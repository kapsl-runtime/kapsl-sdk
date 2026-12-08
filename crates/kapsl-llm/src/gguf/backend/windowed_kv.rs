//! KV topology of the shared pool, and the windowed allocation that gives
//! sliding-window attention layers a fixed ring of blocks.

#[cfg(feature = "gguf-cuda-shared-kv")]
use crate::gguf_backend::{gguf_env_is_truthy, GgufServingConfig};
use kapsl_kv_abi::{
    KvCacheGeometry, KvCacheGroup, KvCachePolicy, KvElementType, KvLayerId, KvShard,
    KvTensorLayout, KvTopology, KAPSL_KV_ABI_VERSION,
};
#[cfg(feature = "gguf-cuda-shared-kv")]
use llama_cpp_2::model::LlamaModel;

/// Windowed KV allocation for sliding-window models (Phase 2 of SWA on
/// shared-KV). Instead of allocating `ctx_per_seq` worth of blocks on every
/// layer, each SWA layer gets a fixed ring of `window_blocks` physical blocks;
/// its block-table row maps logical block `P` to ring slot `P % window_blocks`,
/// so a block is recycled exactly when every position in it has fallen out of
/// every live query's attention window. Full-attention layers are unchanged.
///
/// The paged-attention kernel guarantees it never dereferences a block-table
/// entry below the window start (see `kapsl_swa_window_start` in kapsl-kv.cu),
/// which is what makes recycling safe.
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) struct GgufWindowedKvConfig {
    /// Ring capacity, in blocks, for every sliding-window layer.
    window_blocks: usize,
    /// Logical attention window reported through the backend-neutral topology.
    pub(super) window_tokens: u32,
    /// Per-layer flag: `true` = SWA layer (ring-mapped), `false` = full attention.
    pub(super) swa_layers: Vec<bool>,
}

#[cfg(feature = "gguf-cuda-shared-kv")]
impl GgufWindowedKvConfig {
    /// `Some(window_blocks)` when layer `il` is ring-mapped, `None` when full.
    pub(super) fn layer_window(&self, il: usize) -> Option<usize> {
        self.swa_layers
            .get(il)
            .copied()
            .unwrap_or(false)
            .then_some(self.window_blocks)
    }
}

/// Number of physical blocks a sliding-window layer's KV ring must hold.
///
/// A query at position `p` reads keys in `[win_start(p), p]` with
/// `win_start(p) >= p - n_swa + 1` for every supported window type, and one
/// ubatch writes up to `n_ubatch` positions before any of its queries run
/// attention, so `n_swa + n_ubatch` positions must stay live simultaneously
/// (the same bound llama.cpp's native iSWA cache uses for its SWA buffer).
/// The `+ 1` covers block-boundary straddle at both ends.
///
/// Only the shared-KV pool sizes rings, so outside that feature this is
/// compiled solely for its unit tests.
#[cfg(any(feature = "gguf-cuda-shared-kv", all(test, feature = "gguf")))]
pub(super) fn swa_window_blocks(n_swa: usize, n_ubatch: usize, block_size: usize) -> usize {
    (n_swa + n_ubatch).div_ceil(block_size.max(1)) + 1
}

/// Physical blocks a layer needs to cover `logical` logical blocks: capped at
/// the ring size on windowed layers, uncapped on full-attention layers.
#[cfg(any(feature = "gguf-cuda-shared-kv", all(test, feature = "gguf")))]
pub(super) fn windowed_layer_capacity(logical: usize, layer_window: Option<usize>) -> usize {
    match layer_window {
        Some(window_blocks) => logical.min(window_blocks),
        None => logical,
    }
}

/// Build the windowed-KV config for a loaded model, or `None` when windowing
/// is disabled, inapplicable, or would not save memory.
///
/// Opt-in via `KAPSL_GGUF_SWA_WINDOWED_KV` (on top of the Phase 1
/// `KAPSL_GGUF_ENABLE_SWA_SHARED_KV` gate — a SWA model only reaches shared-KV
/// at all when that admitted it).
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn gguf_windowed_kv_config(
    model: &LlamaModel,
    config: GgufServingConfig,
    block_size: usize,
) -> Option<GgufWindowedKvConfig> {
    if !gguf_env_is_truthy("KAPSL_GGUF_SWA_WINDOWED_KV") {
        return None;
    }
    let n_swa = model.n_swa() as usize;
    if n_swa == 0 {
        return None;
    }
    let n_layers = model.n_layer().max(1) as usize;
    let swa_layers: Vec<bool> = (0..n_layers)
        .map(|il| model.is_swa_layer(il as u32))
        .collect();
    let n_swa_layers = swa_layers.iter().filter(|&&s| s).count();
    if n_swa_layers == 0 {
        return None;
    }
    let window_blocks = swa_window_blocks(n_swa, config.n_batch() as usize, block_size);
    let blocks_per_seq = (config.ctx_per_seq as usize)
        .div_ceil(block_size.max(1))
        .max(1);
    if window_blocks >= blocks_per_seq {
        log::info!(
            "[gguf] SWA windowed KV requested but the ring ({window_blocks} blocks incl. \
             ubatch slack) is not smaller than ctx_per_seq ({blocks_per_seq} blocks); \
             keeping full allocation"
        );
        return None;
    }
    log::info!(
        "[gguf] SWA windowed KV enabled: n_swa={n_swa}, swa_layers={n_swa_layers}/{n_layers}, \
         ring={window_blocks} blocks/layer vs {blocks_per_seq} full (per-seq KV ~{}% of uniform)",
        ((n_layers - n_swa_layers) * blocks_per_seq + n_swa_layers * window_blocks) * 100
            / (n_layers * blocks_per_seq).max(1)
    );
    Some(GgufWindowedKvConfig {
        window_blocks,
        window_tokens: n_swa as u32,
        swa_layers,
    })
}

/// Translate llama.cpp's current shared-pool geometry into Kapsl's neutral KV
/// topology. Other adapters can describe heterogeneous cache groups without
/// adopting the fork's uniform raw-pointer descriptor.
#[cfg(any(
    feature = "gguf-cuda-shared-kv",
    feature = "gguf-external-kv",
    all(test, feature = "gguf")
))]
pub(super) fn gguf_shared_kv_topology(
    model_fingerprint: u64,
    n_layers: usize,
    block_size_tokens: usize,
    kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<(&[bool], u32)>,
) -> KvTopology {
    let geometry = KvCacheGeometry::PagedAttention {
        block_size_tokens: block_size_tokens as u32,
        kv_heads: kv_heads as u32,
        key_head_dim: head_dim as u32,
        value_head_dim: head_dim as u32,
        element_type: KvElementType::F16,
        layout: KvTensorLayout::BlockKvHeadTokenDim,
    };
    let mut full_layers = Vec::new();
    let mut windowed_layers = Vec::new();
    for layer in 0..n_layers {
        let is_windowed = sliding_window
            .and_then(|(layers, _)| layers.get(layer))
            .copied()
            .unwrap_or(false);
        if is_windowed {
            windowed_layers.push(KvLayerId::indexed(layer as u32));
        } else {
            full_layers.push(KvLayerId::indexed(layer as u32));
        }
    }

    let mut cache_groups = Vec::with_capacity(2);
    if !full_layers.is_empty() {
        cache_groups.push(KvCacheGroup {
            group_id: "attention.full".to_string(),
            layers: full_layers,
            geometry: geometry.clone(),
            policy: KvCachePolicy::FullAttention,
        });
    }
    if !windowed_layers.is_empty() {
        cache_groups.push(KvCacheGroup {
            group_id: "attention.sliding_window".to_string(),
            layers: windowed_layers,
            geometry,
            policy: KvCachePolicy::SlidingWindow {
                window_tokens: sliding_window.map(|(_, tokens)| tokens).unwrap_or(1),
            },
        });
    }

    KvTopology {
        abi_version: KAPSL_KV_ABI_VERSION,
        model_fingerprint: format!("llama-gguf:{model_fingerprint:016x}"),
        shard: KvShard::default(),
        cache_groups,
    }
}
