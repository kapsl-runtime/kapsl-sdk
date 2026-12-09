//! Planned memory of a GGUF model before it is loaded: KV bytes per cell,
//! compute buffers, scratch, and the block counts of the paged KV pools.

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
use crate::gguf_backend::GgufServingConfig;
use crate::gguf_backend::{gguf_prefill_chunk_size, max_concurrent, n_ctx_per_seq};
#[cfg(feature = "gguf-cuda-shared-kv")]
use crate::gguf_backend::{windowed_layer_capacity, GgufWindowedKvConfig};
use kapsl_engine_api::EngineError;
use llama_cpp_2::model::LlamaModel;
use std::path::Path;

#[cfg(feature = "gguf")]
pub(super) fn estimate_kv_bytes_per_cell(model: &LlamaModel) -> usize {
    let n_head_kv = model.n_head_kv().max(1) as usize;
    let head_dim_k = model.n_embd_head_k().max(1) as usize;
    let head_dim_v = model.n_embd_head_v().max(1) as usize;

    // llama.cpp reports this path as K/V f16 in the load log. Treat one KV cell
    // as K + V for every layer so Prometheus/admission logic has a comparable
    // capacity signal to the native/ONNX paths.
    model.n_layer().max(1) as usize
        * n_head_kv
        * (head_dim_k + head_dim_v)
        * std::mem::size_of::<u16>()
}

/// Shape inputs of llama.cpp's worst-case compute-buffer reservation.
#[cfg(feature = "gguf")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ComputeBufferShape {
    pub(super) n_vocab: usize,
    pub(super) n_embd: usize,
    pub(super) n_ff: usize,
    /// Tokens per micro-batch (`n_ubatch`); the reserve graph is built for this
    /// many tokens, every one of which may be an output row.
    pub(super) n_ubatch: usize,
    /// Total context cells (`n_ctx` = `n_seq_max` * context per sequence).
    pub(super) n_ctx: usize,
}

/// Estimates the per-context device compute buffer llama.cpp reserves, in bytes.
///
/// ```text
/// bytes = (8*n_vocab*n_ubatch + 4*(n_embd + n_ff)*n_ubatch + 256*n_ctx) * 17/16
/// ```
///
/// * `8 * n_vocab * n_ubatch`: with backend sampling every sequence slot is
///   sampled on-device, so the reserve graph holds the f32 logits for all
///   `n_ubatch` rows plus the sampler's working copy (2 x 4 bytes per logit).
///   This is >98% of the buffer for the Qwen2.5 family (151,936-token vocab).
/// * `4 * (n_embd + n_ff) * n_ubatch`: one f32 hidden and FFN activation row per
///   token. An upper bound; measured activations are 13 KB/token (0.5B) and
///   18 KB/token (3B) against 23 KB and 52 KB here.
/// * `256 * n_ctx`: attention mask / position bookkeeping, fitted (~230 B/cell).
/// * `17/16`: 6.25% headroom so the estimate stays an upper bound across
///   backends. The measured buffer replaces the estimate after load.
///
/// Error against measurements (kapsl llama.cpp fork, Qwen2.5 Q4_K_M, buffer read
/// from `LlamaContext::device_compute_memory` after the scheduler reserve; see
/// `COMPUTE_BUFFER_MEASUREMENTS` in the tests and `docs/gguf-memory-accounting.md`):
///
/// * Metal, 0.5B and 3B, `n_ubatch` 136..1032, `n_ctx` 4096..65536: the raw
///   formula is +1.0% to +5.3% above measured, the planned value (with margin)
///   +7.3% to +11.9%. The 3B overshoot comes from the activation upper bound.
/// * CUDA (RTX 3090, 0.5B, 616.26 MiB): the run's `KAPSL_GGUF_*` settings were
///   not recorded; assuming defaults (`n_ubatch` 544, `n_ctx` 65536) the raw
///   formula is +6.9% and the planned value +13.5%. CUDA is not yet measured
///   for 3B; re-run `tests/gguf_memory_probe.rs` on a GPU box to confirm.
#[cfg(feature = "gguf")]
pub(super) fn estimate_compute_buffer_bytes(shape: ComputeBufferShape) -> usize {
    const MIN_BYTES: usize = 64 * 1024 * 1024;
    let logits = 8usize
        .saturating_mul(shape.n_vocab)
        .saturating_mul(shape.n_ubatch);
    let activations = 4usize
        .saturating_mul(shape.n_embd.saturating_add(shape.n_ff))
        .saturating_mul(shape.n_ubatch);
    let context = 256usize.saturating_mul(shape.n_ctx);
    let raw = logits.saturating_add(activations).saturating_add(context);
    (raw.saturating_add(raw / 16)).max(MIN_BYTES)
}

/// Planned compute-buffer bytes for the context `run_scheduler` will create.
/// Falls back to the legacy `max(file_size / 8, 256 MiB)` guess when the GGUF
/// header cannot be read, so planning never fails on account of the estimate.
#[cfg(feature = "gguf")]
pub(super) fn planned_gguf_scratch_bytes(model_path: &Path, file_bytes: usize) -> usize {
    let legacy = (file_bytes / 8).max(256 * 1024 * 1024);
    let config = match kapsl_loader::gguf_loader::GgufFile::open(model_path)
        .and_then(|file| file.extract_config())
    {
        Ok(config) => config,
        Err(error) => {
            log::warn!(
                "[gguf] cannot read GGUF config for compute-buffer planning ({error}); \
                 using file-size heuristic"
            );
            return legacy;
        }
    };
    let max_concurrent = max_concurrent().max(1);
    let ctx_per_seq = n_ctx_per_seq()
        .min(config.max_position_embeddings as u32)
        .max(1) as usize;
    // Mirrors `GgufServingConfig::{from_model, n_batch}`.
    let prefill_chunk = gguf_prefill_chunk_size().min(ctx_per_seq).max(1);
    estimate_compute_buffer_bytes(ComputeBufferShape {
        n_vocab: config.vocab_size,
        n_embd: config.hidden_size,
        n_ff: config.intermediate_size,
        n_ubatch: prefill_chunk.saturating_add(max_concurrent),
        n_ctx: max_concurrent.saturating_mul(ctx_per_seq),
    })
}

#[cfg(feature = "gguf")]
pub(super) fn planned_gguf_kv_bytes(model_path: &Path) -> Result<usize, EngineError> {
    let file = kapsl_loader::gguf_loader::GgufFile::open(model_path)
        .map_err(|error| EngineError::backend(format!("read GGUF metadata: {error}")))?;
    let config = file
        .extract_config()
        .map_err(|error| EngineError::backend(format!("read GGUF config: {error}")))?;
    let ctx_per_sequence = n_ctx_per_seq()
        .min(config.max_position_embeddings as u32)
        .max(1) as usize;
    let bytes_per_cell = config
        .num_hidden_layers
        .max(1)
        .saturating_mul(config.num_kv_heads().max(1))
        .saturating_mul(config.head_dim().max(1))
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<u16>());
    Ok(max_concurrent()
        .max(1)
        .saturating_mul(ctx_per_sequence)
        .saturating_mul(bytes_per_cell))
}

#[cfg(any(
    feature = "gguf-cuda-shared-kv",
    feature = "gguf-external-kv",
    all(test, feature = "gguf")
))]
pub(super) fn planned_gguf_request_kv_bytes(
    prompt_tokens: usize,
    max_new_tokens: usize,
    ctx_per_seq: usize,
    block_size: usize,
    kv_bytes_per_cell: usize,
) -> usize {
    if ctx_per_seq == 0 || block_size == 0 || kv_bytes_per_cell == 0 {
        return 0;
    }

    let requested_tokens = prompt_tokens
        .saturating_add(max_new_tokens)
        .min(ctx_per_seq);
    let reserved_tokens = requested_tokens
        .div_ceil(block_size)
        .saturating_mul(block_size)
        .min(ctx_per_seq.div_ceil(block_size).saturating_mul(block_size));
    reserved_tokens.saturating_mul(kv_bytes_per_cell)
}

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn gguf_shared_kv_block_count(
    n_layers: usize,
    config: GgufServingConfig,
    block_size: usize,
    windowed: Option<&GgufWindowedKvConfig>,
) -> usize {
    if let Some(blocks) = std::env::var("KAPSL_GGUF_CUDA_SHARED_KV_POOL_BLOCKS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        return blocks.max(n_layers);
    }
    let blocks_per_seq = (config.ctx_per_seq as usize)
        .div_ceil(block_size.max(1))
        .max(1);
    // Windowed SWA layers never hold more than their ring, so the pool can be
    // sized for it — this is where the Phase 2 memory saving is realized.
    let per_seq_blocks: usize = match windowed {
        Some(w) => (0..n_layers)
            .map(|il| windowed_layer_capacity(blocks_per_seq, w.layer_window(il)))
            .sum(),
        None => n_layers.saturating_mul(blocks_per_seq),
    };
    per_seq_blocks
        .saturating_mul(config.max_concurrent.max(1))
        .max(n_layers)
}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
pub(super) fn gguf_external_kv_block_count(
    n_layers: usize,
    config: GgufServingConfig,
    block_size: usize,
) -> usize {
    if let Some(blocks) = std::env::var("KAPSL_GGUF_CUDA_SHARED_KV_POOL_BLOCKS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|blocks| *blocks > 0)
    {
        return blocks.max(n_layers);
    }
    let blocks_per_sequence = (config.ctx_per_seq as usize)
        .div_ceil(block_size.max(1))
        .max(1);
    n_layers
        .saturating_mul(blocks_per_sequence)
        .saturating_mul(config.max_concurrent.max(1))
        .max(n_layers)
}
