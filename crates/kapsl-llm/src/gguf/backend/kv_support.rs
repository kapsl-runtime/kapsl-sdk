//! Which KV path a model can take: whether its architecture supports the
//! shared pool, and whether it keeps recurrent (state-space) memory.

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
use crate::gguf_backend::gguf_env_is_truthy;
use llama_cpp_2::model::LlamaModel;

/// Decide whether the Kapsl shared-KV (paged external KV) path can serve a
/// loaded GGUF model. Returns `Some(reason)` when it cannot and the engine must
/// fall back to llama.cpp's native KV cache instead.
///
/// The shared-KV ABI (`llama_kapsl_kv_pool_desc`) describes a *single uniform*
/// KV geometry: one `num_kv_heads`/`head_dim`, a separate-K/V `[2, …]` block
/// layout, and full causal attention only. Architectures that violate those
/// assumptions either hard-abort inside llama.cpp — `create_memory()` runs
/// `GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE)` when a kapsl pool is
/// attached — or silently bypass the external pool (recurrent / hybrid memory),
/// wasting the allocation. We detect those here, before the pool is built, via
/// architecture-scoped GGUF metadata so the model runs correctly on the native
/// path rather than crashing or producing a mislabeled benchmark.
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
pub(super) fn gguf_shared_kv_disable_reason(model: &LlamaModel) -> Option<String> {
    // Operator override — this is the real wiring for the flag the benchmark
    // scripts already pass (previously a no-op read by nothing).
    if gguf_env_is_truthy("KAPSL_GGUF_DISABLE_SHARED_KV") {
        return Some("disabled by KAPSL_GGUF_DISABLE_SHARED_KV".to_string());
    }

    // Escape hatch for deliberately exercising the shared-KV path on an
    // architecture this guard would otherwise reject (e.g. measuring the
    // sliding-window abort, or a model whose metadata trips the conservative
    // detection below). Opt-in only; may abort or produce wrong output.
    if gguf_env_is_truthy("KAPSL_GGUF_FORCE_SHARED_KV") {
        log::warn!(
            "[gguf] KAPSL_GGUF_FORCE_SHARED_KV set: bypassing shared-KV architecture guard; \
             this may abort or yield incorrect output on unsupported models"
        );
        return None;
    }

    let arch = model
        .meta_val_str("general.architecture")
        .unwrap_or_default();
    let has_key = |suffix: &str| model.meta_val_str(&format!("{arch}.{suffix}")).is_ok();
    let pos_int = |suffix: &str| {
        model
            .meta_val_str(&format!("{arch}.{suffix}"))
            .ok()
            .and_then(|v| v.trim().parse::<i64>().ok())
            .is_some_and(|n| n > 0)
    };

    // Phase 1: the kapsl paged-attention kernel now applies a per-layer
    // sliding-window mask, so SWA models can run on the shared-KV path. This is
    // opt-in until GPU-verified — by default SWA still falls back to the native
    // cache. Recurrent/hybrid and MLA remain unconditionally unsupported.
    let allow_swa = gguf_env_is_truthy("KAPSL_GGUF_ENABLE_SWA_SHARED_KV");

    // `n_swa` is the authoritative post-load window size: it is populated by
    // llama.cpp's per-architecture hparam loader regardless of which GGUF key
    // (or hard-coded default) the window came from, so it catches models the
    // raw-metadata heuristics below would miss (see `classify_shared_kv_support`).
    classify_shared_kv_support(&arch, model.n_swa(), allow_swa, has_key, pos_int)
}

/// Architectures whose sliding-window attention is quality-verified on the
/// shared-KV paged path (sampled eval vs native shows no regression). The Gemma
/// family is all-RoPE ISWA: gemma2/gemma3 are eval-verified; gemma3n/gemma4 share
/// the same structure. Cohere2 (and other SWA families) are excluded — cohere2's
/// NoPE global-attention layers degenerate on the paged path, and the rest are
/// not yet eval-checked. Extend this as more families are verified.
#[cfg(any(
    feature = "gguf-cuda-shared-kv",
    feature = "gguf-external-kv",
    all(test, feature = "gguf")
))]
fn swa_shared_kv_arch_verified(arch: &str) -> bool {
    matches!(arch, "gemma2" | "gemma3" | "gemma3n" | "gemma4")
}

/// Pure classification core of [`gguf_shared_kv_disable_reason`], separated so it
/// can be unit-tested without a loaded model. Returns `Some(reason)` when the
/// uniform shared-KV pool cannot represent the model and the engine must fall
/// back to llama.cpp's native KV cache.
///
/// `n_swa` is the loaded model's sliding-window size (`0` for full attention);
/// `allow_swa` opts sliding-window models onto the shared-KV path (Phase 1,
/// gated by `KAPSL_GGUF_ENABLE_SWA_SHARED_KV`); `has_key`/`pos_int` look up
/// architecture-scoped GGUF metadata (already prefixed with `<arch>.` by the
/// caller) — presence, and positive-integer value, respectively.
#[cfg(any(
    feature = "gguf-cuda-shared-kv",
    feature = "gguf-external-kv",
    all(test, feature = "gguf")
))]
pub(super) fn classify_shared_kv_support(
    arch: &str,
    n_swa: u32,
    allow_swa: bool,
    has_key: impl Fn(&str) -> bool,
    pos_int: impl Fn(&str) -> bool,
) -> Option<String> {
    if arch.is_empty() {
        // Without a known architecture we cannot vet the KV geometry; stay on
        // the safe native path rather than risk a mismatch or abort.
        return Some("unknown architecture (no general.architecture metadata)".to_string());
    }

    // 1. Sliding-window / ISWA / chunked attention (Gemma 2/3, Phi-3-SWA,
    //    Cohere2, Llama 4, gpt-oss, …). The kapsl paged-attention kernel applies
    //    the per-layer window mask (Phase 1), but this is opt-in until verified;
    //    when disabled, keep these off the pool (llama.cpp would otherwise abort
    //    on `swa_type == NONE`).
    //
    //    Prefer the authoritative `n_swa` over the metadata key: architectures
    //    such as Llama 4 hard-code a non-zero window (swa_type = CHUNKED,
    //    n_swa = 8192) when `attention.sliding_window` is absent, so the key
    //    check alone lets them slip through.
    let is_swa = n_swa > 0 || pos_int("attention.sliding_window");
    if is_swa {
        if !allow_swa {
            // Opt-in disabled: keep every SWA model on the native cache.
            return Some(format!(
                "sliding-window/chunked attention (arch={arch}, n_swa={n_swa})"
            ));
        }
        if !swa_shared_kv_arch_verified(arch) {
            // Opt-in enabled but this architecture is not on the quality-verified
            // allowlist. Cohere2 (NoPE global layers) regresses on the paged path
            // and other SWA families are not yet eval-checked, so they stay native
            // even with the flag set. Use KAPSL_GGUF_FORCE_SHARED_KV to override.
            return Some(format!(
                "sliding-window attention on unverified arch for shared-KV (arch={arch})"
            ));
        }
    }

    // 2. Multi-head latent attention (DeepSeek-V2/V3-style): the compressed
    //    latent KV does not fit the [2, num_kv_heads, head_dim] pool layout.
    if has_key("attention.kv_lora_rank") {
        return Some(format!("multi-head latent attention (arch={arch})"));
    }

    // 3. Recurrent / hybrid state-space memory (Mamba, RWKV, Jamba, Falcon-H1,
    //    Nemotron-H, …): these route through llama.cpp's recurrent / hybrid
    //    memory and ignore the external pool entirely. Detected by the presence
    //    of SSM / WKV metadata rather than an exact architecture allowlist.
    if gguf_uses_state_space_memory(&has_key) {
        return Some(format!("recurrent/hybrid state-space memory (arch={arch})"));
    }

    None
}

/// True when the model's memory is (partly or fully) recurrent state-space
/// (Mamba/RWKV) rather than a pure growing per-token attention KV cache —
/// detected via the same SSM/WKV metadata keys llama.cpp's own hparam loader
/// requires to build any of these architectures (Mamba, Mamba2, RWKV6/7,
/// Jamba, Falcon-H1, Nemotron-H, Granite-hybrid, …), so this generalizes
/// without an exact architecture allowlist. `has_key` takes an
/// architecture-scoped GGUF metadata suffix, matching the shared-KV guard's
/// convention.
///
/// Available whenever GGUF serving is compiled in (not gated behind the CUDA
/// shared-KV pool feature): these models always run on llama.cpp's native
/// memory regardless of which KV backend feature is enabled, so callers that
/// need to reason about their memory shape (e.g. KV metrics) need this
/// outside the shared-KV-only code paths too.
#[cfg(feature = "gguf")]
pub(super) fn gguf_uses_state_space_memory(has_key: impl Fn(&str) -> bool) -> bool {
    has_key("ssm.state_size") || has_key("ssm.conv_kernel") || has_key("wkv.head_size")
}

/// [`gguf_uses_state_space_memory`] applied to a loaded model's own
/// architecture-scoped metadata.
#[cfg(feature = "gguf")]
pub(super) fn gguf_model_uses_state_space_memory(model: &LlamaModel) -> bool {
    let arch = model
        .meta_val_str("general.architecture")
        .unwrap_or_default();
    let has_key = |suffix: &str| model.meta_val_str(&format!("{arch}.{suffix}")).is_ok();
    gguf_uses_state_space_memory(has_key)
}
