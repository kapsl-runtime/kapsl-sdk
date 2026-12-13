//! Serving configuration of the GGUF backend: defaults, the `KAPSL_GGUF_*`
//! environment settings and the llama.cpp model parameters built from them.

#[cfg(feature = "gguf-cuda")]
use crate::gguf_backend::llama_device_list;
use crate::gguf_backend::{estimate_kv_bytes_per_cell, gguf_model_uses_state_space_memory};
#[cfg(feature = "gguf-cuda")]
use crate::gguf_placement::engine_devices;
use kapsl_engine_api::EngineError;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use std::time::Duration;

#[cfg(feature = "gguf")]
const MAX_CONCURRENT_DEFAULT: usize = 32;
#[cfg(feature = "gguf")]
const N_CTX_PER_SEQ_DEFAULT: u32 = 2048;
#[cfg(feature = "gguf")]
pub(super) const GGUF_N_GPU_LAYERS_ENV: &str = "KAPSL_GGUF_N_GPU_LAYERS";
#[cfg(feature = "gguf")]
const GGUF_TARGET_CONCURRENCY_ENV: &str = "KAPSL_GGUF_TARGET_CONCURRENCY";
#[cfg(feature = "gguf")]
pub(super) const GGUF_THREADS_ENV: &str = "KAPSL_GGUF_THREADS";
#[cfg(feature = "gguf")]
const GGUF_QUEUE_DELAY_US_DEFAULT: u64 = 1_000;
#[cfg(feature = "gguf")]
const GGUF_PREFILL_CHUNK_SIZE_DEFAULT: usize = 512;
#[cfg(feature = "gguf")]
pub(super) const GGUF_TIMING_ENV: &str = "KAPSL_GGUF_TIMING";
#[cfg(feature = "gguf")]
pub(super) const GGUF_TIMING_LOG_EVERY_ENV: &str = "KAPSL_GGUF_TIMING_LOG_EVERY";
#[cfg(feature = "gguf")]
pub(super) const GGUF_TIMING_LOG_EVERY_DEFAULT: u64 = 512;
// llama.cpp sequence-copy asserts unless the context uses a full/unified KV buffer.
// Keep this opt-in until we can detect that mode safely at runtime.
#[cfg(feature = "gguf")]
const GGUF_EXACT_PROMPT_KV_REUSE_DEFAULT: bool = false;

#[cfg(feature = "gguf")]
pub(super) fn max_concurrent() -> usize {
    if let Some(value) = std::env::var("KAPSL_GGUF_MAX_CONCURRENT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
    {
        return value;
    }

    std::env::var(GGUF_TARGET_CONCURRENCY_ENV)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(MAX_CONCURRENT_DEFAULT)
}

#[cfg(feature = "gguf")]
pub(super) fn n_ctx_per_seq() -> u32 {
    std::env::var("KAPSL_GGUF_CTX_PER_SEQ")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(N_CTX_PER_SEQ_DEFAULT)
}

/// llama.cpp device values for engine CUDA device `engine_id` (see
/// [`crate::gguf_placement::CudaLlamaDevicePlan`]).
#[cfg(feature = "gguf-cuda")]
fn gguf_cuda_device_plan(
    engine_id: usize,
) -> Result<crate::gguf_placement::CudaLlamaDevicePlan, EngineError> {
    let ordinal = crate::cuda_ordinal::to_cuda_ordinal(engine_id)
        .map_err(|error| EngineError::backend(error.to_string()))?;
    crate::gguf_placement::plan_cuda_llama_devices(
        &llama_device_list(),
        &engine_devices(),
        engine_id,
        ordinal,
    )
    .map_err(|error| EngineError::backend(format!("select llama.cpp CUDA device: {error}")))
}

#[cfg(feature = "gguf")]
pub(super) fn base_gguf_model_params() -> LlamaModelParams {
    let mut params = LlamaModelParams::default();
    params = match std::env::var(GGUF_N_GPU_LAYERS_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        Some(n_gpu_layers) => params.with_n_gpu_layers(n_gpu_layers),
        None => params,
    };
    params
}

pub(super) fn gguf_model_params(device_id: usize) -> Result<LlamaModelParams, EngineError> {
    let params = base_gguf_model_params();
    #[cfg(feature = "gguf-cuda")]
    let params = {
        let plan = gguf_cuda_device_plan(device_id)?;
        params
            .with_devices(&[plan.llama_device])
            .map_err(|error| EngineError::backend(format!("select llama.cpp device: {error}")))?
            .with_main_gpu(plan.main_gpu)
    };
    #[cfg(not(feature = "gguf-cuda"))]
    let _ = device_id;
    Ok(params)
}

/// CPU threads for one llama.cpp context, as `KAPSL_GGUF_THREADS` gives
/// them. Unset or invalid leaves llama.cpp's own default, which is 4 threads
/// whatever the core count.
#[cfg(feature = "gguf")]
pub(super) fn gguf_cpu_threads(value: Option<&str>) -> Option<i32> {
    value
        .and_then(|value| value.trim().parse::<i32>().ok())
        .filter(|threads| *threads > 0)
}

#[cfg(feature = "gguf")]
fn gguf_queue_delay() -> Duration {
    let micros = std::env::var("KAPSL_GGUF_QUEUE_DELAY_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(GGUF_QUEUE_DELAY_US_DEFAULT);
    Duration::from_micros(micros)
}

#[cfg(feature = "gguf")]
pub(super) fn gguf_prefill_chunk_size() -> usize {
    std::env::var("KAPSL_GGUF_PREFILL_CHUNK_SIZE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(GGUF_PREFILL_CHUNK_SIZE_DEFAULT)
}

#[cfg(feature = "gguf")]
fn gguf_exact_prompt_kv_reuse() -> bool {
    std::env::var("KAPSL_GGUF_EXACT_PROMPT_KV_REUSE")
        .ok()
        .map(|v| {
            let v = v.trim().to_ascii_lowercase();
            !matches!(v.as_str(), "0" | "false" | "no" | "off")
        })
        .unwrap_or(GGUF_EXACT_PROMPT_KV_REUSE_DEFAULT)
}

#[cfg(any(feature = "gguf-cuda-shared-kv", all(test, feature = "gguf")))]
pub(super) fn gguf_cross_session_prefix_cache_opt_in(value: Option<&str>) -> bool {
    value
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            matches!(value.as_str(), "1" | "true" | "yes" | "on")
        })
        .unwrap_or(false)
}

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn gguf_allow_cross_session_prefix_cache() -> bool {
    let value = std::env::var("KAPSL_GGUF_ALLOW_CROSS_SESSION_PREFIX_CACHE").ok();
    gguf_cross_session_prefix_cache_opt_in(value.as_deref())
}

#[cfg(feature = "gguf")]
#[derive(Clone, Copy, Debug)]
pub(super) struct GgufServingConfig {
    pub(super) max_concurrent: usize,
    pub(super) ctx_per_seq: u32,
    pub(super) queue_delay: Duration,
    pub(super) prefill_chunk_size: usize,
    pub(super) exact_prompt_kv_reuse: bool,
    pub(super) kv_bytes_per_cell: usize,
    /// True when the model's memory includes recurrent/SSM state (Mamba,
    /// RWKV, or a hybrid mix like Jamba/Granite) rather than being a pure
    /// per-token attention KV cache. `update_gguf_metrics` uses this to avoid
    /// reporting KV pressure that scales with generated token count: real
    /// recurrent-state footprint is ~constant per active sequence, not
    /// proportional to how far each sequence has decoded. These models always
    /// run on llama.cpp's native memory (the shared-KV pool guard rejects
    /// them unconditionally), regardless of which KV backend feature is
    /// compiled in.
    pub(super) uses_state_space_memory: bool,
}

#[cfg(feature = "gguf")]
impl GgufServingConfig {
    pub(super) fn from_model(model: &LlamaModel, n_ctx_train: u32) -> Self {
        let max_concurrent = max_concurrent();
        let ctx_per_seq = n_ctx_per_seq().min(n_ctx_train);
        let prefill_chunk_size = gguf_prefill_chunk_size().min(ctx_per_seq as usize).max(1);
        Self {
            max_concurrent,
            ctx_per_seq,
            queue_delay: gguf_queue_delay(),
            prefill_chunk_size,
            exact_prompt_kv_reuse: gguf_exact_prompt_kv_reuse(),
            kv_bytes_per_cell: estimate_kv_bytes_per_cell(model),
            uses_state_space_memory: gguf_model_uses_state_space_memory(model),
        }
    }

    pub(super) fn total_ctx(self) -> usize {
        self.max_concurrent * self.ctx_per_seq as usize
    }

    pub(super) fn n_batch(self) -> u32 {
        self.prefill_chunk_size
            .saturating_add(self.max_concurrent.max(1)) as u32
    }
}

/// Parse an environment variable using the same truthiness rules as the other
/// `KAPSL_GGUF_*` boolean toggles: unset, empty, `0`, `false`, `no`, `off`
/// (case-insensitive) are false; anything else is true.
#[cfg(feature = "gguf")]
pub(super) fn gguf_env_is_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(false)
}
