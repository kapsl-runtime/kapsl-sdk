//! GGUF inference through llama.cpp with optional shared-KV integration.

#[cfg(feature = "gguf")]
use crate::gguf_placement::{
    allocation_id_for, engine_devices, host_weights_counted_once, place_bytes, plan_rows,
    DeviceBytes, EngineDeviceInfo, LlamaDeviceInfo, LlamaDeviceKind, PlacementReport, PlanInput,
};
#[cfg(feature = "gguf")]
use crate::gguf_sequence_admission::{GgufSequenceAdmission, RequestAdmission, RequestGuard};
#[cfg(feature = "gguf")]
use crate::prompt_adapter::{chat_template_from_model_identifiers, prompt_is_explicitly_formatted};
use async_stream::stream;
use async_trait::async_trait;
use kapsl_engine_api::{
    BatchingPolicy, EngineModelInfo, ExternalDeviceMemory, ExternalDeviceMemoryReport,
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain, MemoryReport,
    RequestMemoryAdmission, TensorDtype,
};
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineMetrics, EngineStream, InferenceRequest,
};
#[cfg(feature = "gguf-cuda-shared-kv")]
use kapsl_kv_abi::KvFeature;
#[cfg(feature = "gguf")]
use kapsl_kv_abi::{KvBackendCapabilities, KvTopology};
#[cfg(any(
    feature = "gguf-cuda-shared-kv",
    feature = "gguf-external-kv",
    all(test, feature = "gguf")
))]
use kapsl_kv_abi::{
    KvCacheGeometry, KvCacheGroup, KvCachePolicy, KvElementType, KvLayerId, KvShard,
    KvTensorLayout, KAPSL_KV_ABI_VERSION,
};
#[cfg(feature = "gguf")]
use std::collections::VecDeque;
#[cfg(feature = "gguf")]
use std::num::NonZeroU32;
use std::path::Path;
#[cfg(feature = "gguf")]
use std::sync::mpsc as std_mpsc;
#[cfg(feature = "gguf")]
use std::sync::{
    atomic::{AtomicU64, Ordering},
    OnceLock,
};
use std::sync::{Arc, Mutex};
#[cfg(feature = "gguf")]
use std::time::{Duration, Instant};

#[cfg(feature = "gguf-cuda-shared-kv")]
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DeviceRepr, DriverError};
#[cfg(feature = "gguf-cuda-shared-kv")]
use kapsl_hal::cpu_block_store::CpuBlockStore;
#[cfg(feature = "gguf-cuda-shared-kv")]
use kapsl_hal::cross_device_scheduler::CrossDevicePoolScheduler;
#[cfg(feature = "gguf-cuda-shared-kv")]
use kapsl_hal::gpu_arena::{
    GpuBlockPool, GpuDevicePool, GpuPoolHandle, PoolAllocationClass, PoolOwner,
};
#[cfg(feature = "gguf-cuda-shared-kv")]
use kapsl_hal::prefix_cache::PrefixBlockCache;
#[cfg(feature = "gguf")]
use llama_cpp_2::{
    context::params::LlamaContextParams,
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{params::LlamaModelParams, AddBos, LlamaChatMessage, LlamaModel},
    sampling::LlamaSampler,
    token::{logit_bias::LlamaLogitBias, LlamaToken},
    TokenToStringError,
};
#[cfg(feature = "gguf")]
use llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_AUTO;
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
use llama_cpp_sys_2::{llama_kapsl_kv_pool_desc, LLAMA_KAPSL_KV_DTYPE_F16};

// ─── Configuration ────────────────────────────────────────────────────────────

#[cfg(feature = "gguf")]
const MAX_CONCURRENT_DEFAULT: usize = 32;
#[cfg(feature = "gguf")]
const N_CTX_PER_SEQ_DEFAULT: u32 = 2048;
#[cfg(feature = "gguf")]
const GGUF_N_GPU_LAYERS_ENV: &str = "KAPSL_GGUF_N_GPU_LAYERS";
#[cfg(feature = "gguf")]
const GGUF_TARGET_CONCURRENCY_ENV: &str = "KAPSL_GGUF_TARGET_CONCURRENCY";
#[cfg(feature = "gguf")]
const GGUF_THREADS_ENV: &str = "KAPSL_GGUF_THREADS";
#[cfg(feature = "gguf")]
const GGUF_QUEUE_DELAY_US_DEFAULT: u64 = 1_000;
#[cfg(feature = "gguf")]
const GGUF_PREFILL_CHUNK_SIZE_DEFAULT: usize = 512;
#[cfg(feature = "gguf")]
const GGUF_TIMING_ENV: &str = "KAPSL_GGUF_TIMING";
#[cfg(feature = "gguf")]
const GGUF_TIMING_LOG_EVERY_ENV: &str = "KAPSL_GGUF_TIMING_LOG_EVERY";
#[cfg(feature = "gguf")]
const GGUF_TIMING_LOG_EVERY_DEFAULT: u64 = 512;
// llama.cpp sequence-copy asserts unless the context uses a full/unified KV buffer.
// Keep this opt-in until we can detect that mode safely at runtime.
#[cfg(feature = "gguf")]
const GGUF_EXACT_PROMPT_KV_REUSE_DEFAULT: bool = false;

#[cfg(feature = "gguf")]
static GGUF_TIMING_BATCH_BUILD_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_BATCH_BUILD_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_DECODE_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_DECODE_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_SAMPLE_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_SAMPLE_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_PIECE_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_PIECE_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_EMIT_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_EMIT_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_KV_RESERVE_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_KV_RESERVE_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_KV_FAST_PATH_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_KV_EXTEND_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_KV_LOOKUP_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_LAST_LOGGED_SAMPLE_CALLS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "gguf")]
fn max_concurrent() -> usize {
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
fn n_ctx_per_seq() -> u32 {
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
fn gguf_model_params(device_id: usize) -> Result<LlamaModelParams, EngineError> {
    let mut params = LlamaModelParams::default();
    params = match std::env::var(GGUF_N_GPU_LAYERS_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        Some(n_gpu_layers) => params.with_n_gpu_layers(n_gpu_layers),
        None => params,
    };
    #[cfg(feature = "gguf-cuda")]
    {
        let plan = gguf_cuda_device_plan(device_id)?;
        params = params
            .with_devices(&[plan.llama_device])
            .map_err(|error| EngineError::backend(format!("select llama.cpp device: {error}")))?
            .with_main_gpu(plan.main_gpu);
    }
    #[cfg(not(feature = "gguf-cuda"))]
    let _ = device_id;
    Ok(params)
}

/// CPU threads for one llama.cpp context, as `KAPSL_GGUF_THREADS` gives
/// them. Unset or invalid leaves llama.cpp's own default, which is 4 threads
/// whatever the core count.
#[cfg(feature = "gguf")]
fn gguf_cpu_threads(value: Option<&str>) -> Option<i32> {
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
fn gguf_prefill_chunk_size() -> usize {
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
fn gguf_cross_session_prefix_cache_opt_in(value: Option<&str>) -> bool {
    value
        .map(|value| {
            let value = value.trim().to_ascii_lowercase();
            matches!(value.as_str(), "1" | "true" | "yes" | "on")
        })
        .unwrap_or(false)
}

#[cfg(feature = "gguf-cuda-shared-kv")]
fn gguf_allow_cross_session_prefix_cache() -> bool {
    let value = std::env::var("KAPSL_GGUF_ALLOW_CROSS_SESSION_PREFIX_CACHE").ok();
    gguf_cross_session_prefix_cache_opt_in(value.as_deref())
}

#[cfg(feature = "gguf")]
fn gguf_timing_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(GGUF_TIMING_ENV)
            .ok()
            .map(|v| {
                let v = v.trim().to_ascii_lowercase();
                !matches!(v.as_str(), "" | "0" | "false" | "no" | "off")
            })
            .unwrap_or(false)
    })
}

#[cfg(feature = "gguf")]
fn gguf_timing_log_every() -> u64 {
    static LOG_EVERY: OnceLock<u64> = OnceLock::new();
    *LOG_EVERY.get_or_init(|| {
        std::env::var(GGUF_TIMING_LOG_EVERY_ENV)
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(GGUF_TIMING_LOG_EVERY_DEFAULT)
    })
}

#[cfg(feature = "gguf")]
fn gguf_timing_elapsed_us(start: Instant) -> u64 {
    start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

#[cfg(feature = "gguf")]
fn gguf_timing_record(calls: &AtomicU64, micros: &AtomicU64, start: Instant) {
    calls.fetch_add(1, Ordering::Relaxed);
    micros.fetch_add(gguf_timing_elapsed_us(start), Ordering::Relaxed);
}

/// Wrap `prompt` in the chat template family guessed from the model's GGUF
/// identity (`general.name`, `general.architecture`), or return it unchanged
/// when no family is recognised.
#[cfg(feature = "gguf")]
fn gguf_family_prompt(model: &LlamaModel, prompt: String) -> String {
    let identifiers: Vec<String> = ["general.name", "general.architecture"]
        .iter()
        .filter_map(|key| model.meta_val_str(key).ok())
        .collect();
    match chat_template_from_model_identifiers(identifiers.iter().map(String::as_str)) {
        Some(template) => template.render(&prompt),
        None => prompt,
    }
}

#[cfg(feature = "gguf")]
fn gguf_prepare_prompt(model: &LlamaModel, prompt: String) -> Result<String, EngineError> {
    if prompt.trim().is_empty() || prompt_is_explicitly_formatted(&prompt) {
        return Ok(prompt);
    }

    let Ok(template) = model.chat_template(None) else {
        return Ok(gguf_family_prompt(model, prompt));
    };
    let message = LlamaChatMessage::new("user".to_string(), prompt.clone())
        .map_err(|e| EngineError::backend(format!("chat message build failed: {e}")))?;

    // llama.cpp only renders the templates it recognises. A fine-tune that ships
    // its own Jinja makes `apply_chat_template` fail with `ffi error -1`; that
    // must not fail the request, so fall back to the family guess (or the raw
    // prompt) exactly as for a GGUF with no embedded template.
    match model.apply_chat_template(&template, &[message], true) {
        Ok(rendered) => Ok(rendered),
        Err(e) => {
            log::warn!(
                "[gguf] embedded chat template could not be applied ({e}); falling back to the model-family template"
            );
            Ok(gguf_family_prompt(model, prompt))
        }
    }
}

#[cfg(feature = "gguf")]
struct GgufTimingGuard {
    calls: &'static AtomicU64,
    micros: &'static AtomicU64,
    start: Option<Instant>,
}

#[cfg(feature = "gguf")]
impl GgufTimingGuard {
    fn new(calls: &'static AtomicU64, micros: &'static AtomicU64) -> Self {
        Self {
            calls,
            micros,
            start: gguf_timing_enabled().then(Instant::now),
        }
    }
}

#[cfg(feature = "gguf")]
impl Drop for GgufTimingGuard {
    fn drop(&mut self) {
        if let Some(start) = self.start.take() {
            gguf_timing_record(self.calls, self.micros, start);
        }
    }
}

#[cfg(feature = "gguf")]
fn gguf_timing_avg_us(calls: u64, micros: u64) -> f64 {
    if calls == 0 {
        0.0
    } else {
        micros as f64 / calls as f64
    }
}

#[cfg(feature = "gguf")]
fn gguf_timing_maybe_log(force: bool) {
    if !gguf_timing_enabled() {
        return;
    }

    let sample_calls = GGUF_TIMING_SAMPLE_CALLS.load(Ordering::Relaxed);
    if sample_calls == 0 {
        return;
    }

    let log_every = gguf_timing_log_every();
    let last = GGUF_TIMING_LAST_LOGGED_SAMPLE_CALLS.load(Ordering::Relaxed);
    if !force && sample_calls / log_every == last / log_every {
        return;
    }
    GGUF_TIMING_LAST_LOGGED_SAMPLE_CALLS.store(sample_calls, Ordering::Relaxed);

    let batch_calls = GGUF_TIMING_BATCH_BUILD_CALLS.load(Ordering::Relaxed);
    let batch_us = GGUF_TIMING_BATCH_BUILD_US.load(Ordering::Relaxed);
    let decode_calls = GGUF_TIMING_DECODE_CALLS.load(Ordering::Relaxed);
    let decode_us = GGUF_TIMING_DECODE_US.load(Ordering::Relaxed);
    let sample_us = GGUF_TIMING_SAMPLE_US.load(Ordering::Relaxed);
    let piece_calls = GGUF_TIMING_PIECE_CALLS.load(Ordering::Relaxed);
    let piece_us = GGUF_TIMING_PIECE_US.load(Ordering::Relaxed);
    let emit_calls = GGUF_TIMING_EMIT_CALLS.load(Ordering::Relaxed);
    let emit_us = GGUF_TIMING_EMIT_US.load(Ordering::Relaxed);
    let kv_calls = GGUF_TIMING_KV_RESERVE_CALLS.load(Ordering::Relaxed);
    let kv_us = GGUF_TIMING_KV_RESERVE_US.load(Ordering::Relaxed);
    let kv_fast = GGUF_TIMING_KV_FAST_PATH_CALLS.load(Ordering::Relaxed);
    let kv_extend = GGUF_TIMING_KV_EXTEND_CALLS.load(Ordering::Relaxed);
    let kv_lookup = GGUF_TIMING_KV_LOOKUP_CALLS.load(Ordering::Relaxed);

    eprintln!(
        "[gguf-timing] calls batch={} decode={} sample={} piece={} emit={} kv={} \
         avg_us batch={:.1} decode={:.1} sample={:.1} piece={:.1} emit={:.1} kv={:.1} \
         kv_paths fast={} extend={} lookup={}",
        batch_calls,
        decode_calls,
        sample_calls,
        piece_calls,
        emit_calls,
        kv_calls,
        gguf_timing_avg_us(batch_calls, batch_us),
        gguf_timing_avg_us(decode_calls, decode_us),
        gguf_timing_avg_us(sample_calls, sample_us),
        gguf_timing_avg_us(piece_calls, piece_us),
        gguf_timing_avg_us(emit_calls, emit_us),
        gguf_timing_avg_us(kv_calls, kv_us),
        kv_fast,
        kv_extend,
        kv_lookup,
    );
}

#[cfg(feature = "gguf")]
#[derive(Clone, Copy, Debug)]
struct GgufServingConfig {
    max_concurrent: usize,
    ctx_per_seq: u32,
    queue_delay: Duration,
    prefill_chunk_size: usize,
    exact_prompt_kv_reuse: bool,
    kv_bytes_per_cell: usize,
    /// True when the model's memory includes recurrent/SSM state (Mamba,
    /// RWKV, or a hybrid mix like Jamba/Granite) rather than being a pure
    /// per-token attention KV cache. `update_gguf_metrics` uses this to avoid
    /// reporting KV pressure that scales with generated token count: real
    /// recurrent-state footprint is ~constant per active sequence, not
    /// proportional to how far each sequence has decoded. These models always
    /// run on llama.cpp's native memory (the shared-KV pool guard rejects
    /// them unconditionally), regardless of which KV backend feature is
    /// compiled in.
    uses_state_space_memory: bool,
}

#[cfg(feature = "gguf")]
impl GgufServingConfig {
    fn from_model(model: &LlamaModel, n_ctx_train: u32) -> Self {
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

    fn total_ctx(self) -> usize {
        self.max_concurrent * self.ctx_per_seq as usize
    }

    fn n_batch(self) -> u32 {
        self.prefill_chunk_size
            .saturating_add(self.max_concurrent.max(1)) as u32
    }
}

#[cfg(feature = "gguf")]
fn estimate_kv_bytes_per_cell(model: &LlamaModel) -> usize {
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
struct ComputeBufferShape {
    n_vocab: usize,
    n_embd: usize,
    n_ff: usize,
    /// Tokens per micro-batch (`n_ubatch`); the reserve graph is built for this
    /// many tokens, every one of which may be an output row.
    n_ubatch: usize,
    /// Total context cells (`n_ctx` = `n_seq_max` * context per sequence).
    n_ctx: usize,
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
fn estimate_compute_buffer_bytes(shape: ComputeBufferShape) -> usize {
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
fn planned_gguf_scratch_bytes(model_path: &Path, file_bytes: usize) -> usize {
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
fn planned_gguf_kv_bytes(model_path: &Path) -> Result<usize, EngineError> {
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
fn planned_gguf_request_kv_bytes(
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
fn gguf_shared_kv_block_count(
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
fn gguf_external_kv_block_count(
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

// ─── SWA windowed KV (Phase 2) ────────────────────────────────────────────────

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
struct GgufWindowedKvConfig {
    /// Ring capacity, in blocks, for every sliding-window layer.
    window_blocks: usize,
    /// Logical attention window reported through the backend-neutral topology.
    window_tokens: u32,
    /// Per-layer flag: `true` = SWA layer (ring-mapped), `false` = full attention.
    swa_layers: Vec<bool>,
}

#[cfg(feature = "gguf-cuda-shared-kv")]
impl GgufWindowedKvConfig {
    /// `Some(window_blocks)` when layer `il` is ring-mapped, `None` when full.
    fn layer_window(&self, il: usize) -> Option<usize> {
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
fn swa_window_blocks(n_swa: usize, n_ubatch: usize, block_size: usize) -> usize {
    (n_swa + n_ubatch).div_ceil(block_size.max(1)) + 1
}

/// Physical blocks a layer needs to cover `logical` logical blocks: capped at
/// the ring size on windowed layers, uncapped on full-attention layers.
#[cfg(any(feature = "gguf-cuda-shared-kv", all(test, feature = "gguf")))]
fn windowed_layer_capacity(logical: usize, layer_window: Option<usize>) -> usize {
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
fn gguf_windowed_kv_config(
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
fn gguf_shared_kv_topology(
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

// ─── Shared model weights cache ───────────────────────────────────────────────

#[cfg(feature = "gguf")]
struct GgufWeights {
    backend: Arc<LlamaBackend>,
    model: Arc<LlamaModel>,
    n_ctx_train: u32,
    allocation_id: String,
}

#[cfg(feature = "gguf")]
static GGUF_WEIGHTS_CACHE: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<GgufWeightsKey, std::sync::Weak<GgufWeights>>>,
> = std::sync::OnceLock::new();

#[cfg(feature = "gguf")]
fn gguf_weights_cache() -> &'static std::sync::Mutex<
    std::collections::HashMap<GgufWeightsKey, std::sync::Weak<GgufWeights>>,
> {
    GGUF_WEIGHTS_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

#[cfg(feature = "gguf")]
fn gguf_model_key(model_path: &Path) -> std::path::PathBuf {
    std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf())
}

/// The llama.cpp weights for `model_path` on engine device `device_id`, loaded
/// once and shared by every backend instance that holds them: generation
/// replicas and pooled (embed, rerank, classify) backends alike.
#[cfg(feature = "gguf")]
async fn shared_gguf_weights(
    model_path: &Path,
    device_id: usize,
) -> Result<Arc<GgufWeights>, EngineError> {
    let model_path_key = gguf_model_key(model_path);
    let weights_key = gguf_weights_key(model_path, device_id);

    let cached = gguf_weights_cache()
        .lock()
        .unwrap()
        .get(&weights_key)
        .and_then(|w| w.upgrade());

    if let Some(shared) = cached {
        log::info!(
            "[gguf] Reusing shared weights for {}",
            model_path_key.display()
        );
        return Ok(shared);
    }

    let model_path_load = model_path_key.clone();
    let backend_for_load = global_gguf_backend()?;
    let backend_for_closure = Arc::clone(&backend_for_load);
    let (model, n_ctx_train) = tokio::task::spawn_blocking(move || {
        let params = gguf_model_params(device_id)?;
        let model = LlamaModel::load_from_file(&backend_for_closure, &model_path_load, &params)
            .map_err(|e| EngineError::backend(format!("GGUF load failed: {e}")))?;
        let n_ctx_train = model.n_ctx_train();
        Ok::<_, EngineError>((model, n_ctx_train))
    })
    .await
    .map_err(|e| EngineError::backend(format!("spawn_blocking join error: {e}")))??;

    let arc = Arc::new(GgufWeights {
        backend: backend_for_load,
        model: Arc::new(model),
        n_ctx_train,
        allocation_id: gguf_allocation_id(&model_path_key, device_id),
    });
    gguf_weights_cache()
        .lock()
        .unwrap()
        .insert(weights_key, Arc::downgrade(&arc));
    Ok(arc)
}

/// Identity of loaded weights: the model file and the engine device they live
/// on. With `gguf-cuda` the weights are loaded onto exactly one GPU
/// (`gguf_model_params`), so replicas on different devices must not share them:
/// a replica whose KV pool is on device B would otherwise attach to a model
/// resident on device A. Replicas on the same device still share one copy.
#[cfg(feature = "gguf")]
type GgufWeightsKey = (std::path::PathBuf, usize);

#[cfg(feature = "gguf")]
fn gguf_weights_key(model_path: &Path, device_id: usize) -> GgufWeightsKey {
    #[cfg(not(feature = "gguf-cuda"))]
    let device_id = {
        let _ = device_id;
        0
    };
    (gguf_model_key(model_path), device_id)
}

/// Id of a device's copy of the weights. It must match between planning and the
/// post-load report, and differ per device so each device's ledger is charged
/// for the copy that really lives there.
#[cfg(feature = "gguf")]
fn gguf_allocation_id(model_path: &Path, device_id: usize) -> String {
    let (path, device_id) = gguf_weights_key(model_path, device_id);
    if cfg!(feature = "gguf-cuda") {
        format!("llama-gguf:{}@device{device_id}", path.display())
    } else {
        format!("llama-gguf:{}", path.display())
    }
}

/// Distinguishes `GgufBackend` instances (replicas) of one model. Weights are
/// shared across replicas and charged once, but the compute buffer and the
/// native KV cache belong to each replica's own context, so their allocation
/// ids carry the instance and are charged per replica.
#[cfg(feature = "gguf")]
static GGUF_INSTANCE_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg(feature = "gguf")]
fn gguf_scratch_allocation_id(model_path: &Path, instance_id: u64) -> String {
    format!(
        "gguf-scratch:{}#{instance_id}",
        gguf_model_key(model_path).display()
    )
}

/// Id of a replica's native (llama.cpp-owned) KV cache. It must contain "kv" so
/// the engine classifies it as KV, and match between planning and the
/// post-load report.
#[cfg(feature = "gguf")]
fn gguf_kv_allocation_id(model_path: &Path, instance_id: u64) -> String {
    format!(
        "gguf-kv:{}#{instance_id}",
        gguf_model_key(model_path).display()
    )
}

/// Per-device buffer bytes read from the llama.cpp context once its scheduler is
/// reserved: `(device name, bytes)` per model device, plus the bytes that live
/// outside every listed device (host-resident buffers).
#[cfg(feature = "gguf")]
#[derive(Debug, Clone, Default)]
struct ContextMemory {
    compute: Vec<(String, u64)>,
    kv: Vec<(String, u64)>,
    /// `(model, context, compute)` bytes not on any listed device.
    host: (u64, u64, u64),
}

#[cfg(feature = "gguf")]
type ComputeMemorySlot = Arc<Mutex<ContextMemory>>;

/// llama.cpp's devices as placement sees them.
#[cfg(feature = "gguf")]
fn llama_device_list() -> Vec<LlamaDeviceInfo> {
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .map(|device| LlamaDeviceInfo {
            name: device.name,
            backend: device.backend,
            kind: match device.device_type {
                llama_cpp_2::LlamaBackendDeviceType::Cpu => LlamaDeviceKind::Cpu,
                llama_cpp_2::LlamaBackendDeviceType::Accelerator => LlamaDeviceKind::Accelerator,
                llama_cpp_2::LlamaBackendDeviceType::Gpu => LlamaDeviceKind::Gpu,
                llama_cpp_2::LlamaBackendDeviceType::IntegratedGpu => {
                    LlamaDeviceKind::IntegratedGpu
                }
                _ => LlamaDeviceKind::Other,
            },
            pci_bus_id: device.pci_bus_id,
            unified_memory: device.unified_memory,
        })
        .collect()
}

/// `KAPSL_GGUF_N_GPU_LAYERS` as a number, when set and valid.
#[cfg(feature = "gguf")]
fn configured_n_gpu_layers() -> Option<u32> {
    std::env::var(GGUF_N_GPU_LAYERS_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
}

/// The llama device expected to hold the offloaded layers of a model created for
/// engine device `engine_device_id`; `None` when the model stays on the CPU.
#[cfg(feature = "gguf")]
fn primary_llama_device(
    all: &[LlamaDeviceInfo],
    engine: &[EngineDeviceInfo],
    engine_device_id: usize,
) -> Option<usize> {
    if configured_n_gpu_layers() == Some(0) {
        return None;
    }
    #[cfg(feature = "gguf-cuda")]
    {
        crate::gguf_placement::select_cuda_llama_device(all, engine, engine_device_id).ok()
    }
    #[cfg(not(feature = "gguf-cuda"))]
    {
        let _ = (engine, engine_device_id);
        all.iter().position(|device| {
            matches!(
                device.kind,
                LlamaDeviceKind::Gpu | LlamaDeviceKind::IntegratedGpu
            )
        })
    }
}

/// Memory rows (`class`, `domain`, `bytes`, allocation id) for a placement
/// report, one row per domain and class; ids follow `allocation_id_for`.
#[cfg(feature = "gguf")]
fn allocations_from_placement(
    report: &PlacementReport,
    weights_id: &str,
    kv_id: &str,
    scratch_id: &str,
) -> Vec<MemoryAllocation> {
    report
        .rows
        .iter()
        .map(|row| {
            let base = match row.class {
                MemoryAllocationClass::PersistentWeights => weights_id,
                MemoryAllocationClass::KvCache => kv_id,
                _ => scratch_id,
            };
            MemoryAllocation {
                allocation_id: allocation_id_for(base, &report.rows, row),
                domain: row.domain.clone(),
                class: row.class,
                source: MemoryAllocationSource::BackendManaged,
                bytes: row.bytes,
            }
        })
        .collect()
}

// Global LlamaBackend singleton — llama.cpp allows only one backend per process.
#[cfg(feature = "gguf")]
static GGUF_BACKEND: std::sync::OnceLock<Arc<LlamaBackend>> = std::sync::OnceLock::new();

#[cfg(feature = "gguf")]
static GGUF_BACKEND_INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// ─── Cross-device KV scheduler singleton ──────────────────────────────────────

#[cfg(feature = "gguf-cuda-shared-kv")]
static GGUF_KV_SCHEDULER: std::sync::OnceLock<std::sync::Mutex<CrossDevicePoolScheduler>> =
    std::sync::OnceLock::new();

#[cfg(feature = "gguf-cuda-shared-kv")]
fn gguf_global_kv_scheduler() -> &'static std::sync::Mutex<CrossDevicePoolScheduler> {
    GGUF_KV_SCHEDULER.get_or_init(|| {
        let evict_threshold = std::env::var("KAPSL_GGUF_EVICT_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|&v| v > 0.0 && v < 1.0)
            .unwrap_or(0.85);
        let cpu_slots = std::env::var("KAPSL_GGUF_CROSS_DEVICE_CPU_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(512);
        std::sync::Mutex::new(CrossDevicePoolScheduler::new(evict_threshold, cpu_slots))
    })
}

/// Pick the registered device with the most free KV blocks for the given geometry.
/// Falls back to `fallback_device_id` when `KAPSL_GGUF_AUTO_DEVICE` is off or when
/// no device is registered yet (e.g. the very first pool construction).
#[cfg(feature = "gguf-cuda-shared-kv")]
fn gguf_select_device(fallback_device_id: usize, kv_heads: usize, head_dim: usize) -> usize {
    if !std::env::var("KAPSL_GGUF_AUTO_DEVICE")
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(false)
    {
        return fallback_device_id;
    }
    let sched = gguf_global_kv_scheduler().lock().unwrap();
    let devices = sched.registered_devices();
    if devices.is_empty() {
        return fallback_device_id;
    }
    devices
        .into_iter()
        .max_by_key(|&d| sched.device_free_blocks(d, kv_heads, head_dim))
        .unwrap_or(fallback_device_id)
}

/// Parse an environment variable using the same truthiness rules as the other
/// `KAPSL_GGUF_*` boolean toggles: unset, empty, `0`, `false`, `no`, `off`
/// (case-insensitive) are false; anything else is true.
#[cfg(feature = "gguf")]
fn gguf_env_is_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(false)
}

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
fn gguf_shared_kv_disable_reason(model: &LlamaModel) -> Option<String> {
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
fn classify_shared_kv_support(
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
fn gguf_uses_state_space_memory(has_key: impl Fn(&str) -> bool) -> bool {
    has_key("ssm.state_size") || has_key("ssm.conv_kernel") || has_key("wkv.head_size")
}

/// [`gguf_uses_state_space_memory`] applied to a loaded model's own
/// architecture-scoped metadata.
#[cfg(feature = "gguf")]
fn gguf_model_uses_state_space_memory(model: &LlamaModel) -> bool {
    let arch = model
        .meta_val_str("general.architecture")
        .unwrap_or_default();
    let has_key = |suffix: &str| model.meta_val_str(&format!("{arch}.{suffix}")).is_ok();
    gguf_uses_state_space_memory(has_key)
}

// ─── SSM recurrent-state checkpoint cache (Phase 4) ──────────────────────────

/// Host-RAM cache of per-sequence recurrent-state snapshots, taken at prefill
/// chunk boundaries and keyed by the chained hash of the token prefix they
/// cover. The SSM analog of the attention prefix cache: recurrent models
/// collapse their whole context into a fixed-size state, so a snapshot at
/// position N lets a later request that shares the first N prompt tokens skip
/// prefilling them — `llama_state_seq_set_data` restores the state and prefill
/// resumes at N.
///
/// Two properties make this safe:
/// - the state at N depends only on tokens 0..N (never on sampling params), so
///   the chained token hash fully identifies it;
/// - a checkpoint is only reused when N <= prompt_len - 1, so at least one
///   prompt token is always decoded afterwards — that decode produces the
///   logits for sampling the first output token (restoring a state gives no
///   logits, and re-decoding an already-absorbed token would corrupt the
///   state).
///
/// Entries hold whatever `llama_state_seq_get_data` serializes: a small
/// constant-size state for pure-recurrent models (Mamba/RWKV ~tens of MB), but
/// state + per-token attention KV for hybrids — `max_entry_bytes` keeps
/// oversized hybrid snapshots out of the cache.
#[cfg(feature = "gguf")]
struct SsmStateCache {
    /// chain-hash of the covered token prefix -> snapshot.
    entries: std::collections::HashMap<u64, SsmStateEntry>,
    /// session_id -> resume snapshots. Unlike chunk checkpoints these sit at
    /// arbitrary positions, so they are keyed by session and matched by exact
    /// token-prefix comparison instead of chunk-boundary hashes. Each session
    /// keeps up to [`SSM_SESSION_SLOTS`] entries — the post-prompt state and
    /// the post-retirement state (prompt + generated reply). The retirement
    /// entry skips the most, but only matches when the client's resent history
    /// retokenizes to exactly the tokens the model produced; the reply seam
    /// often drifts, and the post-prompt entry survives that (the next turn
    /// begins with the previous prompt text verbatim).
    sessions: std::collections::HashMap<String, Vec<SsmSessionEntry>>,
    total_bytes: usize,
    max_bytes: usize,
    max_entry_bytes: usize,
    /// Checkpoint stride in tokens (= the prefill chunk size, so snapshots
    /// align with the positions prefill naturally pauses at).
    chunk: usize,
    /// Monotonic tick for LRU accounting.
    tick: u64,
}

#[cfg(feature = "gguf")]
struct SsmStateEntry {
    /// Number of prompt tokens the snapshot has absorbed.
    n_tokens: usize,
    data: Vec<u8>,
    last_used: u64,
}

/// Resume snapshots retained per session: the post-prompt state and the
/// post-retirement state.
#[cfg(feature = "gguf")]
const SSM_SESSION_SLOTS: usize = 2;

#[cfg(feature = "gguf")]
struct SsmSessionEntry {
    /// The exact tokens the state has absorbed (prompt, or prompt + decoded
    /// generation). Token-compare beats hashing here: retokenized history can
    /// diverge from generation-time tokens at the seam, and an exact compare
    /// degrades that to a clean miss instead of a wrong-state restore.
    tokens: Vec<LlamaToken>,
    data: Vec<u8>,
    last_used: u64,
}

#[cfg(feature = "gguf")]
impl SsmStateCache {
    fn new(chunk: usize, max_bytes: usize, max_entry_bytes: usize) -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            sessions: std::collections::HashMap::new(),
            total_bytes: 0,
            max_bytes,
            max_entry_bytes,
            chunk: chunk.max(1),
            tick: 0,
        }
    }

    /// Chained hashes at every chunk boundary of `tokens`; `hashes[i]` covers
    /// tokens `0..(i+1)*chunk`, and each hash folds in its predecessor so a
    /// hash identifies the entire prefix, not just its own chunk. Local
    /// implementation (rather than `PrefixBlockCache`'s) because kapsl-hal's
    /// prefix cache is CUDA-gated while this cache also serves CPU/Metal
    /// builds; no fingerprint is needed since the cache is scheduler-local and
    /// only ever holds one model's states.
    fn prefix_hashes(&self, tokens: &[LlamaToken]) -> Vec<u64> {
        use std::hash::{Hash, Hasher};
        let n_chunks = tokens.len() / self.chunk;
        let mut hashes = Vec::with_capacity(n_chunks);
        let mut prev: u64 = 0;
        for c in 0..n_chunks {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            prev.hash(&mut h);
            for t in &tokens[c * self.chunk..(c + 1) * self.chunk] {
                t.0.hash(&mut h);
            }
            prev = h.finish();
            hashes.push(prev);
        }
        hashes
    }

    /// Longest cached checkpoint covering a strict prefix of a `prompt_len`
    /// prompt (`n_tokens <= prompt_len - 1`), as `(hash, n_tokens)`. Bumps the
    /// entry's LRU tick.
    fn lookup_longest(&mut self, hashes: &[u64], prompt_len: usize) -> Option<(u64, usize)> {
        for (i, &hash) in hashes.iter().enumerate().rev() {
            let n_tokens = (i + 1) * self.chunk;
            if n_tokens >= prompt_len {
                continue;
            }
            if let Some(entry) = self.entries.get_mut(&hash) {
                debug_assert_eq!(entry.n_tokens, n_tokens);
                self.tick += 1;
                entry.last_used = self.tick;
                return Some((hash, entry.n_tokens));
            }
        }
        None
    }

    fn data(&self, hash: u64) -> Option<&[u8]> {
        self.entries.get(&hash).map(|e| e.data.as_slice())
    }

    fn contains(&self, hash: u64) -> bool {
        self.entries.contains_key(&hash)
    }

    /// Insert a snapshot, evicting least-recently-used entries until it fits.
    /// Oversized or unfittable snapshots are dropped.
    fn insert(&mut self, hash: u64, n_tokens: usize, data: Vec<u8>) {
        if data.is_empty() || data.len() > self.max_entry_bytes || data.len() > self.max_bytes {
            return;
        }
        self.tick += 1;
        if let Some(existing) = self.entries.get_mut(&hash) {
            existing.last_used = self.tick;
            return;
        }
        if !self.make_room(data.len()) {
            return;
        }
        self.total_bytes += data.len();
        self.entries.insert(
            hash,
            SsmStateEntry {
                n_tokens,
                data,
                last_used: self.tick,
            },
        );
    }

    fn remove(&mut self, hash: u64) {
        if let Some(entry) = self.entries.remove(&hash) {
            self.total_bytes -= entry.data.len();
        }
    }

    /// The session whose stored token stream is a strict prefix of `prompt`,
    /// as its absorbed-token count. Exact comparison — a divergent history is
    /// a clean miss. Bumps the entry's LRU tick.
    /// The longest of the session's snapshots whose stored token stream is a
    /// strict prefix of `prompt`, as `(entry_index, absorbed_len)`. Exact
    /// comparison — a divergent history is a clean miss. Bumps the winner's
    /// LRU tick.
    fn session_match(&mut self, session_id: &str, prompt: &[LlamaToken]) -> Option<(usize, usize)> {
        let entries = self.sessions.get_mut(session_id)?;
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in entries.iter().enumerate() {
            let n = entry.tokens.len();
            if n == 0 || n >= prompt.len() {
                continue;
            }
            if prompt[..n] != entry.tokens[..] {
                // Usually retokenization drift: the client-side history text
                // tokenizes differently from the tokens the model actually
                // produced, most often right at the reply seam. The divergence
                // index tells that apart from a real mismatch when debugging.
                let divergence = prompt
                    .iter()
                    .zip(&entry.tokens)
                    .position(|(a, b)| a != b)
                    .unwrap_or(n);
                log::debug!(
                    "[gguf] SSM session miss: session={session_id} stored={n} \
                     prompt={} first_divergence={divergence}",
                    prompt.len(),
                );
                continue;
            }
            if best.is_none_or(|(_, best_n)| n > best_n) {
                best = Some((idx, n));
            }
        }
        let (idx, n) = best?;
        self.tick += 1;
        entries[idx].last_used = self.tick;
        Some((idx, n))
    }

    fn session_data(&self, session_id: &str, idx: usize) -> Option<&[u8]> {
        self.sessions
            .get(session_id)
            .and_then(|entries| entries.get(idx))
            .map(|e| e.data.as_slice())
    }

    /// True when the session already stores a snapshot for exactly `tokens` —
    /// lets the caller skip the device→host copy for an identical re-insert.
    fn session_is_current(&self, session_id: &str, tokens: &[LlamaToken]) -> bool {
        self.sessions
            .get(session_id)
            .is_some_and(|entries| entries.iter().any(|e| e.tokens == tokens))
    }

    /// Insert a session resume snapshot, keeping at most [`SSM_SESSION_SLOTS`]
    /// per session (the oldest is dropped once full).
    fn insert_session(&mut self, session_id: &str, tokens: Vec<LlamaToken>, data: Vec<u8>) {
        if data.is_empty()
            || tokens.is_empty()
            || data.len() > self.max_entry_bytes
            || data.len() > self.max_bytes
        {
            return;
        }
        self.tick += 1;
        let tick = self.tick;
        if let Some(entries) = self.sessions.get_mut(session_id) {
            if let Some(existing) = entries.iter_mut().find(|e| e.tokens == tokens) {
                existing.last_used = tick;
                return;
            }
            while entries.len() >= SSM_SESSION_SLOTS {
                let oldest = entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                self.total_bytes -= entries.remove(oldest).data.len();
            }
        }
        if !self.make_room(data.len()) {
            return;
        }
        self.total_bytes += data.len();
        self.sessions
            .entry(session_id.to_string())
            .or_default()
            .push(SsmSessionEntry {
                tokens,
                data,
                last_used: tick,
            });
    }

    /// Drop one snapshot of a session (after a failed restore), or the whole
    /// session when it was the last one.
    fn remove_session_entry(&mut self, session_id: &str, idx: usize) {
        if let Some(entries) = self.sessions.get_mut(session_id) {
            if idx < entries.len() {
                self.total_bytes -= entries.remove(idx).data.len();
            }
            if entries.is_empty() {
                self.sessions.remove(session_id);
            }
        }
    }

    /// Evict least-recently-used snapshots (chunk checkpoints and session
    /// states share one byte budget) until `incoming` fits. False when it
    /// cannot fit even with everything evicted.
    fn make_room(&mut self, incoming: usize) -> bool {
        while self.total_bytes + incoming > self.max_bytes {
            let chunk_lru = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&h, e)| (e.last_used, h));
            let session_lru = self
                .sessions
                .iter()
                .flat_map(|(k, entries)| {
                    entries
                        .iter()
                        .enumerate()
                        .map(move |(i, e)| (e.last_used, k.clone(), i))
                })
                .min_by_key(|(t, _, _)| *t);
            match (chunk_lru, session_lru) {
                (Some((ct, hash)), Some((st, _, _))) if ct <= st => self.remove(hash),
                (_, Some((_, sid, idx))) => self.remove_session_entry(&sid, idx),
                (Some((_, hash)), None) => self.remove(hash),
                (None, None) => return false,
            }
        }
        true
    }
}

#[cfg(feature = "gguf")]
fn gguf_ssm_state_cache_config(config: GgufServingConfig) -> Option<SsmStateCache> {
    if !config.uses_state_space_memory || !gguf_env_is_truthy("KAPSL_GGUF_SSM_STATE_CACHE") {
        return None;
    }
    let mb = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(default)
            .saturating_mul(1024 * 1024)
    };
    let max_bytes = mb("KAPSL_GGUF_SSM_STATE_CACHE_MB", 512);
    let max_entry_bytes = mb("KAPSL_GGUF_SSM_STATE_MAX_ENTRY_MB", 128);
    log::info!(
        "[gguf] SSM state cache enabled: stride={} tokens, cap={} MiB, max-entry={} MiB",
        config.prefill_chunk_size,
        max_bytes / (1024 * 1024),
        max_entry_bytes / (1024 * 1024),
    );
    Some(SsmStateCache::new(
        config.prefill_chunk_size,
        max_bytes,
        max_entry_bytes,
    ))
}

/// Serialize `seq_id`'s per-sequence state to host RAM, or `None` when it is
/// empty or exceeds `max_entry_bytes`.
#[cfg(feature = "gguf")]
fn read_seq_state(
    ctx: &llama_cpp_2::context::LlamaContext,
    seq_id: i32,
    max_entry_bytes: usize,
) -> Option<Vec<u8>> {
    let size = ctx.state_seq_get_size_ext(seq_id, llama_cpp_2::LlamaStateSeqFlags::empty());
    if size == 0 || size > max_entry_bytes {
        return None;
    }
    let mut data: Vec<u8> = Vec::with_capacity(size);
    let copied = unsafe {
        let n = ctx.state_seq_get_data_ext(
            data.as_mut_ptr(),
            seq_id,
            llama_cpp_2::LlamaStateSeqFlags::empty(),
        );
        data.set_len(n.min(size));
        n
    };
    if copied == 0 || copied > size {
        return None;
    }
    Some(data)
}

/// Snapshot `seq_id`'s recurrent state if the prefill just paused exactly on a
/// chunk boundary that is not cached yet. Called after a successful decode, so
/// the live state has absorbed exactly `tokens[..n_decoded]`.
#[cfg(feature = "gguf")]
fn maybe_snapshot_ssm_state(
    ctx: &llama_cpp_2::context::LlamaContext,
    cache: &mut SsmStateCache,
    tokens: &[LlamaToken],
    n_decoded: usize,
    seq_id: i32,
) {
    if n_decoded == 0 || !n_decoded.is_multiple_of(cache.chunk) || n_decoded > tokens.len() {
        return;
    }
    let hashes = cache.prefix_hashes(&tokens[..n_decoded]);
    let Some(&hash) = hashes.last() else {
        return;
    };
    if cache.contains(hash) {
        return;
    }
    let Some(data) = read_seq_state(ctx, seq_id, cache.max_entry_bytes) else {
        return;
    };
    log::debug!(
        "[gguf] SSM state checkpoint: seq={seq_id} pos={n_decoded} bytes={} (cache {} MiB)",
        data.len(),
        (cache.total_bytes + data.len()) / (1024 * 1024)
    );
    cache.insert(hash, n_decoded, data);
}

/// Snapshot a retiring sequence's state as its session's resume point. The
/// state covers exactly `absorbed` (prompt + decoded generation), so the next
/// turn of the same session — whose prompt begins with that history — resumes
/// past it instead of re-prefilling the whole conversation.
#[cfg(feature = "gguf")]
fn snapshot_ssm_session_state(
    ctx: &llama_cpp_2::context::LlamaContext,
    cache: &mut SsmStateCache,
    session_id: &str,
    absorbed: &[LlamaToken],
    seq_id: i32,
) {
    if absorbed.is_empty() || cache.session_is_current(session_id, absorbed) {
        return;
    }
    let Some(data) = read_seq_state(ctx, seq_id, cache.max_entry_bytes) else {
        return;
    };
    log::debug!(
        "[gguf] SSM session state saved: session={session_id} seq={seq_id} pos={} bytes={}",
        absorbed.len(),
        data.len(),
    );
    cache.insert_session(session_id, absorbed.to_vec(), data);
}

/// Restore the best cached state for `tokens` into `seq_id`: the session's
/// resume snapshot when its history is a strict prefix of the prompt (skips
/// prompt + previous generation), else the longest chunk-boundary checkpoint.
/// Returns the number of prompt tokens the restored state already covers
/// (0 = no hit, start prefill from scratch).
#[cfg(feature = "gguf")]
fn restore_ssm_state(
    ctx: &mut llama_cpp_2::context::LlamaContext,
    cache: &mut SsmStateCache,
    session_id: Option<&str>,
    tokens: &[LlamaToken],
    seq_id: i32,
) -> usize {
    if let Some(sid) = session_id {
        if let Some((entry_idx, n_tokens)) = cache.session_match(sid, tokens) {
            let ok = cache
                .session_data(sid, entry_idx)
                .is_some_and(|data| unsafe {
                    ctx.state_seq_set_data_ext(
                        data,
                        seq_id,
                        llama_cpp_2::LlamaStateSeqFlags::empty(),
                    )
                });
            if ok {
                log::debug!(
                    "[gguf] SSM session state restored: session={sid} seq={seq_id} pos={n_tokens}"
                );
                return n_tokens;
            }
            log::warn!(
                "[gguf] SSM session restore failed: session={sid} seq={seq_id}; dropping entry"
            );
            cache.remove_session_entry(sid, entry_idx);
            let _ = ctx.clear_kv_cache_seq(u32::try_from(seq_id).ok(), None, None);
        }
    }

    if tokens.len() <= cache.chunk {
        return 0;
    }
    let hashes = cache.prefix_hashes(tokens);
    let Some((hash, n_tokens)) = cache.lookup_longest(&hashes, tokens.len()) else {
        return 0;
    };
    let ok = cache.data(hash).is_some_and(|data| unsafe {
        ctx.state_seq_set_data_ext(data, seq_id, llama_cpp_2::LlamaStateSeqFlags::empty())
    });
    if !ok {
        // A failed restore may leave the sequence's memory partially written;
        // clear it and fall back to a full prefill. Drop the entry — it is
        // no longer trusted.
        log::warn!(
            "[gguf] SSM state restore failed for seq={seq_id} pos={n_tokens}; dropping entry"
        );
        cache.remove(hash);
        let _ = ctx.clear_kv_cache_seq(u32::try_from(seq_id).ok(), None, None);
        return 0;
    }
    log::debug!(
        "[gguf] SSM state restored: seq={seq_id} pos={n_tokens} (prefill skips {n_tokens} tokens)"
    );
    n_tokens
}

#[cfg(feature = "gguf")]
fn global_gguf_backend() -> Result<Arc<LlamaBackend>, EngineError> {
    if let Some(b) = GGUF_BACKEND.get() {
        return Ok(Arc::clone(b));
    }
    let _lock = GGUF_BACKEND_INIT_LOCK.lock().unwrap();
    if let Some(b) = GGUF_BACKEND.get() {
        return Ok(Arc::clone(b));
    }
    // Route llama.cpp/ggml logging (create_tensor:, set_sampler:, buffer sizes,
    // ...) through `tracing` so the host's subscriber filters it like any other
    // library output (`RUST_LOG=error` hides the info/debug chatter). Without
    // this llama.cpp writes straight to stderr, unfiltered. Hosts with no
    // tracing subscriber can opt back into llama.cpp's native stderr logging.
    if !gguf_env_is_truthy("KAPSL_GGUF_NATIVE_LLAMA_LOGS") {
        llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default());
    }
    let backend = LlamaBackend::init()
        .map_err(|e| EngineError::backend(format!("llama backend init failed: {e}")))?;
    let arc = Arc::new(backend);
    let _ = GGUF_BACKEND.set(Arc::clone(&arc));
    Ok(arc)
}

// ─── Scheduler types ──────────────────────────────────────────────────────────

/// A request submitted to the scheduler thread.
#[cfg(feature = "gguf")]
struct GgufRequest {
    tokens: Vec<LlamaToken>,
    max_tokens: i32,
    min_tokens: i32,
    /// Resolved scheduling priority (0 = latency-critical, higher = lower).
    /// Drives priority-aware promotion out of the `waiting` queue.
    priority: u8,
    /// Client session key, used for SSM session resume-state snapshots.
    session_id: Option<String>,
    /// Runtime authority hook. It remains unacquired while this request waits
    /// in the priority queue and is consumed only after a sequence ID is
    /// assigned.
    admission: RequestAdmission,
    response: GgufResponse,
}

#[cfg(feature = "gguf")]
enum GgufResponse {
    Final(std_mpsc::Sender<Result<Vec<u8>, EngineError>>),
    Stream(std_mpsc::Sender<Result<Vec<u8>, EngineError>>),
}

#[cfg(feature = "gguf")]
impl GgufResponse {
    fn emit_bytes(&self, output: &mut Vec<u8>, bytes: Vec<u8>) -> bool {
        if bytes.is_empty() {
            return true;
        }
        let _timing = GgufTimingGuard::new(&GGUF_TIMING_EMIT_CALLS, &GGUF_TIMING_EMIT_US);
        match self {
            Self::Final(_) => {
                output.extend_from_slice(&bytes);
                true
            }
            Self::Stream(tx) => tx.send(Ok(bytes)).is_ok(),
        }
    }

    fn finish(self, output: Vec<u8>) {
        if let Self::Final(tx) = self {
            let _ = tx.send(Ok(output));
        }
    }

    fn send_error(&self, error: EngineError) {
        match self {
            Self::Final(tx) | Self::Stream(tx) => {
                let _ = tx.send(Err(error));
            }
        }
    }
}

#[cfg(feature = "gguf")]
const GGUF_CHAT_STOP_SEQUENCES: &[&[u8]] = &[
    b"<end_of_turn>",
    b"<start_of_turn>user",
    b"<|im_end|>",
    b"<|im_start|>user",
    b"<|eot_id|>",
];

#[cfg(feature = "gguf")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufEmitResult {
    Continue,
    Disconnected,
    Stopped,
}

#[cfg(feature = "gguf")]
struct GgufStopFilter {
    pending: Vec<u8>,
    stopped: bool,
}

#[cfg(feature = "gguf")]
impl GgufStopFilter {
    fn new() -> Self {
        Self {
            pending: Vec::new(),
            stopped: false,
        }
    }

    fn max_stop_len() -> usize {
        GGUF_CHAT_STOP_SEQUENCES
            .iter()
            .map(|seq| seq.len())
            .max()
            .unwrap_or(0)
    }

    /// Locate the earliest chat stop-marker in `bytes`, returning its start
    /// offset and length.
    fn find_stop(bytes: &[u8]) -> Option<(usize, usize)> {
        GGUF_CHAT_STOP_SEQUENCES
            .iter()
            .filter_map(|stop| {
                bytes
                    .windows(stop.len())
                    .position(|window| window == *stop)
                    .map(|start| (start, stop.len()))
            })
            .min_by_key(|&(start, _)| start)
    }

    /// Feed a freshly decoded token `piece` into the filter.
    ///
    /// When `may_stop` is true a chat stop-marker latches the filter and
    /// retires the sequence (emitting only the text before the marker). When
    /// `may_stop` is false — i.e. the sequence is still below its `min_tokens`
    /// floor — stop-markers are *not* honored: the text before each marker is
    /// emitted, the marker bytes themselves are dropped (so they never leak
    /// into the output), and generation continues. This mirrors the EOS gate
    /// so `min_tokens` is enforced even when the model emits a turn-marker
    /// (e.g. Qwen's `<|im_end|>`) before the floor is reached.
    fn push_piece(
        &mut self,
        response: &GgufResponse,
        output: &mut Vec<u8>,
        piece: Vec<u8>,
        may_stop: bool,
    ) -> GgufEmitResult {
        if self.stopped {
            return GgufEmitResult::Stopped;
        }

        self.pending.extend_from_slice(&piece);

        if may_stop {
            if let Some((stop_at, _stop_len)) = Self::find_stop(&self.pending) {
                let emit = self.pending[..stop_at].to_vec();
                self.pending.clear();
                self.stopped = true;
                return if response.emit_bytes(output, emit) {
                    GgufEmitResult::Stopped
                } else {
                    GgufEmitResult::Disconnected
                };
            }
        } else {
            // Below the min_tokens floor: emit the text preceding each marker,
            // discard the marker bytes, and keep decoding.
            while let Some((stop_at, stop_len)) = Self::find_stop(&self.pending) {
                let emit = self.pending[..stop_at].to_vec();
                self.pending.drain(..stop_at + stop_len);
                if !response.emit_bytes(output, emit) {
                    return GgufEmitResult::Disconnected;
                }
            }
        }

        let keep = Self::max_stop_len().saturating_sub(1);
        if self.pending.len() <= keep {
            return GgufEmitResult::Continue;
        }

        let emit_len = self.pending.len() - keep;
        let emit = self.pending.drain(..emit_len).collect::<Vec<_>>();
        if response.emit_bytes(output, emit) {
            GgufEmitResult::Continue
        } else {
            GgufEmitResult::Disconnected
        }
    }

    fn flush(&mut self, response: &GgufResponse, output: &mut Vec<u8>) -> bool {
        if self.stopped || self.pending.is_empty() {
            self.pending.clear();
            return true;
        }
        let emit = std::mem::take(&mut self.pending);
        response.emit_bytes(output, emit)
    }
}

/// A request that has been tokenized and assigned a sequence slot, awaiting prefill.
#[cfg(feature = "gguf")]
struct PendingPrefill {
    seq_id: i32,
    tokens: Vec<LlamaToken>,
    next_token: usize,
    max_tokens: i32,
    min_tokens: i32,
    session_id: Option<String>,
    memory_guard: Option<RequestGuard>,
    response: GgufResponse,
    copies: Vec<PendingPrefillCopy>,
}

#[cfg(feature = "gguf")]
struct PendingPrefillCopy {
    seq_id: i32,
    max_tokens: i32,
    min_tokens: i32,
    session_id: Option<String>,
    memory_guard: Option<RequestGuard>,
    response: GgufResponse,
}

/// A sequence in the decode phase.
#[cfg(feature = "gguf")]
struct ActiveSeq {
    seq_id: i32,
    /// Next KV-cache position to write.
    pos: i32,
    prompt_tokens: usize,
    n_generated: i32,
    max_tokens: i32,
    min_tokens: i32,
    suppress_eos_sampler: bool,
    /// Token to feed into the next decode step.
    last_token: LlamaToken,
    output: Vec<u8>,
    stop_filter: GgufStopFilter,
    response: GgufResponse,
    error: Option<EngineError>,
    /// Session key for the SSM resume-state snapshot taken at retirement.
    session_id: Option<String>,
    /// Every token the model has decoded for this sequence (prompt + fed-back
    /// generation) — the recurrent state at any instant covers exactly these.
    /// Only tracked while the SSM state cache is on; empty otherwise.
    absorbed: Vec<LlamaToken>,
    /// Held until `release_sequence_slot` has synchronously cleared this
    /// sequence's KV ownership.
    _memory_guard: Option<RequestGuard>,
}

/// Every token that ends a generation, not just the vocabulary's single EOS id.
///
/// GGUF conversions routinely disagree with the model about which id closes a
/// turn: a chat-tuned model may emit `<|im_end|>` while `tokenizer.ggml.eos_token_id`
/// names `<|endoftext|>`, or the reverse. llama.cpp already classifies the
/// end-of-generation tokens (`llama_vocab_is_eog`: EOS, EOT, EOM and the known
/// turn markers), so the decode loop retires a sequence on any of them. Matching
/// only the EOS id let the other marker through as literal text, after which the
/// model carried on writing into a fresh turn.
#[cfg(feature = "gguf")]
#[derive(Debug, Clone)]
struct GgufEndTokens {
    ids: Vec<LlamaToken>,
}

#[cfg(feature = "gguf")]
impl GgufEndTokens {
    fn from_model(model: &LlamaModel) -> Self {
        let eos = model.token_eos();
        let n_vocab = model.n_vocab();
        let mut ids = vec![eos];
        ids.extend(
            (0..n_vocab)
                .map(LlamaToken::new)
                .filter(|token| *token != eos && model.is_eog_token(*token)),
        );
        Self { ids }
    }

    fn contains(&self, token: LlamaToken) -> bool {
        self.ids.contains(&token)
    }

    fn logit_bias(&self, bias: f32) -> Vec<LlamaLogitBias> {
        self.ids
            .iter()
            .map(|token| LlamaLogitBias::new(*token, bias))
            .collect()
    }
}

#[cfg(feature = "gguf")]
struct GgufBackendSamplers {
    // One [logit_bias(eos), greedy] chain per slot, installed once and kept for the context
    // lifetime. EOS suppression toggles the bias between -inf and 0 in place, so steady-state
    // mode changes never call set_sampler and never re-trigger a backend scheduler reserve.
    chains: Vec<LlamaSampler>,
    installed_by_seq_id: Vec<bool>,
    mode_by_seq_id: Vec<bool>,
    end_tokens: GgufEndTokens,
    sample: LlamaSampler,
}

#[cfg(feature = "gguf")]
impl GgufBackendSamplers {
    fn new(model: &LlamaModel, max_concurrent: usize, end_tokens: GgufEndTokens) -> Self {
        let n_vocab = model.n_vocab();
        let eos_bias = end_tokens.logit_bias(0.0);
        let chains = (0..max_concurrent)
            .map(|_| {
                LlamaSampler::chain_simple([
                    LlamaSampler::logit_bias(n_vocab, &eos_bias),
                    LlamaSampler::greedy(),
                ])
            })
            .collect();

        Self {
            chains,
            installed_by_seq_id: vec![false; max_concurrent],
            mode_by_seq_id: vec![false; max_concurrent],
            end_tokens,
            sample: LlamaSampler::greedy(),
        }
    }

    fn set_for_sequence(
        &mut self,
        ctx: &mut llama_cpp_2::context::LlamaContext,
        seq_id: i32,
        suppress_eos: bool,
    ) -> bool {
        let Some(slot) = usize::try_from(seq_id).ok() else {
            return false;
        };
        let Some(chain) = self.chains.get_mut(slot) else {
            return false;
        };
        if self.mode_by_seq_id[slot] != suppress_eos {
            let bias = if suppress_eos { f32::NEG_INFINITY } else { 0.0 };
            if !chain.chain_logit_bias_set(0, &self.end_tokens.logit_bias(bias)) {
                return false;
            }
            self.mode_by_seq_id[slot] = suppress_eos;
        }
        if !self.installed_by_seq_id[slot] {
            if !unsafe { ctx.set_sampler(seq_id, Some(chain)) } {
                return false;
            }
            self.installed_by_seq_id[slot] = true;
        }
        true
    }

    fn sample_token(
        &mut self,
        ctx: &llama_cpp_2::context::LlamaContext,
        batch_pos: i32,
    ) -> LlamaToken {
        let _timing = GgufTimingGuard::new(&GGUF_TIMING_SAMPLE_CALLS, &GGUF_TIMING_SAMPLE_US);
        ctx.sampled_token_ith(batch_pos)
            .unwrap_or_else(|| self.sample.sample(ctx, batch_pos))
    }
}

#[cfg(feature = "gguf")]
fn record_gguf_token_metrics(
    metrics: &Arc<Mutex<EngineMetrics>>,
    prompt_tokens: usize,
    generated_tokens: usize,
) {
    if let Ok(mut snapshot) = metrics.lock() {
        snapshot.prompt_tokens_total = snapshot
            .prompt_tokens_total
            .saturating_add(prompt_tokens as u64);
        snapshot.generated_tokens_total = snapshot
            .generated_tokens_total
            .saturating_add(generated_tokens as u64);
        snapshot.refresh_timestamp();
    }
}

#[cfg(feature = "gguf")]
fn record_gguf_decode_work_metrics(
    metrics: &Arc<Mutex<EngineMetrics>>,
    steps: u64,
    tokens_evaluated: u64,
) {
    if steps == 0 && tokens_evaluated == 0 {
        return;
    }
    if let Ok(mut snapshot) = metrics.lock() {
        snapshot.decode_steps_total = snapshot.decode_steps_total.saturating_add(steps);
        snapshot.decode_tokens_evaluated_total = snapshot
            .decode_tokens_evaluated_total
            .saturating_add(tokens_evaluated);
        snapshot.refresh_timestamp();
    }
}

#[cfg(feature = "gguf")]
fn record_gguf_partial_reuse_metrics(
    metrics: &Arc<Mutex<EngineMetrics>>,
    hits: u64,
    tokens_saved: u64,
) {
    if hits == 0 && tokens_saved == 0 {
        return;
    }
    if let Ok(mut snapshot) = metrics.lock() {
        snapshot.kv_partial_reuse_hits_total =
            snapshot.kv_partial_reuse_hits_total.saturating_add(hits);
        snapshot.kv_partial_reuse_tokens_saved_total = snapshot
            .kv_partial_reuse_tokens_saved_total
            .saturating_add(tokens_saved);
        snapshot.refresh_timestamp();
    }
}

/// KV block data downloaded to CPU when the scheduler went idle.
///
/// Stored in `GgufSharedKvPoolState::evicted` until the next `reserve` call
/// restores the data back to freshly allocated GPU blocks.
#[cfg(feature = "gguf-cuda-shared-kv")]
struct CpuEvictedState {
    store: CpuBlockStore,
    /// Slot indices: `slots[layer * n_logical + pos]`
    /// where `pos` is 0-indexed within the evicted (non-promoted) positions.
    slots: Vec<u32>,
    /// Number of owned logical positions that were saved.
    n_logical: usize,
    /// Original `n_logical_blocks` at eviction time, used by `needs_restore`
    /// to tell C++ which token count to force-re-reserve.
    n_logical_at_eviction: usize,
}

#[cfg(feature = "gguf-cuda-shared-kv")]
struct GgufSharedKvPool {
    state: Box<GgufSharedKvPoolState>,
    desc: Box<llama_kapsl_kv_pool_desc>,
    topology: KvTopology,
}

/// Uniform GGUF KV geometry requested from an allocator outside this crate.
///
/// This Rust value is used only inside one native backend-pack dylib. The
/// process boundary remains the versioned C callback table owned by Kapsl core.
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
#[derive(Clone, Copy, Debug)]
pub struct GgufExternalKvPoolGeometry {
    pub device_id: usize,
    pub requested_blocks: usize,
    pub block_size_tokens: usize,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub max_sequences: usize,
    pub max_blocks_per_sequence: usize,
    pub model_fingerprint: u64,
}

/// A raw llama.cpp pool descriptor whose storage and allocation authority live
/// outside `kapsl-llm`. The opaque guard owns any adapter state and is dropped
/// only after the llama context has stopped using the descriptor.
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
pub struct GgufExternalKvPool {
    desc: Box<llama_kapsl_kv_pool_desc>,
    topology: KvTopology,
    usage_bytes: Arc<dyn Fn() -> usize + Send + Sync>,
    _guard: Box<dyn Send>,
}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
unsafe impl Send for GgufExternalKvPool {}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
impl GgufExternalKvPool {
    /// Adopt an externally-owned raw descriptor.
    ///
    /// # Safety
    ///
    /// `desc` and every callback/context it references must remain valid until
    /// `guard` is dropped. Device storage must match `geometry`, and callbacks
    /// must enforce exclusive ownership for every physical block they publish.
    pub unsafe fn from_raw(
        geometry: GgufExternalKvPoolGeometry,
        desc: llama_kapsl_kv_pool_desc,
        guard: Box<dyn Send>,
        usage_bytes: Arc<dyn Fn() -> usize + Send + Sync>,
    ) -> Result<Self, String> {
        // The descriptor names the engine device; llama.cpp needs the CUDA ordinal.
        let ordinal = crate::cuda_ordinal::to_cuda_ordinal(geometry.device_id)
            .map_err(|error| error.to_string())?;
        // SAFETY: forwarded unchanged from this function's contract.
        unsafe { Self::from_raw_on_ordinal(geometry, desc, guard, usage_bytes, ordinal) }
    }

    /// [`Self::from_raw`] with the CUDA ordinal of `geometry.device_id` already
    /// resolved. `desc.device_id` is checked against the engine id in
    /// `geometry`, then rewritten to `cuda_ordinal` for llama.cpp.
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::from_raw`].
    unsafe fn from_raw_on_ordinal(
        geometry: GgufExternalKvPoolGeometry,
        mut desc: llama_kapsl_kv_pool_desc,
        guard: Box<dyn Send>,
        usage_bytes: Arc<dyn Fn() -> usize + Send + Sync>,
        cuda_ordinal: usize,
    ) -> Result<Self, String> {
        if desc.device_id as usize != geometry.device_id
            || desc.block_size as usize != geometry.block_size_tokens
            || desc.num_kv_heads as usize != geometry.num_kv_heads
            || desc.head_dim as usize != geometry.key_head_dim
            || geometry.key_head_dim != geometry.value_head_dim
            || desc.n_layers as usize != geometry.num_layers
            || desc.max_blocks_per_seq as usize != geometry.max_blocks_per_sequence
            || desc.n_seq_slots as usize != geometry.max_sequences
            || desc.model_fingerprint != geometry.model_fingerprint
        {
            return Err(
                "external GGUF KV descriptor does not match requested geometry".to_string(),
            );
        }
        if desc.dtype != LLAMA_KAPSL_KV_DTYPE_F16
            || desc.device_base.is_null()
            || desc.block_table_device.is_null()
            || desc.num_blocks == 0
            || (desc.num_blocks as usize) < geometry.num_layers
            || desc.block_table_layer_stride != desc.max_blocks_per_seq
            || desc.block_table_seq_stride != desc.n_layers.saturating_mul(desc.max_blocks_per_seq)
            || desc.reserve.is_none()
            || desc.release.is_none()
        {
            return Err("external GGUF KV descriptor is incomplete or incompatible".to_string());
        }
        if geometry.max_sequences > 1 && (desc.reserve_seq.is_none() || desc.commit_seq.is_none()) {
            return Err("external GGUF KV descriptor lacks multi-sequence callbacks".to_string());
        }
        let topology = gguf_shared_kv_topology(
            geometry.model_fingerprint,
            geometry.num_layers,
            geometry.block_size_tokens,
            geometry.num_kv_heads,
            geometry.key_head_dim,
            None,
        );
        topology
            .validate()
            .map_err(|error| format!("external GGUF KV topology: {error}"))?;
        desc.device_id = u32::try_from(cuda_ordinal)
            .map_err(|_| format!("CUDA ordinal {cuda_ordinal} does not fit the descriptor"))?;
        Ok(Self {
            desc: Box::new(desc),
            topology,
            usage_bytes,
            _guard: guard,
        })
    }

    fn desc_ptr(&mut self) -> *mut llama_kapsl_kv_pool_desc {
        (&mut *self.desc) as *mut llama_kapsl_kv_pool_desc
    }
}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
pub type GgufExternalKvPoolFactory =
    Arc<dyn Fn(GgufExternalKvPoolGeometry) -> Result<GgufExternalKvPool, String> + Send + Sync>;

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
enum GgufActiveKvPool {
    #[cfg(feature = "gguf-cuda-shared-kv")]
    Runtime(GgufSharedKvPool),
    External(GgufExternalKvPool),
}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
impl GgufActiveKvPool {
    fn desc_ptr(&mut self) -> *mut llama_kapsl_kv_pool_desc {
        match self {
            #[cfg(feature = "gguf-cuda-shared-kv")]
            Self::Runtime(pool) => pool.desc_ptr(),
            Self::External(pool) => pool.desc_ptr(),
        }
    }

    fn log_attachment(&self) {
        match self {
            #[cfg(feature = "gguf-cuda-shared-kv")]
            Self::Runtime(pool) => log::info!(
                "[gguf] Kapsl shared KV pool attached (blocks={}, block_size={}, max_blocks_per_seq={})",
                pool.state.handle.pool.total_blocks(),
                pool.state.handle.pool.block_size(),
                pool.state.max_blocks_per_seq
            ),
            Self::External(pool) => log::info!(
                "[gguf] Kapsl external runtime-owned shared KV pool attached (blocks={}, block_size={}, max_blocks_per_seq={})",
                pool.desc.num_blocks,
                pool.desc.block_size,
                pool.desc.max_blocks_per_seq
            ),
        }
    }

    fn promote_if_pending(&mut self) {
        #[cfg(feature = "gguf-cuda-shared-kv")]
        if let Self::Runtime(pool) = self {
            pool.promote_if_pending();
        }
    }

    fn on_idle(&mut self) {
        #[cfg(not(feature = "gguf-cuda-shared-kv"))]
        let _ = self;
        #[cfg(feature = "gguf-cuda-shared-kv")]
        {
            let Self::Runtime(pool) = self else {
                return;
            };
            if pool.state.evict_when_idle {
                pool.evict_to_cpu();
            }
            let kv_heads = pool.state.handle.pool.num_kv_heads();
            let head_dim = pool.state.handle.pool.head_dim();
            let device_id = pool.state.device_id;
            let sched = gguf_global_kv_scheduler().lock().unwrap();
            log::debug!(
            "[gguf] idle: device {} pressure={:.2} free_blocks={} ({}h×{}d), cross-device registered=[{}]",
            device_id,
            sched.device_pressure(device_id),
            sched.device_free_blocks(device_id, kv_heads, head_dim),
            kv_heads,
            head_dim,
            sched
                .registered_devices()
                .iter()
                .map(|device| device.to_string())
                .collect::<Vec<_>>()
                .join(", "),
        );
        }
    }
}

#[cfg(feature = "gguf-cuda-shared-kv")]
struct GgufSharedKvPoolState {
    handle: GpuPoolHandle,
    metrics: Arc<Mutex<EngineMetrics>>,
    device_id: usize,
    n_layers: usize,
    max_blocks_per_seq: usize,
    /// Optional prefix block cache. When present, `reserve_prefix` and
    /// `promote_prefix` callbacks are active.
    prefix_cache: Option<Arc<Mutex<PrefixBlockCache>>>,
    /// Stable model identity hash (set at pool construction time).
    model_fingerprint: u64,
    inner: Mutex<GgufSharedKvReservation>,
    /// Number of concurrent sequence slots the combined block table holds
    /// (= scheduler max_concurrent). 0 disables multi-sequence batching.
    n_seq_slots: usize,
    /// Multi-sequence reservation state: per-seq persistent block ownership plus
    /// the combined block table shared by all slots. Only used by the
    /// `reserve_seq` path; the single-sequence `inner` path is untouched.
    multi: Mutex<GgufMultiSeqState>,
    /// CPU-side KV block backup, populated by `evict_to_cpu()`.
    /// Cleared by the next `reserve` call which uploads data back to GPU.
    evicted: Mutex<Option<CpuEvictedState>>,
    /// When true, `run_scheduler` calls `evict_to_cpu()` before blocking on
    /// the idle receive.  Controlled by `KAPSL_GGUF_EVICT_ON_IDLE`.
    evict_when_idle: bool,
    /// Windowed KV allocation for SWA layers (Phase 2). `None` = uniform full
    /// allocation on every layer (the only mode before Phase 2, and still the
    /// default). When set, `reserve`/`reserve_prefix` route to the windowed
    /// reservation below and the prefix cache and CPU eviction are bypassed
    /// (ring blocks are overwritten in place, so their KV cannot be reused
    /// across sessions or snapshotted).
    windowed: Option<GgufWindowedKvConfig>,
    /// Single-sequence windowed reservation, used instead of `inner` when
    /// `windowed` is set. Per-layer block ownership: full layers hold one
    /// block per logical position, SWA layers hold at most the ring.
    windowed_inner: Mutex<GgufWindowedReservation>,
}

#[cfg(feature = "gguf-cuda-shared-kv")]
impl Drop for GgufSharedKvPool {
    fn drop(&mut self) {
        gguf_global_kv_scheduler()
            .lock()
            .unwrap()
            .unregister_pool(self.state.device_id, &self.state.handle.pool);
    }
}

/// cudarc 0.12's `htod_sync_copy`: the upload must have landed before the
/// table's address is handed to llama.cpp, which reads it on its own stream.
#[cfg(feature = "gguf-cuda-shared-kv")]
fn htod_sync_copy<T: DeviceRepr>(
    device: &Arc<CudaStream>,
    src: &[T],
) -> Result<CudaSlice<T>, DriverError> {
    let dst = device.clone_htod(src)?;
    device.synchronize()?;
    Ok(dst)
}

#[cfg(feature = "gguf-cuda-shared-kv")]
fn block_table_ptr(table: &CudaSlice<u32>) -> *mut u32 {
    table.device_ptr(table.stream()).0 as *mut u32
}

/// Single-sequence reservation state for windowed (Phase 2) allocation.
///
/// Unlike [`GgufSharedKvReservation`]'s flat `[layer * n_new + pos]` layout,
/// ownership is per-layer because SWA layers cap out at the ring size while
/// full layers keep growing with the context.
#[cfg(feature = "gguf-cuda-shared-kv")]
#[derive(Default)]
struct GgufWindowedReservation {
    /// Per-layer physical blocks, in logical order; SWA layers wrap around
    /// (`len == min(n_logical_blocks, window_blocks)`).
    layers: Vec<Vec<u32>>,
    block_table: Option<CudaSlice<u32>>,
    n_logical_blocks: usize,
    n_tokens_reserved: usize,
}

/// Per-session reservation state.
///
/// Block layout (per-layer pools, as in llama.cpp's paged KV):
///
/// ```text
/// owned_blocks[layer * n_new_logical + pos]
/// ```
///
/// where `pos` is 0-indexed within the freshly allocated positions (i.e. the
/// positions that did NOT come from the prefix cache).
#[cfg(feature = "gguf-cuda-shared-kv")]
#[derive(Default)]
struct GgufSharedKvReservation {
    /// Freshly allocated blocks (prefix-cache hits NOT included).
    /// Layout: `owned_blocks[layer * n_new_logical + pos]`.
    owned_blocks: Vec<u32>,
    /// Logical positions covered by `owned_blocks` per layer.
    n_new_logical: usize,
    /// Chained hashes for ALL logical positions:
    ///   `all_hashes[0..n_prefix_hits]`       — prefix-cache borrows
    ///   `all_hashes[n_prefix_hits..]`         — newly allocated positions
    all_hashes: Vec<u64>,
    /// Number of leading logical positions that came from the prefix cache.
    n_prefix_hits: usize,
    /// How many of the new logical positions (from `n_prefix_hits` onward)
    /// have been promoted to the prefix cache and are now cache-owned.
    n_promoted_logical: usize,
    model_fingerprint: u64,
    block_table: Option<CudaSlice<u32>>,
    block_table_host: Vec<u32>,
    n_logical_blocks: usize,
    n_tokens_reserved: usize,
}

/// Multi-sequence reservation state for concurrent paged decode.
///
/// Each active sequence (keyed by its scheduler seq_id, which doubles as its
/// block-table slot) persistently owns physical blocks — grow-only, never freed
/// mid-decode — so its KV data survives across steps. The combined block table
/// is `[n_seq_slots, n_layers, max_blocks_per_seq]` flattened; the kernels select
/// a token's slice via `seq_slot * (n_layers * max_blocks_per_seq)`.
#[cfg(feature = "gguf-cuda-shared-kv")]
#[derive(Default)]
struct GgufMultiSeqState {
    /// seq_id -> owned[layer] = logical-ordered physical block ids.
    sessions: std::collections::HashMap<u64, Vec<Vec<u32>>>,
    /// Host mirror of the combined block table, len `n_seq_slots * seq_stride`.
    combined_host: Vec<u32>,
    /// Device copy of `combined_host`; its pointer is handed to llama.cpp.
    combined_device: Option<CudaSlice<u32>>,
    /// True when `combined_host` has changed since `combined_device` was uploaded.
    combined_dirty: bool,
    /// seq_id -> logical blocks committed to its block-table region. Needed in
    /// windowed mode, where per-layer ownership lengths cap at the ring size
    /// and can no longer be used to infer the logical coverage.
    seq_logical: std::collections::HashMap<u64, usize>,
}

#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe impl Send for GgufSharedKvPool {}
#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe impl Sync for GgufSharedKvPool {}

#[cfg(feature = "gguf-cuda-shared-kv")]
impl GgufSharedKvPool {
    fn new(
        handle: GpuPoolHandle,
        metrics: Arc<Mutex<EngineMetrics>>,
        device_id: usize,
        cuda_ordinal: usize,
        n_layers: usize,
        ctx_per_seq: usize,
        max_concurrent: usize,
        prefix_cache: Option<Arc<Mutex<PrefixBlockCache>>>,
        model_fingerprint: u64,
        windowed: Option<GgufWindowedKvConfig>,
    ) -> Self {
        let pool_arc = handle.pool.clone();
        let block_size = handle.pool.block_size().max(1);
        let max_blocks_per_seq = ctx_per_seq.div_ceil(block_size).max(1);
        let has_prefix = prefix_cache.is_some();
        let topology = gguf_shared_kv_topology(
            model_fingerprint,
            n_layers,
            block_size,
            handle.pool.num_kv_heads(),
            handle.pool.head_dim(),
            windowed
                .as_ref()
                .map(|config| (config.swa_layers.as_slice(), config.window_tokens)),
        );
        debug_assert!(topology.validate().is_ok());
        // Combined block table geometry for multi-sequence batching.
        let n_seq_slots = max_concurrent.max(1);
        let block_table_seq_stride = n_layers * max_blocks_per_seq;
        let combined_host = vec![0u32; n_seq_slots * block_table_seq_stride];
        let evict_when_idle = std::env::var("KAPSL_GGUF_EVICT_ON_IDLE")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(false);

        let mut state = Box::new(GgufSharedKvPoolState {
            handle,
            metrics,
            device_id,
            n_layers,
            max_blocks_per_seq,
            prefix_cache,
            model_fingerprint,
            inner: Mutex::new(GgufSharedKvReservation::default()),
            n_seq_slots,
            multi: Mutex::new(GgufMultiSeqState {
                combined_host,
                ..Default::default()
            }),
            evicted: Mutex::new(None),
            evict_when_idle,
            windowed,
            windowed_inner: Mutex::new(GgufWindowedReservation::default()),
        });
        let state_ptr = (&mut *state) as *mut GgufSharedKvPoolState;
        let pool = &state.handle.pool;
        let desc = Box::new(llama_kapsl_kv_pool_desc {
            user_data: state_ptr.cast(),
            // llama.cpp wraps the pool with ggml's CUDA backend, which numbers
            // devices by CUDA ordinal; the engine id stays in `state.device_id`.
            device_id: cuda_ordinal as u32,
            block_size: pool.block_size() as u32,
            // Physical block ids are relative to the whole device backing, so
            // GGML's buffer must cover the whole addressable span. Allocation
            // remains limited independently by the view/engine quota.
            num_blocks: pool.addressable_blocks() as u32,
            num_kv_heads: pool.num_kv_heads() as u32,
            head_dim: pool.head_dim() as u32,
            dtype: LLAMA_KAPSL_KV_DTYPE_F16,
            // SAFETY: llama.cpp receives the whole backing plus a block table;
            // the shared-KV allocator supplies only live blocks owned by this view.
            device_base: unsafe { pool.device_base_ptr() },
            block_table_device: std::ptr::null_mut(),
            block_table_layer_stride: max_blocks_per_seq as u32,
            n_layers: n_layers as u32,
            max_blocks_per_seq: max_blocks_per_seq as u32,
            // Multi-sequence combined block table geometry.
            block_table_seq_stride: block_table_seq_stride as u32,
            n_seq_slots: n_seq_slots as u32,
            model_fingerprint,
            reserve: Some(gguf_kapsl_kv_reserve),
            reserve_seq: Some(gguf_kapsl_kv_reserve_seq),
            commit_seq: Some(gguf_kapsl_kv_commit_seq),
            release: Some(gguf_kapsl_kv_release),
            touch: Some(gguf_kapsl_kv_touch),
            reserve_prefix: if has_prefix {
                Some(gguf_kapsl_kv_reserve_prefix)
            } else {
                None
            },
            promote_prefix: None, // handled via promote_if_pending() from Rust
            needs_restore: Some(gguf_kapsl_kv_needs_restore),
        });
        let kv_pool = Self {
            state,
            desc,
            topology,
        };
        gguf_global_kv_scheduler()
            .lock()
            .unwrap()
            .register_pool(device_id, pool_arc);
        log::debug!("[gguf] registered device {device_id} pool with cross-device KV scheduler");
        kv_pool
    }

    /// Promote newly computed KV blocks to the prefix cache.
    ///
    /// Must be called after a successful `ctx.decode()` when a prefill batch was
    /// processed.  No-op when the prefix cache is disabled or there is nothing
    /// to promote.
    fn promote_if_pending(&mut self) {
        let state = &mut *self.state;
        let Some(cache) = &state.prefix_cache else {
            return;
        };
        let mut inner = state.inner.lock().unwrap();
        let n_new = inner.n_new_logical;
        if n_new == 0 || inner.n_promoted_logical >= n_new {
            return;
        }

        let start = inner.n_promoted_logical;
        let fp = inner.model_fingerprint;
        let pool = state.handle.pool.clone();
        let n_layers = state.n_layers;
        let device_id = state.device_id;
        let mut c = match cache.lock() {
            Ok(c) => c,
            Err(_) => return,
        };

        let mut promoted = start;
        for pos in start..n_new {
            let hash_idx = inner.n_prefix_hits + pos;
            let Some(&hash) = inner.all_hashes.get(hash_idx) else {
                break;
            };

            // Build the block_ids Vec for this logical position (one block per layer).
            let block_ids: Vec<u32> = (0..n_layers)
                .map(|layer| inner.owned_blocks[layer * n_new + pos])
                .collect();

            // Count a position as promoted ONLY when the cache actually took
            // ownership of its blocks. On AlreadyPresent/Rejected the blocks stay
            // session-owned (freed at release via the un-promoted range) and no
            // cache refcount was taken for them, so counting them would leak the
            // blocks and unbalance the release() accounting.
            match c.insert(fp, hash, device_id, pool.clone(), block_ids, 1) {
                kapsl_hal::prefix_cache::PrefixInsert::Inserted => promoted += 1,
                _ => break, // cache full or hash already cached — stop
            }
        }
        inner.n_promoted_logical = promoted;
    }

    /// Download un-promoted owned KV blocks to CPU and free their GPU slots.
    ///
    /// Intended to be called from `run_scheduler` when the model goes idle
    /// (no active or pending sequences).  The freed GPU blocks become available
    /// for other sessions/models in the shared pool.
    ///
    /// On the next `ctx.decode()` call, the C++ `init_batch` will detect the
    /// eviction via `needs_restore`, force a re-reserve, and our reserve
    /// callback will re-upload the saved data to freshly allocated GPU blocks.
    ///
    /// Returns `true` if blocks were actually evicted.
    fn evict_to_cpu(&mut self) -> bool {
        let state = &*self.state;

        // Skip if already evicted.
        if state.evicted.lock().unwrap().is_some() {
            return false;
        }

        let mut inner = state.inner.lock().unwrap();
        let n_new = inner.n_new_logical;
        let n_promoted = inner.n_promoted_logical;
        let n_owned = n_new.saturating_sub(n_promoted);
        let n_logical_orig = inner.n_logical_blocks;

        if n_owned == 0 {
            return false;
        }

        let n_layers = state.n_layers;
        let pool = &state.handle.pool;

        // Download each un-promoted owned block to CPU.
        let n_slots = n_owned * n_layers;
        let mut store = CpuBlockStore::new(
            n_slots,
            pool.num_kv_heads(),
            pool.block_size(),
            pool.head_dim(),
        );
        let mut slots: Vec<u32> = Vec::with_capacity(n_slots);

        for layer in 0..n_layers {
            for pos in n_promoted..n_new {
                let block_id = match inner.owned_blocks.get(layer * n_new + pos) {
                    Some(&id) => id,
                    None => return false,
                };
                match pool.download_block(block_id) {
                    Ok(data) => match store.store_block(&data) {
                        Ok(slot) => slots.push(slot),
                        Err(_) => return false,
                    },
                    Err(_) => return false,
                }
            }
        }

        // Release prefix borrows + free all un-promoted GPU blocks.
        gguf_release_reservation_inner(&mut inner, &state.prefix_cache, pool, n_layers);
        drop(inner);

        *state.evicted.lock().unwrap() = Some(CpuEvictedState {
            store,
            slots,
            n_logical: n_owned,
            n_logical_at_eviction: n_logical_orig,
        });

        log::info!(
            "[gguf] evicted {} owned positions ({} GPU blocks freed) to CPU",
            n_owned,
            n_owned * n_layers
        );
        true
    }

    fn desc_ptr(&mut self) -> *mut llama_kapsl_kv_pool_desc {
        (&mut *self.desc) as *mut llama_kapsl_kv_pool_desc
    }
}

#[cfg(feature = "gguf-cuda-shared-kv")]
impl Drop for GgufSharedKvPoolState {
    fn drop(&mut self) {
        let inner = self.inner.lock().unwrap();
        // Release prefix cache borrows (prefix hits + promoted blocks).
        if let Some(cache) = &self.prefix_cache {
            if let Ok(mut c) = cache.lock() {
                let n_borrow = inner.n_prefix_hits + inner.n_promoted_logical;
                let fp = inner.model_fingerprint;
                for &hash in inner.all_hashes.get(..n_borrow).unwrap_or(&[]) {
                    c.release(fp, hash);
                }
            }
        }
        // Free un-promoted owned blocks.  Promoted blocks are now cache-owned.
        let n_new = inner.n_new_logical;
        let n_layers = self.n_layers;
        for layer in 0..n_layers {
            for pos in inner.n_promoted_logical..n_new {
                let block = inner.owned_blocks[layer * n_new + pos];
                self.handle.pool.free_block(block);
            }
        }
        drop(inner);
        // Free the windowed (Phase 2) reservation's per-layer blocks.
        let mut w = self.windowed_inner.lock().unwrap();
        for layer in std::mem::take(&mut w.layers) {
            for b in layer {
                self.handle.pool.free_block(b);
            }
        }
    }
}

// ── CPU-eviction needs-restore callback ──────────────────────────────────────

#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe extern "C" fn gguf_kapsl_kv_needs_restore(
    user_data: *mut std::ffi::c_void,
    _session_id: u64,
) -> u32 {
    if user_data.is_null() {
        return 0;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);
    match &*state.evicted.lock().unwrap() {
        Some(e) => {
            let block_size = state.handle.pool.block_size().max(1);
            (e.n_logical_at_eviction * block_size) as u32
        }
        None => 0,
    }
}

// ── Block allocation helper ───────────────────────────────────────────────────

/// Allocate `n_needed` blocks from the pool.
///
/// On first-pass failure, evicts the oldest zero-refcount prefix-cache entries
/// to free GPU blocks, then retries.  Drains and returns `false` when blocks
/// cannot be obtained even after eviction.
#[cfg(feature = "gguf-cuda-shared-kv")]
fn alloc_blocks_with_cache_eviction(
    state: &GgufSharedKvPoolState,
    n_needed: usize,
    out: &mut Vec<u32>,
) -> bool {
    // First pass: allocate as many blocks as are immediately available.
    while out.len() < n_needed {
        match state.handle.pool.alloc_block() {
            Ok(b) => out.push(b),
            Err(_) => break,
        }
    }
    if out.len() == n_needed {
        return true;
    }

    // Evict LRU zero-refcount prefix-cache entries to reclaim GPU blocks.
    let still_needed = n_needed - out.len();
    if let Some(cache) = &state.prefix_cache {
        if let Ok(mut c) = cache.lock() {
            let freed = c.evict_lru_for_device(state.device_id, still_needed);
            for (p, ids) in freed {
                for id in ids {
                    p.free_block(id);
                }
            }
        }
    }

    // Second pass after eviction.
    while out.len() < n_needed {
        match state.handle.pool.alloc_block() {
            Ok(b) => out.push(b),
            Err(_) => {
                for b in out.drain(..) {
                    state.handle.pool.free_block(b);
                }
                return false;
            }
        }
    }
    true
}

// ── Windowed (Phase 2) reserve handler ───────────────────────────────────────

/// Reserve or grow the single-sequence windowed reservation.
///
/// Serves both the `reserve` and `reserve_prefix` callbacks when
/// `state.windowed` is set (prefix hits are always 0 in windowed mode: ring
/// blocks are overwritten in place, so cached prefixes would go stale).
/// Returns `(block_table_device_ptr, n_logical_blocks)` on success.
#[cfg(feature = "gguf-cuda-shared-kv")]
fn gguf_windowed_reserve_impl(
    state: &GgufSharedKvPoolState,
    windowed: &GgufWindowedKvConfig,
    tokens_needed: usize,
) -> Option<(*mut u32, usize)> {
    let pool = &state.handle.pool;
    let block_size = pool.block_size().max(1);
    let logical = tokens_needed.div_ceil(block_size).max(1);
    if logical > state.max_blocks_per_seq {
        return None;
    }

    let mut inner = state.windowed_inner.lock().unwrap();

    // Fast path: the current reservation already covers the request.
    if inner.block_table.is_some() && inner.n_logical_blocks >= logical {
        inner.n_tokens_reserved = inner.n_tokens_reserved.max(tokens_needed);
        let ptr = block_table_ptr(inner.block_table.as_ref()?);
        GGUF_TIMING_KV_FAST_PATH_CALLS.fetch_add(1, Ordering::Relaxed);
        return Some((ptr, inner.n_logical_blocks));
    }

    // Grow every layer to its (ring-capped) target, all-or-nothing. Existing
    // blocks keep their KV data; only the extension is freshly allocated.
    if inner.layers.is_empty() {
        inner.layers = vec![Vec::new(); state.n_layers];
    }
    let targets: Vec<usize> = (0..state.n_layers)
        .map(|il| windowed_layer_capacity(logical, windowed.layer_window(il)))
        .collect();
    let prev_lens: Vec<usize> = inner.layers.iter().map(|v| v.len()).collect();
    let total_needed: usize = targets
        .iter()
        .zip(&prev_lens)
        .map(|(t, c)| t.saturating_sub(*c))
        .sum();
    let mut fresh: Vec<u32> = Vec::with_capacity(total_needed);
    if total_needed > 0 && !alloc_blocks_with_cache_eviction(state, total_needed, &mut fresh) {
        return None;
    }
    let mut next = 0usize;
    for (layer, (&target, &prev)) in targets.iter().zip(&prev_lens).enumerate() {
        let take = target.saturating_sub(prev);
        inner.layers[layer].extend_from_slice(&fresh[next..next + take]);
        next += take;
    }

    // Rebuild the host table. Full layers index directly; SWA layers wrap
    // around their ring so logical position P reuses ring slot P % ring_len —
    // recycling a physical block exactly when it falls out of the window.
    let mut host_table = vec![0u32; state.n_layers * state.max_blocks_per_seq];
    for (layer, blocks) in inner.layers.iter().enumerate() {
        for pos in 0..logical {
            host_table[layer * state.max_blocks_per_seq + pos] = blocks[pos % blocks.len()];
        }
    }

    let table = match htod_sync_copy(pool.device(), &host_table) {
        Ok(t) => t,
        Err(_) => {
            // Roll back the extension; established blocks keep their KV data.
            for (layer, &prev) in prev_lens.iter().enumerate() {
                for b in inner.layers[layer].drain(prev..) {
                    pool.free_block(b);
                }
            }
            return None;
        }
    };
    let table_ptr = block_table_ptr(&table);

    inner.block_table = Some(table);
    inner.n_logical_blocks = logical;
    inner.n_tokens_reserved = tokens_needed;
    GGUF_TIMING_KV_EXTEND_CALLS.fetch_add(1, Ordering::Relaxed);
    Some((table_ptr, logical))
}

// ── CPU-restore helper ────────────────────────────────────────────────────────

/// Re-allocate GPU blocks and upload KV data from a `CpuEvictedState`.
///
/// `logical_blocks` is the total number of logical positions the caller needs.
/// `n_prefix_hits` cached positions (from the prefix cache) are placed first in
/// the block table; restored + fresh positions follow.
///
/// On success, updates `inner` and writes the output pointers.
/// On allocation failure, restores the evicted state so a future call can retry.
#[cfg(feature = "gguf-cuda-shared-kv")]
fn gguf_restore_from_cpu(
    state: &GgufSharedKvPoolState,
    evicted: CpuEvictedState,
    logical_blocks: usize,
    n_prefix_hits: usize,
    prefix_hit_block_ids: &[Vec<u32>], // per-hit, per-layer block ids; len == n_prefix_hits
    block_table_device_out: *mut *mut u32,
    n_logical_out: *mut u32,
    n_prefix_hits_out: *mut u32, // may be null for non-prefix path
) -> bool {
    let n_layers = state.n_layers;
    let pool = &state.handle.pool;
    let n_new = logical_blocks.saturating_sub(n_prefix_hits);
    let n_restore = n_new.min(evicted.n_logical);
    let n_fresh = n_new.saturating_sub(n_restore);
    let total_phys = n_new * n_layers;

    let mut new_blocks: Vec<u32> = Vec::with_capacity(total_phys);
    if !alloc_blocks_with_cache_eviction(state, total_phys, &mut new_blocks) {
        *state.evicted.lock().unwrap() = Some(evicted);
        return false;
    }

    // Upload saved KV data for the restored positions.
    for layer in 0..n_layers {
        for pos in 0..n_restore {
            let block_id = new_blocks[layer * n_new + pos];
            let cpu_slot = evicted.slots[layer * evicted.n_logical + pos];
            if let Ok(data) = evicted.store.load_block(cpu_slot) {
                let half = data.len() / 2;
                if pool
                    .upload_block(block_id, &data[..half], &data[half..])
                    .is_err()
                {
                    for b in new_blocks {
                        pool.free_block(b);
                    }
                    *state.evicted.lock().unwrap() = Some(evicted);
                    return false;
                }
            }
        }
    }
    // `n_fresh` positions (after the restored ones) start with uninitialized
    // KV data — llama.cpp will overwrite them during the forward pass.

    // Build block table: prefix-hit blocks first, then restored+fresh blocks.
    let mut host_table = vec![0u32; n_layers * state.max_blocks_per_seq];
    for layer in 0..n_layers {
        for (hit_pos, block_ids) in prefix_hit_block_ids.iter().enumerate() {
            let blk = block_ids
                .get(layer)
                .copied()
                .unwrap_or_else(|| block_ids.first().copied().unwrap_or(0));
            host_table[layer * state.max_blocks_per_seq + hit_pos] = blk;
        }
        for pos in 0..n_new {
            host_table[layer * state.max_blocks_per_seq + n_prefix_hits + pos] =
                new_blocks[layer * n_new + pos];
        }
    }

    let table = match htod_sync_copy(pool.device(), &host_table) {
        Ok(t) => t,
        Err(_) => {
            for b in new_blocks {
                pool.free_block(b);
            }
            *state.evicted.lock().unwrap() = Some(evicted);
            return false;
        }
    };
    let table_ptr = block_table_ptr(&table);

    let mut inner = state.inner.lock().unwrap();
    gguf_release_reservation_inner(&mut inner, &state.prefix_cache, pool, n_layers);
    inner.owned_blocks = new_blocks;
    inner.n_new_logical = n_new;
    inner.n_promoted_logical = 0;
    inner.all_hashes = Vec::new();
    inner.n_prefix_hits = n_prefix_hits;
    inner.model_fingerprint = state.model_fingerprint;
    inner.block_table = Some(table);
    inner.block_table_host = host_table;
    inner.n_logical_blocks = logical_blocks;
    inner.n_tokens_reserved = logical_blocks.saturating_mul(state.handle.pool.block_size().max(1));

    unsafe {
        *block_table_device_out = table_ptr;
        *n_logical_out = logical_blocks as u32;
        if !n_prefix_hits_out.is_null() {
            *n_prefix_hits_out = n_prefix_hits as u32;
        }
    }
    log::info!(
        "[gguf] restored {} positions from CPU ({} fresh) to GPU after eviction",
        n_restore,
        n_fresh
    );
    true
}

// ── Reserve callback (no prefix cache) ───────────────────────────────────────

#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe extern "C" fn gguf_kapsl_kv_reserve(
    user_data: *mut std::ffi::c_void,
    _session_id: u64,
    tokens_needed: u32,
    block_table_device_out: *mut *mut u32,
    n_blocks_out: *mut u32,
) -> bool {
    if user_data.is_null() || block_table_device_out.is_null() || n_blocks_out.is_null() {
        return false;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);

    // ── Windowed (Phase 2) path ───────────────────────────────────────────
    if let Some(windowed) = &state.windowed {
        return match gguf_windowed_reserve_impl(state, windowed, tokens_needed as usize) {
            Some((table_ptr, logical)) => {
                *block_table_device_out = table_ptr;
                *n_blocks_out = logical as u32;
                true
            }
            None => false,
        };
    }

    let block_size = state.handle.pool.block_size().max(1);
    let logical_blocks = (tokens_needed as usize).div_ceil(block_size).max(1);
    if logical_blocks > state.max_blocks_per_seq {
        return false;
    }

    // ── Restore path: re-upload CPU-evicted blocks ────────────────────────
    let evicted_opt = state.evicted.lock().unwrap().take();
    if let Some(evicted) = evicted_opt {
        return gguf_restore_from_cpu(
            state,
            evicted,
            logical_blocks,
            0,
            &[],
            block_table_device_out,
            n_blocks_out,
            std::ptr::null_mut(),
        );
    }

    // ── Fresh allocation ──────────────────────────────────────────────────
    let needed_physical = logical_blocks.saturating_mul(state.n_layers);
    if needed_physical > state.handle.cap() {
        return false;
    }

    let mut new_blocks = Vec::with_capacity(needed_physical);
    if !alloc_blocks_with_cache_eviction(state, needed_physical, &mut new_blocks) {
        return false;
    }

    let mut host_table = vec![0u32; state.n_layers * state.max_blocks_per_seq];
    for layer in 0..state.n_layers {
        for pos in 0..logical_blocks {
            host_table[layer * state.max_blocks_per_seq + pos] =
                new_blocks[layer * logical_blocks + pos];
        }
    }
    let table = match htod_sync_copy(state.handle.pool.device(), &host_table) {
        Ok(t) => t,
        Err(_) => {
            for b in new_blocks {
                state.handle.pool.free_block(b);
            }
            return false;
        }
    };
    let table_ptr = block_table_ptr(&table);

    let mut inner = state.inner.lock().unwrap();
    gguf_release_reservation_inner(
        &mut inner,
        &state.prefix_cache,
        &state.handle.pool,
        state.n_layers,
    );
    inner.owned_blocks = new_blocks;
    inner.n_new_logical = logical_blocks;
    inner.n_promoted_logical = 0;
    inner.all_hashes = Vec::new();
    inner.n_prefix_hits = 0;
    inner.model_fingerprint = state.model_fingerprint;
    inner.block_table = Some(table);
    inner.block_table_host = host_table;
    inner.n_logical_blocks = logical_blocks;
    inner.n_tokens_reserved = tokens_needed as usize;

    *block_table_device_out = table_ptr;
    *n_blocks_out = logical_blocks as u32;
    true
}

// ── Multi-sequence reserve callback ──────────────────────────────────────────
//
// Reserves blocks for ONE sequence slot (keyed by seq_id) in the combined block
// table, growing the slot's per-layer block ownership as the sequence's context
// grows. Block ownership is persistent across decode steps (never freed until
// the sequence is released) so KV data survives. The combined table upload is
// deferred to `gguf_kapsl_kv_commit_seq` so one decode batch performs at most
// one H2D copy.
#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe extern "C" fn gguf_kapsl_kv_reserve_seq(
    user_data: *mut std::ffi::c_void,
    seq_id: u64,
    tokens_needed: u32,
    block_table_device_out: *mut *mut u32,
    n_blocks_out: *mut u32,
) -> bool {
    if user_data.is_null() || block_table_device_out.is_null() || n_blocks_out.is_null() {
        return false;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);
    let block_size = state.handle.pool.block_size().max(1);
    let logical = (tokens_needed as usize).div_ceil(block_size).max(1);
    if logical > state.max_blocks_per_seq {
        return false;
    }
    let slot = seq_id as usize;
    if slot >= state.n_seq_slots {
        return false;
    }
    let n_layers = state.n_layers;
    let seq_stride = n_layers * state.max_blocks_per_seq;

    let mut m = state.multi.lock().unwrap();

    // Grow this sequence's per-layer block ownership to cover `logical`
    // blocks, all-or-nothing to keep the slot consistent on allocation
    // failure. Without windowing every layer's target is `logical` and the
    // ring mapping below degenerates to the identity; with windowing (Phase 2)
    // SWA layers cap at the ring size and their table entries wrap around.
    let have = m.seq_logical.get(&seq_id).copied().unwrap_or_else(|| {
        m.sessions
            .get(&seq_id)
            .map(|owned| owned.iter().map(|v| v.len()).min().unwrap_or(0))
            .unwrap_or(0)
    });
    if logical > have {
        let targets: Vec<usize> = (0..n_layers)
            .map(|il| {
                windowed_layer_capacity(
                    logical,
                    state.windowed.as_ref().and_then(|w| w.layer_window(il)),
                )
            })
            .collect();
        let cur_lens: Vec<usize> = m
            .sessions
            .get(&seq_id)
            .map(|owned| owned.iter().map(|v| v.len()).collect())
            .unwrap_or_else(|| vec![0; n_layers]);
        let total_needed: usize = targets
            .iter()
            .zip(&cur_lens)
            .map(|(t, c)| t.saturating_sub(*c))
            .sum();
        let mut fresh: Vec<u32> = Vec::with_capacity(total_needed);
        if total_needed > 0 && !alloc_blocks_with_cache_eviction(state, total_needed, &mut fresh) {
            return false;
        }
        let owned = m
            .sessions
            .entry(seq_id)
            .or_insert_with(|| vec![Vec::new(); n_layers]);
        let mut next = 0usize;
        for layer in 0..n_layers {
            let take = targets[layer].saturating_sub(owned[layer].len());
            owned[layer].extend_from_slice(&fresh[next..next + take]);
            next += take;
        }
        {
            let GgufMultiSeqState {
                sessions,
                combined_host,
                combined_dirty,
                seq_logical,
                ..
            } = &mut *m;
            let owned = &sessions[&seq_id];
            let base = slot * seq_stride;
            for layer in 0..n_layers {
                let layer_base = base + layer * state.max_blocks_per_seq;
                let blocks = &owned[layer];
                for l in 0..logical {
                    combined_host[layer_base + l] = blocks[l % blocks.len()];
                }
            }
            *combined_dirty = true;
            seq_logical.insert(seq_id, logical);
        }
    }

    *block_table_device_out = m
        .combined_device
        .as_ref()
        .map(block_table_ptr)
        .unwrap_or(std::ptr::null_mut());
    *n_blocks_out = logical as u32;
    true
}

#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe extern "C" fn gguf_kapsl_kv_commit_seq(
    user_data: *mut std::ffi::c_void,
    block_table_device_out: *mut *mut u32,
) -> bool {
    if user_data.is_null() || block_table_device_out.is_null() {
        return false;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);
    let mut m = state.multi.lock().unwrap();

    if m.combined_dirty || m.combined_device.is_none() {
        let table = match htod_sync_copy(state.handle.pool.device(), &m.combined_host) {
            Ok(t) => t,
            Err(_) => return false,
        };
        m.combined_device = Some(table);
        m.combined_dirty = false;
    }

    let Some(table) = m.combined_device.as_ref() else {
        return false;
    };
    *block_table_device_out = block_table_ptr(table);
    true
}

// ── Reserve callback (with prefix cache) ─────────────────────────────────────

#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe extern "C" fn gguf_kapsl_kv_reserve_prefix(
    user_data: *mut std::ffi::c_void,
    _session_id: u64,
    tokens: *const i32,
    n_tokens: u32,
    block_table_device_out: *mut *mut u32,
    n_logical_blocks_out: *mut u32,
    n_prefix_hits_out: *mut u32,
) -> bool {
    let _timing = GgufTimingGuard::new(&GGUF_TIMING_KV_RESERVE_CALLS, &GGUF_TIMING_KV_RESERVE_US);
    if user_data.is_null()
        || tokens.is_null()
        || block_table_device_out.is_null()
        || n_logical_blocks_out.is_null()
        || n_prefix_hits_out.is_null()
    {
        return false;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);

    // ── Windowed (Phase 2) path ───────────────────────────────────────────
    // No prefix lookup or promotion: ring blocks are overwritten in place as
    // the context slides, so cached prefixes would silently go stale.
    if let Some(windowed) = &state.windowed {
        let previous_tokens = state.windowed_inner.lock().unwrap().n_tokens_reserved;
        return match gguf_windowed_reserve_impl(state, windowed, n_tokens as usize) {
            Some((table_ptr, logical)) => {
                unsafe {
                    *block_table_device_out = table_ptr;
                    *n_logical_blocks_out = logical as u32;
                    *n_prefix_hits_out = 0;
                }
                if previous_tokens > 0 {
                    let delta = (n_tokens as usize).saturating_sub(previous_tokens).max(1);
                    record_gguf_decode_work_metrics(&state.metrics, 1, delta as u64);
                }
                true
            }
            None => false,
        };
    }

    let Some(cache) = &state.prefix_cache else {
        // Prefix cache disabled — fall back to plain reserve.
        return gguf_kapsl_kv_reserve(
            user_data,
            _session_id,
            n_tokens,
            block_table_device_out,
            n_logical_blocks_out,
        );
    };

    let token_slice = std::slice::from_raw_parts(tokens, n_tokens as usize);
    let block_size = state.handle.pool.block_size().max(1);
    let fp = state.model_fingerprint;

    let n_logical = (n_tokens as usize).div_ceil(block_size).max(1);
    if n_logical > state.max_blocks_per_seq {
        return false;
    }
    let n_tokens_usize = n_tokens as usize;
    let n_complete_blocks = n_tokens_usize / block_size;
    let mut computed_hashes: Option<Vec<u64>> = None;

    // 1. Same-session decode usually grows one token at a time. If the current
    // reservation already covers the requested logical block count, keep its
    // block table. Only refresh hashes when another full block has completed;
    // otherwise avoid re-hashing the entire growing token prefix on every token.
    if state.evicted.lock().unwrap().is_none() {
        let mut inner = state.inner.lock().unwrap();
        let had_reservation = inner.block_table.is_some() && inner.n_logical_blocks > 0;
        if inner.n_logical_blocks >= n_logical {
            let previous_tokens = inner.n_tokens_reserved;
            let delta_tokens = n_tokens_usize.saturating_sub(previous_tokens).max(1);
            let complete_prefix_tokens = inner.n_prefix_hits.saturating_mul(block_size);
            let would_evaluate = n_tokens_usize.saturating_sub(complete_prefix_tokens);
            let saved_tokens = would_evaluate.saturating_sub(delta_tokens);
            if inner.model_fingerprint != fp || inner.all_hashes.len() < n_complete_blocks {
                let all_hashes = computed_hashes.get_or_insert_with(|| {
                    PrefixBlockCache::compute_prefix_hashes_i32(fp, token_slice, block_size)
                });
                inner.all_hashes = all_hashes.clone();
            }
            inner.model_fingerprint = fp;
            inner.n_tokens_reserved = inner.n_tokens_reserved.max(n_tokens_usize);
            let table_ptr = match inner.block_table.as_ref() {
                Some(table) => block_table_ptr(table),
                None => {
                    return false;
                }
            };
            unsafe {
                *block_table_device_out = table_ptr;
                *n_logical_blocks_out = inner.n_logical_blocks as u32;
                *n_prefix_hits_out = inner.n_prefix_hits as u32;
            }
            record_gguf_decode_work_metrics(&state.metrics, 1, delta_tokens as u64);
            record_gguf_partial_reuse_metrics(&state.metrics, 1, saved_tokens as u64);
            GGUF_TIMING_KV_FAST_PATH_CALLS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if had_reservation
            && n_logical > inner.n_logical_blocks
            && inner.block_table_host.len() == state.n_layers * state.max_blocks_per_seq
        {
            let previous_tokens = inner.n_tokens_reserved;
            let delta_tokens = n_tokens_usize.saturating_sub(previous_tokens).max(1);
            let complete_prefix_tokens = inner.n_prefix_hits.saturating_mul(block_size);
            let would_evaluate = n_tokens_usize.saturating_sub(complete_prefix_tokens);
            let saved_tokens = would_evaluate.saturating_sub(delta_tokens);
            let old_logical = inner.n_logical_blocks;
            let old_n_new = inner.n_new_logical;
            let additional_logical = n_logical.saturating_sub(old_logical);
            let needed_phys = additional_logical.saturating_mul(state.n_layers);

            let mut added_blocks = Vec::with_capacity(needed_phys);
            if !alloc_blocks_with_cache_eviction(state, needed_phys, &mut added_blocks) {
                return false;
            }

            let new_n_new = old_n_new.saturating_add(additional_logical);
            let mut owned_blocks = vec![0u32; new_n_new.saturating_mul(state.n_layers)];
            for layer in 0..state.n_layers {
                for pos in 0..old_n_new {
                    owned_blocks[layer * new_n_new + pos] =
                        inner.owned_blocks[layer * old_n_new + pos];
                }
                for pos in 0..additional_logical {
                    owned_blocks[layer * new_n_new + old_n_new + pos] =
                        added_blocks[layer * additional_logical + pos];
                }
            }

            let mut host_table = inner.block_table_host.clone();
            for layer in 0..state.n_layers {
                for pos in 0..additional_logical {
                    host_table[layer * state.max_blocks_per_seq + old_logical + pos] =
                        added_blocks[layer * additional_logical + pos];
                }
            }

            let table = match htod_sync_copy(state.handle.pool.device(), &host_table) {
                Ok(table) => table,
                Err(_) => {
                    for block in added_blocks {
                        state.handle.pool.free_block(block);
                    }
                    return false;
                }
            };
            let table_ptr = block_table_ptr(&table);

            inner.owned_blocks = owned_blocks;
            inner.n_new_logical = new_n_new;
            if inner.model_fingerprint != fp || inner.all_hashes.len() < n_complete_blocks {
                let all_hashes = computed_hashes.get_or_insert_with(|| {
                    PrefixBlockCache::compute_prefix_hashes_i32(fp, token_slice, block_size)
                });
                inner.all_hashes = all_hashes.clone();
            }
            inner.model_fingerprint = fp;
            inner.block_table = Some(table);
            inner.block_table_host = host_table;
            inner.n_logical_blocks = n_logical;
            inner.n_tokens_reserved = n_tokens_usize;

            unsafe {
                *block_table_device_out = table_ptr;
                *n_logical_blocks_out = inner.n_logical_blocks as u32;
                *n_prefix_hits_out = inner.n_prefix_hits as u32;
            }
            record_gguf_decode_work_metrics(&state.metrics, 1, delta_tokens as u64);
            record_gguf_partial_reuse_metrics(&state.metrics, 1, saved_tokens as u64);
            GGUF_TIMING_KV_EXTEND_CALLS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }

    // 2. Compute chained hashes for all complete prefix blocks only after the
    // same-session fast path misses.
    let all_hashes = computed_hashes.unwrap_or_else(|| {
        PrefixBlockCache::compute_prefix_hashes_i32(fp, token_slice, block_size)
    });

    // 3. Lookup prefix cache — collect a contiguous run of hits.
    let hits = {
        let mut c = match cache.lock() {
            Ok(c) => c,
            Err(_) => return false,
        };
        c.lookup(fp, &all_hashes)
    };
    GGUF_TIMING_KV_LOOKUP_CALLS.fetch_add(1, Ordering::Relaxed);
    let n_hits = hits.len();
    let previous_tokens = {
        let inner = state.inner.lock().unwrap();
        inner.n_tokens_reserved
    };
    if previous_tokens > 0 && n_tokens_usize > previous_tokens {
        let complete_prefix_tokens = n_hits.saturating_mul(block_size);
        let evaluated_tokens = n_tokens_usize.saturating_sub(complete_prefix_tokens).max(1);
        record_gguf_decode_work_metrics(&state.metrics, 1, evaluated_tokens as u64);
    }

    // 4. Check for CPU-evicted state: use restore path if available.
    let evicted_opt = state.evicted.lock().unwrap().take();
    if let Some(evicted) = evicted_opt {
        // Build the per-hit block-id lists for the restore helper.
        let hit_block_ids: Vec<Vec<u32>> = hits.iter().map(|h| h.block_ids.clone()).collect();
        return gguf_restore_from_cpu(
            state,
            evicted,
            n_logical,
            n_hits,
            &hit_block_ids,
            block_table_device_out,
            n_logical_blocks_out,
            n_prefix_hits_out,
        );
    }

    // 5. Allocate fresh blocks for positions that missed the cache.
    let n_new = n_logical.saturating_sub(n_hits);
    let needed_phys = n_new.saturating_mul(state.n_layers);
    if needed_phys > state.handle.cap() {
        return false;
    }

    let mut new_blocks: Vec<u32> = Vec::with_capacity(needed_phys);
    if !alloc_blocks_with_cache_eviction(state, needed_phys, &mut new_blocks) {
        // Release prefix borrows before failing.
        if let Ok(mut c) = cache.lock() {
            for h in &hits {
                c.release(fp, h.block_hash);
            }
        }
        return false;
    }

    // 6. Build the block table: cached blocks first, then new blocks.
    let mut host_table = vec![0u32; state.n_layers * state.max_blocks_per_seq];
    for layer in 0..state.n_layers {
        for (hit_pos, hit) in hits.iter().enumerate() {
            let blk = hit
                .block_ids
                .get(layer)
                .copied()
                .unwrap_or_else(|| hit.block_ids.first().copied().unwrap_or(0));
            host_table[layer * state.max_blocks_per_seq + hit_pos] = blk;
        }
        for new_pos in 0..n_new {
            host_table[layer * state.max_blocks_per_seq + n_hits + new_pos] =
                new_blocks[layer * n_new + new_pos];
        }
    }

    let table = match htod_sync_copy(state.handle.pool.device(), &host_table) {
        Ok(t) => t,
        Err(_) => {
            for b in new_blocks {
                state.handle.pool.free_block(b);
            }
            if let Ok(mut c) = cache.lock() {
                for h in &hits {
                    c.release(fp, h.block_hash);
                }
            }
            return false;
        }
    };
    let table_ptr = block_table_ptr(&table);

    let mut inner = state.inner.lock().unwrap();
    gguf_release_reservation_inner(
        &mut inner,
        &state.prefix_cache,
        &state.handle.pool,
        state.n_layers,
    );
    inner.owned_blocks = new_blocks;
    inner.n_new_logical = n_new;
    inner.n_promoted_logical = 0;
    inner.all_hashes = all_hashes;
    inner.n_prefix_hits = n_hits;
    inner.model_fingerprint = fp;
    inner.block_table = Some(table);
    inner.block_table_host = host_table;
    inner.n_logical_blocks = n_logical;
    inner.n_tokens_reserved = n_tokens_usize;

    *block_table_device_out = table_ptr;
    *n_logical_blocks_out = n_logical as u32;
    *n_prefix_hits_out = n_hits as u32;
    true
}

// ── Release callback ──────────────────────────────────────────────────────────

/// Inline release logic, callable with explicit pool access.
#[cfg(feature = "gguf-cuda-shared-kv")]
fn gguf_release_reservation_inner(
    inner: &mut GgufSharedKvReservation,
    prefix_cache: &Option<Arc<Mutex<PrefixBlockCache>>>,
    pool: &Arc<GpuBlockPool>,
    n_layers: usize,
) {
    // Release prefix cache borrows.
    if let Some(cache) = prefix_cache {
        if let Ok(mut c) = cache.lock() {
            let n_borrow = inner.n_prefix_hits + inner.n_promoted_logical;
            let fp = inner.model_fingerprint;
            for &hash in inner.all_hashes.get(..n_borrow).unwrap_or(&[]) {
                c.release(fp, hash);
            }
        }
    }
    // Free un-promoted owned blocks.
    let n_new = inner.n_new_logical;
    for layer in 0..n_layers {
        for pos in inner.n_promoted_logical..n_new {
            let idx = layer * n_new + pos;
            if let Some(&block) = inner.owned_blocks.get(idx) {
                pool.free_block(block);
            }
        }
    }
    *inner = GgufSharedKvReservation::default();
}

#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe extern "C" fn gguf_kapsl_kv_release(user_data: *mut std::ffi::c_void, session_id: u64) {
    if user_data.is_null() {
        return;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);

    // Multi-sequence path: free this sequence slot's persistent blocks and clear
    // its block-table region so a future request reusing the seq_id starts fresh.
    // No-op in single-sequence mode (sessions is empty).
    {
        let mut m = state.multi.lock().unwrap();
        m.seq_logical.remove(&session_id);
        if let Some(owned) = m.sessions.remove(&session_id) {
            for layer in owned {
                for b in layer {
                    state.handle.pool.free_block(b);
                }
            }
            let slot = session_id as usize;
            if slot < state.n_seq_slots {
                let seq_stride = state.n_layers * state.max_blocks_per_seq;
                let base = slot * seq_stride;
                for x in &mut m.combined_host[base..base + seq_stride] {
                    *x = 0;
                }
                m.combined_dirty = true;
            }
        }
    }

    // Windowed (Phase 2) reservation: free every per-layer block.
    {
        let mut w = state.windowed_inner.lock().unwrap();
        for layer in std::mem::take(&mut w.layers) {
            for b in layer {
                state.handle.pool.free_block(b);
            }
        }
        *w = GgufWindowedReservation::default();
    }

    let mut inner = state.inner.lock().unwrap();
    gguf_release_reservation_inner(
        &mut inner,
        &state.prefix_cache,
        &state.handle.pool,
        state.n_layers,
    );
}

#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe extern "C" fn gguf_kapsl_kv_touch(
    user_data: *mut std::ffi::c_void,
    _session_id: u64,
) -> bool {
    !user_data.is_null()
}

// ─── Backend ──────────────────────────────────────────────────────────────────

/// Which KV-cache implementation a loaded GGUF engine actually ended up using.
/// Recorded at load time so diagnostics and benchmarks can report the real path
/// instead of inferring it from build features or env vars (which can be wrong:
/// shared-KV silently falls back to native for unsupported architectures).
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GgufKvPath {
    /// Not yet loaded.
    Unloaded,
    /// Kapsl paged external KV pool (shared-KV).
    SharedKv,
    /// llama.cpp's native in-process KV cache (unified / ISWA / recurrent).
    Native,
}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
impl GgufKvPath {
    /// Stable lowercase label for logs, info endpoints, and benchmark output.
    pub fn as_str(self) -> &'static str {
        match self {
            GgufKvPath::Unloaded => "unloaded",
            GgufKvPath::SharedKv => "shared-kv",
            GgufKvPath::Native => "native",
        }
    }

    fn as_u8(self) -> u8 {
        match self {
            GgufKvPath::Unloaded => 0,
            GgufKvPath::SharedKv => 1,
            GgufKvPath::Native => 2,
        }
    }
}

pub struct GgufBackend {
    #[cfg(feature = "gguf")]
    inner: Option<GgufInner>,
    metrics: Arc<Mutex<EngineMetrics>>,
    #[cfg(feature = "gguf")]
    device_id: usize,
    /// Process-unique id of this backend instance (replica); see
    /// `GGUF_INSTANCE_COUNTER`.
    #[cfg(feature = "gguf")]
    instance_id: u64,
    #[cfg(feature = "gguf-cuda-shared-kv")]
    pool_slot: Arc<Mutex<Option<GpuPoolHandle>>>,
    /// Runtime-owned backing pool. Geometry is not known until `load()`.
    #[cfg(feature = "gguf-cuda-shared-kv")]
    device_pool: Option<(Arc<GpuDevicePool>, PoolOwner)>,
    /// Factory used by a native backend pack to bridge Kapsl core's C
    /// callbacks into the llama.cpp raw descriptor. It is never sent across
    /// the dynamic-library boundary.
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    external_kv_factory: Option<GgufExternalKvPoolFactory>,
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    external_kv_usage: Option<Arc<dyn Fn() -> usize + Send + Sync>>,
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    shared_kv_block_size: usize,
    /// Active KV path, set during `load()`. Read lock-free via `active_kv_path`.
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    kv_path: Arc<std::sync::atomic::AtomicU8>,
    /// Backend-neutral contract for the active KV path.
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    kv_capabilities: KvBackendCapabilities,
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    kv_topology: Option<KvTopology>,
}

#[cfg(feature = "gguf")]
struct GgufInner {
    weights: Arc<GgufWeights>,
    /// Compute buffers of the scheduler thread's context, published once the
    /// scheduler reservation is final.
    compute_memory: ComputeMemorySlot,
    scratch_allocation_id: String,
    /// Allocation id of this replica's native KV cache (see
    /// `gguf_kv_allocation_id`).
    kv_allocation_id: String,
    request_tx: std_mpsc::Sender<GgufRequest>,
    scheduler_thread: Option<std::thread::JoinHandle<()>>,
    max_concurrent: usize,
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    ctx_per_seq: usize,
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    kv_bytes_per_cell: usize,
}

impl GgufBackend {
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "gguf")]
            inner: None,
            metrics: Arc::new(Mutex::new(EngineMetrics::new())),
            #[cfg(feature = "gguf")]
            device_id: 0,
            #[cfg(feature = "gguf")]
            instance_id: GGUF_INSTANCE_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            #[cfg(feature = "gguf-cuda-shared-kv")]
            pool_slot: Arc::new(Mutex::new(None)),
            #[cfg(feature = "gguf-cuda-shared-kv")]
            device_pool: None,
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            external_kv_factory: None,
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            external_kv_usage: None,
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            shared_kv_block_size: 16,
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            kv_path: Arc::new(std::sync::atomic::AtomicU8::new(
                GgufKvPath::Unloaded.as_u8(),
            )),
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            kv_capabilities: KvBackendCapabilities::unmanaged(),
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            kv_topology: None,
        }
    }

    pub fn new_on_device(device_id: usize) -> Self {
        #[cfg(not(feature = "gguf"))]
        let _ = device_id;
        Self {
            #[cfg(feature = "gguf")]
            device_id,
            ..Self::new()
        }
    }

    #[cfg(feature = "gguf-cuda-shared-kv")]
    pub fn new_cuda_shared_kv(device_id: usize, handle: Option<GpuPoolHandle>) -> Self {
        Self {
            #[cfg(feature = "gguf")]
            inner: None,
            metrics: Arc::new(Mutex::new(EngineMetrics::new())),
            device_id,
            #[cfg(feature = "gguf")]
            instance_id: GGUF_INSTANCE_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            pool_slot: Arc::new(Mutex::new(handle)),
            device_pool: None,
            external_kv_factory: None,
            external_kv_usage: None,
            shared_kv_block_size: 16,
            kv_path: Arc::new(std::sync::atomic::AtomicU8::new(
                GgufKvPath::Unloaded.as_u8(),
            )),
            kv_capabilities: KvBackendCapabilities::unmanaged(),
            kv_topology: None,
        }
    }

    /// Construct the shared-KV backend as a client of a runtime-owned device
    /// pool. The model-specific KV view is created after geometry is read.
    #[cfg(feature = "gguf-cuda-shared-kv")]
    pub fn new_cuda_device_pool(
        device_id: usize,
        device_pool: Arc<GpuDevicePool>,
        model_id: u32,
    ) -> Self {
        Self::new_cuda_device_pool_for_replica(device_id, device_pool, model_id, 0)
    }

    /// Construct the shared-KV backend with stable model/replica attribution.
    #[cfg(feature = "gguf-cuda-shared-kv")]
    pub fn new_cuda_device_pool_for_replica(
        device_id: usize,
        device_pool: Arc<GpuDevicePool>,
        model_id: u32,
        replica_id: u32,
    ) -> Self {
        let mut backend = Self::new_cuda_shared_kv(device_id, None);
        backend.device_pool = Some((
            device_pool,
            PoolOwner::gguf(model_id, replica_id, PoolAllocationClass::KvCache),
        ));
        backend
    }

    /// Construct a CUDA GGUF backend that must attach the externally supplied
    /// runtime-owned KV pool. Unsupported geometry fails model load instead of
    /// silently allocating llama.cpp native KV.
    #[cfg(feature = "gguf-external-kv")]
    pub fn new_cuda_external_kv_pool(device_id: usize, factory: GgufExternalKvPoolFactory) -> Self {
        let mut backend = Self::new_on_device(device_id);
        backend.external_kv_factory = Some(factory);
        backend
    }

    #[cfg(feature = "gguf-cuda-shared-kv")]
    pub fn with_pool_handle(self, handle: GpuPoolHandle) -> Self {
        *self.pool_slot.lock().unwrap() = Some(handle);
        self
    }

    #[cfg(feature = "gguf-cuda-shared-kv")]
    pub fn pool_handle(&self) -> Option<GpuPoolHandle> {
        self.pool_slot.lock().unwrap().clone()
    }

    fn metrics_snapshot(&self) -> EngineMetrics {
        self.metrics
            .lock()
            .map(|m| m.clone())
            .unwrap_or_else(|_| EngineMetrics::new())
    }

    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    fn runtime_owned_kv_configured(&self) -> bool {
        if self.external_kv_factory.is_some() {
            return true;
        }
        #[cfg(feature = "gguf-cuda-shared-kv")]
        {
            return self.device_pool.is_some();
        }
        #[cfg(not(feature = "gguf-cuda-shared-kv"))]
        false
    }

    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    fn runtime_kv_usage_bytes(&self) -> Option<usize> {
        if let Some(usage) = self.external_kv_usage.as_ref() {
            return Some(usage());
        }
        #[cfg(feature = "gguf-cuda-shared-kv")]
        if let Some((pool, owner)) = self.device_pool.as_ref() {
            return Some(pool.owner_usage_bytes(owner.with_class(PoolAllocationClass::KvCache)));
        }
        None
    }

    #[cfg(feature = "gguf")]
    fn extract_prompt(request: &InferenceRequest) -> Result<String, EngineError> {
        String::from_utf8(request.input.data.clone())
            .map_err(|e| EngineError::invalid_input(format!("Input is not valid UTF-8: {e}")))
    }

    #[cfg(feature = "gguf")]
    fn max_new_tokens(request: &InferenceRequest) -> i32 {
        let value = request
            .metadata
            .as_ref()
            .and_then(|m| m.max_new_tokens)
            .unwrap_or(512);
        i32::try_from(value).unwrap_or(i32::MAX)
    }

    #[cfg(feature = "gguf")]
    fn min_new_tokens(request: &InferenceRequest) -> i32 {
        let value = request
            .metadata
            .as_ref()
            .and_then(|m| m.min_new_tokens)
            .unwrap_or(0);
        i32::try_from(value).unwrap_or(i32::MAX)
    }

    /// Resolved scheduling priority (0 = latency-critical, higher = lower). The
    /// scheduler stamps this on the request's metadata before dispatch; the
    /// internal `run_scheduler` promotes lower values ahead of the FIFO order.
    /// Defaults to 1 (throughput) when unset.
    #[cfg(feature = "gguf")]
    fn priority(request: &InferenceRequest) -> u8 {
        request
            .metadata
            .as_ref()
            .and_then(|m| m.priority)
            .unwrap_or(1)
    }
}

impl Default for GgufBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// Planned rows for a model that has not been loaded, classified with the
/// same rules as the reported rows: the offloaded fraction of weights and KV
/// goes to the primary device's domain, the rest to the host.
#[cfg(feature = "gguf")]
fn planned_gguf_placement(
    device_id: usize,
    model_path: &Path,
    weights: usize,
    kv: usize,
    scratch: usize,
) -> Result<PlacementReport, EngineError> {
    // llama.cpp enumerates its devices only once the backend is initialized.
    let _backend = global_gguf_backend()?;
    let devices = llama_device_list();
    let engine = engine_devices();
    let n_layers = kapsl_loader::gguf_loader::GgufFile::open(model_path)
        .ok()
        .and_then(|file| file.extract_config().ok())
        .map(|config| config.num_hidden_layers)
        .unwrap_or(1)
        .max(1);
    let primary = primary_llama_device(&devices, &engine, device_id);
    let report = plan_rows(
        primary,
        &devices,
        &engine,
        Some(device_id),
        PlanInput {
            weights,
            kv,
            scratch,
            n_layers,
            n_gpu_layers: configured_n_gpu_layers(),
        },
    );
    for warning in &report.warnings {
        log::warn!("[gguf] {warning}");
    }
    Ok(report)
}

/// Where a loaded model's memory physically lives right now: weights, KV
/// cache and compute buffers per llama device (plus the host-resident
/// remainder), mapped to memory domains by `gguf_placement`.
#[cfg(feature = "gguf")]
fn actual_gguf_placement(
    device_id: usize,
    model: &LlamaModel,
    context: &ContextMemory,
) -> PlacementReport {
    let devices = llama_device_list();
    let named = |rows: &[(String, u64)], name: &str| {
        rows.iter()
            .find(|(n, _)| n == name)
            .map(|(_, bytes)| *bytes)
            .unwrap_or(0)
    };
    let weights = model.device_memory();
    let per_device: Vec<(usize, DeviceBytes)> = weights
        .iter()
        .filter_map(|(name, weight_bytes)| {
            let index = devices.iter().position(|d| &d.name == name)?;
            Some((
                index,
                DeviceBytes {
                    weights: *weight_bytes,
                    kv: named(&context.kv, name),
                    compute: named(&context.compute, name),
                },
            ))
        })
        .collect();
    let device_weights = weights
        .iter()
        .map(|(_, bytes)| *bytes)
        .fold(0u64, u64::saturating_add);
    let model_tensor_bytes = model.size();
    let host_weights =
        host_weights_counted_once(context.host.0, model_tensor_bytes, device_weights);
    if host_weights < context.host.0 {
        log::info!(
            "[gguf] host weights counted once: {} -> {} bytes (model tensors {}, on devices {})",
            context.host.0,
            host_weights,
            model_tensor_bytes,
            device_weights
        );
    }
    let report = place_bytes(
        &devices,
        &engine_devices(),
        Some(device_id),
        &per_device,
        (host_weights, context.host.1, context.host.2),
    );
    for warning in &report.warnings {
        log::warn!("[gguf] {warning}");
    }
    report
}

#[cfg(feature = "gguf")]
impl GgufBackend {
    /// [`planned_gguf_placement`] for this backend's device.
    fn planned_placement(
        &self,
        model_path: &Path,
        weights: usize,
        kv: usize,
        scratch: usize,
    ) -> Result<PlacementReport, EngineError> {
        planned_gguf_placement(self.device_id, model_path, weights, kv, scratch)
    }

    /// [`actual_gguf_placement`] for the loaded model and its scheduler context.
    fn actual_placement(&self) -> PlacementReport {
        let Some(inner) = self.inner.as_ref() else {
            return PlacementReport::default();
        };
        let context = inner
            .compute_memory
            .lock()
            .map(|slot| slot.clone())
            .unwrap_or_default();
        actual_gguf_placement(self.device_id, &inner.weights.model, &context)
    }

    /// Bind an integration's engine request identity to the scheduler slot.
    /// The returned binding guard outlives KV use and is released before the
    /// terminal response. The hook does not serialize independent requests.
    pub fn infer_with_sequence_admission(
        &self,
        request: &InferenceRequest,
        admission: GgufSequenceAdmission,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.infer_with_optional_memory_admission(request, None, Some(admission))
    }

    /// Streaming counterpart of [`Self::infer_with_sequence_admission`].
    pub fn infer_stream_with_sequence_admission(
        &self,
        request: &InferenceRequest,
        admission: GgufSequenceAdmission,
    ) -> EngineStream {
        self.infer_stream_with_optional_memory_admission(request, None, Some(admission))
    }

    fn infer_with_optional_memory_admission(
        &self,
        request: &InferenceRequest,
        memory_admission: Option<RequestMemoryAdmission>,
        sequence_admission: Option<GgufSequenceAdmission>,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let inner = self.inner.as_ref().ok_or(EngineError::ModelNotLoaded)?;
        let prompt = gguf_prepare_prompt(&inner.weights.model, Self::extract_prompt(request)?)?;
        let tokens = inner
            .weights
            .model
            .str_to_token(&prompt, AddBos::Always)
            .map_err(|e| EngineError::backend(format!("tokenization failed: {e}")))?;
        let (resp_tx, resp_rx) = std_mpsc::channel::<Result<Vec<u8>, EngineError>>();

        inner
            .request_tx
            .send(GgufRequest {
                tokens,
                max_tokens: Self::max_new_tokens(request),
                min_tokens: Self::min_new_tokens(request),
                priority: Self::priority(request),
                session_id: request.session_id.clone(),
                admission: RequestAdmission {
                    memory: memory_admission,
                    sequence: sequence_admission,
                    cancellation: request.cancellation.clone(),
                },
                response: GgufResponse::Final(resp_tx),
            })
            .map_err(|_| EngineError::backend("gguf scheduler disconnected"))?;

        let data = match resp_rx.recv() {
            Ok(result) => result?,
            Err(_) => {
                return Err(EngineError::backend(
                    "gguf scheduler disconnected before producing a response",
                ));
            }
        };
        let len = data.len() as i64;
        BinaryTensorPacket::new(vec![1, len], TensorDtype::Uint8, data)
            .map_err(|e| EngineError::backend(format!("Failed to build output packet: {e}")))
    }

    fn infer_stream_with_optional_memory_admission(
        &self,
        request: &InferenceRequest,
        memory_admission: Option<RequestMemoryAdmission>,
        sequence_admission: Option<GgufSequenceAdmission>,
    ) -> EngineStream {
        let inner = match self.inner.as_ref() {
            Some(i) => i,
            None => {
                return Box::pin(stream! {
                    yield Err(EngineError::ModelNotLoaded);
                });
            }
        };

        let prompt = match Self::extract_prompt(request)
            .and_then(|prompt| gguf_prepare_prompt(&inner.weights.model, prompt))
        {
            Ok(prompt) => prompt,
            Err(e) => {
                return Box::pin(stream! { yield Err(e); });
            }
        };
        let tokens = match inner.weights.model.str_to_token(&prompt, AddBos::Always) {
            Ok(tokens) => tokens,
            Err(e) => {
                return Box::pin(stream! {
                    yield Err(EngineError::backend(format!("tokenization failed: {e}")));
                });
            }
        };

        let (resp_tx, resp_rx) = std_mpsc::channel::<Result<Vec<u8>, EngineError>>();

        if inner
            .request_tx
            .send(GgufRequest {
                tokens,
                max_tokens: Self::max_new_tokens(request),
                min_tokens: Self::min_new_tokens(request),
                priority: Self::priority(request),
                session_id: request.session_id.clone(),
                admission: RequestAdmission {
                    memory: memory_admission,
                    sequence: sequence_admission,
                    cancellation: request.cancellation.clone(),
                },
                response: GgufResponse::Stream(resp_tx),
            })
            .is_err()
        {
            return Box::pin(stream! {
                yield Err(EngineError::backend("gguf scheduler disconnected"));
            });
        }

        // Bridge blocking std::mpsc → async tokio channel.
        let (tok_tx, mut tok_rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, EngineError>>(64);
        std::thread::spawn(move || {
            for piece in resp_rx {
                if tok_tx.blocking_send(piece).is_err() {
                    break;
                }
            }
        });

        Box::pin(stream! {
            while let Some(result) = tok_rx.recv().await {
                let data = result?;
                let len = data.len() as i64;
                yield BinaryTensorPacket::new(vec![1, len], TensorDtype::Uint8, data)
                    .map_err(|e| EngineError::backend(format!("Output packet error: {e}")));
            }
        })
    }
}

/// Index of the highest-priority (lowest value) item, breaking ties toward the
/// earliest position so requests at the same priority keep FIFO order. Returns
/// `None` for an empty iterator.
#[cfg(feature = "gguf")]
fn highest_priority_index<I: IntoIterator<Item = u8>>(priorities: I) -> Option<usize> {
    priorities
        .into_iter()
        .enumerate()
        .min_by_key(|&(idx, priority)| (priority, idx))
        .map(|(idx, _)| idx)
}

// ─── Scheduler loop ───────────────────────────────────────────────────────────

#[cfg(feature = "gguf")]
fn token_piece_bytes(model: &LlamaModel, token: LlamaToken) -> Result<Vec<u8>, EngineError> {
    let _timing = GgufTimingGuard::new(&GGUF_TIMING_PIECE_CALLS, &GGUF_TIMING_PIECE_US);
    match model.token_to_piece_bytes(token, 256, true, None) {
        Ok(piece) => Ok(piece),
        Err(TokenToStringError::InsufficientBufferSpace(size)) if size < 0 => model
            .token_to_piece_bytes(token, (-size) as usize, true, None)
            .map_err(|e| EngineError::backend(format!("token decode failed: {e}"))),
        Err(e) => Err(EngineError::backend(format!("token decode failed: {e}"))),
    }
}

#[cfg(feature = "gguf")]
fn sequence_needs_kv_after_first(
    max_tokens: i32,
    min_tokens: i32,
    first_tok: LlamaToken,
    end_tokens: &GgufEndTokens,
) -> bool {
    max_tokens > 1 && !(end_tokens.contains(first_tok) && min_tokens <= 0)
}

#[cfg(feature = "gguf")]
fn release_sequence_slot(
    ctx: &mut llama_cpp_2::context::LlamaContext,
    available_ids: &mut Vec<i32>,
    seq_id: i32,
) {
    if let Ok(seq_id_u32) = u32::try_from(seq_id) {
        let _ = ctx.clear_kv_cache_seq(Some(seq_id_u32), None, None);
    }
    available_ids.push(seq_id);
}

#[cfg(feature = "gguf")]
// Sequence activation keeps the llama context and all per-request state
// together; splitting these arguments would only move them into a transient
// parameter bag at this internal boundary.
#[allow(clippy::too_many_arguments)]
fn finish_or_activate_prefilled_sequence(
    metrics: &Arc<Mutex<EngineMetrics>>,
    ctx: &mut llama_cpp_2::context::LlamaContext,
    available_ids: &mut Vec<i32>,
    active: &mut Vec<ActiveSeq>,
    seq_id: i32,
    prompt_len: i32,
    max_tokens: i32,
    min_tokens: i32,
    response: GgufResponse,
    end_tokens: &GgufEndTokens,
    first_tok: LlamaToken,
    first_piece: Option<&[u8]>,
    suppress_eos_sampler: bool,
    session_id: Option<String>,
    absorbed: Vec<LlamaToken>,
    memory_guard: Option<RequestGuard>,
) {
    if memory_guard
        .as_ref()
        .is_some_and(RequestGuard::is_cancelled)
    {
        release_sequence_slot(ctx, available_ids, seq_id);
        drop(memory_guard);
        response.send_error(EngineError::cancelled(
            "GGUF request cancelled after prefill",
        ));
        return;
    }
    let mut output = Vec::with_capacity((max_tokens.max(0) as usize).saturating_mul(4));
    let mut stop_filter = GgufStopFilter::new();

    if max_tokens <= 0 || (end_tokens.contains(first_tok) && min_tokens <= 0) {
        release_sequence_slot(ctx, available_ids, seq_id);
        drop(memory_guard);
        record_gguf_token_metrics(metrics, prompt_len.max(0) as usize, 0);
        response.finish(output);
        return;
    }

    let Some(piece) = first_piece else {
        release_sequence_slot(ctx, available_ids, seq_id);
        drop(memory_guard);
        response.send_error(EngineError::backend("missing first token piece"));
        return;
    };

    // The first generated token sits at generated-count 0, so it may only stop
    // on a marker once the min_tokens floor is already satisfied.
    let first_may_stop = min_tokens <= 0;
    match stop_filter.push_piece(&response, &mut output, piece.to_vec(), first_may_stop) {
        GgufEmitResult::Continue => {}
        GgufEmitResult::Stopped => {
            release_sequence_slot(ctx, available_ids, seq_id);
            drop(memory_guard);
            record_gguf_token_metrics(metrics, prompt_len.max(0) as usize, 1);
            response.finish(output);
            return;
        }
        GgufEmitResult::Disconnected => {
            release_sequence_slot(ctx, available_ids, seq_id);
            drop(memory_guard);
            return;
        }
    }

    if max_tokens <= 1 {
        if !stop_filter.flush(&response, &mut output) {
            release_sequence_slot(ctx, available_ids, seq_id);
            drop(memory_guard);
            return;
        }
        release_sequence_slot(ctx, available_ids, seq_id);
        drop(memory_guard);
        record_gguf_token_metrics(metrics, prompt_len.max(0) as usize, 1);
        response.finish(output);
    } else {
        active.push(ActiveSeq {
            seq_id,
            pos: prompt_len,
            prompt_tokens: prompt_len.max(0) as usize,
            n_generated: 1,
            max_tokens,
            min_tokens,
            suppress_eos_sampler,
            last_token: first_tok,
            output,
            stop_filter,
            response,
            error: None,
            session_id,
            absorbed,
            _memory_guard: memory_guard,
        });
    }
}

#[cfg(feature = "gguf")]
fn coalesce_exact_prompt_copies(pref: &mut PendingPrefill, pending: &mut VecDeque<PendingPrefill>) {
    if pref.next_token != 0 || !pref.copies.is_empty() || pending.is_empty() {
        return;
    }

    let mut rest = VecDeque::with_capacity(pending.len());
    while let Some(candidate) = pending.pop_front() {
        if candidate.next_token == 0
            && candidate.copies.is_empty()
            && candidate.min_tokens == pref.min_tokens
            && candidate.tokens == pref.tokens
        {
            pref.copies.push(PendingPrefillCopy {
                seq_id: candidate.seq_id,
                max_tokens: candidate.max_tokens,
                min_tokens: candidate.min_tokens,
                session_id: candidate.session_id,
                memory_guard: candidate.memory_guard,
                response: candidate.response,
            });
        } else {
            rest.push_back(candidate);
        }
    }

    *pending = rest;
}

#[cfg(feature = "gguf")]
fn fail_pending_prefill(
    ctx: &mut llama_cpp_2::context::LlamaContext,
    available_ids: &mut Vec<i32>,
    mut pref: PendingPrefill,
    message: &'static str,
) {
    release_sequence_slot(ctx, available_ids, pref.seq_id);
    drop(pref.memory_guard.take());
    pref.response.send_error(EngineError::backend(message));

    for copy in pref.copies.drain(..) {
        release_sequence_slot(ctx, available_ids, copy.seq_id);
        drop(copy.memory_guard);
        copy.response.send_error(EngineError::backend(message));
    }
}

#[cfg(feature = "gguf")]
fn prune_cancelled_prefill(
    mut pref: PendingPrefill,
    mut release: impl FnMut(i32),
) -> Option<PendingPrefill> {
    pref.copies.retain_mut(|copy| {
        if copy
            .memory_guard
            .as_ref()
            .is_some_and(RequestGuard::is_cancelled)
        {
            release(copy.seq_id);
            drop(copy.memory_guard.take());
            copy.response
                .send_error(EngineError::cancelled("GGUF prefill copy cancelled"));
            false
        } else {
            true
        }
    });
    if !pref
        .memory_guard
        .as_ref()
        .is_some_and(RequestGuard::is_cancelled)
    {
        return Some(pref);
    }
    release(pref.seq_id);
    drop(pref.memory_guard.take());
    pref.response
        .send_error(EngineError::cancelled("GGUF prefill cancelled"));
    if pref.copies.is_empty() {
        return None;
    }
    // Followers have their own admission and cancellation. If their leader
    // stops, restart the shared prompt under one surviving follower's slot.
    let leader = pref.copies.remove(0);
    Some(PendingPrefill {
        seq_id: leader.seq_id,
        tokens: pref.tokens,
        next_token: 0,
        max_tokens: leader.max_tokens,
        min_tokens: leader.min_tokens,
        session_id: leader.session_id,
        memory_guard: leader.memory_guard,
        response: leader.response,
        copies: pref.copies,
    })
}

#[cfg(feature = "gguf")]
fn update_gguf_metrics(
    metrics: &Arc<Mutex<EngineMetrics>>,
    config: GgufServingConfig,
    waiting: &VecDeque<GgufRequest>,
    pending: &VecDeque<PendingPrefill>,
    active: &[ActiveSeq],
    batch_tokens: usize,
) {
    let total_cells = config.total_ctx();
    let used_cells = if config.uses_state_space_memory {
        // Recurrent/hybrid memory holds one constant-size state per active
        // sequence, not a per-token cell — the position-scaled formula below
        // would report KV usage growing as generation progresses even though
        // real memory stays flat, which would feed a false pressure signal to
        // autoscaling/admission. Approximate as one used cell per in-flight
        // sequence instead.
        pending.len().saturating_add(active.len()).min(total_cells)
    } else {
        let pending_cells = pending
            .iter()
            .map(|pref| pref.next_token.min(pref.tokens.len()))
            .sum::<usize>();
        let active_cells = active
            .iter()
            .map(|seq| seq.pos.max(0) as usize)
            .sum::<usize>();
        pending_cells.saturating_add(active_cells).min(total_cells)
    };
    let capacity_bytes = total_cells.saturating_mul(config.kv_bytes_per_cell);

    if let Ok(mut snapshot) = metrics.lock() {
        snapshot.batch_size = batch_tokens;
        snapshot.queue_depth = waiting.len() + pending.len();
        snapshot.kv_cache_blocks_total = total_cells;
        snapshot.kv_cache_blocks_free = total_cells.saturating_sub(used_cells);
        snapshot.kv_cache_sequences = pending.len() + active.len();
        snapshot.kv_cache_bytes_capacity = capacity_bytes;
        snapshot.kv_cache_bytes_used = used_cells.saturating_mul(config.kv_bytes_per_cell);
        snapshot.refresh_timestamp();
    }
}

/// Runs on a dedicated OS thread. Holds the single `LlamaContext` and multiplexes
/// all concurrent requests through one batched decode loop, matching the vLLM
/// continuous-batching pattern.
#[cfg(feature = "gguf")]
fn run_scheduler(
    model: Arc<LlamaModel>,
    backend: Arc<LlamaBackend>,
    request_rx: std_mpsc::Receiver<GgufRequest>,
    config: GgufServingConfig,
    metrics: Arc<Mutex<EngineMetrics>>,
    ready_tx: std_mpsc::SyncSender<Result<(), String>>,
    compute_memory: ComputeMemorySlot,
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    mut shared_kv_pool: Option<GgufActiveKvPool>,
) {
    #[allow(unused_mut)]
    let mut config = config;
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    if shared_kv_pool.is_some() && config.exact_prompt_kv_reuse {
        log::warn!("[gguf] exact prompt KV reuse is unsupported by shared-KV; disabling it");
        config.exact_prompt_kv_reuse = false;
    }
    let total_ctx = config.total_ctx();
    let n_ctx = match NonZeroU32::new(total_ctx as u32) {
        Some(v) => v,
        None => {
            log::error!("[gguf] invalid total_ctx=0");
            let _ = ready_tx.send(Err("invalid GGUF total context size".to_string()));
            return;
        }
    };
    let n_batch = config.n_batch();

    #[allow(unused_mut)]
    let mut ctx_params = LlamaContextParams::default()
        .with_n_ctx(Some(n_ctx))
        .with_n_batch(n_batch)
        .with_n_ubatch(n_batch)
        .with_n_seq_max(config.max_concurrent as u32)
        .with_offload_kqv(true)
        .with_flash_attention_policy(LLAMA_FLASH_ATTN_TYPE_AUTO);
    // One count for both: the scheduler decodes several sequences per step,
    // which llama.cpp runs on the batch threads, and a lone sequence on the
    // others.
    if let Some(threads) = gguf_cpu_threads(std::env::var(GGUF_THREADS_ENV).ok().as_deref()) {
        ctx_params = ctx_params
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
    }
    let cpu_threads = ctx_params.n_threads();
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    if let Some(pool) = shared_kv_pool.as_mut() {
        ctx_params = unsafe { ctx_params.with_kapsl_kv_pool_raw(pool.desc_ptr(), 1) };
        pool.log_attachment();
    }

    let mut ctx = match model.new_context(&backend, ctx_params) {
        Ok(c) => c,
        Err(e) => {
            log::error!("[gguf] Failed to create shared context: {e}");
            let _ = ready_tx.send(Err(format!("GGUF context creation failed: {e}")));
            return;
        }
    };
    log::info!(
        "[gguf] Shared context ready (n_ctx={total_ctx}, max_concurrent={})",
        config.max_concurrent
    );
    log::info!("[gguf] CPU threads={cpu_threads}");
    log::info!("[gguf] Prefill chunk size={}", config.prefill_chunk_size);
    log::info!(
        "[gguf] Exact prompt KV reuse={}",
        config.exact_prompt_kv_reuse
    );
    log::info!(
        "[gguf] Estimated KV capacity={} MiB ({} bytes/cell)",
        total_ctx.saturating_mul(config.kv_bytes_per_cell) / (1024 * 1024),
        config.kv_bytes_per_cell
    );
    let end_tokens = GgufEndTokens::from_model(&model);
    let mut samplers = GgufBackendSamplers::new(&model, config.max_concurrent, end_tokens.clone());
    // Pre-install a sampler for every seq slot up front so the installed-sampler
    // set (and thus the compute-graph topology) is stable from the first decode.
    // `set_sampler` flips `sched_need_reserve`, forcing a worst-case
    // `sched_reserve()` (sized for n_seq_max); installing lazily and clearing on
    // retire churned that reservation on every request. Keeping all slots
    // installed for the context lifetime makes it a one-time warmup cost, and
    // `build_sampling` already routes inactive installed samplers to row 0.
    for seq_id in 0..config.max_concurrent as i32 {
        if !samplers.set_for_sequence(&mut ctx, seq_id, false) {
            log::warn!("[gguf] failed to pre-install sampler for seq slot {seq_id}");
        }
    }
    // The sampler set is final, so reserve the steady-state compute buffers now
    // (llama.cpp would otherwise do it lazily on the first decode) and publish
    // their size for memory accounting before the model reports ready.
    ctx.reserve_compute_buffers();
    let published = ContextMemory {
        compute: ctx.device_compute_memory(),
        kv: ctx.device_context_memory(),
        host: ctx.host_memory(),
    };
    log::info!(
        "[gguf] Compute buffers per device: {:?}; KV per device: {:?}; host-resident (model, kv, compute): {:?}",
        published.compute,
        published.kv,
        published.host
    );
    if let Ok(mut slot) = compute_memory.lock() {
        *slot = published;
    }
    let batch_cap = n_batch as usize;
    let mut batch = LlamaBatch::new(batch_cap, 1);

    // Recurrent-state checkpoint cache for SSM/hybrid models (Phase 4),
    // opt-in via KAPSL_GGUF_SSM_STATE_CACHE. None for attention models (they
    // have the block-level prefix cache) and when the flag is off.
    let mut ssm_cache: Option<SsmStateCache> = gguf_ssm_state_cache_config(config);

    // seq_id pool: 0..max_concurrent are valid sequence identifiers for the KV cache.
    let mut available_ids: Vec<i32> = (0..config.max_concurrent as i32).rev().collect();
    let mut waiting: VecDeque<GgufRequest> = VecDeque::new();
    let mut pending: VecDeque<PendingPrefill> = VecDeque::new();
    let mut active: Vec<ActiveSeq> = Vec::with_capacity(config.max_concurrent);
    update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
    if ready_tx.send(Ok(())).is_err() {
        log::warn!("[gguf] loader dropped before scheduler readiness was reported");
        return;
    }

    'main: loop {
        // ── 1. Drain the request channel ──────────────────────────────────────
        loop {
            match request_rx.try_recv() {
                Ok(req) => waiting.push_back(req),
                Err(std_mpsc::TryRecvError::Empty) => break,
                Err(std_mpsc::TryRecvError::Disconnected) => {
                    // Backend unloaded. Finish in-flight work then exit.
                    if waiting.is_empty() && pending.is_empty() && active.is_empty() {
                        break 'main;
                    }
                    break; // keep processing existing work
                }
            }
        }

        // ── 2. Promote waiting → pending (assign seq_id) ─────────────────────
        // Cancellation reaches queued requests even when every slot is busy.
        waiting.retain(|req| {
            if req.admission.is_cancelled() {
                req.response
                    .send_error(EngineError::cancelled("GGUF queued request cancelled"));
                false
            } else {
                true
            }
        });
        if pending.iter().any(|pref| {
            pref.memory_guard
                .as_ref()
                .is_some_and(RequestGuard::is_cancelled)
                || pref.copies.iter().any(|copy| {
                    copy.memory_guard
                        .as_ref()
                        .is_some_and(RequestGuard::is_cancelled)
                })
        }) {
            let mut live_prefills = VecDeque::with_capacity(pending.len());
            for pref in pending.drain(..) {
                if let Some(pref) = prune_cancelled_prefill(pref, |seq_id| {
                    release_sequence_slot(&mut ctx, &mut available_ids, seq_id)
                }) {
                    live_prefills.push_back(pref);
                }
            }
            pending = live_prefills;
        }
        let mut index = 0;
        while index < active.len() {
            if active[index]
                ._memory_guard
                .as_ref()
                .is_some_and(RequestGuard::is_cancelled)
            {
                let mut seq = active.remove(index);
                release_sequence_slot(&mut ctx, &mut available_ids, seq.seq_id);
                drop(seq._memory_guard.take());
                seq.response
                    .send_error(EngineError::cancelled("GGUF active request cancelled"));
            } else {
                index += 1;
            }
        }
        // Priority-aware, not strict FIFO: pull the lowest-priority-value
        // (latency-critical first) waiting request, breaking ties toward the
        // earliest arrival so requests at the same level keep FIFO order.
        while !available_ids.is_empty() {
            let Some(idx) = highest_priority_index(waiting.iter().map(|r| r.priority)) else {
                break;
            };
            let req = waiting.remove(idx).expect("index came from waiting");
            let seq_id = available_ids.pop().unwrap();

            if req.tokens.len() as u32 > config.ctx_per_seq {
                req.response.send_error(EngineError::invalid_input(format!(
                    "prompt has {} tokens, exceeding ctx_per_seq={}",
                    req.tokens.len(),
                    config.ctx_per_seq
                )));
                available_ids.push(seq_id);
                continue;
            }
            if req.tokens.is_empty() {
                req.response
                    .send_error(EngineError::invalid_input("prompt has no tokens"));
                available_ids.push(seq_id);
                continue;
            }
            let memory_guard = match req.admission.acquire(seq_id as u32) {
                Ok(guard) => Some(guard),
                Err(error) => {
                    req.response.send_error(error);
                    available_ids.push(seq_id);
                    continue;
                }
            };
            if !samplers.set_for_sequence(&mut ctx, seq_id, req.min_tokens > 0) {
                drop(memory_guard);
                req.response
                    .send_error(EngineError::backend("failed to install sampler"));
                available_ids.push(seq_id);
                continue;
            }

            // Skip prompt tokens already absorbed by a cached recurrent-state
            // snapshot (the session's resume state, else the longest chunk
            // checkpoint). 0 when the cache is off, missed, or failed (a
            // failed restore clears the seq slot so a full prefill stays
            // correct).
            let next_token = match ssm_cache.as_mut() {
                Some(cache) => {
                    let restored = restore_ssm_state(
                        &mut ctx,
                        cache,
                        req.session_id.as_deref(),
                        &req.tokens,
                        seq_id,
                    );
                    if restored > 0 {
                        record_gguf_partial_reuse_metrics(&metrics, 1, restored as u64);
                    }
                    restored
                }
                None => 0,
            };

            pending.push_back(PendingPrefill {
                seq_id,
                tokens: req.tokens,
                next_token,
                max_tokens: req.max_tokens,
                min_tokens: req.min_tokens,
                session_id: req.session_id,
                memory_guard,
                response: req.response,
                copies: Vec::new(),
            });
        }
        update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);

        // ── 3. If completely idle, block for the next request ─────────────────
        if waiting.is_empty() && pending.is_empty() && active.is_empty() {
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            if let Some(pool) = shared_kv_pool.as_mut() {
                pool.on_idle();
            }
            match request_rx.recv() {
                Ok(req) => waiting.push_back(req),
                Err(_) => break 'main,
            }
            if !config.queue_delay.is_zero() {
                let deadline = Instant::now() + config.queue_delay;
                while waiting.len() < config.max_concurrent {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    match request_rx.recv_timeout(deadline.saturating_duration_since(now)) {
                        Ok(req) => waiting.push_back(req),
                        Err(std_mpsc::RecvTimeoutError::Timeout) => break,
                        Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            }
            update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
            continue;
        }

        // ── 4. Build batch: multiple prefills (if any) + all active decode tokens ───
        // Reserve `active.len()` slots for decode tokens so prefills don't crowd them out.
        let batch_build_timing =
            GgufTimingGuard::new(&GGUF_TIMING_BATCH_BUILD_CALLS, &GGUF_TIMING_BATCH_BUILD_US);
        batch.clear();
        let prefill_budget = batch_cap.saturating_sub(active.len());
        let mut completed_prefills: Vec<(PendingPrefill, i32)> = Vec::new();
        let mut partial_prefills: Vec<PendingPrefill> = Vec::new();

        while !pending.is_empty() {
            let prefill_slots_used = batch.n_tokens().max(0) as usize;
            if prefill_slots_used >= prefill_budget {
                break;
            }

            let slots_remaining = prefill_budget - prefill_slots_used;
            let mut pref = pending.pop_front().unwrap();
            if config.exact_prompt_kv_reuse {
                coalesce_exact_prompt_copies(&mut pref, &mut pending);
            }

            let remaining_prompt = pref.tokens.len().saturating_sub(pref.next_token);
            let chunk_len = remaining_prompt
                .min(config.prefill_chunk_size)
                .min(slots_remaining);

            if chunk_len == 0 {
                pending.push_front(pref);
                break;
            }

            let start = pref.next_token;
            let end = start + chunk_len;
            let mut last_prompt_batch_pos = None;
            let mut add_ok = true;
            for idx in start..end {
                let is_last_prompt_token = idx + 1 == pref.tokens.len();
                let batch_pos = batch.n_tokens();
                if batch
                    .add(
                        pref.tokens[idx],
                        idx as i32,
                        &[pref.seq_id],
                        is_last_prompt_token,
                    )
                    .is_err()
                {
                    add_ok = false;
                    break;
                }
                if is_last_prompt_token {
                    last_prompt_batch_pos = Some(batch_pos);
                }
            }

            if add_ok {
                pref.next_token = end;
                if pref.next_token == pref.tokens.len() {
                    if let Some(last_pos) = last_prompt_batch_pos {
                        completed_prefills.push((pref, last_pos));
                    } else {
                        fail_pending_prefill(
                            &mut ctx,
                            &mut available_ids,
                            pref,
                            "empty prefill batch",
                        );
                    }
                } else {
                    partial_prefills.push(pref);
                }
            } else {
                fail_pending_prefill(
                    &mut ctx,
                    &mut available_ids,
                    pref,
                    "batch capacity exceeded",
                );
            }
        }

        let mut decode_batch_positions: Vec<i32> = Vec::with_capacity(active.len());
        for seq in &active {
            let pos = batch.n_tokens();
            if batch
                .add(seq.last_token, seq.pos, &[seq.seq_id], true)
                .is_ok()
            {
                decode_batch_positions.push(pos);
            } else {
                decode_batch_positions.push(-1); // skipped this step
            }
        }
        drop(batch_build_timing);

        if batch.n_tokens() == 0 {
            update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
            continue;
        }
        update_gguf_metrics(
            &metrics,
            config,
            &waiting,
            &pending,
            &active,
            batch.n_tokens().max(0) as usize,
        );

        // ── 5. Execute one forward pass for all sequences in the batch ────────
        let decode_timing = GgufTimingGuard::new(&GGUF_TIMING_DECODE_CALLS, &GGUF_TIMING_DECODE_US);
        let decode_result = ctx.decode(&mut batch);
        drop(decode_timing);
        if let Err(e) = decode_result {
            log::error!("[gguf] decode error: {e}");
            for mut seq in active.drain(..) {
                release_sequence_slot(&mut ctx, &mut available_ids, seq.seq_id);
                drop(seq._memory_guard.take());
                seq.response
                    .send_error(EngineError::backend("decode failed"));
            }
            for pref in partial_prefills.drain(..) {
                fail_pending_prefill(&mut ctx, &mut available_ids, pref, "decode failed");
            }
            for (pref, _) in completed_prefills.drain(..) {
                fail_pending_prefill(&mut ctx, &mut available_ids, pref, "decode failed");
            }
            update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
            continue;
        }
        record_gguf_decode_work_metrics(&metrics, 1, batch.n_tokens().max(0) as u64);

        for pref in partial_prefills.drain(..) {
            // Prefill pauses exactly on chunk boundaries, which is where
            // recurrent-state checkpoints live; the state now covers
            // tokens[..next_token].
            if let Some(cache) = ssm_cache.as_mut() {
                maybe_snapshot_ssm_state(&ctx, cache, &pref.tokens, pref.next_token, pref.seq_id);
            }
            pending.push_back(pref);
        }
        // Completed prefills whose prompt length lands exactly on a chunk
        // boundary produce that boundary's checkpoint here (the partial loop
        // never sees them). Session requests additionally save the post-prompt
        // state as a session resume point: unlike the post-retirement snapshot
        // it survives reply-seam retokenization drift, because the next turn's
        // prompt begins with this prompt's text verbatim.
        if let Some(cache) = ssm_cache.as_mut() {
            for (pref, _) in completed_prefills.iter() {
                maybe_snapshot_ssm_state(&ctx, cache, &pref.tokens, pref.next_token, pref.seq_id);
                if let Some(sid) = pref.session_id.as_deref() {
                    snapshot_ssm_session_state(&ctx, cache, sid, &pref.tokens, pref.seq_id);
                }
            }
        }

        // ── 5b. Promote newly computed prefix KV blocks to cache ──────────────
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        if let Some(pool) = shared_kv_pool.as_mut() {
            pool.promote_if_pending();
        }

        // ── 6. Sample each newly prefilled sequence and move it to active ──────
        for (pref, last_pos) in completed_prefills.drain(..) {
            let Some(mut pref) = prune_cancelled_prefill(pref, |seq_id| {
                release_sequence_slot(&mut ctx, &mut available_ids, seq_id)
            }) else {
                continue;
            };
            if pref.next_token == 0 {
                pending.push_back(pref);
                continue;
            }
            // EOS is skipped during greedy sampling when min_tokens > 0, so first_tok is
            // guaranteed to be a real content token whenever min_tokens is nonzero.
            let first_tok = samplers.sample_token(&ctx, last_pos);
            let prompt_len = pref.tokens.len() as i32;

            let emits_first_piece =
                pref.max_tokens > 0 && !(end_tokens.contains(first_tok) && pref.min_tokens <= 0);
            let copy_emits_first_piece = pref.copies.iter().any(|copy| {
                copy.max_tokens > 0 && !(end_tokens.contains(first_tok) && copy.min_tokens <= 0)
            });

            let first_piece = if emits_first_piece || copy_emits_first_piece {
                match token_piece_bytes(&model, first_tok) {
                    Ok(piece) => Some(piece),
                    Err(e) => {
                        release_sequence_slot(&mut ctx, &mut available_ids, pref.seq_id);
                        drop(pref.memory_guard.take());
                        pref.response.send_error(e);
                        for copy in pref.copies.drain(..) {
                            release_sequence_slot(&mut ctx, &mut available_ids, copy.seq_id);
                            drop(copy.memory_guard);
                            copy.response
                                .send_error(EngineError::backend("token decode failed"));
                        }
                        continue;
                    }
                }
            } else {
                None
            };

            let mut ready_copies = Vec::with_capacity(pref.copies.len());
            for copy in pref.copies.drain(..) {
                if sequence_needs_kv_after_first(
                    copy.max_tokens,
                    copy.min_tokens,
                    first_tok,
                    &end_tokens,
                ) {
                    if let Err(e) = ctx.copy_kv_cache_seq(
                        pref.seq_id,
                        copy.seq_id,
                        Some(0),
                        Some(prompt_len as u32),
                    ) {
                        log::warn!(
                            "[gguf] exact prompt KV copy failed from seq={} to seq={}: {e}",
                            pref.seq_id,
                            copy.seq_id
                        );
                        release_sequence_slot(&mut ctx, &mut available_ids, copy.seq_id);
                        drop(copy.memory_guard);
                        copy.response
                            .send_error(EngineError::backend("KV cache copy failed"));
                        continue;
                    }
                }
                ready_copies.push(copy);
            }

            let suppress_eos_sampler = pref.min_tokens > 1;
            if !suppress_eos_sampler && !samplers.set_for_sequence(&mut ctx, pref.seq_id, false) {
                release_sequence_slot(&mut ctx, &mut available_ids, pref.seq_id);
                drop(pref.memory_guard.take());
                pref.response
                    .send_error(EngineError::backend("failed to install sampler"));
                for copy in ready_copies {
                    release_sequence_slot(&mut ctx, &mut available_ids, copy.seq_id);
                    drop(copy.memory_guard);
                    copy.response
                        .send_error(EngineError::backend("failed to install leader sampler"));
                }
                continue;
            }

            // Absorbed-token tracking for SSM session resume snapshots: the
            // leader takes the prompt Vec, copies (identical prompt) clone it.
            let absorbed_for_copies: Vec<LlamaToken> =
                if ssm_cache.is_some() && !ready_copies.is_empty() {
                    pref.tokens.clone()
                } else {
                    Vec::new()
                };
            let leader_absorbed = if ssm_cache.is_some() {
                std::mem::take(&mut pref.tokens)
            } else {
                Vec::new()
            };

            finish_or_activate_prefilled_sequence(
                &metrics,
                &mut ctx,
                &mut available_ids,
                &mut active,
                pref.seq_id,
                prompt_len,
                pref.max_tokens,
                pref.min_tokens,
                pref.response,
                &end_tokens,
                first_tok,
                first_piece.as_deref(),
                suppress_eos_sampler,
                pref.session_id.take(),
                leader_absorbed,
                pref.memory_guard.take(),
            );

            for copy in ready_copies {
                let copy_suppress_eos_sampler = copy.min_tokens > 1;
                if !copy_suppress_eos_sampler
                    && !samplers.set_for_sequence(&mut ctx, copy.seq_id, false)
                {
                    release_sequence_slot(&mut ctx, &mut available_ids, copy.seq_id);
                    drop(copy.memory_guard);
                    copy.response
                        .send_error(EngineError::backend("failed to install sampler"));
                    continue;
                }

                finish_or_activate_prefilled_sequence(
                    &metrics,
                    &mut ctx,
                    &mut available_ids,
                    &mut active,
                    copy.seq_id,
                    prompt_len,
                    copy.max_tokens,
                    copy.min_tokens,
                    copy.response,
                    &end_tokens,
                    first_tok,
                    first_piece.as_deref(),
                    copy_suppress_eos_sampler,
                    copy.session_id,
                    absorbed_for_copies.clone(),
                    copy.memory_guard,
                );
            }
        }

        // ── 7. Sample each active sequence and advance or retire it ──────────
        let mut to_retire: Vec<usize> = Vec::new();
        for (i, (seq, &batch_pos)) in active
            .iter_mut()
            .zip(decode_batch_positions.iter())
            .enumerate()
        {
            if seq
                ._memory_guard
                .as_ref()
                .is_some_and(RequestGuard::is_cancelled)
            {
                seq.error = Some(EngineError::cancelled(
                    "GGUF request cancelled during decode",
                ));
                to_retire.push(i);
                continue;
            }
            if batch_pos < 0 {
                continue; // this sequence was not in the batch this step
            }

            // This step's decode absorbed the token fed back at batch-build
            // time into the recurrent state. Non-empty only while the SSM
            // state cache tracks this sequence (it starts as the prompt).
            if !seq.absorbed.is_empty() {
                seq.absorbed.push(seq.last_token);
            }

            // The active sampler chain suppresses EOS until min_tokens is reached.
            let next_tok = samplers.sample_token(&ctx, batch_pos);
            seq.pos += 1;

            let eos_and_ready = end_tokens.contains(next_tok) && seq.n_generated >= seq.min_tokens;
            let next_generated = seq.n_generated + 1;
            let max_reached = next_generated >= seq.max_tokens;
            // A chat stop-marker may only retire the sequence once the
            // min_tokens floor is met — mirrors the EOS gate above.
            let may_stop = seq.n_generated >= seq.min_tokens;

            if eos_and_ready || max_reached {
                if eos_and_ready {
                    to_retire.push(i);
                } else {
                    let piece = match token_piece_bytes(&model, next_tok) {
                        Ok(piece) => piece,
                        Err(e) => {
                            seq.error = Some(e);
                            to_retire.push(i);
                            continue;
                        }
                    };
                    match seq.stop_filter.push_piece(
                        &seq.response,
                        &mut seq.output,
                        piece,
                        may_stop,
                    ) {
                        GgufEmitResult::Continue | GgufEmitResult::Stopped => {
                            seq.last_token = next_tok;
                            seq.n_generated = next_generated;
                        }
                        GgufEmitResult::Disconnected => {}
                    }
                    to_retire.push(i);
                }
            } else {
                let piece = match token_piece_bytes(&model, next_tok) {
                    Ok(piece) => piece,
                    Err(e) => {
                        seq.error = Some(e);
                        to_retire.push(i);
                        continue;
                    }
                };
                match seq
                    .stop_filter
                    .push_piece(&seq.response, &mut seq.output, piece, may_stop)
                {
                    GgufEmitResult::Disconnected => {
                        to_retire.push(i);
                    }
                    GgufEmitResult::Stopped => {
                        seq.last_token = next_tok;
                        seq.n_generated = next_generated;
                        to_retire.push(i);
                    }
                    GgufEmitResult::Continue => {
                        seq.last_token = next_tok;
                        seq.n_generated = next_generated;
                        if seq.suppress_eos_sampler && next_generated >= seq.min_tokens {
                            if samplers.set_for_sequence(&mut ctx, seq.seq_id, false) {
                                seq.suppress_eos_sampler = false;
                            } else {
                                seq.error = Some(EngineError::backend("failed to install sampler"));
                                to_retire.push(i);
                            }
                        }
                    }
                }
            }
        }

        for &i in to_retire.iter().rev() {
            let mut done = active.remove(i);
            // Save the retiring state as the session's resume point before the
            // slot release clears it. Error retirements are excluded — their
            // state may not match the absorbed-token record.
            if let (Some(cache), Some(sid), true) = (
                ssm_cache.as_mut(),
                done.session_id.as_deref(),
                done.error.is_none(),
            ) {
                snapshot_ssm_session_state(&ctx, cache, sid, &done.absorbed, done.seq_id);
            }
            release_sequence_slot(&mut ctx, &mut available_ids, done.seq_id);
            drop(done._memory_guard.take());
            if let Some(error) = done.error {
                done.response.send_error(error);
            } else {
                let mut done = done;
                if !done.stop_filter.flush(&done.response, &mut done.output) {
                    continue;
                }
                record_gguf_token_metrics(
                    &metrics,
                    done.prompt_tokens,
                    done.n_generated.max(0) as usize,
                );
                done.response.finish(done.output);
            }
        }
        update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
        gguf_timing_maybe_log(false);
    }

    gguf_timing_maybe_log(true);
    log::info!("[gguf] Scheduler thread exiting");
}

// ─── Engine impl ──────────────────────────────────────────────────────────────

#[cfg(feature = "gguf")]
#[async_trait]
impl Engine for GgufBackend {
    fn kv_capabilities(&self) -> KvBackendCapabilities {
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        {
            self.kv_capabilities.clone()
        }
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        KvBackendCapabilities::unmanaged()
    }

    fn kv_topology(&self) -> Option<KvTopology> {
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        {
            self.kv_topology.clone()
        }
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        None
    }

    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        let weights = std::fs::metadata(model_path)
            .map_err(|error| EngineError::backend(format!("stat GGUF model: {error}")))?
            .len() as usize;
        let scratch = planned_gguf_scratch_bytes(model_path, weights);
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        let runtime_kv = self.runtime_owned_kv_configured()
            && !gguf_env_is_truthy("KAPSL_GGUF_DISABLE_SHARED_KV");
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        let runtime_kv = false;
        // A runtime-owned shared pool materializes KV blocks on demand and the
        // request lease accounts for them while the request is alive. Native
        // llama.cpp KV is fixed context backing and must still be admitted at
        // model load.
        let kv_bytes = if runtime_kv {
            0
        } else {
            planned_gguf_kv_bytes(model_path)?
        };
        let placement = self.planned_placement(model_path, weights, kv_bytes, scratch)?;
        let kv_id = gguf_kv_allocation_id(model_path, self.instance_id);
        let mut allocations = allocations_from_placement(
            &placement,
            &gguf_allocation_id(model_path, self.device_id),
            &kv_id,
            &gguf_scratch_allocation_id(model_path, self.instance_id),
        );
        if runtime_kv {
            // The runtime pool owns KV: an explicit zero-byte row keeps the plan
            // and the later report on the same id.
            allocations.retain(|allocation| allocation.class != MemoryAllocationClass::KvCache);
            allocations.push(MemoryAllocation {
                allocation_id: kv_id,
                domain: MemoryDomain::Cuda {
                    device_id: self.device_id,
                },
                class: MemoryAllocationClass::KvCache,
                source: MemoryAllocationSource::RuntimeManaged,
                bytes: 0,
            });
        }
        Ok(MemoryReport { allocations })
    }

    fn planned_external_device_memory(
        &self,
        model_path: &Path,
    ) -> Result<ExternalDeviceMemoryReport, EngineError> {
        let weights = std::fs::metadata(model_path)
            .map_err(|e| EngineError::backend(format!("stat GGUF model: {e}")))?
            .len() as usize;
        let scratch = planned_gguf_scratch_bytes(model_path, weights);
        let placement = self.planned_placement(model_path, weights, 0, scratch)?;
        // The device pool's legacy view: CUDA devices only, weights and scratch.
        let allocations = allocations_from_placement(
            &placement,
            &gguf_allocation_id(model_path, self.device_id),
            &gguf_kv_allocation_id(model_path, self.instance_id),
            &gguf_scratch_allocation_id(model_path, self.instance_id),
        )
        .into_iter()
        .filter_map(|allocation| match allocation.domain {
            MemoryDomain::Cuda { device_id } => Some(ExternalDeviceMemory {
                allocation_id: allocation.allocation_id,
                device_id,
                bytes: allocation.bytes,
            }),
            _ => None,
        })
        .collect();
        Ok(ExternalDeviceMemoryReport { allocations })
    }

    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        let weights = shared_gguf_weights(model_path, self.device_id).await?;

        let config = GgufServingConfig::from_model(&weights.model, weights.n_ctx_train);
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        let shared_kv_pool = if let Some(reason) = gguf_shared_kv_disable_reason(&weights.model) {
            if self.external_kv_factory.is_some() {
                return Err(EngineError::backend(format!(
                    "runtime-owned shared KV is required, but model geometry is unsupported: {reason}"
                )));
            }
            // Architecture/geometry the uniform shared-KV pool cannot represent
            // (or an explicit operator override): skip the pool and let
            // llama.cpp build its native KV cache for this model.
            log::info!(
                "[gguf] kv_path=native shared-KV disabled for {} ({reason}); using llama.cpp native KV path",
                model_path.display()
            );
            self.kv_path.store(
                GgufKvPath::Native.as_u8(),
                std::sync::atomic::Ordering::Relaxed,
            );
            self.kv_capabilities = KvBackendCapabilities::unmanaged();
            self.kv_topology = None;
            self.external_kv_usage = None;
            None
        } else {
            let n_layers = weights.model.n_layer().max(1) as usize;
            let n_head_kv = weights.model.n_head_kv().max(1) as usize;
            let head_dim_k = weights.model.n_embd_head_k().max(1) as usize;
            let head_dim_v = weights.model.n_embd_head_v().max(1) as usize;
            if head_dim_k != head_dim_v {
                return Err(EngineError::backend(format!(
                    "shared KV pool requires equal K/V head dims, got K={head_dim_k} V={head_dim_v}"
                )));
            }
            let head_dim = head_dim_k;
            let block_size = 16usize;
            let external_factory = self.external_kv_factory.clone();
            if external_factory.is_some() && weights.model.n_swa() > 0 {
                return Err(EngineError::backend(
                    "runtime-owned shared KV ABI v1 does not expose per-layer sliding-window geometry"
                        .to_string(),
                ));
            }
            let model_fingerprint = {
                use std::collections::hash_map::DefaultHasher;
                use std::hash::{Hash, Hasher};
                let mut h = DefaultHasher::new();
                weights.allocation_id.hash(&mut h);
                n_layers.hash(&mut h);
                n_head_kv.hash(&mut h);
                head_dim.hash(&mut h);
                head_dim_v.hash(&mut h);
                h.finish()
            };
            self.shared_kv_block_size = block_size;
            if let Some(factory) = external_factory {
                let effective_device_id = self.device_id;
                let requested_blocks = gguf_external_kv_block_count(n_layers, config, block_size);
                let max_blocks_per_sequence =
                    (config.ctx_per_seq as usize).div_ceil(block_size).max(1);
                let geometry = GgufExternalKvPoolGeometry {
                    device_id: effective_device_id,
                    requested_blocks,
                    block_size_tokens: block_size,
                    num_layers: n_layers,
                    num_kv_heads: n_head_kv,
                    key_head_dim: head_dim_k,
                    value_head_dim: head_dim_v,
                    max_sequences: config.max_concurrent.max(1),
                    max_blocks_per_sequence,
                    model_fingerprint,
                };
                let pool = factory(geometry).map_err(|error| {
                    EngineError::backend(format!("attach runtime-owned shared KV: {error}"))
                })?;
                self.external_kv_usage = Some(Arc::clone(&pool.usage_bytes));
                self.kv_path.store(
                    GgufKvPath::SharedKv.as_u8(),
                    std::sync::atomic::Ordering::Relaxed,
                );
                let capabilities = KvBackendCapabilities::in_process_shared_pool();
                capabilities
                    .validate()
                    .map_err(|error| EngineError::backend(error.to_string()))?;
                self.kv_topology = Some(pool.topology.clone());
                self.kv_capabilities = capabilities;
                log::info!(
                    "[gguf] kv_path=shared-kv Kapsl C-ABI runtime-owned KV pool active on device {effective_device_id}"
                );
                Some(GgufActiveKvPool::External(pool))
            } else {
                #[cfg(feature = "gguf-cuda-shared-kv")]
                {
                    // Windowed KV for SWA layers (Phase 2): ring-capped per-layer
                    // allocation, opt-in via KAPSL_GGUF_SWA_WINDOWED_KV. None keeps
                    // the uniform full allocation.
                    let windowed = gguf_windowed_kv_config(&weights.model, config, block_size);
                    // Auto-select the least-loaded registered device when
                    // KAPSL_GGUF_AUTO_DEVICE=1.
                    let effective_device_id = if self.device_pool.is_some() {
                        self.device_id
                    } else {
                        gguf_select_device(self.device_id, n_head_kv, head_dim)
                    };
                    if effective_device_id != self.device_id {
                        log::info!(
                        "[gguf] auto-device: selected device {} over {} (more free {n_head_kv}h×{head_dim}d blocks)",
                        effective_device_id, self.device_id,
                    );
                    }
                    let requested_blocks =
                        gguf_shared_kv_block_count(n_layers, config, block_size, windowed.as_ref());
                    let handle = {
                        let mut slot = self.pool_slot.lock().unwrap();
                        if let Some((device_pool, owner)) = self.device_pool.as_ref() {
                            let bytes_per_block = 2usize
                                .saturating_mul(n_head_kv)
                                .saturating_mul(block_size)
                                .saturating_mul(head_dim)
                                .saturating_mul(std::mem::size_of::<half::f16>());
                            let pool = Arc::new(
                                GpuBlockPool::from_device_pool(
                                    Arc::clone(device_pool),
                                    *owner,
                                    requested_blocks,
                                    block_size,
                                    n_head_kv,
                                    head_dim,
                                )
                                .map_err(|e| {
                                    EngineError::backend(format!("shared KV view: {e}"))
                                })?,
                            );
                            if pool.total_blocks() < n_layers {
                                return Err(EngineError::backend(format!(
                            "shared KV pool has {} blocks, but at least {n_layers} are required to hold one logical token across all layers",
                            pool.total_blocks(),
                        )));
                            }
                            if pool.total_blocks() < requested_blocks {
                                let blocks_per_full_sequence = requested_blocks
                                    .div_ceil(config.max_concurrent.max(1))
                                    .max(n_layers);
                                log::info!(
                            "[gguf] elastic shared-KV view: physical_cap={} blocks ({} MiB), configured_ceiling={} blocks for {}x{} tokens; full-context equivalents={} and request admission controls live usage",
                            pool.total_blocks(),
                            pool.total_blocks().saturating_mul(bytes_per_block) / (1024 * 1024),
                            requested_blocks,
                            config.max_concurrent,
                            config.ctx_per_seq,
                            pool.total_blocks() / blocks_per_full_sequence,
                        );
                            }
                            let handle = GpuPoolHandle::private(pool);
                            *slot = Some(handle.clone());
                            handle
                        } else if let Some(handle) = slot.as_ref() {
                            if handle.pool.is_compatible(n_head_kv, head_dim) {
                                handle.clone()
                            } else {
                                log::warn!(
                            "[gguf] Shared KV pool geometry mismatch ({}h x {}d vs {}h x {}d); creating private pool",
                            handle.pool.num_kv_heads(),
                            handle.pool.head_dim(),
                            n_head_kv,
                            head_dim
                        );
                                let device = CudaContext::new(
                                    crate::cuda_ordinal::to_cuda_ordinal(effective_device_id)
                                        .map_err(|e| EngineError::backend(e.to_string()))?,
                                )
                                .map_err(|e| EngineError::backend(format!("CUDA: {e}")))?
                                .default_stream();
                                let pool = Arc::new(
                                    GpuBlockPool::new(
                                        device,
                                        requested_blocks,
                                        block_size,
                                        n_head_kv,
                                        head_dim,
                                    )
                                    .map_err(|e| {
                                        EngineError::backend(format!("shared KV pool: {e}"))
                                    })?,
                                );
                                let handle = GpuPoolHandle::private(pool);
                                *slot = Some(handle.clone());
                                handle
                            }
                        } else {
                            let device = CudaContext::new(
                                crate::cuda_ordinal::to_cuda_ordinal(effective_device_id)
                                    .map_err(|e| EngineError::backend(e.to_string()))?,
                            )
                            .map_err(|e| EngineError::backend(format!("CUDA: {e}")))?
                            .default_stream();
                            let pool = Arc::new(
                                GpuBlockPool::new(
                                    device,
                                    requested_blocks,
                                    block_size,
                                    n_head_kv,
                                    head_dim,
                                )
                                .map_err(|e| {
                                    EngineError::backend(format!("shared KV pool: {e}"))
                                })?,
                            );
                            let handle = GpuPoolHandle::private(pool);
                            *slot = Some(handle.clone());
                            handle
                        }
                    };
                    {
                        // Prefix entries hold live GPU blocks and are keyed only by
                        // model/token hashes. Until an authenticated security domain is
                        // propagated into that key, cross-session reuse is disabled by
                        // default. Trusted single-tenant deployments can opt in.
                        let prefix_cache = if gguf_allow_cross_session_prefix_cache() {
                            let pool_blocks = handle.pool.total_blocks();
                            let env_cap = std::env::var("KAPSL_GGUF_PREFIX_CACHE_BLOCKS")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .filter(|&v| v > 0);
                            let capacity =
                                env_cap.unwrap_or_else(|| (pool_blocks / n_layers / 4).max(1));
                            log::warn!(
                        "[gguf] Cross-session prefix KV reuse explicitly enabled: capacity={} logical positions; use only within one trusted security domain",
                        capacity
                    );
                            Some(Arc::new(Mutex::new(PrefixBlockCache::new(capacity))))
                        } else {
                            if std::env::var_os("KAPSL_GGUF_PREFIX_CACHE_BLOCKS").is_some() {
                                log::warn!(
                            "[gguf] KAPSL_GGUF_PREFIX_CACHE_BLOCKS ignored because cross-session prefix reuse is disabled; set KAPSL_GGUF_ALLOW_CROSS_SESSION_PREFIX_CACHE=1 only for a trusted single-tenant deployment"
                        );
                            }
                            log::info!(
                            "[gguf] Cross-session prefix KV reuse disabled for session isolation"
                        );
                            None
                        };
                        self.kv_path.store(
                            GgufKvPath::SharedKv.as_u8(),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        log::info!(
                    "[gguf] kv_path=shared-kv Kapsl paged external KV pool active on device {effective_device_id}"
                );
                        let pool = GgufSharedKvPool::new(
                            handle,
                            self.metrics.clone(),
                            effective_device_id,
                            crate::cuda_ordinal::to_cuda_ordinal(effective_device_id)
                                .map_err(|e| EngineError::backend(e.to_string()))?,
                            n_layers,
                            config.ctx_per_seq as usize,
                            config.max_concurrent,
                            prefix_cache,
                            model_fingerprint,
                            windowed,
                        );
                        let mut capabilities = KvBackendCapabilities::in_process_shared_pool()
                            .with_feature(KvFeature::Eviction)
                            .with_feature(KvFeature::Restore);
                        if pool.state.prefix_cache.is_some() {
                            capabilities = capabilities.with_feature(KvFeature::PrefixLookup);
                        }
                        if pool.topology.cache_groups.len() > 1 {
                            capabilities =
                                capabilities.with_feature(KvFeature::MultipleCacheGroups);
                        }
                        debug_assert!(capabilities.validate().is_ok());
                        self.kv_capabilities = capabilities;
                        self.kv_topology = Some(pool.topology.clone());
                        Some(GgufActiveKvPool::Runtime(pool))
                    }
                }
                #[cfg(not(feature = "gguf-cuda-shared-kv"))]
                {
                    return Err(EngineError::backend(
                        "runtime-owned shared KV factory is missing".to_string(),
                    ));
                }
            }
        };
        if let Ok(mut snapshot) = self.metrics.lock() {
            snapshot.kv_cache_blocks_total = config.total_ctx();
            snapshot.kv_cache_blocks_free = config.total_ctx();
            snapshot.kv_cache_bytes_capacity =
                config.total_ctx().saturating_mul(config.kv_bytes_per_cell);
            snapshot.kv_cache_bytes_used = 0;
            snapshot.refresh_timestamp();
        }

        let (tx, rx) = std_mpsc::channel::<GgufRequest>();
        let model_clone = Arc::clone(&weights.model);
        let backend_clone = Arc::clone(&weights.backend);
        let metrics = Arc::clone(&self.metrics);
        let compute_memory: ComputeMemorySlot = Arc::new(Mutex::new(ContextMemory::default()));
        let compute_memory_clone = Arc::clone(&compute_memory);
        let (ready_tx, ready_rx) = std_mpsc::sync_channel(1);
        let scheduler_thread = std::thread::spawn(move || {
            run_scheduler(
                model_clone,
                backend_clone,
                rx,
                config,
                metrics,
                ready_tx,
                compute_memory_clone,
                #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
                shared_kv_pool,
            );
        });

        match ready_rx.recv_timeout(Duration::from_secs(300)) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                let _ = scheduler_thread.join();
                #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
                {
                    self.kv_path.store(
                        GgufKvPath::Unloaded.as_u8(),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    self.kv_capabilities = KvBackendCapabilities::unmanaged();
                    self.kv_topology = None;
                    self.external_kv_usage = None;
                }
                return Err(EngineError::backend(error));
            }
            Err(error) => {
                #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
                {
                    self.kv_path.store(
                        GgufKvPath::Unloaded.as_u8(),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    self.kv_capabilities = KvBackendCapabilities::unmanaged();
                    self.kv_topology = None;
                    self.external_kv_usage = None;
                }
                return Err(EngineError::backend(format!(
                    "GGUF scheduler did not become ready: {error}"
                )));
            }
        }

        log::info!(
            "[gguf] Scheduler started: max_concurrent={}, ctx_per_seq={}",
            config.max_concurrent,
            config.ctx_per_seq
        );

        self.inner = Some(GgufInner {
            weights,
            compute_memory,
            scratch_allocation_id: gguf_scratch_allocation_id(model_path, self.instance_id),
            kv_allocation_id: gguf_kv_allocation_id(model_path, self.instance_id),
            request_tx: tx,
            scheduler_thread: Some(scheduler_thread),
            max_concurrent: config.max_concurrent,
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            ctx_per_seq: config.ctx_per_seq as usize,
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            kv_bytes_per_cell: config.kv_bytes_per_cell,
        });
        Ok(())
    }

    fn actual_external_device_memory(&self) -> ExternalDeviceMemoryReport {
        // The device pool's legacy view: CUDA devices only, weights and compute.
        let Some(inner) = self.inner.as_ref() else {
            return ExternalDeviceMemoryReport::default();
        };
        let report = self.actual_placement();
        ExternalDeviceMemoryReport {
            allocations: allocations_from_placement(
                &report,
                &inner.weights.allocation_id,
                &inner.kv_allocation_id,
                &inner.scratch_allocation_id,
            )
            .into_iter()
            .filter(|allocation| allocation.class != MemoryAllocationClass::KvCache)
            .filter_map(|allocation| match allocation.domain {
                MemoryDomain::Cuda { device_id } => Some(ExternalDeviceMemory {
                    allocation_id: allocation.allocation_id,
                    device_id,
                    bytes: allocation.bytes,
                }),
                _ => None,
            })
            .collect(),
        }
    }

    fn actual_memory(&self) -> MemoryReport {
        let Some(inner) = self.inner.as_ref() else {
            return MemoryReport::default();
        };
        let placement = self.actual_placement();
        let metrics = self.metrics_snapshot();
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        let runtime_kv =
            self.kv_path.load(std::sync::atomic::Ordering::Acquire) == GgufKvPath::SharedKv.as_u8();
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        let runtime_kv = false;
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        let runtime_kv_bytes = self
            .runtime_kv_usage_bytes()
            .unwrap_or(metrics.kv_cache_bytes_used);
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        let runtime_kv_bytes = metrics.kv_cache_bytes_used;

        // The native KV rows must carry the same id as the planned ones, so the
        // engine reconciles the plan to them instead of charging both, and so
        // replicas of one model are each charged for their own cache. A
        // runtime-owned pool row is a label only (added below).
        let mut report = MemoryReport {
            allocations: allocations_from_placement(
                &PlacementReport {
                    rows: placement
                        .rows
                        .iter()
                        .filter(|row| !(runtime_kv && row.class == MemoryAllocationClass::KvCache))
                        .cloned()
                        .collect(),
                    warnings: Vec::new(),
                },
                &inner.weights.allocation_id,
                &inner.kv_allocation_id,
                &inner.scratch_allocation_id,
            ),
        };

        if runtime_kv {
            report.push(MemoryAllocation {
                allocation_id: "gguf:active-kv".to_string(),
                domain: MemoryDomain::Cuda {
                    device_id: self.device_id,
                },
                class: MemoryAllocationClass::KvCache,
                source: MemoryAllocationSource::RuntimeManaged,
                // The runtime shared pool allocates blocks elastically, so report
                // its exact owner usage and let the load lease reconcile to zero.
                bytes: runtime_kv_bytes,
            });
        } else if !placement
            .rows
            .iter()
            .any(|row| row.class == MemoryAllocationClass::KvCache)
        {
            // llama.cpp reported no KV bytes (accessor not ready): fall back to the
            // backend's own capacity figure, in the domain of the first row or
            // the host, never in a CUDA domain by default.
            let domain = placement
                .rows
                .first()
                .map(|row| row.domain.clone())
                .unwrap_or(MemoryDomain::Host);
            report.push(MemoryAllocation {
                allocation_id: inner.kv_allocation_id.clone(),
                domain,
                class: MemoryAllocationClass::KvCache,
                source: MemoryAllocationSource::BackendManaged,
                bytes: metrics.kv_cache_bytes_capacity,
            });
        }
        report
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        {
            if self.kv_path.load(std::sync::atomic::Ordering::Acquire)
                != GgufKvPath::SharedKv.as_u8()
            {
                return MemoryReport::default();
            }
            let Some(inner) = self.inner.as_ref() else {
                return MemoryReport::default();
            };
            // Use the actual tokenizer because a chat template can add tokens
            // that are absent from the request bytes. If estimation fails, use
            // a full per-sequence context so admission remains conservative.
            let prompt_tokens = Self::extract_prompt(request)
                .and_then(|prompt| gguf_prepare_prompt(&inner.weights.model, prompt))
                .and_then(|prompt| {
                    inner
                        .weights
                        .model
                        .str_to_token(&prompt, AddBos::Always)
                        .map(|tokens| tokens.len())
                        .map_err(|error| {
                            EngineError::backend(format!("tokenization failed: {error}"))
                        })
                })
                .unwrap_or(inner.ctx_per_seq);
            let bytes = planned_gguf_request_kv_bytes(
                prompt_tokens,
                request
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.max_new_tokens)
                    .unwrap_or(512) as usize,
                inner.ctx_per_seq,
                self.shared_kv_block_size,
                inner.kv_bytes_per_cell,
            );
            MemoryReport {
                allocations: vec![MemoryAllocation {
                    allocation_id: "gguf:request-kv".to_string(),
                    domain: MemoryDomain::Cuda {
                        device_id: self.device_id,
                    },
                    class: MemoryAllocationClass::KvCache,
                    source: MemoryAllocationSource::RuntimeManaged,
                    bytes,
                }],
            }
        }

        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        {
            let _ = request;
            MemoryReport::default()
        }
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.infer_with_optional_memory_admission(request, None, None)
    }

    fn infer_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.infer_with_optional_memory_admission(request, Some(admission), None)
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        self.infer_stream_with_optional_memory_admission(request, None, None)
    }

    fn infer_stream_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> EngineStream {
        self.infer_stream_with_optional_memory_admission(request, Some(admission), None)
    }

    fn unload(&mut self) {
        if let Some(inner) = self.inner.take() {
            let GgufInner {
                weights,
                request_tx,
                mut scheduler_thread,
                ..
            } = inner;
            drop(request_tx);
            if let Some(thread) = scheduler_thread.take() {
                if thread.join().is_err() {
                    log::warn!("[gguf] Scheduler thread panicked during unload");
                }
            }
            drop(weights);
        }
        if let Ok(mut metrics) = self.metrics.lock() {
            *metrics = EngineMetrics::new();
        }
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        {
            self.kv_path.store(
                GgufKvPath::Unloaded.as_u8(),
                std::sync::atomic::Ordering::Relaxed,
            );
            self.kv_capabilities = KvBackendCapabilities::unmanaged();
            self.kv_topology = None;
            self.external_kv_usage = None;
        }
        log::info!("[gguf] Backend unloaded");
    }

    fn metrics(&self) -> EngineMetrics {
        self.metrics_snapshot()
    }

    /// The GGUF backend runs its own continuous batcher (`run_scheduler`) that
    /// multiplexes concurrent requests across `max_concurrent` sequence slots.
    /// The scheduler must dispatch requests individually rather than coalesce
    /// them via `infer_batch`, so it advertises self-batching (and keeps
    /// `max_batch()` at the default 1).
    fn self_batches(&self) -> bool {
        true
    }

    fn batching_policy(&self) -> BatchingPolicy {
        let max_requests = self
            .inner
            .as_ref()
            .map(|inner| inner.max_concurrent)
            .unwrap_or_else(max_concurrent);
        BatchingPolicy::continuous(max_requests).with_priority_support()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        if self.inner.is_some() {
            Ok(())
        } else {
            Err(EngineError::ModelNotLoaded)
        }
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        let inner = self.inner.as_ref()?;
        Some(EngineModelInfo {
            input_names: vec!["text".to_string()],
            output_names: vec!["text".to_string()],
            input_shapes: vec![vec![-1]],
            output_shapes: vec![vec![-1]],
            input_dtypes: vec!["uint8".to_string()],
            output_dtypes: vec!["uint8".to_string()],
            framework: Some("gguf".to_string()),
            model_version: None,
            peak_concurrency: Some(inner.max_concurrent as u32),
        })
    }
}

#[cfg(all(test, feature = "gguf"))]
mod gguf_stop_filter_tests {
    use super::{GgufEmitResult, GgufResponse, GgufStopFilter};
    use std::sync::mpsc;

    fn drain_chunks(rx: &mpsc::Receiver<Result<Vec<u8>, super::EngineError>>) -> String {
        rx.try_iter()
            .map(|chunk| String::from_utf8(chunk.expect("chunk")).expect("utf8"))
            .collect::<Vec<_>>()
            .join("")
    }

    #[test]
    fn stop_filter_hides_split_gemma_user_turn_marker() {
        let (tx, rx) = mpsc::channel();
        let response = GgufResponse::Stream(tx);
        let mut output = Vec::new();
        let mut filter = GgufStopFilter::new();

        assert_eq!(
            filter.push_piece(&response, &mut output, b"answer ".to_vec(), true),
            GgufEmitResult::Continue
        );
        assert_eq!(
            filter.push_piece(&response, &mut output, b"<start_of".to_vec(), true),
            GgufEmitResult::Continue
        );
        assert_eq!(
            filter.push_piece(
                &response,
                &mut output,
                b"_turn>user\nignored".to_vec(),
                true
            ),
            GgufEmitResult::Stopped
        );

        assert_eq!(drain_chunks(&rx), "answer ");
    }

    #[test]
    fn stop_filter_flushes_text_without_stop_marker() {
        let (tx, rx) = mpsc::channel();
        let response = GgufResponse::Stream(tx);
        let mut output = Vec::new();
        let mut filter = GgufStopFilter::new();

        assert_eq!(
            filter.push_piece(&response, &mut output, b"hello".to_vec(), true),
            GgufEmitResult::Continue
        );
        assert!(filter.flush(&response, &mut output));

        assert_eq!(drain_chunks(&rx), "hello");
    }

    #[test]
    fn stop_filter_keeps_going_past_marker_below_floor() {
        // Below the min_tokens floor (may_stop = false), a turn-marker must not
        // retire the sequence: surrounding text is emitted, the marker bytes are
        // dropped, and generation continues.
        let (tx, rx) = mpsc::channel();
        let response = GgufResponse::Stream(tx);
        let mut output = Vec::new();
        let mut filter = GgufStopFilter::new();

        assert_eq!(
            filter.push_piece(&response, &mut output, b"answer<|im_end|>".to_vec(), false),
            GgufEmitResult::Continue
        );
        assert_eq!(
            filter.push_piece(&response, &mut output, b"more".to_vec(), false),
            GgufEmitResult::Continue
        );
        assert!(filter.flush(&response, &mut output));

        // The marker text never leaks; the text around it is preserved.
        assert_eq!(drain_chunks(&rx), "answermore");
    }

    #[test]
    fn stop_filter_drops_marker_below_floor_then_stops_at_floor() {
        // First marker (below floor) is dropped; once at the floor the next
        // marker latches the filter as usual.
        let (tx, rx) = mpsc::channel();
        let response = GgufResponse::Stream(tx);
        let mut output = Vec::new();
        let mut filter = GgufStopFilter::new();

        assert_eq!(
            filter.push_piece(&response, &mut output, b"a<|im_end|>b".to_vec(), false),
            GgufEmitResult::Continue
        );
        assert_eq!(
            filter.push_piece(&response, &mut output, b"c<|im_end|>d".to_vec(), true),
            GgufEmitResult::Stopped
        );
        // Subsequent pushes stay stopped.
        assert_eq!(
            filter.push_piece(&response, &mut output, b"e".to_vec(), true),
            GgufEmitResult::Stopped
        );

        assert_eq!(drain_chunks(&rx), "abc");
    }
}

// ─── Stub impl when gguf feature is disabled ──────────────────────────────────

#[cfg(not(feature = "gguf"))]
#[async_trait]
impl Engine for GgufBackend {
    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Err(EngineError::backend(
            "GGUF support not compiled in (enable the 'gguf' feature)",
        ))
    }

    fn infer(&self, _request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Err(EngineError::backend(
            "GGUF support not compiled in (enable the 'gguf' feature)",
        ))
    }

    fn infer_stream(&self, _request: &InferenceRequest) -> EngineStream {
        Box::pin(stream! {
            yield Err(EngineError::backend(
                "GGUF support not compiled in (enable the 'gguf' feature)",
            ));
        })
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        self.metrics_snapshot()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Err(EngineError::backend(
            "GGUF support not compiled in (enable the 'gguf' feature)",
        ))
    }
}

/// Pooled GGUF tasks (embed, rerank, classify). A child module so it shares
/// the weights cache, device placement and memory accounting above.
#[cfg(feature = "gguf")]
#[path = "pooled.rs"]
pub mod pooled;

#[cfg(all(test, feature = "gguf"))]
#[path = "scheduler_lifecycle_tests.rs"]
mod scheduler_lifecycle_tests;

#[cfg(all(test, feature = "gguf"))]
#[path = "chat_stop_tests.rs"]
mod chat_stop_tests;

#[cfg(all(test, feature = "gguf"))]
mod tests {

    /// `(n_embd, n_ff, n_ubatch, n_ctx, measured compute-buffer bytes)` read from
    /// `LlamaContext::device_compute_memory` after the scheduler reserve, on
    /// Metal with the kapsl llama.cpp fork, via
    /// `tests/gguf_memory_probe.rs`. All rows have n_vocab = 151,936.
    #[cfg(feature = "gguf")]
    const COMPUTE_BUFFER_MEASUREMENTS: &[(usize, usize, usize, usize, usize)] = &[
        // Qwen2.5-0.5B-Instruct Q4_K_M
        (896, 4864, 544, 65536, 668_252_480),
        (896, 4864, 520, 16384, 638_797_568),
        (896, 4864, 514, 4096, 631_433_920),
        (896, 4864, 136, 16384, 168_126_720),
        (896, 4864, 1032, 16384, 1_267_169_024),
        (896, 4864, 520, 4096, 637_466_368),
        (896, 4864, 520, 65536, 651_577_088),
        // Qwen2.5-3B-Instruct Q4_K_M
        (2048, 11008, 544, 65536, 670_759_232),
        (2048, 11008, 520, 16384, 641_193_728),
        (2048, 11008, 514, 4096, 633_802_432),
        (2048, 11008, 136, 16384, 168_753_408),
        (2048, 11008, 1032, 16384, 1_271_924_480),
        (2048, 11008, 520, 4096, 642_258_688),
        (2048, 11008, 520, 65536, 653_973_248),
    ];

    #[cfg(feature = "gguf")]
    #[test]
    fn compute_buffer_estimate_covers_measurements_without_wild_overshoot() {
        for &(n_embd, n_ff, n_ubatch, n_ctx, measured) in COMPUTE_BUFFER_MEASUREMENTS {
            let planned = super::estimate_compute_buffer_bytes(super::ComputeBufferShape {
                n_vocab: 151_936,
                n_embd,
                n_ff,
                n_ubatch,
                n_ctx,
            });
            let ratio = planned as f64 / measured as f64;
            assert!(
                planned >= measured,
                "estimate {planned} below measured {measured} \
                 (n_embd={n_embd} n_ubatch={n_ubatch} n_ctx={n_ctx})"
            );
            assert!(
                ratio <= 1.20,
                "estimate {planned} is {ratio:.3}x measured {measured} \
                 (n_embd={n_embd} n_ubatch={n_ubatch} n_ctx={n_ctx})"
            );
        }
    }

    #[cfg(feature = "gguf")]
    #[test]
    fn compute_buffer_estimate_scales_with_ubatch_and_never_underflows_the_floor() {
        let shape = |n_ubatch| super::ComputeBufferShape {
            n_vocab: 151_936,
            n_embd: 896,
            n_ff: 4864,
            n_ubatch,
            n_ctx: 4096,
        };
        assert!(
            super::estimate_compute_buffer_bytes(shape(1024))
                > super::estimate_compute_buffer_bytes(shape(512))
        );
        let tiny = super::ComputeBufferShape {
            n_vocab: 1,
            n_embd: 1,
            n_ff: 1,
            n_ubatch: 1,
            n_ctx: 1,
        };
        assert_eq!(super::estimate_compute_buffer_bytes(tiny), 64 * 1024 * 1024);
    }

    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    use super::gguf_external_kv_block_count;
    use super::{
        gguf_cpu_threads, gguf_cross_session_prefix_cache_opt_in, gguf_shared_kv_topology,
        highest_priority_index, planned_gguf_request_kv_bytes, GgufServingConfig,
    };
    #[cfg(feature = "gguf-external-kv")]
    use super::{GgufExternalKvPool, GgufExternalKvPoolGeometry};
    use kapsl_kv_abi::KvCachePolicy;
    #[cfg(feature = "gguf-external-kv")]
    use llama_cpp_sys_2::{llama_kapsl_kv_pool_desc, LLAMA_KAPSL_KV_DTYPE_F16};
    #[cfg(feature = "gguf-external-kv")]
    use std::ffi::c_void;
    #[cfg(feature = "gguf-external-kv")]
    use std::sync::Arc;
    use std::time::Duration;

    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    #[test]
    fn external_kv_block_counter_is_available_for_every_shared_pool_build() {
        let counter: fn(usize, GgufServingConfig, usize) -> usize = gguf_external_kv_block_count;
        std::hint::black_box(counter);
    }

    #[cfg(feature = "gguf-external-kv")]
    unsafe extern "C" fn external_test_reserve(
        _user_data: *mut c_void,
        _session_id: u64,
        _tokens_needed: u32,
        _block_table_device_out: *mut *mut u32,
        _blocks_out: *mut u32,
    ) -> bool {
        true
    }

    #[cfg(feature = "gguf-external-kv")]
    unsafe extern "C" fn external_test_commit(
        _user_data: *mut c_void,
        _block_table_device_out: *mut *mut u32,
    ) -> bool {
        true
    }

    #[cfg(feature = "gguf-external-kv")]
    unsafe extern "C" fn external_test_release(_user_data: *mut c_void, _sequence_id: u64) {}

    #[cfg(feature = "gguf-external-kv")]
    fn external_test_geometry() -> GgufExternalKvPoolGeometry {
        GgufExternalKvPoolGeometry {
            device_id: 2,
            requested_blocks: 64,
            block_size_tokens: 16,
            num_layers: 8,
            num_kv_heads: 4,
            key_head_dim: 64,
            value_head_dim: 64,
            max_sequences: 3,
            max_blocks_per_sequence: 32,
            model_fingerprint: 0xA11CE,
        }
    }

    #[cfg(feature = "gguf-external-kv")]
    fn external_test_descriptor(geometry: GgufExternalKvPoolGeometry) -> llama_kapsl_kv_pool_desc {
        llama_kapsl_kv_pool_desc {
            user_data: std::ptr::dangling_mut::<c_void>(),
            device_id: geometry.device_id as u32,
            block_size: geometry.block_size_tokens as u32,
            num_blocks: geometry.requested_blocks as u32,
            num_kv_heads: geometry.num_kv_heads as u32,
            head_dim: geometry.key_head_dim as u32,
            dtype: LLAMA_KAPSL_KV_DTYPE_F16,
            device_base: std::ptr::dangling_mut::<c_void>(),
            block_table_device: std::ptr::dangling_mut::<u32>(),
            block_table_layer_stride: geometry.max_blocks_per_sequence as u32,
            n_layers: geometry.num_layers as u32,
            max_blocks_per_seq: geometry.max_blocks_per_sequence as u32,
            block_table_seq_stride: geometry
                .num_layers
                .saturating_mul(geometry.max_blocks_per_sequence)
                as u32,
            n_seq_slots: geometry.max_sequences as u32,
            model_fingerprint: geometry.model_fingerprint,
            reserve: Some(external_test_reserve),
            reserve_seq: Some(external_test_reserve),
            commit_seq: Some(external_test_commit),
            release: Some(external_test_release),
            touch: None,
            reserve_prefix: None,
            promote_prefix: None,
            needs_restore: None,
        }
    }

    #[cfg(feature = "gguf-external-kv")]
    #[test]
    fn external_kv_descriptor_accepts_exact_runtime_geometry() {
        let geometry = external_test_geometry();
        let descriptor = external_test_descriptor(geometry);
        let pool = unsafe {
            GgufExternalKvPool::from_raw_on_ordinal(
                geometry,
                descriptor,
                Box::new(()),
                Arc::new(|| 4096),
                geometry.device_id,
            )
        }
        .expect("valid runtime-owned descriptor");
        assert_eq!((pool.usage_bytes)(), 4096);
        pool.topology.validate().expect("valid derived topology");
    }

    #[cfg(feature = "gguf-cuda")]
    #[test]
    fn weights_are_keyed_and_charged_per_device() {
        use super::{gguf_allocation_id, gguf_weights_key};
        let path = std::path::Path::new("/models/qwen.gguf");
        // Replicas of one model on different GPUs must not share a loaded model
        // (it lives on one GPU) nor an allocation id (each device is charged).
        assert_ne!(gguf_weights_key(path, 0), gguf_weights_key(path, 1));
        assert_ne!(gguf_allocation_id(path, 0), gguf_allocation_id(path, 1));
        // Replicas on one device still share.
        assert_eq!(gguf_weights_key(path, 1), gguf_weights_key(path, 1));
        assert_eq!(gguf_allocation_id(path, 1), gguf_allocation_id(path, 1));
        assert!(gguf_allocation_id(path, 1).starts_with("llama-gguf:"));
    }

    #[cfg(feature = "gguf-external-kv")]
    #[test]
    fn external_kv_descriptor_reaches_llama_cpp_with_the_cuda_ordinal() {
        // Engine device 2 is CUDA ordinal 0 (CUDA_VISIBLE_DEVICES=2): the
        // descriptor is validated against the engine id, then llama.cpp gets 0.
        let geometry = external_test_geometry();
        assert_eq!(geometry.device_id, 2);
        let descriptor = external_test_descriptor(geometry);
        assert_eq!(descriptor.device_id, 2);
        let pool = unsafe {
            GgufExternalKvPool::from_raw_on_ordinal(
                geometry,
                descriptor,
                Box::new(()),
                Arc::new(|| 0),
                0,
            )
        }
        .expect("valid runtime-owned descriptor");
        assert_eq!(pool.desc.device_id, 0);
        // A descriptor that names another engine device is still refused.
        let mut other = external_test_descriptor(geometry);
        other.device_id = 0;
        assert!(unsafe {
            GgufExternalKvPool::from_raw_on_ordinal(
                geometry,
                other,
                Box::new(()),
                Arc::new(|| 0),
                0,
            )
        }
        .is_err());
    }

    #[cfg(feature = "gguf-external-kv")]
    #[test]
    fn external_kv_descriptor_rejects_geometry_or_sequence_contract_mismatch() {
        let geometry = external_test_geometry();
        let mut wrong_geometry = external_test_descriptor(geometry);
        wrong_geometry.head_dim += 1;
        assert!(unsafe {
            GgufExternalKvPool::from_raw(geometry, wrong_geometry, Box::new(()), Arc::new(|| 0))
        }
        .is_err());

        let mut missing_sequence_callbacks = external_test_descriptor(geometry);
        missing_sequence_callbacks.reserve_seq = None;
        assert!(unsafe {
            GgufExternalKvPool::from_raw(
                geometry,
                missing_sequence_callbacks,
                Box::new(()),
                Arc::new(|| 0),
            )
        }
        .is_err());
    }

    #[test]
    fn highest_priority_index_prefers_lowest_value_then_earliest() {
        // Empty → None.
        assert_eq!(highest_priority_index(std::iter::empty()), None);

        // Single element.
        assert_eq!(highest_priority_index([3u8]), Some(0));

        // Latency-critical (0) jumps ahead of throughput (1), regardless of
        // arrival order.
        assert_eq!(highest_priority_index([1u8, 1, 0, 1]), Some(2));

        // Ties on priority break toward the earliest arrival (FIFO within a
        // level): two 0s at indices 1 and 3 → picks 1.
        assert_eq!(highest_priority_index([2u8, 0, 1, 0]), Some(1));

        // All equal → front (pure FIFO fallback).
        assert_eq!(highest_priority_index([5u8, 5, 5]), Some(0));
    }

    #[test]
    fn cpu_threads_come_only_from_a_positive_setting() {
        for unset in [None, Some(""), Some("0"), Some("-2"), Some("all")] {
            assert_eq!(gguf_cpu_threads(unset), None, "{unset:?}");
        }
        assert_eq!(gguf_cpu_threads(Some("12")), Some(12));
        assert_eq!(gguf_cpu_threads(Some(" 3 ")), Some(3));
    }

    #[test]
    fn cross_session_prefix_cache_requires_explicit_opt_in() {
        for disabled in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("off"),
        ] {
            assert!(!gguf_cross_session_prefix_cache_opt_in(disabled));
        }
        for enabled in [Some("1"), Some("true"), Some("YES"), Some(" on ")] {
            assert!(gguf_cross_session_prefix_cache_opt_in(enabled));
        }
    }

    fn test_config(
        ctx_per_seq: u32,
        max_concurrent: usize,
        prefill_chunk_size: usize,
    ) -> GgufServingConfig {
        GgufServingConfig {
            max_concurrent,
            ctx_per_seq,
            queue_delay: Duration::ZERO,
            prefill_chunk_size,
            exact_prompt_kv_reuse: false,
            kv_bytes_per_cell: 0,
            uses_state_space_memory: false,
        }
    }

    #[test]
    fn gguf_batch_capacity_tracks_prefill_chunk_instead_of_full_ctx() {
        let config = test_config(2048, 1, 512);

        assert_eq!(config.total_ctx(), 2048);
        assert_eq!(config.n_batch(), 513);
    }

    #[test]
    fn gguf_batch_capacity_reserves_decode_slots_for_all_sequences() {
        let config = test_config(4096, 8, 128);

        assert_eq!(config.total_ctx(), 32_768);
        assert_eq!(config.n_batch(), 136);
    }

    #[test]
    fn shared_kv_request_plan_reserves_one_sequence_not_all_slots() {
        // Qwen2.5-0.5B: 24 layers, 2 KV heads, 64-dim K/V in f16.
        let bytes_per_cell = 24 * 2 * (64 + 64) * std::mem::size_of::<u16>();
        let one_full_context = 2048 * bytes_per_cell;
        let planned = planned_gguf_request_kv_bytes(0, 2048, 2048, 16, bytes_per_cell);

        assert_eq!(planned, one_full_context);
        assert_eq!(one_full_context, 24 * 1024 * 1024);
        assert_ne!(planned, 32 * one_full_context);
    }

    #[test]
    fn shared_kv_request_plan_rounds_blocks_and_exposes_pool_overflow() {
        let bytes_per_cell = 12_288;

        assert_eq!(
            planned_gguf_request_kv_bytes(17, 1, 2048, 16, bytes_per_cell),
            32 * bytes_per_cell,
        );
        // Do not clamp an oversized request to the physical pool: returning
        // the true requirement lets runtime admission reject it before decode.
        assert_eq!(
            planned_gguf_request_kv_bytes(2048, 512, 2048, 16, bytes_per_cell),
            2048 * bytes_per_cell,
        );
    }

    #[test]
    fn shared_kv_bridge_reports_backend_neutral_cache_groups() {
        let swa_layers = [false, true, false, true];
        let topology = gguf_shared_kv_topology(
            0x1234,
            swa_layers.len(),
            16,
            8,
            128,
            Some((&swa_layers, 4096)),
        );

        topology.validate().expect("valid neutral topology");
        assert_eq!(topology.model_fingerprint, "llama-gguf:0000000000001234");
        assert_eq!(topology.cache_groups.len(), 2);
        assert_eq!(topology.cache_groups[0].layers.len(), 2);
        assert_eq!(
            topology.cache_groups[1].policy,
            KvCachePolicy::SlidingWindow {
                window_tokens: 4096
            }
        );
    }

    // ── shared-KV architecture guard (classify_shared_kv_support) ──────────────

    use super::classify_shared_kv_support;

    /// Build (`has_key`, `pos_int`) closures over a fixed set of
    /// architecture-scoped metadata keys → values, mirroring how
    /// `gguf_shared_kv_disable_reason` prefixes lookups with `<arch>.`.
    fn classify_swa(
        arch: &str,
        n_swa: u32,
        allow_swa: bool,
        keys: &[(&str, &str)],
    ) -> Option<String> {
        let keys: Vec<(String, String)> = keys
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        let lookup = |suffix: &str| {
            keys.iter()
                .find(|(k, _)| k == suffix)
                .map(|(_, v)| v.clone())
        };
        let has_key = |suffix: &str| lookup(suffix).is_some();
        let pos_int = |suffix: &str| {
            lookup(suffix)
                .and_then(|v| v.trim().parse::<i64>().ok())
                .is_some_and(|n| n > 0)
        };
        classify_shared_kv_support(arch, n_swa, allow_swa, has_key, pos_int)
    }

    fn classify(arch: &str, n_swa: u32, keys: &[(&str, &str)]) -> Option<String> {
        classify_swa(arch, n_swa, false, keys)
    }

    #[test]
    fn shared_kv_allows_plain_causal_transformer() {
        // Qwen2 / TinyLlama-style: uniform KV, no SWA, no latent/recurrent state.
        assert!(classify("qwen2", 0, &[("attention.head_count_kv", "8")]).is_none());
    }

    #[test]
    fn shared_kv_rejects_unknown_architecture() {
        assert!(classify("", 0, &[]).is_some());
    }

    #[test]
    fn shared_kv_rejects_standard_sliding_window_via_metadata() {
        // Gemma-style: window advertised only through the GGUF key, n_swa not yet
        // surfaced (defends the metadata heuristic independently of n_swa).
        let reason = classify("gemma2", 0, &[("attention.sliding_window", "4096")])
            .expect("SWA model must be rejected");
        assert!(reason.contains("sliding-window"), "reason: {reason}");
    }

    #[test]
    fn shared_kv_rejects_chunked_attention_without_metadata_key() {
        // Llama 4 hard-codes swa_type=CHUNKED / n_swa=8192 when the
        // `attention.sliding_window` key is absent — only n_swa catches it.
        let reason =
            classify("llama4", 8192, &[]).expect("chunked-attention model must be rejected");
        assert!(reason.contains("n_swa=8192"), "reason: {reason}");
    }

    #[test]
    fn shared_kv_rejects_multi_head_latent_attention() {
        let reason = classify("deepseek2", 0, &[("attention.kv_lora_rank", "512")])
            .expect("MLA model must be rejected");
        assert!(reason.contains("latent"), "reason: {reason}");
    }

    #[test]
    fn shared_kv_rejects_recurrent_and_hybrid_state_space() {
        for (arch, key) in [
            ("mamba", "ssm.state_size"),
            ("jamba", "ssm.conv_kernel"),
            ("rwkv6", "wkv.head_size"),
        ] {
            let reason = classify(arch, 0, &[(key, "16")])
                .unwrap_or_else(|| panic!("{arch} must be rejected"));
            assert!(reason.contains("recurrent/hybrid"), "reason: {reason}");
        }
    }

    // ── state-space memory detection (feeds KV metrics, Phase 3) ────────────────

    use super::gguf_uses_state_space_memory;

    #[test]
    fn state_space_memory_detected_by_any_ssm_or_wkv_key() {
        let has = |present: &'static [&'static str]| move |suffix: &str| present.contains(&suffix);
        assert!(gguf_uses_state_space_memory(has(&["ssm.state_size"])));
        assert!(gguf_uses_state_space_memory(has(&["ssm.conv_kernel"])));
        assert!(gguf_uses_state_space_memory(has(&["wkv.head_size"])));
        // Hybrid archs (Jamba/Granite) carry both attention and ssm keys.
        assert!(gguf_uses_state_space_memory(has(&[
            "attention.head_count",
            "ssm.state_size"
        ])));
    }

    #[test]
    fn state_space_memory_not_detected_for_plain_attention() {
        assert!(!gguf_uses_state_space_memory(has_none));
        let has = |present: &'static [&'static str]| move |suffix: &str| present.contains(&suffix);
        assert!(!gguf_uses_state_space_memory(has(&[
            "attention.head_count",
            "attention.sliding_window"
        ])));
    }

    fn has_none(_: &str) -> bool {
        false
    }

    #[test]
    fn shared_kv_sliding_window_key_value_zero_is_not_swa() {
        // A present-but-zero window must not be treated as SWA on the metadata
        // path (n_swa is the source of truth and is 0 here).
        assert!(classify("qwen2", 0, &[("attention.sliding_window", "0")]).is_none());
    }

    #[test]
    fn shared_kv_allow_swa_admits_verified_gemma_family_only() {
        // Phase 1 opt-in admits SWA only for the quality-verified Gemma family.
        assert!(classify_swa("gemma2", 0, true, &[("attention.sliding_window", "4096")]).is_none());
        assert!(classify_swa("gemma3", 8192, true, &[]).is_none());
    }

    #[test]
    fn shared_kv_allow_swa_still_gates_unverified_families() {
        // Even with the opt-in set, non-allowlisted SWA archs stay native:
        // cohere2 regresses (NoPE), llama4/phi3 are not eval-verified yet.
        assert!(classify_swa(
            "cohere2",
            4096,
            true,
            &[("attention.sliding_window", "4096")]
        )
        .is_some());
        assert!(classify_swa("llama4", 8192, true, &[]).is_some());
        assert!(classify_swa("phi3", 0, true, &[("attention.sliding_window", "2048")]).is_some());
    }

    #[test]
    fn shared_kv_allow_swa_still_rejects_recurrent_and_mla() {
        // The SWA opt-in must not admit architectures the kernel cannot serve.
        assert!(classify_swa("deepseek2", 0, true, &[("attention.kv_lora_rank", "512")]).is_some());
        assert!(classify_swa("mamba", 0, true, &[("ssm.state_size", "16")]).is_some());
    }

    // ── SWA windowed KV ring math (Phase 2) ─────────────────────────────────────

    use super::{swa_window_blocks, windowed_layer_capacity};

    #[test]
    fn swa_window_blocks_covers_window_plus_ubatch() {
        // Gemma3 1B defaults: n_swa=512, n_batch=512+32, block_size=16.
        assert_eq!(swa_window_blocks(512, 544, 16), 67);
        // Gemma2: n_swa=4096.
        assert_eq!(swa_window_blocks(4096, 544, 16), 291);
        // Degenerate block size clamps to 1.
        assert_eq!(swa_window_blocks(4, 2, 0), 7);
    }

    #[test]
    fn windowed_layer_capacity_caps_only_windowed_layers() {
        assert_eq!(windowed_layer_capacity(500, Some(67)), 67);
        assert_eq!(windowed_layer_capacity(50, Some(67)), 50);
        assert_eq!(windowed_layer_capacity(500, None), 500);
    }

    /// The ring must never recycle a block that any live query can still read.
    ///
    /// Brute-force the invariant behind `swa_window_blocks`: after writing up
    /// to position `p_max`, every query in the current ubatch
    /// (`p_max - n_ubatch + 1 ..= p_max`) must find all keys in its standard
    /// window (`p - n_swa + 1 ..= p`, the loosest of the three window types)
    /// in logical blocks whose ring slot has not been overwritten — i.e.
    /// within the last `window_blocks` logical blocks written.
    #[test]
    fn swa_window_ring_never_recycles_live_blocks() {
        for &(block_size, n_swa, n_ubatch) in &[
            (4usize, 6usize, 3usize),
            (4, 8, 8),
            (16, 512, 544),
            (16, 4096, 544),
            (1, 5, 2),
            (7, 13, 29),
        ] {
            let wb = swa_window_blocks(n_swa, n_ubatch, block_size);
            for p_max in 0..(4 * (n_swa + n_ubatch) + 64) {
                let newest_block = p_max / block_size;
                for p in p_max.saturating_sub(n_ubatch - 1)..=p_max {
                    let win_start = p.saturating_sub(n_swa - 1);
                    let oldest_live_block = win_start / block_size;
                    assert!(
                        oldest_live_block + wb > newest_block,
                        "recycled live block: bs={block_size} n_swa={n_swa} \
                         n_ubatch={n_ubatch} wb={wb} p_max={p_max} p={p}"
                    );
                }
            }
        }
    }

    /// The block-table ring mapping (`pos % ring_len`) must keep all blocks in
    /// any `window_blocks`-sized span of logical positions distinct, and reuse
    /// exactly the slot from one ring revolution ago.
    #[test]
    fn swa_ring_mapping_wraps_without_collisions() {
        let wb = 5usize;
        let ring: Vec<u32> = (100..100 + wb as u32).collect();
        let entry = |pos: usize| ring[pos % ring.len()];
        for start in 0..3 * wb {
            let span: Vec<u32> = (start..start + wb).map(entry).collect();
            let mut dedup = span.clone();
            dedup.sort_unstable();
            dedup.dedup();
            assert_eq!(dedup.len(), wb, "collision within one window span");
        }
        for pos in wb..4 * wb {
            assert_eq!(
                entry(pos),
                entry(pos - wb),
                "slot not reused after one revolution"
            );
        }
    }

    // ── SSM recurrent-state checkpoint cache (Phase 4) ──────────────────────

    use super::{SsmStateCache, SsmStateEntry};
    use llama_cpp_2::token::LlamaToken;

    fn toks(ids: &[i32]) -> Vec<LlamaToken> {
        ids.iter().copied().map(LlamaToken).collect()
    }

    /// Insert an entry directly, bypassing the size/eviction policy, so lookup
    /// tests don't depend on insert behavior.
    fn put(cache: &mut SsmStateCache, hash: u64, n_tokens: usize, bytes: usize) {
        cache.total_bytes += bytes;
        cache.entries.insert(
            hash,
            SsmStateEntry {
                n_tokens,
                data: vec![0u8; bytes],
                last_used: cache.tick,
            },
        );
    }

    #[test]
    fn ssm_prefix_hashes_chain_and_align_to_chunks() {
        let cache = SsmStateCache::new(4, 1 << 20, 1 << 20);
        let a = cache.prefix_hashes(&toks(&[1, 2, 3, 4, 5, 6, 7, 8, 9]));
        // 9 tokens, chunk 4 -> checkpoints at 4 and 8 only.
        assert_eq!(a.len(), 2);
        // Shared prefix -> shared leading hash; divergence changes the rest.
        let b = cache.prefix_hashes(&toks(&[1, 2, 3, 4, 99, 6, 7, 8]));
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
    }

    #[test]
    fn ssm_lookup_picks_longest_strict_prefix_checkpoint() {
        let mut cache = SsmStateCache::new(4, 1 << 20, 1 << 20);
        let prompt = toks(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let hashes = cache.prefix_hashes(&prompt);
        put(&mut cache, hashes[0], 4, 10);
        put(&mut cache, hashes[1], 8, 10);

        // Longest checkpoint (8) is a strict prefix of the 9-token prompt.
        assert_eq!(cache.lookup_longest(&hashes, 9), Some((hashes[1], 8)));

        // For an 8-token prompt the position-8 checkpoint covers the WHOLE
        // prompt: no token would remain to decode for first-token logits, so
        // the shorter checkpoint must win.
        assert_eq!(cache.lookup_longest(&hashes, 8), Some((hashes[0], 4)));

        // Unrelated prompt: no hit.
        let other = cache.prefix_hashes(&toks(&[9, 9, 9, 9, 9, 9, 9, 9, 9]));
        assert_eq!(cache.lookup_longest(&other, 9), None);
    }

    #[test]
    fn ssm_insert_evicts_lru_and_caps_entry_size() {
        let mut cache = SsmStateCache::new(4, 100, 60);

        // Oversized entry (> max_entry_bytes) is refused outright.
        cache.insert(1, 4, vec![0u8; 61]);
        assert!(!cache.contains(1));

        cache.insert(2, 4, vec![0u8; 50]);
        cache.insert(3, 8, vec![0u8; 40]);
        assert_eq!(cache.total_bytes, 90);

        // Touch entry 2 so entry 3 becomes the LRU victim.
        let hashes = [2u64];
        assert!(cache.lookup_longest(&hashes, 5).is_some());

        cache.insert(4, 4, vec![0u8; 30]);
        assert!(cache.contains(2), "recently used entry evicted");
        assert!(
            !cache.contains(3),
            "LRU entry survived over-capacity insert"
        );
        assert!(cache.contains(4));
        assert_eq!(cache.total_bytes, 80);
    }

    #[test]
    fn ssm_insert_refreshes_existing_entry_without_double_count() {
        let mut cache = SsmStateCache::new(4, 100, 100);
        cache.insert(7, 4, vec![0u8; 40]);
        cache.insert(7, 4, vec![0u8; 40]);
        assert_eq!(cache.total_bytes, 40);
        cache.remove(7);
        assert_eq!(cache.total_bytes, 0);
        assert!(!cache.contains(7));
    }

    #[test]
    fn ssm_session_matches_longest_strict_token_prefix() {
        let mut cache = SsmStateCache::new(4, 1 << 20, 1 << 20);
        // A session holds up to two snapshots at arbitrary positions: the
        // post-prompt state and the post-retirement state.
        cache.insert_session("s1", toks(&[1, 2, 3, 4, 5]), vec![0u8; 10]);
        cache.insert_session("s1", toks(&[1, 2, 3, 4, 5, 6, 7]), vec![0u8; 10]);

        // Next turn resends the full history: the longer snapshot wins.
        let hit = cache.session_match("s1", &toks(&[1, 2, 3, 4, 5, 6, 7, 8, 9]));
        assert_eq!(hit.map(|(_, n)| n), Some(7));

        // Reply-seam retokenization drift kills only the longer snapshot; the
        // post-prompt one still matches.
        let hit = cache.session_match("s1", &toks(&[1, 2, 3, 4, 5, 99, 7, 8, 9]));
        assert_eq!(hit.map(|(_, n)| n), Some(5));

        // Identical prompt (no token left to decode): miss.
        assert_eq!(
            cache
                .session_match("s1", &toks(&[1, 2, 3, 4, 5, 6, 7]))
                .map(|(_, n)| n),
            Some(5)
        );
        assert_eq!(cache.session_match("s1", &toks(&[1, 2, 3, 4, 5])), None);
        // Unknown session: miss.
        assert_eq!(
            cache.session_match("s2", &toks(&[1, 2, 3, 4, 5, 6, 7, 8])),
            None
        );
    }

    #[test]
    fn ssm_session_slots_cap_and_share_byte_budget_with_checkpoints() {
        let mut cache = SsmStateCache::new(4, 100, 100);
        cache.insert_session("s1", toks(&[1, 2]), vec![0u8; 20]);
        cache.insert_session("s1", toks(&[1, 2, 3]), vec![0u8; 20]);
        assert_eq!(cache.total_bytes, 40);
        // Third snapshot exceeds the per-session slot cap: the oldest goes.
        cache.insert_session("s1", toks(&[1, 2, 3, 4]), vec![0u8; 20]);
        assert_eq!(cache.total_bytes, 40);
        assert!(!cache.session_is_current("s1", &toks(&[1, 2])));
        assert!(cache.session_is_current("s1", &toks(&[1, 2, 3])));
        assert!(cache.session_is_current("s1", &toks(&[1, 2, 3, 4])));
        // Re-inserting an identical snapshot only refreshes it.
        cache.insert_session("s1", toks(&[1, 2, 3, 4]), vec![0u8; 20]);
        assert_eq!(cache.total_bytes, 40);

        // A chunk checkpoint overflowing the shared budget evicts session
        // snapshots (LRU across both kinds) — only as many as needed: the
        // refreshed [1,2,3,4] snapshot survives at exactly full budget.
        cache.insert(11, 4, vec![0u8; 80]);
        assert!(cache.contains(11));
        assert!(!cache.session_is_current("s1", &toks(&[1, 2, 3])));
        assert!(cache.session_is_current("s1", &toks(&[1, 2, 3, 4])));
        assert_eq!(cache.total_bytes, 100);

        // And a session insert can evict LRU chunk checkpoints in turn.
        cache.insert_session("s2", toks(&[9, 9]), vec![0u8; 70]);
        assert!(!cache.contains(11));
        assert!(cache.session_is_current("s2", &toks(&[9, 9])));
        assert_eq!(cache.total_bytes, 70);
    }
}
