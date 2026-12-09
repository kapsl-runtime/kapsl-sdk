//! Environment settings of the ONNX backend, the CUDA execution providers
//! and device ordinal it loads with, and session ids as they are logged.

use kapsl_engine_api::{EngineError, TensorDtype};
use ort::tensor::TensorElementType;
use std::path::Path;
use std::sync::OnceLock;

/// Apple silicon CPUs, GPU and Neural Engine share one memory.
pub(super) fn apple_silicon_unified_memory() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

/// The execution providers for a CUDA or TensorRT session on CUDA `ordinal`.
///
/// The CUDA provider is registered with `error_on_failure`: without it ONNX
/// Runtime logs "may fall back to CPU" and builds a CPU session, which the engine
/// would then charge to a GPU it never touches. A TensorRT request keeps CUDA as
/// its documented fallback for graphs TensorRT rejects, so TensorRT alone may fail
/// to register, but the session is never left with neither.
pub(crate) fn cuda_execution_providers(
    tensorrt: bool,
    ordinal: i32,
) -> Vec<ort::execution_providers::ExecutionProviderDispatch> {
    use ort::execution_providers::{CUDAExecutionProvider, TensorRTExecutionProvider};
    let mut providers = Vec::new();
    if tensorrt {
        providers.push(
            TensorRTExecutionProvider::default()
                .with_device_id(ordinal)
                .build(),
        );
    }
    providers.push(
        CUDAExecutionProvider::default()
            .with_device_id(ordinal)
            .build()
            .error_on_failure(),
    );
    providers
}

/// CUDA ordinal for an engine device id, as a load failure when the device has
/// none (hidden from this process, unmatched): never another GPU's ordinal.
pub(super) fn cuda_ordinal_for_load(device_id: i32, model_path: &Path) -> Result<i32, EngineError> {
    kapsl_llm::cuda_ordinal::to_cuda_ordinal_i32(device_id).map_err(|error| {
        EngineError::ModelLoadError {
            path: model_path.to_string_lossy().into_owned(),
            source: Box::new(error),
        }
    })
}

/// CUDA ordinal for accounting queries made after (or independent of) a load.
/// `None` means there is no such device for this process; the load itself fails
/// in [`cuda_ordinal_for_load`], so a query never selects a device.
pub(super) fn mapped_cuda_ordinal(device_id: i32) -> Option<i32> {
    match kapsl_llm::cuda_ordinal::to_cuda_ordinal_i32(device_id) {
        Ok(ordinal) => Some(ordinal),
        Err(error) => {
            log::error!("{error}");
            None
        }
    }
}

pub(super) const ORT_MEMORY_PATTERN_ENV: &str = "KAPSL_ORT_MEMORY_PATTERN";
pub(super) const ORT_DISABLE_CPU_MEM_ARENA_ENV: &str = "KAPSL_ORT_DISABLE_CPU_MEM_ARENA";
pub(super) const ORT_SESSION_BUCKETS_ENV: &str = "KAPSL_ORT_SESSION_BUCKETS";
pub(super) const ORT_BUCKET_DIM_GRANULARITY_ENV: &str = "KAPSL_ORT_BUCKET_DIM_GRANULARITY";
pub(super) const ORT_BUCKET_MAX_DIMS_ENV: &str = "KAPSL_ORT_BUCKET_MAX_DIMS";
pub(super) const MODEL_PEAK_CONCURRENCY_ENV: &str = "KAPSL_MODEL_PEAK_CONCURRENCY";
pub(super) const ORT_INTRA_OP_THREADS_ENV: &str = "KAPSL_ORT_INTRA_OP_THREADS";
pub(super) const ORT_SESSION_BUCKETS_MAX: usize = 64;

pub(super) fn read_env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
}

pub(super) fn read_env_u32(name: &str) -> Option<u32> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .filter(|value| *value > 0)
}

fn expose_sensitive_ids_in_logs() -> bool {
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        std::env::var("KAPSL_LOG_SENSITIVE_IDS")
            .or_else(|_| std::env::var("KAPSL_LOG_SENSITIVE_IDS"))
            .ok()
            .map(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false)
    })
}

pub(super) fn redact_session_id_for_log(session_id: &str) -> String {
    if expose_sensitive_ids_in_logs() || session_id.is_empty() {
        return session_id.to_string();
    }
    let prefix: String = session_id.chars().take(4).collect();
    format!("{}...[redacted]", prefix)
}

pub(super) fn map_ort_dtype(dtype: TensorElementType) -> Option<TensorDtype> {
    match dtype {
        TensorElementType::Float32 => Some(TensorDtype::Float32),
        TensorElementType::Float64 => Some(TensorDtype::Float64),
        TensorElementType::Float16 => Some(TensorDtype::Float16),
        TensorElementType::Int32 => Some(TensorDtype::Int32),
        TensorElementType::Int64 => Some(TensorDtype::Int64),
        TensorElementType::Uint8 => Some(TensorDtype::Uint8),
        _ => None,
    }
}
