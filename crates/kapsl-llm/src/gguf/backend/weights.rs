//! Model weights shared by the replicas of one GGUF file, the process-wide
//! llama.cpp backend, and the allocation ids a replica reports under.

use crate::gguf_backend::{gguf_env_is_truthy, gguf_model_params};
use kapsl_engine_api::EngineError;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::LlamaModel;
use std::path::Path;
use std::sync::{Arc, Mutex};

#[cfg(feature = "gguf")]
pub(super) struct GgufWeights {
    pub(super) backend: Arc<LlamaBackend>,
    pub(super) model: Arc<LlamaModel>,
    pub(super) n_ctx_train: u32,
    pub(super) allocation_id: String,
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
pub(super) async fn shared_gguf_weights(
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
pub(super) fn gguf_weights_key(model_path: &Path, device_id: usize) -> GgufWeightsKey {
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
pub(super) fn gguf_allocation_id(model_path: &Path, device_id: usize) -> String {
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
pub(super) static GGUF_INSTANCE_COUNTER: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

#[cfg(feature = "gguf")]
pub(super) fn gguf_scratch_allocation_id(model_path: &Path, instance_id: u64) -> String {
    format!(
        "gguf-scratch:{}#{instance_id}",
        gguf_model_key(model_path).display()
    )
}

/// Id of a replica's native (llama.cpp-owned) KV cache. It must contain "kv" so
/// the engine classifies it as KV, and match between planning and the
/// post-load report.
#[cfg(feature = "gguf")]
pub(super) fn gguf_kv_allocation_id(model_path: &Path, instance_id: u64) -> String {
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
pub(super) struct ContextMemory {
    pub(super) compute: Vec<(String, u64)>,
    pub(super) kv: Vec<(String, u64)>,
    /// `(model, context, compute)` bytes not on any listed device.
    pub(super) host: (u64, u64, u64),
}

#[cfg(feature = "gguf")]
pub(super) type ComputeMemorySlot = Arc<Mutex<ContextMemory>>;

// Global LlamaBackend singleton — llama.cpp allows only one backend per process.
#[cfg(feature = "gguf")]
static GGUF_BACKEND: std::sync::OnceLock<Arc<LlamaBackend>> = std::sync::OnceLock::new();

#[cfg(feature = "gguf")]
static GGUF_BACKEND_INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "gguf")]
pub(super) fn global_gguf_backend() -> Result<Arc<LlamaBackend>, EngineError> {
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
