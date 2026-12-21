//! GGUF inference through llama.cpp with optional shared-KV integration.

#[cfg(feature = "gguf")]
use crate::gguf_placement::PlacementReport;
#[cfg(feature = "gguf")]
use crate::gguf_sequence_admission::{GgufSequenceAdmission, RequestAdmission};
use async_stream::stream;
#[cfg(not(feature = "gguf"))]
use async_trait::async_trait;
#[cfg(not(feature = "gguf"))]
use kapsl_engine_api::Engine;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, EngineMetrics, EngineStream, InferenceRequest,
};
#[cfg(feature = "gguf")]
use kapsl_engine_api::{RequestMemoryAdmission, TensorDtype};
#[cfg(feature = "gguf-cuda-shared-kv")]
use kapsl_hal::gpu_arena::{
    GpuDevicePool, GpuPoolHandle, PoolAllocationClass, PoolBackend, PoolOwner,
};
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
use kapsl_kv_abi::{KvBackendCapabilities, KvTopology};
#[cfg(feature = "gguf")]
use llama_cpp_2::model::AddBos;
use std::path::Path;
#[cfg(feature = "gguf")]
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};

/// The name of the label this backend's allocations carry in the runtime's
/// device pool.
pub const GGUF_POOL_BACKEND: &str = "gguf";

#[cfg(feature = "gguf")]
#[path = "backend/config.rs"]
mod config;
#[cfg(feature = "gguf")]
#[path = "backend/device_placement.rs"]
mod device_placement;
#[cfg(feature = "gguf")]
#[path = "backend/engine_impl.rs"]
mod engine_impl;
#[cfg(feature = "gguf")]
#[path = "backend/external_device.rs"]
mod external_device;
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
#[path = "backend/external_pool.rs"]
mod external_pool;
#[cfg(feature = "gguf-cuda-shared-kv")]
#[path = "backend/kv_prefix_reserve.rs"]
mod kv_prefix_reserve;
#[cfg(feature = "gguf-cuda-shared-kv")]
#[path = "backend/kv_reserve.rs"]
mod kv_reserve;
#[cfg(feature = "gguf")]
#[path = "backend/kv_support.rs"]
mod kv_support;
#[cfg(feature = "gguf")]
#[path = "backend/metrics.rs"]
mod metrics;
#[cfg(feature = "gguf")]
#[path = "backend/scheduler_loop.rs"]
mod scheduler_loop;
#[cfg(feature = "gguf")]
#[path = "backend/scheduler_steps.rs"]
mod scheduler_steps;
#[cfg(feature = "gguf")]
#[path = "backend/sequence_state.rs"]
mod sequence_state;
#[cfg(feature = "gguf-cuda-shared-kv")]
#[path = "backend/shared_pool.rs"]
mod shared_pool;
#[cfg(feature = "gguf")]
#[path = "backend/sizing.rs"]
mod sizing;
#[cfg(feature = "gguf")]
#[path = "backend/ssm_state.rs"]
mod ssm_state;
#[cfg(feature = "gguf")]
#[path = "backend/text.rs"]
mod text;
#[cfg(feature = "gguf")]
#[path = "backend/timing.rs"]
mod timing;
#[cfg(feature = "gguf")]
pub use external_device::{GgufExternalDevice, GgufExternalDeviceFactory};
#[cfg(feature = "gguf")]
#[path = "backend/weights.rs"]
mod weights;
#[cfg(any(
    feature = "gguf-cuda-shared-kv",
    feature = "gguf-external-kv",
    all(test, feature = "gguf")
))]
#[path = "backend/windowed_kv.rs"]
mod windowed_kv;

#[cfg(feature = "gguf")]
use config::*;
#[cfg(feature = "gguf")]
use device_placement::*;
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
pub use external_pool::*;
#[cfg(feature = "gguf-cuda-shared-kv")]
use kv_prefix_reserve::*;
#[cfg(feature = "gguf-cuda-shared-kv")]
use kv_reserve::*;
#[cfg(feature = "gguf")]
use kv_support::*;
#[cfg(feature = "gguf")]
use metrics::*;
#[cfg(feature = "gguf")]
use scheduler_loop::*;
#[cfg(feature = "gguf")]
use scheduler_steps::*;
#[cfg(feature = "gguf")]
use sequence_state::*;
#[cfg(feature = "gguf-cuda-shared-kv")]
use shared_pool::*;
#[cfg(feature = "gguf")]
use sizing::*;
#[cfg(feature = "gguf")]
use ssm_state::*;
#[cfg(feature = "gguf")]
use text::*;
#[cfg(feature = "gguf")]
use timing::*;
#[cfg(feature = "gguf")]
use weights::*;
#[cfg(any(
    feature = "gguf-cuda-shared-kv",
    feature = "gguf-external-kv",
    all(test, feature = "gguf")
))]
use windowed_kv::*;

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
    #[cfg(feature = "gguf")]
    weight_source: GgufWeightSource,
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
            #[cfg(feature = "gguf")]
            weight_source: GgufWeightSource::Shared,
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

    /// Load this replica's weights on an owner-bound ggml device. This can
    /// be combined with an external KV pool before loading the model.
    #[cfg(feature = "gguf")]
    pub fn with_external_device_factory(
        mut self,
        factory: GgufExternalDeviceFactory,
    ) -> Result<Self, EngineError> {
        if self.inner.is_some() {
            return Err(EngineError::backend(
                "cannot change the device of a loaded GGUF model",
            ));
        }
        self.weight_source = GgufWeightSource::External {
            owner: self.instance_id,
            factory,
        };
        Ok(self)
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
            #[cfg(feature = "gguf")]
            weight_source: GgufWeightSource::Shared,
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
            PoolOwner::new(
                PoolBackend::from_static(GGUF_POOL_BACKEND),
                model_id,
                replica_id,
                PoolAllocationClass::KvCache,
            ),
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

#[cfg(all(test, feature = "gguf"))]
#[path = "stop_filter_tests.rs"]
mod gguf_stop_filter_tests;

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
#[path = "backend_tests.rs"]
mod tests;
