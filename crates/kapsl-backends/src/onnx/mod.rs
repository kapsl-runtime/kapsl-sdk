use crate::memory_measure::{
    creation_tracker, process_resident_bytes, MemoryMeter, Placement, PoolUsage,
};
use kapsl_core::OnnxModelBytes;
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineMetrics, InferenceRequest, TensorDtype,
};
#[cfg(feature = "onnx-cuda-pool")]
use kapsl_hal::gpu_arena::{PoolAllocationClass, PoolOwner, PoolOwnerScope};
use ort::execution_providers::ExecutionProvider as OrtExecutionProvider;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, RwLock};

mod builder;
mod engine_impl;
mod inputs;
mod run;
mod session_pool;
mod settings;

pub use builder::*;
use engine_impl::*;
use inputs::*;
use run::*;
use session_pool::*;
pub(crate) use settings::*;

/// How many session pools a model may keep: the primary pool plus one per extra
/// input-shape bucket.
///
/// On CPU, a bucket pool keeps a session whose memory pattern fits that shape
/// range. On CUDA/TensorRT every extra session uploads another full copy of the
/// weights into the fixed device pool, so a few distinct input lengths exhaust
/// it and the next workspace allocation fails (kapsl-engine#250). ORT already
/// serves dynamic shapes from one session, so those providers keep a single pool.
fn effective_bucket_sessions(provider: ExecutionProvider, configured: usize) -> usize {
    match provider {
        ExecutionProvider::CUDA | ExecutionProvider::TensorRT => 1,
        _ => configured,
    }
}

// TODO: Consider adding support for OpenVINO and other backends
#[derive(Debug, Clone, Copy)]
pub enum ExecutionProvider {
    CPU,
    CUDA,
    TensorRT,
    DirectML,
    ROCm,
    OpenVINO,
    CoreML,
}

#[derive(Debug, Clone)]
pub struct ModelMetadata {
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    pub input_shapes: Vec<Vec<i64>>,
    pub output_shapes: Vec<Vec<i64>>,
    pub input_dtypes: Vec<Option<TensorDtype>>,
    pub output_dtypes: Vec<Option<TensorDtype>>,
}

/// Upper bound on how many independent requests the ONNX backend advertises it
/// can coalesce into one stacked `session.run` (see [`OnnxBackend::max_batch`]).
/// The scheduler's micro-batcher caps its accumulation to this value.
const ONNX_MAX_MICRO_BATCH: usize = 32;
static NEXT_ONNX_EXTERNAL_ALLOCATION_ID: AtomicU64 = AtomicU64::new(1);

pub struct OnnxBackend {
    session: Arc<RwLock<Option<Arc<SessionPool>>>>,
    bucket_sessions: Arc<RwLock<BucketSessionState>>,
    model_path: Arc<RwLock<Option<PathBuf>>>,
    /// The bytes of the model while one is loaded.
    loaded_model: Arc<RwLock<Option<OnnxModelBytes>>>,
    provider: ExecutionProvider,
    optimization_level: u8,
    device_id: i32,
    memory_pattern: bool,
    disable_cpu_mem_arena: bool,
    max_bucket_sessions: usize,
    bucket_dim_granularity: usize,
    bucket_max_dims: usize,
    peak_concurrency_hint: Option<u32>,
    /// Intra-op threads of each session. `None` leaves ONNX Runtime's
    /// default: one thread per physical core, in every session.
    intra_op_threads: Option<usize>,
    metrics: Arc<RwLock<EngineMetrics>>,
    metadata: Arc<RwLock<Option<ModelMetadata>>>,
    warmed_up: Arc<AtomicBool>,
    external_allocation_id: String,
    #[cfg_attr(not(feature = "onnx-cuda-pool"), allow(dead_code))]
    memory_owner: Option<(u32, u32)>,
    /// Measured memory of every live session, behind `actual_memory`.
    meter: Arc<MemoryMeter>,
}

// TODO: Review if manual unsafe impl is necessary - Session should already be Send + Sync
// TODO: Add documentation explaining thread safety guarantees
// Session is Send + Sync, so OnnxBackend is Send + Sync
unsafe impl Send for OnnxBackend {}
unsafe impl Sync for OnnxBackend {}

impl OnnxBackend {
    #[cfg(feature = "onnx-cuda-pool")]
    fn enter_pool_scope(&self, class: PoolAllocationClass) -> Option<PoolOwnerScope> {
        if !matches!(
            self.provider,
            ExecutionProvider::CUDA | ExecutionProvider::TensorRT
        ) || !mapped_cuda_ordinal(self.device_id)
            .is_some_and(crate::ort_pool_allocator::is_registered)
        {
            return None;
        }
        let backend = crate::ort_pool_allocator::pool_backend();
        let owner = self.memory_owner.map_or_else(
            || PoolOwner::unattributed(backend, class),
            |(model_id, replica_id)| PoolOwner::new(backend, model_id, replica_id, class),
        );
        Some(PoolOwnerScope::enter(owner))
    }

    /// Convert stored u8 optimization level to GraphOptimizationLevel
    fn get_opt_level(&self) -> GraphOptimizationLevel {
        match self.optimization_level {
            0 => GraphOptimizationLevel::Disable,
            1 => GraphOptimizationLevel::Level1,
            2 => GraphOptimizationLevel::Level2,
            3 => GraphOptimizationLevel::Level3,
            _ => GraphOptimizationLevel::All,
        }
    }

    pub fn builder() -> OnnxBackendBuilder {
        OnnxBackendBuilder::new()
    }

    pub fn new_cpu() -> Self {
        Self::builder().build()
    }

    pub fn new_cuda(device_id: i32) -> Result<Self, String> {
        Self::new_cuda_with_optimization(GraphOptimizationLevel::Level3, device_id)
    }

    pub fn new_cuda_with_optimization(
        opt_level: GraphOptimizationLevel,
        device_id: i32,
    ) -> Result<Self, String> {
        Ok(Self::builder()
            .with_provider(ExecutionProvider::CUDA)
            .with_optimization_level(opt_level)
            .with_device_id(device_id)?
            .build())
    }

    /// Where this provider's model memory physically lives.
    fn memory_placement(&self) -> Placement {
        match self.provider {
            ExecutionProvider::CPU => Placement::Host,
            ExecutionProvider::CoreML if apple_silicon_unified_memory() => Placement::Host,
            ExecutionProvider::CoreML => Placement::Unattributed,
            ExecutionProvider::CUDA | ExecutionProvider::TensorRT => Placement::Cuda {
                device_id: self.device_id as usize,
                pooled: !self.uses_external_cuda_memory(),
            },
            provider => Placement::Provider {
                name: format!("{provider:?}").to_ascii_lowercase(),
                device_id: self.device_id as usize,
            },
        }
    }

    /// What the Kapsl GPU pool attributes to this replica, when ORT draws
    /// device memory from it and the replica's owner is known.
    fn pool_usage(&self) -> Option<PoolUsage> {
        #[cfg(feature = "onnx-cuda-pool")]
        {
            let (model_id, replica_id) = self.memory_owner?;
            let ordinal = mapped_cuda_ordinal(self.device_id)?;
            let usage = |class| {
                crate::ort_pool_allocator::owner_usage_bytes(
                    ordinal,
                    PoolOwner::new(
                        crate::ort_pool_allocator::pool_backend(),
                        model_id,
                        replica_id,
                        class,
                    ),
                )
            };
            Some(PoolUsage {
                weights: usage(PoolAllocationClass::PersistentWeights)?,
                workspace: usage(PoolAllocationClass::TransientWorkspace)?,
            })
        }
        #[cfg(not(feature = "onnx-cuda-pool"))]
        {
            None
        }
    }

    /// Debug-level `[onnx-mem]` lines (arena statistics per session, pool owner
    /// usage) for `stage` = `load` or `warmup`. Free when the target is off.
    fn log_memory_stage(&self, stage: &str) {
        if !MemoryMeter::log_enabled() {
            return;
        }
        self.refresh_idle_sessions();
        self.meter.log_stage(stage);
        self.meter.log_pool(stage, self.pool_usage());
    }

    /// Refresh the statistics of sessions that are idle right now; busy ones
    /// refresh themselves when their run finishes.
    fn refresh_idle_sessions(&self) {
        let Ok(session_guard) = self.session.try_read() else {
            return;
        };
        let Some(pool) = session_guard.as_ref() else {
            return;
        };
        let idle = pool.sessions.try_lock();
        if let Ok(sessions) = idle {
            for session in sessions.iter() {
                self.meter.refresh(session, true);
            }
        }
    }

    fn session_pool_size(&self) -> usize {
        self.peak_concurrency_hint.unwrap_or(1).max(1) as usize
    }

    fn uses_external_cuda_memory(&self) -> bool {
        if !matches!(
            self.provider,
            ExecutionProvider::CUDA | ExecutionProvider::TensorRT
        ) {
            return false;
        }
        #[cfg(feature = "onnx-cuda-pool")]
        {
            // A device with no CUDA ordinal cannot be pooled: count it as external.
            !mapped_cuda_ordinal(self.device_id)
                .is_some_and(crate::ort_pool_allocator::is_registered)
        }
        #[cfg(not(feature = "onnx-cuda-pool"))]
        {
            true
        }
    }

    fn create_session_pool(&self, session: Session) -> Arc<SessionPool> {
        Arc::new(SessionPool::new(
            session,
            self.session_pool_size(),
            Arc::clone(&self.meter),
        ))
    }

    fn prewarm_session_pool(
        &self,
        pool: &SessionPool,
        model_path: &Path,
        opt_level: GraphOptimizationLevel,
    ) -> Result<(), EngineError> {
        while pool.try_reserve_session() {
            match self.create_session(model_path, opt_level) {
                Ok(session) => pool.add_reserved_session(session)?,
                Err(err) => {
                    pool.release_reserved_session();
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    fn collect_session_pool_stats(&self) -> SessionPoolStats {
        let mut stats = SessionPoolStats::default();
        if let Ok(session_guard) = self.session.read() {
            if let Some(pool) = session_guard.as_ref() {
                let pool_stats = pool.stats();
                stats.total_sessions += pool_stats.total_sessions;
                stats.idle_sessions += pool_stats.idle_sessions;
                stats.waits_total += pool_stats.waits_total;
                stats.wait_seconds_total += pool_stats.wait_seconds_total;
            }
        }
        if let Ok(bucket_guard) = self.bucket_sessions.read() {
            for pool in bucket_guard.sessions.values() {
                let pool_stats = pool.stats();
                stats.total_sessions += pool_stats.total_sessions;
                stats.idle_sessions += pool_stats.idle_sessions;
                stats.waits_total += pool_stats.waits_total;
                stats.wait_seconds_total += pool_stats.wait_seconds_total;
            }
        }
        stats
    }

    fn acquire_session<'a>(
        &'a self,
        pool: &'a Arc<SessionPool>,
    ) -> Result<PooledSession<'a>, EngineError> {
        pool.acquire(|| {
            let model_path = self
                .model_path
                .read()
                .map_err(|_| EngineError::Backend {
                    message: "Lock poisoned".to_string(),
                    source: None,
                })?
                .clone()
                .ok_or(EngineError::ModelNotLoaded)?;
            self.create_session(&model_path, self.get_opt_level())
        })
    }

    fn bucket_key_for_request(&self, request: &InferenceRequest) -> Option<String> {
        if self.max_bucket_sessions <= 1 {
            return None;
        }

        let mut key = format!(
            "{}:r{}",
            request.input.dtype.as_str(),
            request.input.shape.len()
        );
        for (index, dim) in request
            .input
            .shape
            .iter()
            .take(self.bucket_max_dims)
            .copied()
            .enumerate()
        {
            let rounded = if dim <= 0 {
                -1
            } else if index == 0 {
                dim
            } else {
                let granularity = self.bucket_dim_granularity as i64;
                ((dim + granularity - 1) / granularity) * granularity
            };
            key.push(':');
            key.push_str(&rounded.to_string());
        }
        if request.input.shape.len() > self.bucket_max_dims {
            key.push_str(":*");
        }
        Some(key)
    }

    fn touch_bucket_lru(state: &mut BucketSessionState, bucket_key: &str) {
        if let Some(pos) = state.lru.iter().position(|existing| existing == bucket_key) {
            state.lru.remove(pos);
        }
        state.lru.push_back(bucket_key.to_string());
    }

    fn get_or_create_bucket_session_pool(
        &self,
        state: &mut BucketSessionState,
        bucket_key: &str,
    ) -> Result<Arc<SessionPool>, EngineError> {
        if !state.sessions.contains_key(bucket_key) {
            let secondary_capacity = self.max_bucket_sessions.saturating_sub(1).max(1);
            while state.sessions.len() >= secondary_capacity {
                let Some(evict_key) = state.lru.pop_front() else {
                    break;
                };
                state.sessions.remove(&evict_key);
            }

            let model_path = self
                .model_path
                .read()
                .map_err(|_| EngineError::Backend {
                    message: "Lock poisoned".to_string(),
                    source: None,
                })?
                .clone()
                .ok_or(EngineError::ModelNotLoaded)?;
            let session = self.create_session(&model_path, self.get_opt_level())?;
            state
                .sessions
                .insert(bucket_key.to_string(), self.create_session_pool(session));
        }

        Self::touch_bucket_lru(state, bucket_key);
        state
            .sessions
            .get(bucket_key)
            .cloned()
            .ok_or(EngineError::ModelNotLoaded)
    }

    /// Stack a group of requests along dim 0 into a single tensor, run one
    /// inference, then split the batched output back into per-request packets.
    ///
    /// All `indices` must share dtype and trailing dims (`shape[1..]`); dim 0
    /// (the batch axis) may differ per request. Operates on raw bytes so it is
    /// dtype-agnostic. Returns an error (so the caller can fall back to
    /// sequential inference) if the inputs are inconsistent or the model does
    /// not actually honor a batch dimension.
    fn infer_stacked_group(
        &self,
        requests: &[InferenceRequest],
        indices: &[usize],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        let inputs: Vec<&BinaryTensorPacket> =
            indices.iter().map(|&idx| &requests[idx].input).collect();
        let (stacked, row_counts) = stack_group_inputs(&inputs)?;
        let output = self.infer(&InferenceRequest::new(stacked))?;
        split_batched_output(&output, &row_counts)
    }

    /// Create a session and record what it cost: the resident-size growth
    /// around creation (when no other creation overlapped) and the arena
    /// statistics right after load, before any run.
    fn create_session(
        &self,
        model_path: &Path,
        opt_level: GraphOptimizationLevel,
    ) -> Result<Session, EngineError> {
        let window = creation_tracker().begin();
        let rss_before = process_resident_bytes();
        let session = self.create_session_unmeasured(model_path, opt_level);
        let rss_after = process_resident_bytes();
        let alone = window.finish();
        let session = session?;
        self.meter
            .register_creation(&session, rss_before, rss_after, alone);
        Ok(session)
    }

    fn create_session_unmeasured(
        &self,
        model_path: &Path,
        opt_level: GraphOptimizationLevel,
    ) -> Result<Session, EngineError> {
        #[cfg(feature = "onnx-cuda-pool")]
        let _pool_scope = self.enter_pool_scope(PoolAllocationClass::PersistentWeights);
        // Common builder setup
        let mut builder = Session::builder()
            .map_err(|e| EngineError::ModelLoadError {
                path: model_path.to_string_lossy().into_owned(),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?
            .with_optimization_level(opt_level)
            .map_err(|e| EngineError::ModelLoadError {
                path: model_path.to_string_lossy().into_owned(),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?
            .with_memory_pattern(self.memory_pattern)
            .map_err(|e| EngineError::ModelLoadError {
                path: model_path.to_string_lossy().into_owned(),
                source: Box::new(std::io::Error::other(e.to_string())),
            })?;
        if self.disable_cpu_mem_arena {
            builder = builder
                .with_config_entry("session.disable_cpu_mem_arena", "1")
                .map_err(|e| EngineError::ModelLoadError {
                    path: model_path.to_string_lossy().into_owned(),
                    source: Box::new(std::io::Error::other(e.to_string())),
                })?;
        }
        if let Some(threads) = self.intra_op_threads {
            builder =
                builder
                    .with_intra_threads(threads)
                    .map_err(|e| EngineError::ModelLoadError {
                        path: model_path.to_string_lossy().into_owned(),
                        source: Box::new(std::io::Error::other(e.to_string())),
                    })?;
        }

        // When a shared Kapsl GPU pool is registered with ORT for this
        // device, opt into env allocators so this session's device memory is
        // carved out of the same pool as the GGUF KV cache.
        // An engine device this process cannot see has no CUDA ordinal: fail the
        // load instead of opening another GPU or taking the unpooled path.
        #[cfg_attr(not(feature = "onnx-cuda-pool"), allow(unused_variables))]
        let cuda_ordinal = if matches!(
            self.provider,
            ExecutionProvider::CUDA | ExecutionProvider::TensorRT
        ) {
            Some(cuda_ordinal_for_load(self.device_id, model_path)?)
        } else {
            None
        };
        #[cfg(feature = "onnx-cuda-pool")]
        if cuda_ordinal.is_some_and(crate::ort_pool_allocator::is_registered) {
            builder = builder
                .with_config_entry(crate::ort_pool_allocator::USE_ENV_ALLOCATORS_KEY, "1")
                .map_err(|e| EngineError::ModelLoadError {
                    path: model_path.to_string_lossy().into_owned(),
                    source: Box::new(std::io::Error::other(e.to_string())),
                })?;
            log::info!(
                "ONNX session (device {}) using shared Kapsl GPU pool allocator",
                self.device_id
            );
        }

        // Configure execution providers based on the selected backend
        let builder = match self.provider {
            ExecutionProvider::CUDA => {
                if !ort::execution_providers::CUDAExecutionProvider::default()
                    .is_available()
                    .unwrap_or(false)
                {
                    return Err(EngineError::Backend {
                        message:
                            "CUDA execution provider is not available. Please check your CUDA installation."
                                .to_string(),
                        source: None,
                    });
                }
                builder
                    .with_execution_providers(cuda_execution_providers(
                        false,
                        cuda_ordinal_for_load(self.device_id, model_path)?,
                    ))
                    .map_err(|e| EngineError::ModelLoadError {
                        path: model_path.to_string_lossy().into_owned(),
                        source: Box::new(std::io::Error::other(format!(
                            "the CUDA execution provider could not be registered, so ONNX Runtime \
                             would run this model on the CPU: {e}"
                        ))),
                    })?
            }
            ExecutionProvider::TensorRT => {
                if !ort::execution_providers::TensorRTExecutionProvider::default()
                    .is_available()
                    .unwrap_or(false)
                {
                    return Err(EngineError::Backend {
                        message: "TensorRT execution provider is not available.".to_string(),
                        source: None,
                    });
                }
                builder
                    .with_execution_providers(cuda_execution_providers(
                        true,
                        cuda_ordinal_for_load(self.device_id, model_path)?,
                    ))
                    .map_err(|e| EngineError::ModelLoadError {
                        path: model_path.to_string_lossy().into_owned(),
                        source: Box::new(std::io::Error::other(format!(
                            "neither the TensorRT nor the CUDA execution provider could be \
                             registered, so ONNX Runtime would run this model on the CPU: {e}"
                        ))),
                    })?
            }
            ExecutionProvider::DirectML => {
                #[cfg(target_os = "windows")]
                {
                    if !ort::execution_providers::DirectMLExecutionProvider::default()
                        .is_available()
                        .unwrap_or(false)
                    {
                        return Err(EngineError::Backend {
                            message: "DirectML execution provider is not available.".to_string(),
                            source: None,
                        });
                    }
                    builder
                        .with_execution_providers([
                            ort::execution_providers::DirectMLExecutionProvider::default()
                                .with_device_id(self.device_id)
                                .build(),
                        ])
                        .map_err(|e| EngineError::ModelLoadError {
                            path: model_path.to_string_lossy().into_owned(),
                            source: Box::new(std::io::Error::other(e.to_string())),
                        })?
                }
                #[cfg(not(target_os = "windows"))]
                {
                    return Err(EngineError::Backend {
                        message: "DirectML execution provider is only supported on Windows."
                            .to_string(),
                        source: None,
                    });
                }
            }
            ExecutionProvider::ROCm => {
                if !ort::execution_providers::ROCmExecutionProvider::default()
                    .is_available()
                    .unwrap_or(false)
                {
                    return Err(EngineError::Backend {
                        message: "ROCm execution provider is not available.".to_string(),
                        source: None,
                    });
                }
                builder
                    .with_execution_providers([
                        ort::execution_providers::ROCmExecutionProvider::default()
                            .with_device_id(self.device_id)
                            .build(),
                    ])
                    .map_err(|e| EngineError::ModelLoadError {
                        path: model_path.to_string_lossy().into_owned(),
                        source: Box::new(std::io::Error::other(e.to_string())),
                    })?
            }
            ExecutionProvider::OpenVINO => {
                if !ort::execution_providers::OpenVINOExecutionProvider::default()
                    .is_available()
                    .unwrap_or(false)
                {
                    return Err(EngineError::Backend {
                        message: "OpenVINO execution provider is not available.".to_string(),
                        source: None,
                    });
                }
                builder
                    .with_execution_providers([
                        ort::execution_providers::OpenVINOExecutionProvider::default().build(),
                    ])
                    .map_err(|e| EngineError::ModelLoadError {
                        path: model_path.to_string_lossy().into_owned(),
                        source: Box::new(std::io::Error::other(e.to_string())),
                    })?
            }
            ExecutionProvider::CoreML => {
                if !ort::execution_providers::CoreMLExecutionProvider::default()
                    .is_available()
                    .unwrap_or(false)
                {
                    return Err(EngineError::Backend {
                        message: "CoreML execution provider is not available.".to_string(),
                        source: None,
                    });
                }
                builder
                    .with_execution_providers([
                        ort::execution_providers::CoreMLExecutionProvider::default().build(),
                        // Keep CPU registered as a fallback for nodes CoreML cannot handle. Without
                        // this, ONNXRuntime will hard-fail on models that partially compile/run
                        // under CoreML (ex: plan-building failures for certain ops).
                        ort::execution_providers::CPUExecutionProvider::default().build(),
                    ])
                    .map_err(|e| EngineError::ModelLoadError {
                        path: model_path.to_string_lossy().into_owned(),
                        source: Box::new(std::io::Error::other(e.to_string())),
                    })?
            }
            ExecutionProvider::CPU => {
                // CPU is always available, nothing special to add
                builder
            }
        };

        // Finalize session from file
        builder
            .commit_from_file(model_path)
            .map_err(|e| EngineError::ModelLoadError {
                path: model_path.to_string_lossy().into_owned(),
                source: Box::new(std::io::Error::other(e.to_string())),
            })
    }
}

#[path = "tests.rs"]
mod onnx_tests;
