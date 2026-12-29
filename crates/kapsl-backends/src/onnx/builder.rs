//! `OnnxBackendBuilder`: the options an ONNX backend is created with.

use crate::env_util::read_env_flag;
use crate::memory_measure::{MemoryMeter, MeterConfig};
use crate::onnx::{
    effective_bucket_sessions, mapped_cuda_ordinal, read_env_u32, read_env_usize,
    BucketSessionState, ExecutionProvider, OnnxBackend, MODEL_PEAK_CONCURRENCY_ENV,
    NEXT_ONNX_EXTERNAL_ALLOCATION_ID, ORT_BUCKET_DIM_GRANULARITY_ENV, ORT_BUCKET_MAX_DIMS_ENV,
    ORT_DISABLE_CPU_MEM_ARENA_ENV, ORT_INTRA_OP_THREADS_ENV, ORT_MEMORY_PATTERN_ENV,
    ORT_SESSION_BUCKETS_ENV, ORT_SESSION_BUCKETS_MAX,
};
use kapsl_engine_api::EngineMetrics;
use ort::session::builder::GraphOptimizationLevel;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

#[derive(Debug)]
pub struct OnnxBackendBuilder {
    provider: ExecutionProvider,
    optimization_level: GraphOptimizationLevel,
    device_id: i32,
    memory_pattern: bool,
    disable_cpu_mem_arena: bool,
    max_bucket_sessions: usize,
    bucket_dim_granularity: usize,
    bucket_max_dims: usize,
    peak_concurrency_hint: Option<u32>,
    pub(super) intra_op_threads: Option<usize>,
    memory_owner: Option<(u32, u32)>,
}

impl OnnxBackendBuilder {
    pub fn new() -> Self {
        let memory_pattern = read_env_flag(ORT_MEMORY_PATTERN_ENV, true);
        let disable_cpu_mem_arena = read_env_flag(ORT_DISABLE_CPU_MEM_ARENA_ENV, false);
        let max_bucket_sessions = read_env_usize(ORT_SESSION_BUCKETS_ENV)
            .unwrap_or(4)
            .clamp(1, ORT_SESSION_BUCKETS_MAX);
        let bucket_dim_granularity = read_env_usize(ORT_BUCKET_DIM_GRANULARITY_ENV)
            .unwrap_or(64)
            .max(1);
        let bucket_max_dims = read_env_usize(ORT_BUCKET_MAX_DIMS_ENV).unwrap_or(4).max(1);
        let peak_concurrency_hint = read_env_u32(MODEL_PEAK_CONCURRENCY_ENV);
        let intra_op_threads =
            read_env_usize(ORT_INTRA_OP_THREADS_ENV).filter(|threads| *threads > 0);
        Self {
            provider: ExecutionProvider::CPU,
            optimization_level: GraphOptimizationLevel::Level3,
            device_id: 0,
            memory_pattern,
            disable_cpu_mem_arena,
            max_bucket_sessions,
            bucket_dim_granularity,
            bucket_max_dims,
            peak_concurrency_hint,
            intra_op_threads,
            memory_owner: None,
        }
    }

    pub fn with_provider(mut self, provider: ExecutionProvider) -> Self {
        self.provider = provider;
        self
    }

    pub fn with_optimization_level(mut self, opt_level: GraphOptimizationLevel) -> Self {
        self.optimization_level = opt_level;
        self
    }

    pub fn with_device_id(mut self, device_id: i32) -> Result<Self, String> {
        if device_id < 0 {
            return Err("Device ID must be non-negative".to_string());
        }
        self.device_id = device_id;
        Ok(self)
    }

    pub fn with_memory_pattern(mut self, enabled: bool) -> Self {
        self.memory_pattern = enabled;
        self
    }

    pub fn with_disable_cpu_mem_arena(mut self, disabled: bool) -> Self {
        self.disable_cpu_mem_arena = disabled;
        self
    }

    pub fn with_max_bucket_sessions(mut self, max_bucket_sessions: usize) -> Self {
        self.max_bucket_sessions = max_bucket_sessions.clamp(1, ORT_SESSION_BUCKETS_MAX);
        self
    }

    pub fn with_bucket_dim_granularity(mut self, bucket_dim_granularity: usize) -> Self {
        self.bucket_dim_granularity = bucket_dim_granularity.max(1);
        self
    }

    pub fn with_bucket_max_dims(mut self, bucket_max_dims: usize) -> Self {
        self.bucket_max_dims = bucket_max_dims.max(1);
        self
    }

    pub fn with_peak_concurrency_hint(mut self, peak_concurrency_hint: u32) -> Self {
        self.peak_concurrency_hint = Some(peak_concurrency_hint.max(1));
        self
    }

    /// Sets the intra-op thread count of every session this backend opens.
    ///
    /// Each session has its own thread pool, so a backend that opens several
    /// sessions (see [`Self::with_peak_concurrency_hint`]) runs this many
    /// threads in each of them. Without it every session takes one thread
    /// per physical core, whatever else runs on the host.
    pub fn with_intra_op_threads(mut self, threads: usize) -> Self {
        self.intra_op_threads = Some(threads.max(1));
        self
    }

    /// Attribute provider allocations to a stable runtime model replica.
    pub fn with_memory_owner(mut self, model_id: u32, replica_id: u32) -> Self {
        self.memory_owner = Some((model_id, replica_id));
        self
    }

    pub fn build(self) -> OnnxBackend {
        let level_value = match self.optimization_level {
            GraphOptimizationLevel::Disable => 0,
            GraphOptimizationLevel::Level1 => 1,
            GraphOptimizationLevel::Level2 => 2,
            GraphOptimizationLevel::Level3 => 3,
            GraphOptimizationLevel::All => 4,
        };
        OnnxBackend {
            session: Arc::new(RwLock::new(None)),
            bucket_sessions: Arc::new(RwLock::new(BucketSessionState::default())),
            model_path: Arc::new(RwLock::new(None)),
            loaded_model: Arc::new(RwLock::new(None)),
            provider: self.provider,
            optimization_level: level_value,
            device_id: self.device_id,
            memory_pattern: self.memory_pattern,
            disable_cpu_mem_arena: self.disable_cpu_mem_arena,
            max_bucket_sessions: effective_bucket_sessions(self.provider, self.max_bucket_sessions),
            bucket_dim_granularity: self.bucket_dim_granularity,
            bucket_max_dims: self.bucket_max_dims,
            peak_concurrency_hint: self.peak_concurrency_hint,
            intra_op_threads: self.intra_op_threads,
            metrics: Arc::new(RwLock::new(EngineMetrics::default())),
            metadata: Arc::new(RwLock::new(None)),
            warmed_up: Arc::new(AtomicBool::new(false)),
            external_allocation_id: format!(
                "onnx-session:{}:{}",
                self.device_id,
                NEXT_ONNX_EXTERNAL_ALLOCATION_ID.fetch_add(1, Ordering::Relaxed)
            ),
            memory_owner: self.memory_owner,
            meter: Arc::new(
                MemoryMeter::new(MeterConfig {
                    device_arena: matches!(
                        self.provider,
                        ExecutionProvider::CUDA | ExecutionProvider::TensorRT
                    )
                    .then(|| mapped_cuda_ordinal(self.device_id))
                    .flatten()
                    .map(|ordinal| (ort::memory::AllocationDevice::CUDA, ordinal)),
                    use_creation_rss: matches!(
                        self.provider,
                        ExecutionProvider::CPU | ExecutionProvider::CoreML
                    ),
                })
                .with_label(
                    self.memory_owner,
                    &format!("{:?}", self.provider).to_ascii_lowercase(),
                    self.device_id,
                ),
            ),
        }
    }
}

impl Default for OnnxBackendBuilder {
    fn default() -> Self {
        Self::new()
    }
}
