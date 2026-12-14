//! ONNX Runtime LLM execution and KV-state management.

/*
Reworked LLMEngine to detect model KV geometry at load time and use dynamic
num_layers / num_heads / head_dim instead of hard-coded constants.

This file is adapted from the original implementation and preserves the engine's
behavior while making the KV geometry configurable at model-load time.
*/

use crate::allocation_scope::{
    DeviceAllocationClass, DeviceAllocationScope, DeviceAllocationScopeGuard,
    DeviceAllocationScopeKind, DeviceAllocationScopeProvider,
};
use crate::block_manager::{BlockManager, SharedBlockAllocator};
use crate::kv_cache::{KvCache, KvCacheConfig};
use crate::llm_metrics::LLMMetrics;
use crate::onnx_session::{OnnxSessionConfigurator, OnnxSessionContext};
use crate::scheduler::{LLMScheduler, SchedulerConfig};
use crate::sequence::{Sequence, SequenceGroup};
use half::f16;
use kapsl_engine_api::EngineError;
#[cfg(feature = "onnx-cuda-pool")]
use kapsl_hal::gpu_arena::{PoolAllocationClass, PoolBackend, PoolOwner, PoolOwnerScope};
use ort::session::{builder::SessionBuilder, Session};
use ort::tensor::TensorElementType;
use ort::value::DynValue;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::global_scheduler::EngineHealth;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

/// The name of the label this engine's allocations carry in the runtime's
/// device pool.
pub const ONNX_POOL_BACKEND: &str = "onnx";

#[path = "onnx/batched_decode.rs"]
mod batched_decode;
#[path = "onnx/batched_prefill.rs"]
mod batched_prefill;
#[path = "onnx_binding.rs"]
mod binding_execution;
#[path = "onnx/device_kv.rs"]
mod device_kv;
#[path = "onnx/health.rs"]
mod health;
#[path = "onnx/kv_accounting.rs"]
mod kv_accounting;
#[path = "onnx/kv_tensors.rs"]
mod kv_tensors;
#[path = "onnx/load.rs"]
mod load;
#[path = "onnx/model_files.rs"]
mod model_files;
#[path = "onnx/pipeline_step.rs"]
mod pipeline_step;
#[path = "onnx/providers.rs"]
mod providers;
#[path = "onnx/run_loop.rs"]
mod run_loop;
#[path = "onnx/sampling.rs"]
mod sampling;
#[path = "onnx/settings.rs"]
mod settings;
#[path = "onnx/step.rs"]
mod step;

use device_kv::*;
use health::*;
use kv_tensors::*;
use model_files::*;
use providers::*;
use settings::*;

// === DEFAULTS (used until model loads and detection happens) ===
// These are conservative defaults; they will be overridden at load() time when
// the model declares its input shapes.
const DEFAULT_NUM_LAYERS: usize = 32;
const DEFAULT_NUM_HEADS: usize = 32;
const DEFAULT_HEAD_DIM: usize = 128;
const MAX_SEQ_LEN: usize = 4096;

/// Apply the adapter's session hook, then the SDK's allocation authority.
///
/// Scoped device sessions must take device memory from the governed
/// environment allocator. The SDK does not set ORT's
/// `session.disable_cpu_ep_fallback`: ONNX Runtime 1.23.2's CUDA provider
/// always leaves small shape-computation subgraphs to the CPU provider
/// (`GetCpuPreferredNodes`) and that option rejects any graph with a node on
/// the CPU provider, so it failed ordinary transformer exports on every GPU.
/// CPU-provider nodes use host memory only; host/device copies run on the
/// CUDA provider and allocate from the governed allocator. Whether a node may
/// run on the CPU provider depends on the ORT build the integration ships, so
/// that policy belongs to the integration's configurator. Provider selection
/// itself never falls back to the CPU for scoped sessions.
fn configure_adapter_session(
    mut builder: SessionBuilder,
    context: OnnxSessionContext<'_>,
    configurator: Option<&dyn OnnxSessionConfigurator>,
    use_env_allocators: bool,
    scoped_device_provider: bool,
) -> Result<SessionBuilder, EngineError> {
    if let Some(configurator) = configurator {
        builder = configurator.configure(builder, context)?;
    }
    // Apply the authority requirement last, even if the adapter supplied a
    // conflicting setting. A hook cannot opt a governed model out of it.
    if (use_env_allocators
        && matches!(
            context.provider.to_ascii_lowercase().as_str(),
            "cuda" | "tensorrt"
        ))
        || scoped_device_provider
    {
        builder = builder
            .with_config_entry("session.use_env_allocators", "1")
            .map_err(|error| EngineError::backend(error.to_string()))?;
    }
    Ok(builder)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvLayout {
    SeqFirst,
    HeadDimFirst,
}

struct PipelineStage {
    session: Session,
    input_names: HashSet<String>,
    input_shapes: HashMap<String, Vec<i64>>,
    input_types: HashMap<String, TensorElementType>,
}

/// Item used during batched prefill steps; lives at module level so the pool Vec
/// can be stored on LLMEngine and reused across calls without reallocating.
struct PrefillItem {
    group_arc: Arc<Mutex<SequenceGroup>>,
    seq_arc: Arc<Mutex<Sequence>>,
    seq_id: u64,
    input_tokens: Vec<u32>,
    input_len: usize,
    total_len: usize,
}

/// Item used during batched decode steps; lives at module level for the same reason.
struct BatchItem {
    group_arc: Arc<Mutex<SequenceGroup>>,
    seq_arc: Arc<Mutex<Sequence>>,
    seq_id: u64,
    input_token: u32,
    total_len: usize,
}

/// LLM engine: prepares inputs for ONNX Runtime and manages KV cache.
/// Captures model-declared input names and input shapes at load time and ensures
/// required past_key_values inputs exist (even as zero-length tensors) to satisfy graph ops.
pub struct LLMEngine {
    scheduler: LLMScheduler,
    request_rx: mpsc::Receiver<SequenceGroup>,
    sessions: HashMap<String, Arc<Mutex<Sequence>>>,
    session: Option<Session>,
    decode_session: Option<Session>,
    tokenizer: Option<Tokenizer>,
    tokenizer_path: Option<PathBuf>,
    model_path: Option<PathBuf>,
    provider_override: Option<String>,
    device_id_override: Option<i32>,
    device_ids_override: Option<Vec<i32>>,
    use_env_allocators: bool,
    memory_owner: Option<(u32, u32)>,
    allocation_scope_provider: Option<Arc<dyn DeviceAllocationScopeProvider>>,
    onnx_session_configurator: Option<Arc<dyn OnnxSessionConfigurator>>,
    allocation_scope_ids: Arc<AtomicU64>,
    pipeline_stages: Option<Vec<PipelineStage>>,

    // KV cache (recreated when model geometry detected)
    kv_cache: KvCache,
    kv_cache_config: KvCacheConfig,
    metrics: Arc<Mutex<LLMMetrics>>,

    _block_size: usize,
    next_sequence_id: AtomicU64,

    // Keep the set of input names the model declares: used to avoid sending unknown inputs.
    // Wrapped in Arc so per-step clone is O(1) pointer bump instead of deep copy.
    model_input_names: Arc<HashSet<String>>,
    // Keep the model-declared input shapes (if available) so we can construct zero-length tensors
    // that match the model's expected ranks when needed.
    model_input_shapes: Arc<HashMap<String, Vec<i64>>>,
    // Keep model-declared input element types so we can match expected dtypes.
    model_input_types: Arc<HashMap<String, TensorElementType>>,
    // Output names are needed by the CUDA I/O-binding path so only logits are
    // copied to the host while present KV stays on the device.
    model_output_names: Arc<HashSet<String>>,
    // Optional dedicated decode graph metadata. When present, single-token decode can run through
    // a smaller ONNX/CoreML session than the primary prefill graph.
    decode_model_input_names: Arc<HashSet<String>>,
    decode_model_input_shapes: Arc<HashMap<String, Vec<i64>>>,
    decode_model_input_types: Arc<HashMap<String, TensorElementType>>,
    decode_model_output_names: Arc<HashSet<String>>,
    // Cache of zero-length KV arrays keyed by name/dtype/shape to avoid reallocs.
    empty_kv_cache: HashMap<String, EmptyKvArray>,

    // Persistent ONNX KV values retained in CUDA memory through ORT I/O
    // binding. This path is active only for pooled CUDA/TensorRT sessions.
    device_kv_cache: HashMap<u64, DeviceKvSequence>,
    device_kv_enabled: bool,
    device_kv_device_id: i32,

    // Detected model geometry (set at load time). Defaults are used until detection.
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    /// The TensorRT profile's max sequence when the primary session uses a derived profile; requests past it are refused up front.
    trt_profile_max_seq: Option<usize>,
    max_session_tokens: usize,
    kv_layout: KvLayout,
    kv_admission_soft_limit_bytes: Option<usize>,
    /// Per-replica cap on KV cache total_blocks set by the auto-scaler.
    /// Overrides the value from metadata/env when set, so that memory is divided
    /// fairly across replicas sharing the same device.
    kv_blocks_cap: Option<usize>,
    /// TurboQuant KV-cache compression bit-width override (2–4). When set,
    /// takes precedence over metadata.json and KAPSL_LLM_KV_COMPRESSION_BITS.
    kv_compression_bits_override: Option<u8>,
    kv_admission_hard_limit_bytes: Option<usize>,
    // Detected vocabulary size (optional). Populated at load() when available.
    vocab_size: Option<usize>,
    // BOS token id to prepend when enabled by the tokenizer policy (optional).
    prepend_bos_token_id: Option<u32>,
    // Whether to use KV cache inputs/outputs. Some models export these but don't support non-zero past.
    use_kv_cache: bool,
    // Guard to avoid repeated in-loop recovery churn.
    coreml_cpu_fallback_attempted: bool,
    // Reusable workspace for KV packing in batched decode (avoids per-layer allocation).
    kv_workspace_key: Vec<f16>,
    kv_workspace_val: Vec<f16>,
    // Reusable workspace for logits modification (avoids per-sequence clone).
    logits_workspace: Vec<f32>,
    // Reusable Vec storage for per-batch items (avoids realloc on each batched step).
    prefill_items_pool: Vec<PrefillItem>,
    decode_items_pool: Vec<BatchItem>,

    // === Failure isolation ===
    // Wall-clock heartbeat (ms since epoch) bumped at the top of every run_loop
    // iteration; the watchdog reads it to detect a stuck loop.
    heartbeat: Arc<AtomicU64>,
    // Set false when the engine is dropped so its watchdog task can exit.
    watchdog_alive: Arc<AtomicBool>,
    // Consecutive execute_step failures; reset to 0 on a successful step.
    consecutive_errors: u32,
    // Whether the circuit breaker is currently tripped (failing fast).
    circuit_open: bool,
    // When the breaker tripped — used to allow a half-open trial after cooldown.
    circuit_opened_at: Option<Instant>,
    // Optional handle to report health into the cross-model scheduler.
    health_reporter: Option<EngineHealthReporter>,
    // Optional one-shot callback fired when the engine is dropped (its run_loop
    // task ended), so the runtime can fully deregister it. Distinct from the
    // watchdog's advisory `Dead` health, which can be transient/recoverable.
    death_notifier: Option<Box<dyn FnOnce() + Send>>,
}

impl Drop for LLMEngine {
    fn drop(&mut self) {
        // Stop the watchdog task and tell the scheduler this engine is gone, so
        // it stops budgeting work to it immediately. KV blocks are returned to
        // the shared pool by `BlockManager`'s own Drop.
        self.watchdog_alive.store(false, Ordering::Relaxed);
        if let Some(reporter) = self.health_reporter.as_ref() {
            reporter.report(EngineHealth::Dead);
        }
        // Notify the runtime so it can fully deregister this engine (registry,
        // live caps, cap rebalancing) — unambiguous because it fires exactly
        // once when the engine object is dropped.
        if let Some(notify) = self.death_notifier.take() {
            notify();
        }
    }
}

impl LLMEngine {
    fn enter_allocation_scope(
        &self,
        device_id: i32,
        allocation_class: DeviceAllocationClass,
        request_ids: &[u64],
    ) -> Result<Option<Box<dyn DeviceAllocationScopeGuard>>, EngineError> {
        if device_id < 0 {
            return Ok(None);
        }
        if !self.use_env_allocators {
            return if self.allocation_scope_provider.is_some() {
                Err(EngineError::backend(
                    "device allocation scope provider requires ORT environment allocators",
                ))
            } else {
                Ok(None)
            };
        }

        if let Some(provider) = self.allocation_scope_provider.as_ref() {
            let (model_id, replica_id) = self.memory_owner.ok_or_else(|| {
                EngineError::backend(
                    "device allocation scope provider requires a model/replica owner",
                )
            })?;
            let scope_id = self
                .allocation_scope_ids
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                    current.checked_add(1)
                })
                .map_err(|_| EngineError::backend("device allocation scope IDs exhausted"))?;
            let kind = match request_ids.len() {
                0 if allocation_class == DeviceAllocationClass::PersistentWeights => {
                    DeviceAllocationScopeKind::Model
                }
                0 => DeviceAllocationScopeKind::Replica,
                1 => DeviceAllocationScopeKind::Request,
                _ => DeviceAllocationScopeKind::RequestBatch,
            };
            let scope = DeviceAllocationScope {
                kind,
                scope_id,
                device_id: device_id as u32,
                model_id,
                replica_id,
                allocation_class,
                request_ids: request_ids.to_vec(),
            };
            debug_assert!(scope.is_well_formed());
            return provider.enter(&scope).map(Some).map_err(|error| {
                EngineError::backend(format!(
                    "establish governed device allocation scope: {error}"
                ))
            });
        }

        #[cfg(feature = "onnx-cuda-pool")]
        {
            let class = match allocation_class {
                DeviceAllocationClass::PersistentWeights => PoolAllocationClass::PersistentWeights,
                DeviceAllocationClass::KvCache => PoolAllocationClass::KvCache,
                DeviceAllocationClass::TransientWorkspace => {
                    PoolAllocationClass::TransientWorkspace
                }
                DeviceAllocationClass::BlockTable => PoolAllocationClass::BlockTable,
                DeviceAllocationClass::RequestTransient => PoolAllocationClass::RequestTransient,
                DeviceAllocationClass::Other => PoolAllocationClass::ExternallyOwned,
            };
            let backend = PoolBackend::from_static(ONNX_POOL_BACKEND);
            let owner = self.memory_owner.map_or_else(
                || PoolOwner::unattributed(backend, class),
                |(model_id, replica_id)| PoolOwner::new(backend, model_id, replica_id, class),
            );
            return Ok(Some(Box::new(PoolOwnerScope::enter(owner))));
        }

        #[cfg(not(feature = "onnx-cuda-pool"))]
        {
            Err(EngineError::backend(
                "ORT environment allocators require a device allocation scope provider",
            ))
        }
    }

    pub fn set_memory_owner(&mut self, model_id: u32, replica_id: u32) {
        self.memory_owner = Some((model_id, replica_id));
    }

    pub(crate) fn set_allocation_scope_provider(
        &mut self,
        provider: Arc<dyn DeviceAllocationScopeProvider>,
    ) {
        self.allocation_scope_provider = Some(provider);
    }

    pub(crate) fn set_onnx_session_configurator(
        &mut self,
        configurator: Option<Arc<dyn OnnxSessionConfigurator>>,
    ) {
        self.onnx_session_configurator = configurator;
    }

    pub(crate) fn set_allocation_scope_id_source(&mut self, scope_ids: Arc<AtomicU64>) {
        self.allocation_scope_ids = scope_ids;
    }

    fn allocation_request_ids(
        &self,
        groups: &[Arc<Mutex<SequenceGroup>>],
    ) -> Result<Vec<u64>, EngineError> {
        let mut request_ids = Vec::with_capacity(groups.len());
        for group in groups {
            match group.lock().unwrap().allocation_request_id {
                Some(request_id) => {
                    if !request_ids.contains(&request_id) {
                        request_ids.push(request_id);
                    }
                }
                None if self.allocation_scope_provider.is_some() => {
                    return Err(EngineError::backend(
                        "request-aware device allocation scope is missing an external request ID",
                    ));
                }
                None => {}
            }
        }
        Ok(request_ids)
    }

    fn get_empty_kv_value(
        &mut self,
        name: &str,
        dtype: TensorElementType,
        shape: &[usize],
    ) -> Result<DynValue, EngineError> {
        get_empty_kv_value_cached(&mut self.empty_kv_cache, name, dtype, shape)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scheduler_config: SchedulerConfig,
        block_size: usize,
        num_gpu_blocks: usize,
        request_rx: mpsc::Receiver<SequenceGroup>,
        metrics: Arc<Mutex<LLMMetrics>>,
        provider_override: Option<String>,
        device_id_override: Option<i32>,
        device_ids_override: Option<Vec<i32>>,
        use_env_allocators: bool,
    ) -> Self {
        let block_manager = BlockManager::new(num_gpu_blocks, block_size, 0);
        let scheduler = LLMScheduler::new(scheduler_config, block_manager);

        // Initialize kv_cache with defaults; will be replaced in load() if we detect geometry.
        let kv_cache = KvCache::new(
            DEFAULT_NUM_LAYERS,
            DEFAULT_NUM_HEADS,
            MAX_SEQ_LEN,
            DEFAULT_HEAD_DIM,
        );

        Self {
            scheduler,
            request_rx,
            sessions: HashMap::new(),
            session: None,
            decode_session: None,
            tokenizer: None,
            tokenizer_path: None,
            model_path: None,
            provider_override,
            device_id_override,
            device_ids_override,
            use_env_allocators,
            memory_owner: None,
            allocation_scope_provider: None,
            onnx_session_configurator: None,
            allocation_scope_ids: Arc::new(AtomicU64::new(1)),
            pipeline_stages: None,
            kv_cache,
            kv_cache_config: KvCacheConfig::default(),
            metrics,
            _block_size: block_size,
            next_sequence_id: AtomicU64::new(1),
            model_input_names: Arc::new(HashSet::new()),
            model_input_shapes: Arc::new(HashMap::new()),
            model_input_types: Arc::new(HashMap::new()),
            model_output_names: Arc::new(HashSet::new()),
            decode_model_input_names: Arc::new(HashSet::new()),
            decode_model_input_shapes: Arc::new(HashMap::new()),
            decode_model_input_types: Arc::new(HashMap::new()),
            decode_model_output_names: Arc::new(HashSet::new()),
            empty_kv_cache: HashMap::new(),
            device_kv_cache: HashMap::new(),
            device_kv_enabled: false,
            device_kv_device_id: 0,
            num_layers: DEFAULT_NUM_LAYERS,
            num_heads: DEFAULT_NUM_HEADS,
            head_dim: DEFAULT_HEAD_DIM,
            max_seq_len: MAX_SEQ_LEN,
            trt_profile_max_seq: None,
            max_session_tokens: MAX_SEQ_LEN * 4,
            kv_layout: KvLayout::SeqFirst,
            kv_admission_soft_limit_bytes: None,
            kv_admission_hard_limit_bytes: None,
            kv_blocks_cap: None,
            kv_compression_bits_override: None,
            vocab_size: None,
            prepend_bos_token_id: None,
            use_kv_cache: true,
            coreml_cpu_fallback_attempted: false,
            kv_workspace_key: Vec::new(),
            kv_workspace_val: Vec::new(),
            logits_workspace: Vec::new(),
            prefill_items_pool: Vec::new(),
            decode_items_pool: Vec::new(),
            heartbeat: Arc::new(AtomicU64::new(0)),
            watchdog_alive: Arc::new(AtomicBool::new(true)),
            consecutive_errors: 0,
            circuit_open: false,
            circuit_opened_at: None,
            health_reporter: None,
            death_notifier: None,
        }
    }

    /// Replace the private block allocator with a shared one so this engine
    /// draws from the same GPU KV block pool as other engines.
    ///
    /// Must be called **before** `load()`.  Engines sharing the same
    /// `SharedBlockAllocator` form a unified KV block pool: blocks freed by
    /// any engine become immediately available to all others.
    pub fn with_shared_pool(mut self, allocator: SharedBlockAllocator) -> Self {
        let block_size = self._block_size;
        let block_manager = BlockManager::new_shared(allocator, block_size);
        let scheduler = LLMScheduler::new(
            SchedulerConfig {
                max_num_batched_tokens: self.scheduler.config_max_num_batched_tokens(),
                max_num_seqs: self.scheduler.config_max_num_seqs(),
                max_paddings: self.scheduler.config_max_paddings(),
            },
            block_manager,
        );
        self.scheduler = scheduler;
        self
    }

    /// Cap the KV cache `total_blocks` to `cap` during the next `load()` call.
    /// Called by the runtime when creating additional replicas so that each
    /// replica receives a proportional share of the device's block budget.
    pub fn set_kv_blocks_cap(&mut self, cap: usize) {
        self.kv_blocks_cap = Some(cap);
    }

    /// Attach the runtime's live per-engine KV block quota so the block manager
    /// hard-enforces this engine's fair share of the shared pool. Call after
    /// `with_shared_pool` (which rebuilds the scheduler/block manager).
    pub fn set_live_kv_cap(&mut self, cap: Arc<AtomicUsize>) {
        self.scheduler.set_block_live_cap(cap);
    }

    /// Set the engine id used to stamp KV block ownership. Call after
    /// `with_shared_pool` so blocks drawn from the shared pool are traceable.
    pub fn set_block_engine_id(&mut self, engine_id: u32) {
        self.scheduler.set_block_engine_id(engine_id);
    }

    /// Override the TurboQuant KV-cache compression bit-width for this engine.
    /// Takes precedence over `metadata.json` and `KAPSL_LLM_KV_COMPRESSION_BITS`.
    /// `bits` must be 2, 3, or 4; other values are silently ignored.
    pub fn set_kv_compression_bits(&mut self, bits: u8) {
        if (2..=4).contains(&bits) {
            self.kv_compression_bits_override = Some(bits);
        }
    }

    pub fn is_loaded(&self) -> bool {
        (self.session.is_some() || self.pipeline_stages.is_some()) && self.tokenizer.is_some()
    }

    fn decode_model_input_names(&self) -> Arc<HashSet<String>> {
        if self.decode_session.is_some() {
            self.decode_model_input_names.clone()
        } else {
            self.model_input_names.clone()
        }
    }

    fn decode_model_input_shapes(&self) -> Arc<HashMap<String, Vec<i64>>> {
        if self.decode_session.is_some() {
            self.decode_model_input_shapes.clone()
        } else {
            self.model_input_shapes.clone()
        }
    }

    fn decode_model_input_types(&self) -> Arc<HashMap<String, TensorElementType>> {
        if self.decode_session.is_some() {
            self.decode_model_input_types.clone()
        } else {
            self.model_input_types.clone()
        }
    }

    fn decode_model_output_names(&self) -> Arc<HashSet<String>> {
        if self.decode_session.is_some() {
            self.decode_model_output_names.clone()
        } else {
            self.model_output_names.clone()
        }
    }
}

#[path = "engine_tests.rs"]
mod engine_tests;
