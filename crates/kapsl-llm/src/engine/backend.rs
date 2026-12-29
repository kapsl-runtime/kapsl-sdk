//! Engine API adapter for the ONNX LLM runtime.

use crate::allocation_scope::{with_inference_request_id, DeviceAllocationScopeProvider};
use crate::block_manager::SharedBlockAllocator;
use crate::global_scheduler::GlobalKvScheduler;

// parking_lot::Mutex does not poison on panic, so a crash in one engine's
// thread cannot propagate to other engines waiting on the scheduler lock.
type GlobalSchedulerMutex = parking_lot::Mutex<GlobalKvScheduler>;
use crate::llm_metrics::LLMMetrics;
use crate::onnx_session::OnnxSessionConfigurator;
use crate::sequence::SequenceGroup;
use futures::stream;
use kapsl_core::OnnxModelBytes;
use kapsl_engine_api::{BinaryTensorPacket, Engine, EngineError, EngineStream, InferenceRequest};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use tokio::runtime::Runtime;
use tokio::sync::mpsc;

#[path = "backend/engine_impl.rs"]
mod engine_impl;
#[path = "backend/model_config.rs"]
mod model_config;

use model_config::*;

fn shared_runtime() -> &'static Runtime {
    static SHARED_RT: OnceLock<Runtime> = OnceLock::new();
    SHARED_RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("failed to build shared runtime")
    })
}

static NEXT_LLM_EXTERNAL_ALLOCATION_ID: AtomicU64 = AtomicU64::new(1);

/// LLM Backend that bridges the Engine trait to the asynchronous LLMEngine loop
pub struct LLMBackend {
    request_tx: RwLock<Option<mpsc::Sender<SequenceGroup>>>,
    engine_done_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    metrics: Arc<Mutex<LLMMetrics>>,
    model_config: Arc<Mutex<ModelRuntimeConfig>>,
    provider_override: Option<String>,
    device_id_override: Option<i32>,
    device_ids_override: Option<Vec<i32>>,
    /// Opt CUDA/TensorRT sessions into allocators registered on the ORT environment.
    use_env_allocators: bool,
    /// Runtime model/replica identity propagated into ORT allocator scopes.
    memory_owner: Option<(u32, u32)>,
    /// Backend-neutral provider bridge for request-aware allocation scopes.
    allocation_scope_provider: Option<Arc<dyn DeviceAllocationScopeProvider>>,
    onnx_session_configurator: Option<Arc<dyn OnnxSessionConfigurator>>,
    /// Monotonic scope identity retained across unload/reload cycles.
    allocation_scope_ids: Arc<AtomicU64>,
    /// Optional shared block pool.  When set, the engine draws from this pool
    /// instead of a private allocator, enabling unified KV memory across models.
    shared_pool: Option<SharedBlockAllocator>,
    /// Optional per-replica cap on KV cache total_blocks. Set by the runtime
    /// when scaling to multiple replicas to divide the block budget fairly.
    kv_blocks_cap: Option<usize>,
    /// TurboQuant KV-cache compression bit-width (2, 3, or 4). When set,
    /// overrides any value from metadata.json / KAPSL_LLM_KV_COMPRESSION_BITS.
    kv_compression_bits: Option<u8>,
    /// Global KV admission gate shared across all backends on the same runtime.
    /// When set, every `infer_stream` call must successfully reserve tokens
    /// before the request is enqueued.  Tokens are released when the stream
    /// completes (naturally, on error, or on drop/cancellation).
    global_scheduler: Option<Arc<GlobalSchedulerMutex>>,
    /// Stable engine ID assigned by `SharedKvStateInner::attach_engine`.
    /// Used as the key for `GlobalKvScheduler::try_reserve_tokens`.
    engine_id: u32,
    /// Live per-engine KV block cap shared with the runtime scheduler.
    /// The runtime updates this atomic when engines are added or removed so
    /// that block-level limits rebalance without requiring engine restarts.
    live_kv_cap: Option<Arc<AtomicUsize>>,
    /// Optional callback invoked with this backend's `engine_id` when its engine
    /// task ends (drops), so the runtime can fully deregister the dead engine.
    on_engine_death: Option<Arc<dyn Fn(u32) + Send + Sync>>,
    external_allocation_id: String,
    /// The bytes of the model while one is loaded.
    loaded_model: Mutex<Option<OnnxModelBytes>>,
}

/// RAII guard that returns a token reservation to `GlobalKvScheduler` when
/// dropped.  Created in `infer_stream` and held for the stream's lifetime, so
/// the budget is reclaimed whether the stream ends normally, errors, or is
/// cancelled by the caller dropping the future.
struct GlobalTokenGuard {
    scheduler: Arc<GlobalSchedulerMutex>,
    engine_id: u32,
    tokens: usize,
}

impl Drop for GlobalTokenGuard {
    fn drop(&mut self) {
        self.scheduler
            .lock()
            .complete_tokens(self.engine_id, self.tokens);
    }
}

impl LLMBackend {
    /// Translate the engine metadata convention (smaller values are more
    /// important) into the ONNX sequence scheduler convention (larger values
    /// are more important). Unstamped direct SDK calls retain the historical
    /// normal-priority value of zero.
    fn sequence_priority(request: &InferenceRequest) -> u8 {
        request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.priority)
            .map(|priority| u8::MAX.saturating_sub(priority))
            .unwrap_or(0)
    }

    pub fn new() -> Self {
        Self {
            request_tx: RwLock::new(None),
            engine_done_rx: Mutex::new(None),
            metrics: Arc::new(Mutex::new(LLMMetrics::default())),
            model_config: Arc::new(Mutex::new(ModelRuntimeConfig {
                prompt_template: None,
                sampling: default_sampling_params(),
            })),
            provider_override: None,
            device_id_override: None,
            device_ids_override: None,
            use_env_allocators: false,
            memory_owner: None,
            allocation_scope_provider: None,
            onnx_session_configurator: None,
            allocation_scope_ids: Arc::new(AtomicU64::new(1)),
            shared_pool: None,
            kv_blocks_cap: None,
            kv_compression_bits: None,
            global_scheduler: None,
            engine_id: 0,
            live_kv_cap: None,
            on_engine_death: None,
            external_allocation_id: format!(
                "llm-ort:{}",
                NEXT_LLM_EXTERNAL_ALLOCATION_ID.fetch_add(1, Ordering::Relaxed)
            ),
            loaded_model: Mutex::new(None),
        }
    }

    /// Register a callback invoked with this backend's `engine_id` when its
    /// engine task ends, so the runtime can deregister the dead engine.
    pub fn with_on_engine_death(mut self, cb: Arc<dyn Fn(u32) + Send + Sync>) -> Self {
        self.on_engine_death = Some(cb);
        self
    }

    /// Attach a shared block allocator so this backend draws from a unified
    /// KV pool shared with other `LLMBackend` instances on the same device.
    pub fn with_shared_pool(mut self, allocator: SharedBlockAllocator) -> Self {
        self.shared_pool = Some(allocator);
        self
    }

    /// Set a per-replica cap on KV cache total_blocks. The runtime calls this
    /// when spawning additional replicas so the block budget is divided fairly
    /// across all engines on the same device.
    pub fn with_kv_blocks_cap(mut self, cap: usize) -> Self {
        self.kv_blocks_cap = Some(cap);
        self
    }

    /// Enable TurboQuant KV-cache compression at `bits` bits per value (2–4).
    /// Overrides the value in `metadata.json` and `KAPSL_LLM_KV_COMPRESSION_BITS`.
    pub fn with_kv_compression_bits(mut self, bits: u8) -> Self {
        self.kv_compression_bits = Some(bits);
        self
    }

    /// Make CUDA/TensorRT sessions use allocators registered on the shared ORT
    /// environment. The runtime enables this only after registering its stable
    /// device pool.
    pub fn with_env_allocators(mut self, enabled: bool) -> Self {
        self.use_env_allocators = enabled;
        self
    }

    /// Let an integration configure providers and per-model ONNX options.
    /// Governed allocator and no-CPU-fallback requirements are applied after
    /// the hook returns. See [`OnnxSessionConfigurator`] for the load contract.
    pub fn with_onnx_session_configurator(
        mut self,
        configurator: Arc<dyn OnnxSessionConfigurator>,
    ) -> Self {
        self.onnx_session_configurator = Some(configurator);
        self
    }

    /// Attribute ONNX provider allocations to a stable model replica.
    pub fn with_memory_owner(mut self, model_id: u32, replica_id: u32) -> Self {
        self.memory_owner = Some((model_id, replica_id));
        self
    }

    /// Route provider allocations through an adapter-owned, request-aware
    /// scope implementation.
    ///
    /// This also enables the ORT environment allocator and records the stable
    /// model/replica identity supplied to every scope. The provider must fail
    /// closed if it cannot establish the requested context. CUDA/TensorRT
    /// availability is validated from the loaded ORT runtime, legacy provider
    /// pack discovery is bypassed because the caller owns that validation, and
    /// an unavailable provider fails the load instead of selecting the CPU
    /// provider. Nodes that ORT itself places on the CPU provider, such as
    /// CUDA's shape-computation subgraphs, stay allowed unless the session
    /// configurator sets `session.disable_cpu_ep_fallback`. Inference through a
    /// configured provider must use
    /// [`Self::infer_stream_with_allocation_request_id`]; an unstamped request
    /// is rejected before provider execution.
    pub fn with_device_allocation_scope_provider(
        mut self,
        model_id: u32,
        replica_id: u32,
        provider: Arc<dyn DeviceAllocationScopeProvider>,
    ) -> Self {
        self.use_env_allocators = true;
        self.memory_owner = Some((model_id, replica_id));
        self.allocation_scope_provider = Some(provider);
        self
    }

    /// Start a streaming request with the exact external request identity used
    /// for governed device-allocation ownership.
    pub fn infer_stream_with_allocation_request_id(
        &self,
        request: &InferenceRequest,
        allocation_request_id: u64,
    ) -> EngineStream {
        if allocation_request_id == 0 {
            return Box::pin(stream::once(async {
                Err(EngineError::invalid_input(
                    "allocation request ID must be non-zero",
                ))
            }));
        }
        with_inference_request_id(allocation_request_id, || self.infer_stream(request))
    }

    /// Run a one-shot request with the exact external request identity used
    /// for governed device-allocation ownership.
    pub fn infer_with_allocation_request_id(
        &self,
        request: &InferenceRequest,
        allocation_request_id: u64,
    ) -> Result<BinaryTensorPacket, EngineError> {
        if allocation_request_id == 0 {
            return Err(EngineError::invalid_input(
                "allocation request ID must be non-zero",
            ));
        }
        with_inference_request_id(allocation_request_id, || self.infer(request))
    }

    /// Attach a live KV block cap updated by the runtime on engine join/leave.
    ///
    /// When set, `infer_stream` reads the current cap value and injects it into
    /// the `GlobalKvScheduler` budget calculation on each admission check, so
    /// that the effective block limit tracks the live fleet without an engine
    /// restart.
    pub fn with_live_kv_cap(mut self, cap: Arc<AtomicUsize>) -> Self {
        if let Some(scheduler) = self.global_scheduler.as_ref() {
            scheduler
                .lock()
                .register_block_cap(self.engine_id, cap.clone());
        }
        self.live_kv_cap = Some(cap);
        self
    }

    /// Attach the global KV admission gate.
    ///
    /// Once set, every call to `infer_stream` will call
    /// `GlobalKvScheduler::try_reserve_tokens` before enqueuing the request.
    /// If the global budget is exhausted the request is rejected immediately
    /// with `EngineError::overloaded` rather than silently queuing and
    /// potentially OOM-ing the device.
    pub fn with_global_scheduler(
        mut self,
        scheduler: Arc<GlobalSchedulerMutex>,
        engine_id: u32,
    ) -> Self {
        self.global_scheduler = Some(scheduler);
        self.engine_id = engine_id;
        if let (Some(scheduler), Some(cap)) =
            (self.global_scheduler.as_ref(), self.live_kv_cap.as_ref())
        {
            scheduler
                .lock()
                .register_block_cap(self.engine_id, cap.clone());
        }
        self
    }

    /// This engine's current health as the `EngineMetrics` code: 0 = healthy,
    /// 1 = degraded, 2 = dead. Reads the cross-model scheduler's per-engine
    /// health; defaults to healthy when no scheduler is attached.
    fn engine_health_code(&self) -> u8 {
        use crate::global_scheduler::EngineHealth;
        match self
            .global_scheduler
            .as_ref()
            .and_then(|s| s.lock().health_of(self.engine_id))
        {
            Some(EngineHealth::Degraded) => 1,
            Some(EngineHealth::Dead) => 2,
            _ => 0,
        }
    }

    pub fn with_device(provider: String, device_id: i32) -> Self {
        let mut backend = Self::new();
        backend.provider_override = Some(provider);
        backend.device_id_override = Some(device_id);
        backend
    }

    pub fn with_devices(provider: String, device_ids: Vec<i32>) -> Self {
        let mut backend = Self::new();
        backend.provider_override = Some(provider);
        backend.device_ids_override = Some(device_ids);
        backend
    }

    pub fn with_device_id(device_id: i32) -> Self {
        let mut backend = Self::new();
        backend.device_id_override = Some(device_id);
        backend
    }

    pub fn with_device_ids(device_ids: Vec<i32>) -> Self {
        let mut backend = Self::new();
        backend.device_ids_override = Some(device_ids);
        backend
    }

    fn cuda_device_ids(&self) -> Vec<usize> {
        let uses_cuda = self
            .provider_override
            .as_deref()
            .map(|provider| {
                provider.eq_ignore_ascii_case("cuda") || provider.eq_ignore_ascii_case("tensorrt")
            })
            .unwrap_or_else(|| {
                self.device_id_override.is_some() || self.device_ids_override.is_some()
            });
        if !uses_cuda {
            return Vec::new();
        }
        let mut devices = self
            .device_ids_override
            .clone()
            .or_else(|| self.device_id_override.map(|device_id| vec![device_id]))
            .unwrap_or_else(|| vec![0]);
        devices.retain(|device_id| *device_id >= 0);
        devices.sort_unstable();
        devices.dedup();
        devices
            .into_iter()
            .map(|device_id| device_id as usize)
            .collect()
    }
}

impl Default for LLMBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use kapsl_engine_api::TensorDtype;
    use std::path::PathBuf;

    #[test]
    fn test_tokenizer_standalone() {
        let tokenizer_path = PathBuf::from("../../models/deepseek/tokenizer.json");
        if !tokenizer_path.exists() {
            return;
        }
        use tokenizers::Tokenizer;
        let tokenizer = Tokenizer::from_file(&tokenizer_path).expect("Failed to load tokenizer");
        let prompt = "Explain quantum physics in one sentence.";
        let encoded = tokenizer.encode(prompt, true).expect("Failed to tokenize");
        let ids = encoded.get_ids();
        let tokens = encoded.get_tokens();
        println!("Prompt: {}", prompt);
        println!("IDs: {:?}", ids);
        println!("Tokens: {:?}", tokens);
        assert!(ids.len() > 1);
    }

    #[tokio::test]
    async fn test_llm_backend_load() {
        let _ = env_logger::builder().is_test(true).try_init();
        // Only run if model exists
        let model_path = PathBuf::from("../../models/deepseek/model_q4f16.onnx");
        if !model_path.exists() {
            log::warn!(
                "Skipping test because model does not exist at {:?}",
                model_path
            );
            return;
        }

        let mut backend = LLMBackend::new();
        let result = backend.load(&model_path).await;
        assert!(result.is_ok());

        // Test health check
        assert!(backend.health_check().is_ok());

        // Test inference stream
        let request = InferenceRequest {
            input: BinaryTensorPacket {
                shape: vec![1, 1],
                dtype: TensorDtype::Utf8,
                data: "H".as_bytes().to_vec(),
            },
            additional_inputs: Vec::new(),
            session_id: None,
            metadata: None,
            cancellation: None,
        };

        let mut stream = backend.infer_stream(&request);
        let mut text = String::new();
        while let Some(packet_res) = stream.next().await {
            assert!(packet_res.is_ok());
            let packet = packet_res.unwrap();
            let chunk = String::from_utf8_lossy(&packet.data);
            print!("{}", chunk);
            text.push_str(&chunk);
        }

        assert!(!text.is_empty());
        println!("\nGenerated text: {}", text);
    }
}

#[path = "llm_backend_tests.rs"]
mod llm_backend_tests;
