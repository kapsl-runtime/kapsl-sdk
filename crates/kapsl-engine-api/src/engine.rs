//! The `Engine` trait every backend implements, its boxed form, and the
//! model information and stream types it returns.

use crate::{
    BatchingPolicy, BinaryTensorPacket, EngineError, EngineMetrics, ExternalDeviceMemoryReport,
    InferenceRequest, MemoryAllocationClass, MemoryDomain, MemoryReport, OpenAiWireRequest,
    OpenAiWireResponse, OpenAiWireStreamResponse, RequestMemoryAdmission,
};
use async_trait::async_trait;
use futures::stream::Stream;
use futures::StreamExt;
use kapsl_kv_abi::{KvBackendCapabilities, KvTopology};
use serde::{Deserialize, Serialize};
use std::pin::Pin;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineModelInfo {
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    pub input_shapes: Vec<Vec<i64>>,
    pub output_shapes: Vec<Vec<i64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_dtypes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_dtypes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub framework: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_concurrency: Option<u32>,
}

pub type EngineStream = Pin<Box<dyn Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>>;

#[async_trait]
pub trait Engine: Send + Sync {
    /// Report how deeply this backend participates in Kapsl's KV memory plane.
    ///
    /// The default is deliberately conservative: ordinary inference backends
    /// and OpenAI-compatible endpoints are routable but remain unmanaged until
    /// they implement the versioned KV participant contract.
    fn kv_capabilities(&self) -> KvBackendCapabilities {
        KvBackendCapabilities::unmanaged()
    }

    /// Report the loaded model's cache-group topology when structured KV
    /// metadata is available. Opaque and unmanaged backends return `None`.
    fn kv_topology(&self) -> Option<KvTopology> {
        None
    }

    /// Report memory expected during `load` across every memory domain.
    ///
    /// Legacy backends automatically map their external CUDA report into this
    /// representation. New implementations should override this method when
    /// they also own host, pinned, mapped, or non-CUDA provider memory.
    fn planned_memory(&self, model_path: &std::path::Path) -> Result<MemoryReport, EngineError> {
        self.planned_external_device_memory(model_path)
            .map(Into::into)
    }

    /// Report external device allocations expected during `load`.
    ///
    /// The default is empty for CPU backends and legacy implementations. The
    /// runtime still observes CUDA free-memory deltas as a conservative fallback.
    fn planned_external_device_memory(
        &self,
        _model_path: &std::path::Path,
    ) -> Result<ExternalDeviceMemoryReport, EngineError> {
        Ok(ExternalDeviceMemoryReport::default())
    }

    /// Load model weights and prepare runtime state.
    async fn load(&mut self, model_path: &std::path::Path) -> Result<(), EngineError>;

    /// Report the external device allocations currently held by this backend.
    ///
    /// Backends should return an empty report after `unload` has synchronously
    /// released those allocations.
    fn actual_external_device_memory(&self) -> ExternalDeviceMemoryReport {
        ExternalDeviceMemoryReport::default()
    }

    /// Report memory currently retained by this backend across all domains.
    fn actual_memory(&self) -> MemoryReport {
        self.actual_external_device_memory().into()
    }

    /// Report the transient memory Kapsl should reserve while one request is
    /// active. The default covers materialized host input tensors; backends can
    /// add pinned staging, mapped buffers, outputs, and execution workspace.
    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        let bytes = request
            .additional_inputs
            .iter()
            .map(|input| input.tensor.data.len())
            .fold(request.input.data.len(), usize::saturating_add);
        MemoryReport::single(
            "request:materialized-inputs",
            MemoryDomain::Host,
            MemoryAllocationClass::RequestTransient,
            bytes,
        )
    }

    /// Run one request under a runtime-provided memory admission hook.
    ///
    /// The default acquires immediately before inference. Self-scheduling
    /// backends may override this to enqueue the hook and acquire it only when
    /// they assign an execution slot, but must hold the returned guard until
    /// all backing memory for that slot has been released.
    fn infer_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let _guard = admission.acquire()?;
        self.infer(request)
    }

    /// Run a single inference request and return the output tensor.
    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError>;

    /// Whether this engine accepts protocol-native OpenAI wire operations.
    fn supports_openai_wire(&self) -> bool {
        false
    }

    /// Report transient memory held while one protocol-native OpenAI request
    /// is active. The default accounts for the normalized serialized body;
    /// managed backends can add staging, block-table, or request-scoped KV
    /// rows when those are not already covered by persistent capacity.
    fn planned_openai_wire_request_memory(&self, request: &OpenAiWireRequest) -> MemoryReport {
        MemoryReport::single(
            "request:openai-wire-body",
            MemoryDomain::Host,
            MemoryAllocationClass::RequestTransient,
            request.body.len(),
        )
    }

    /// Run one protocol-native OpenAI request under a runtime-provided memory
    /// admission hook. The guard remains live until the complete response has
    /// been received from the backend.
    async fn infer_openai_wire_with_memory_admission(
        &self,
        request: &OpenAiWireRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<OpenAiWireResponse, EngineError> {
        let _guard = admission.acquire()?;
        self.infer_openai_wire(request).await
    }

    /// Forward one validated OpenAI operation without translating its JSON
    /// response into tensors. Public ingress policy and replica selection run
    /// before this engine boundary.
    async fn infer_openai_wire(
        &self,
        _request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, EngineError> {
        Err(EngineError::backend(
            "engine does not support protocol-native OpenAI requests",
        ))
    }

    /// Start one OpenAI SSE relay. Returning the response head separately lets
    /// the public route preserve an upstream non-2xx status before committing
    /// the downstream body stream.
    async fn infer_openai_wire_stream(
        &self,
        _request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        Err(EngineError::backend(
            "engine does not support protocol-native OpenAI streams",
        ))
    }

    /// Start one protocol-native OpenAI stream under a runtime-provided memory
    /// admission hook. The guard is captured by the returned stream and is
    /// released only on completion or downstream cancellation/drop.
    async fn infer_openai_wire_stream_with_memory_admission(
        &self,
        request: &OpenAiWireRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        let guard = admission.acquire()?;
        let response = self.infer_openai_wire_stream(request).await?;
        Ok(OpenAiWireStreamResponse {
            head: response.head,
            body: Box::pin(response.body.map(move |item| {
                let _hold = &guard;
                item
            })),
        })
    }

    /// Run a batch of inference requests.
    fn infer_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        requests.iter().map(|req| self.infer(req)).collect()
    }

    /// Maximum number of independent requests this engine can coalesce into a
    /// single batched execution via [`Engine::infer_batch`].
    ///
    /// Returns 1 when batching is unsupported or unprofitable (the default), so
    /// the scheduler dispatches requests one at a time. Backends that implement
    /// a real (non-serial) `infer_batch` — e.g. an ONNX model with a dynamic
    /// batch dimension — return a value > 1 so the scheduler's micro-batcher
    /// coalesces pending requests before dispatch.
    fn max_batch(&self) -> usize {
        1
    }

    /// Whether this backend performs its own internal batching over concurrent
    /// requests (e.g. an autoregressive LLM that continuously batches active
    /// sequences at the decode step).
    ///
    /// Returns `false` by default. When `true`, the scheduler must NOT coalesce
    /// this backend's requests via [`Engine::infer_batch`] — doing so would run
    /// a request-level batch to completion in one call and fight the backend's
    /// own continuous batcher, reintroducing head-of-line blocking. Instead the
    /// scheduler dispatches such requests individually and lets the backend
    /// multiplex them, gating concurrency by the backend's published occupancy
    /// (see [`Engine::metrics`]). A self-batching backend therefore keeps
    /// [`Engine::max_batch`] at 1.
    fn self_batches(&self) -> bool {
        false
    }

    /// Explicit batching/admission contract for this backend.
    ///
    /// The default preserves legacy behavior by deriving the policy from
    /// `max_batch()` and `self_batches()`. Backends and wrappers should override
    /// this when they need to preserve richer policy details.
    fn batching_policy(&self) -> BatchingPolicy {
        BatchingPolicy::from_legacy(self.max_batch(), self.self_batches())
    }

    /// Run a streaming inference request.
    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream;

    /// Stream one request under a runtime-provided memory admission hook.
    ///
    /// The default acquires before constructing the stream and retains the
    /// guard until the stream completes or is dropped. Self-scheduling
    /// backends can override this to acquire at their internal slot boundary.
    fn infer_stream_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> EngineStream {
        let guard = match admission.acquire() {
            Ok(guard) => guard,
            Err(error) => return Box::pin(futures::stream::once(async move { Err(error) })),
        };
        Box::pin(self.infer_stream(request).map(move |item| {
            let _hold = &guard;
            item
        }))
    }

    /// Warm up the model runtime before serving requests.
    async fn warmup(&self) -> Result<(), EngineError> {
        Ok(())
    }

    /// Release any held resources.
    fn unload(&mut self);

    /// Report the latest metrics snapshot.
    fn metrics(&self) -> EngineMetrics;

    /// Report model metadata when available.
    fn model_info(&self) -> Option<EngineModelInfo> {
        None
    }

    /// Check if the model is healthy.
    fn health_check(&self) -> Result<(), EngineError>;

    /// Whether this backend supports live weight hot-swap.
    fn supports_swap(&self) -> bool {
        false
    }

    /// Whether this backend currently has weights staged in CPU RAM and ready
    /// for a `swap()` call.  Always `false` for backends that don't support swap.
    fn is_staged(&self) -> bool {
        false
    }

    /// Pre-load a model from `path` into CPU staging RAM so a future `swap()`
    /// only needs the PCIe transfer, not the disk read.
    async fn stage(&self, _path: &std::path::Path) -> Result<(), EngineError> {
        Err(EngineError::backend(
            "hot-swap staging not supported by this backend",
        ))
    }

    /// Atomically replace the live GPU weights with the previously staged model.
    /// All active sessions are invalidated; in-flight requests must be drained
    /// by the caller before calling this.
    async fn swap(&self) -> Result<(), EngineError> {
        Err(EngineError::backend(
            "hot-swap not supported by this backend",
        ))
    }
}

#[async_trait]
impl Engine for Box<dyn Engine> {
    fn kv_capabilities(&self) -> KvBackendCapabilities {
        (**self).kv_capabilities()
    }

    fn kv_topology(&self) -> Option<KvTopology> {
        (**self).kv_topology()
    }

    fn planned_memory(&self, model_path: &std::path::Path) -> Result<MemoryReport, EngineError> {
        (**self).planned_memory(model_path)
    }

    fn planned_external_device_memory(
        &self,
        model_path: &std::path::Path,
    ) -> Result<ExternalDeviceMemoryReport, EngineError> {
        (**self).planned_external_device_memory(model_path)
    }

    async fn load(&mut self, model_path: &std::path::Path) -> Result<(), EngineError> {
        (**self).load(model_path).await
    }

    fn actual_external_device_memory(&self) -> ExternalDeviceMemoryReport {
        (**self).actual_external_device_memory()
    }

    fn actual_memory(&self) -> MemoryReport {
        (**self).actual_memory()
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        (**self).planned_request_memory(request)
    }

    fn infer_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<BinaryTensorPacket, EngineError> {
        (**self).infer_with_memory_admission(request, admission)
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        (**self).infer(request)
    }

    fn supports_openai_wire(&self) -> bool {
        (**self).supports_openai_wire()
    }

    fn planned_openai_wire_request_memory(&self, request: &OpenAiWireRequest) -> MemoryReport {
        (**self).planned_openai_wire_request_memory(request)
    }

    async fn infer_openai_wire_with_memory_admission(
        &self,
        request: &OpenAiWireRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<OpenAiWireResponse, EngineError> {
        (**self)
            .infer_openai_wire_with_memory_admission(request, admission)
            .await
    }

    async fn infer_openai_wire(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, EngineError> {
        (**self).infer_openai_wire(request).await
    }

    async fn infer_openai_wire_stream(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        (**self).infer_openai_wire_stream(request).await
    }

    async fn infer_openai_wire_stream_with_memory_admission(
        &self,
        request: &OpenAiWireRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        (**self)
            .infer_openai_wire_stream_with_memory_admission(request, admission)
            .await
    }

    fn infer_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        (**self).infer_batch(requests)
    }

    fn max_batch(&self) -> usize {
        (**self).max_batch()
    }

    fn self_batches(&self) -> bool {
        (**self).self_batches()
    }

    fn batching_policy(&self) -> BatchingPolicy {
        (**self).batching_policy()
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        (**self).infer_stream(request)
    }

    fn infer_stream_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> EngineStream {
        (**self).infer_stream_with_memory_admission(request, admission)
    }

    async fn warmup(&self) -> Result<(), EngineError> {
        (**self).warmup().await
    }

    fn unload(&mut self) {
        (**self).unload()
    }

    fn metrics(&self) -> EngineMetrics {
        (**self).metrics()
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        (**self).model_info()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        (**self).health_check()
    }

    fn supports_swap(&self) -> bool {
        (**self).supports_swap()
    }

    fn is_staged(&self) -> bool {
        (**self).is_staged()
    }

    async fn stage(&self, path: &std::path::Path) -> Result<(), EngineError> {
        (**self).stage(path).await
    }

    async fn swap(&self) -> Result<(), EngineError> {
        (**self).swap().await
    }
}

pub type EngineHandle = Arc<dyn Engine>;
