use super::*;
use crate::request::Request;
use async_trait::async_trait;
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, Engine, EngineError, EngineMetrics, EngineStream,
    InferenceRequest, OpenAiWireEndpoint, OpenAiWireFormat, OpenAiWireMetadata, OpenAiWireRequest,
    OpenAiWireResponse, OpenAiWireResponseHead, OpenAiWireStreamResponse, TensorDtype,
};
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use tokio::sync::oneshot;

mod gpu_executor;
mod queue;
mod stream_and_wire;
mod workers;

struct MockEngine {
    metrics: EngineMetrics,
}

impl MockEngine {
    fn new(metrics: EngineMetrics) -> Self {
        Self { metrics }
    }
}

#[async_trait]
impl Engine for MockEngine {
    async fn load(&mut self, _model_path: &std::path::Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let output = Ok(request.input.clone());
        Box::pin(futures::stream::once(async move { output }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        self.metrics.clone()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// Engine that advertises batching (`max_batch() > 1`) and records the size of
/// every dispatched call, so tests can assert the executor coalesced requests.
struct BatchRecordingEngine {
    calls: Arc<std::sync::Mutex<Vec<usize>>>,
    max_batch: usize,
    self_batches: bool,
    policy_queue_delay_ms: Option<u64>,
}

impl BatchRecordingEngine {
    fn new(calls: Arc<std::sync::Mutex<Vec<usize>>>, max_batch: usize) -> Self {
        Self {
            calls,
            max_batch,
            self_batches: false,
            policy_queue_delay_ms: None,
        }
    }

    fn new_with_policy_delay(
        calls: Arc<std::sync::Mutex<Vec<usize>>>,
        max_batch: usize,
        queue_delay_ms: u64,
    ) -> Self {
        Self {
            calls,
            max_batch,
            self_batches: false,
            policy_queue_delay_ms: Some(queue_delay_ms),
        }
    }

    /// A backend that advertises batching capacity yet self-batches internally,
    /// so the executor must dispatch each request individually anyway.
    fn new_self_batching(calls: Arc<std::sync::Mutex<Vec<usize>>>, max_batch: usize) -> Self {
        Self {
            calls,
            max_batch,
            self_batches: true,
            policy_queue_delay_ms: None,
        }
    }
}

#[async_trait]
impl Engine for BatchRecordingEngine {
    async fn load(&mut self, _model_path: &std::path::Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.calls.lock().unwrap().push(1);
        Ok(request.input.clone())
    }

    fn infer_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        self.calls.lock().unwrap().push(requests.len());
        Ok(requests.iter().map(|req| req.input.clone()).collect())
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn self_batches(&self) -> bool {
        self.self_batches
    }

    fn batching_policy(&self) -> BatchingPolicy {
        let policy = BatchingPolicy::from_legacy(self.max_batch, self.self_batches);
        match self.policy_queue_delay_ms {
            Some(queue_delay_ms) => policy.with_queue_delay_ms(queue_delay_ms),
            None => policy,
        }
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let output = Ok(request.input.clone());
        Box::pin(futures::stream::once(async move { output }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// Self-batching engine whose `infer` blocks until released and whose reported
/// KV occupancy is toggleable, so tests can drive the executor's
/// occupancy-driven admission gate deterministically.
struct GatedEngine {
    started: Arc<AtomicUsize>,
    release: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    saturated: Arc<std::sync::atomic::AtomicBool>,
    kv_total: usize,
}

impl GatedEngine {
    fn new(kv_total: usize) -> Self {
        Self {
            started: Arc::new(AtomicUsize::new(0)),
            release: Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new())),
            saturated: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            kv_total,
        }
    }

    fn release_all(&self) {
        let (lock, cvar) = &*self.release;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    }
}

#[async_trait]
impl Engine for GatedEngine {
    async fn load(&mut self, _model_path: &std::path::Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.started
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let (lock, cvar) = &*self.release;
        let mut released = lock.lock().unwrap();
        while !*released {
            released = cvar.wait(released).unwrap();
        }
        Ok(request.input.clone())
    }

    fn self_batches(&self) -> bool {
        true
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let output = Ok(request.input.clone());
        Box::pin(futures::stream::once(async move { output }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        let free = if self.saturated.load(std::sync::atomic::Ordering::SeqCst) {
            0
        } else {
            self.kv_total
        };
        EngineMetrics {
            kv_cache_blocks_total: self.kv_total,
            kv_cache_blocks_free: free,
            ..EngineMetrics::default()
        }
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// Self-batching engine that records the `metadata.priority` seen on infer and
/// stream calls, so tests can assert schedulers stamp the resolved queue
/// priority before handing work to an internal batcher.
struct PriorityRecordingEngine {
    seen: Arc<std::sync::Mutex<Vec<Option<u8>>>>,
    policy: BatchingPolicy,
}

impl PriorityRecordingEngine {
    fn continuous(seen: Arc<std::sync::Mutex<Vec<Option<u8>>>>) -> Self {
        Self {
            seen,
            policy: BatchingPolicy::continuous(8).with_priority_support(),
        }
    }

    fn delegated(seen: Arc<std::sync::Mutex<Vec<Option<u8>>>>) -> Self {
        Self {
            seen,
            policy: BatchingPolicy::delegated().with_priority_support(),
        }
    }
}

#[async_trait]
impl Engine for PriorityRecordingEngine {
    async fn load(&mut self, _model_path: &std::path::Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        let priority = request.metadata.as_ref().and_then(|m| m.priority);
        self.seen.lock().unwrap().push(priority);
        Ok(request.input.clone())
    }

    fn infer_batch(
        &self,
        _requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        panic!("priority-aware self/delegated backend must not be request-coalesced")
    }

    fn self_batches(&self) -> bool {
        true
    }

    fn supports_openai_wire(&self) -> bool {
        true
    }

    async fn infer_openai_wire(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.seen.lock().unwrap().push(
            request
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.priority),
        );
        Ok(OpenAiWireResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: request.body.clone(),
        })
    }

    async fn infer_openai_wire_stream(
        &self,
        request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        self.seen.lock().unwrap().push(
            request
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.priority),
        );
        Ok(OpenAiWireStreamResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: Box::pin(futures::stream::iter(vec![
                Ok(b"data: one\n\n".to_vec()),
                Ok(b"data: [DONE]\n\n".to_vec()),
            ])),
        })
    }

    fn batching_policy(&self) -> BatchingPolicy {
        self.policy
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let priority = request.metadata.as_ref().and_then(|m| m.priority);
        self.seen.lock().unwrap().push(priority);
        let output = Ok(request.input.clone());
        Box::pin(futures::stream::once(async move { output }))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

struct PendingStreamEngine;

#[async_trait]
impl Engine for PendingStreamEngine {
    async fn load(&mut self, _model_path: &std::path::Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, _request: &InferenceRequest) -> EngineStream {
        Box::pin(futures::stream::pending::<
            Result<BinaryTensorPacket, EngineError>,
        >())
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

fn make_inference_request(session_id: Option<&str>) -> InferenceRequest {
    let input = BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    };
    let request = InferenceRequest::new(input);
    match session_id {
        Some(id) => request.with_session_id(id),
        None => request,
    }
}

fn make_openai_wire_request(format: OpenAiWireFormat) -> OpenAiWireRequest {
    OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        format,
        br#"{"model":"test","messages":[]}"#.to_vec(),
    )
    .with_session_id("wire-session")
    .with_metadata(OpenAiWireMetadata {
        request_id: Some("wire-request".to_string()),
        ..Default::default()
    })
}

fn make_request(session_id: Option<&str>) -> Request {
    let (response_tx, _response_rx) = oneshot::channel();
    Request {
        input: make_inference_request(session_id),
        response_tx,
    }
}

fn build_scheduler_for_queue_tests(
    engines: Vec<EngineHandle>,
    queue_size: usize,
    cpu_active: usize,
) -> Scheduler {
    let cpu_pool = CpuPool::new(1).expect("Failed to create CPU thread pool");

    let high_queue = crate::gpu_executor::WorkQueue::new(queue_size);
    let low_queue = crate::gpu_executor::WorkQueue::new(queue_size);

    use crate::mesh_routing::MeshRouter;

    Scheduler {
        engines: engines.clone(),
        cpu_pool,
        gpu_high_priority_queues: vec![high_queue],
        gpu_low_priority_queues: vec![low_queue],
        worker_engine_indices: vec![0],
        cpu_active_count: Arc::new(AtomicUsize::new(cpu_active)),
        gpu_in_flight_count: Arc::new(AtomicUsize::new(0)),
        gpu_stream_in_flight_count: Arc::new(AtomicUsize::new(0)),
        gpu_stream_admission: PriorityAdmission::new(queue_size.max(1), "GPU stream"),
        router: MeshRouter::new(None, 1),
        max_micro_batch: 1,
        queue_overflow_policy: QueueOverflowPolicy::Block,
        observer: Arc::new(parking_lot::RwLock::new(None)),
    }
}

struct RecordingSchedulerObserver {
    observations: Arc<std::sync::Mutex<Vec<(Priority, &'static str)>>>,
}

impl SchedulerObserver for RecordingSchedulerObserver {
    fn observe_queue_wait(
        &self,
        priority: Priority,
        operation: &'static str,
        _elapsed: std::time::Duration,
    ) {
        self.observations
            .lock()
            .unwrap()
            .push((priority, operation));
    }
}

async fn wait_for_wire_admission_waiters(scheduler: &Scheduler, expected: (usize, usize)) {
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if scheduler.gpu_stream_admission.waiter_counts() == expected {
                return;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "timed out waiting for wire admission state {:?}; observed {:?}",
            expected,
            scheduler.gpu_stream_admission.waiter_counts()
        )
    });
}
