use super::{ReplicaPool, ReplicaScheduler};
use crate::priority::Priority;
use futures::StreamExt;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, InferenceRequest, OpenAiWireEndpoint, OpenAiWireFormat,
    OpenAiWireRequest, OpenAiWireResponse, OpenAiWireResponseHead, OpenAiWireStreamResponse,
    TensorDtype,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct MockScheduler {
    queue_depth: (usize, usize),
    healthy: bool,
    metrics: kapsl_engine_api::EngineMetrics,
}

impl MockScheduler {
    fn new(queue_depth: (usize, usize), healthy: bool) -> Self {
        Self {
            queue_depth,
            healthy,
            metrics: kapsl_engine_api::EngineMetrics {
                queue_depth: queue_depth.0 + queue_depth.1,
                ..kapsl_engine_api::EngineMetrics::default()
            },
        }
    }

    fn with_metrics(
        queue_depth: (usize, usize),
        healthy: bool,
        metrics: kapsl_engine_api::EngineMetrics,
    ) -> Self {
        Self {
            queue_depth,
            healthy,
            metrics,
        }
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for MockScheduler {
    fn get_queue_depth(&self) -> (usize, usize) {
        self.queue_depth
    }

    fn is_healthy(&self) -> bool {
        self.healthy
    }

    async fn infer(
        &self,
        request: &InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        if !self.healthy {
            return Err(EngineError::InferenceError {
                reason: "Unhealthy replica".to_string(),
                source: None,
            });
        }
        Ok(request.input.clone())
    }

    async fn infer_openai_wire(
        &self,
        request: OpenAiWireRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireResponse, EngineError> {
        if !self.healthy {
            return Err(EngineError::backend("Unhealthy replica"));
        }
        Ok(OpenAiWireResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: request.body,
        })
    }

    async fn infer_openai_wire_stream(
        &self,
        request: OpenAiWireRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        if !self.healthy {
            return Err(EngineError::backend("Unhealthy replica"));
        }
        Ok(OpenAiWireStreamResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: Box::pin(futures::stream::once(async move { Ok(request.body) })),
        })
    }

    fn get_metrics(&self) -> kapsl_engine_api::EngineMetrics {
        self.metrics.clone()
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<
        std::pin::Pin<
            Box<dyn futures::Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>,
        >,
        EngineError,
    > {
        if !self.healthy {
            return Err(EngineError::InferenceError {
                reason: "Unhealthy replica".to_string(),
                source: None,
            });
        }
        let result = Ok(request.input.clone());
        Ok(Box::pin(futures::stream::once(async move { result })))
    }
}

#[derive(Debug)]
struct WireDispatchSource(&'static str);

impl std::fmt::Display for WireDispatchSource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for WireDispatchSource {}

#[derive(Clone, Copy)]
enum WireDispatchFailure {
    None,
    Unary,
    Stream,
}

struct WireDispatchScheduler {
    failure: WireDispatchFailure,
    unary_calls: AtomicUsize,
    stream_calls: AtomicUsize,
}

impl WireDispatchScheduler {
    fn new(failure: WireDispatchFailure) -> Self {
        Self {
            failure,
            unary_calls: AtomicUsize::new(0),
            stream_calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for WireDispatchScheduler {
    fn get_queue_depth(&self) -> (usize, usize) {
        (0, 0)
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn get_metrics(&self) -> kapsl_engine_api::EngineMetrics {
        kapsl_engine_api::EngineMetrics::default()
    }

    async fn infer(
        &self,
        request: &InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    async fn infer_openai_wire(
        &self,
        request: OpenAiWireRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.unary_calls.fetch_add(1, Ordering::SeqCst);
        if matches!(self.failure, WireDispatchFailure::Unary) {
            return Err(EngineError::TimeoutError {
                message: "ambiguous unary failure after dispatch".to_string(),
                source: Some(Box::new(WireDispatchSource("unary transport reset"))),
            });
        }

        Ok(OpenAiWireResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: request.body,
        })
    }

    async fn infer_openai_wire_stream(
        &self,
        request: OpenAiWireRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        self.stream_calls.fetch_add(1, Ordering::SeqCst);
        if matches!(self.failure, WireDispatchFailure::Stream) {
            return Err(EngineError::Backend {
                message: "ambiguous stream failure after dispatch".to_string(),
                source: Some(Box::new(WireDispatchSource("stream header reset"))),
            });
        }

        Ok(OpenAiWireStreamResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: Box::pin(futures::stream::once(async move { Ok(request.body) })),
        })
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<
        std::pin::Pin<
            Box<dyn futures::Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>,
        >,
        EngineError,
    > {
        Ok(Box::pin(futures::stream::once(
            async move { Ok(request.input) },
        )))
    }
}

fn assert_preserved_wire_error(
    error: EngineError,
    expected_message: &str,
    expected_source: &str,
    expect_timeout: bool,
) {
    let (message, source) = match error {
        EngineError::TimeoutError { message, source } if expect_timeout => (message, source),
        EngineError::Backend { message, source } if !expect_timeout => (message, source),
        other => panic!("wire error changed variant: {other:?}"),
    };
    assert_eq!(message, expected_message);
    let source = source.expect("wire error source must be preserved");
    let source = source
        .downcast_ref::<WireDispatchSource>()
        .expect("wire error source type must be preserved");
    assert_eq!(source.0, expected_source);
}

#[tokio::test]
async fn openai_wire_unary_ambiguous_error_is_not_replayed_and_is_preserved() {
    let pool = ReplicaPool::new();
    let failing = Arc::new(WireDispatchScheduler::new(WireDispatchFailure::Unary));
    let fallback = Arc::new(WireDispatchScheduler::new(WireDispatchFailure::None));
    pool.add_replica(0, failing.clone());
    pool.add_replica(1, fallback.clone());

    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        b"unary".to_vec(),
    );
    let error = match pool
        .infer_openai_wire(request, Priority::Throughput, false)
        .await
    {
        Ok(_) => panic!("ambiguous unary failure unexpectedly succeeded"),
        Err(error) => error,
    };

    assert_preserved_wire_error(
        error,
        "ambiguous unary failure after dispatch",
        "unary transport reset",
        true,
    );
    assert_eq!(failing.unary_calls.load(Ordering::SeqCst), 1);
    assert_eq!(fallback.unary_calls.load(Ordering::SeqCst), 0);
    assert_eq!(pool.stats()[0].requests_total, 1);
    assert_eq!(pool.stats()[1].requests_total, 0);
}

#[tokio::test]
async fn openai_wire_stream_ambiguous_error_is_not_replayed_and_is_preserved() {
    let pool = ReplicaPool::new();
    let failing = Arc::new(WireDispatchScheduler::new(WireDispatchFailure::Stream));
    let fallback = Arc::new(WireDispatchScheduler::new(WireDispatchFailure::None));
    pool.add_replica(0, failing.clone());
    pool.add_replica(1, fallback.clone());

    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        b"stream".to_vec(),
    );
    let error = match pool
        .infer_openai_wire_stream(request, Priority::LatencyCritical, false)
        .await
    {
        Ok(_) => panic!("ambiguous stream failure unexpectedly succeeded"),
        Err(error) => error,
    };

    assert_preserved_wire_error(
        error,
        "ambiguous stream failure after dispatch",
        "stream header reset",
        false,
    );
    assert_eq!(failing.stream_calls.load(Ordering::SeqCst), 1);
    assert_eq!(fallback.stream_calls.load(Ordering::SeqCst), 0);
    assert_eq!(pool.stats()[0].requests_total, 1);
    assert_eq!(pool.stats()[1].requests_total, 0);
}

#[tokio::test]
async fn least_loaded_spreads_requests_evenly_across_idle_replicas() {
    let pool = ReplicaPool::new();

    // Add 3 replicas that never differ in load
    for i in 0..3 {
        pool.add_replica(i, Arc::new(MockScheduler::new((0, 0), true)));
    }

    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    });

    // Execute 9 requests
    for _ in 0..9 {
        let _ = pool
            .execute(request.clone(), Priority::Throughput, false)
            .await;
    }

    // A tie goes to the replica that has served the fewest requests, so each
    // should have 3 requests.
    let stats = pool.stats();
    for stat in stats {
        assert_eq!(stat.requests_total, 3);
    }
}

#[test]
fn pool_metrics_sum_delegated_capacity_across_replicas() {
    let pool = ReplicaPool::new();
    for (replica_id, capacity) in [(0, 7), (1, 5)] {
        pool.add_replica(
            replica_id,
            Arc::new(MockScheduler::with_metrics(
                (0, 0),
                true,
                kapsl_engine_api::EngineMetrics {
                    batch_size: capacity,
                    ..Default::default()
                },
            )),
        );
    }

    assert_eq!(ReplicaScheduler::get_metrics(&pool).batch_size, 12);
}

#[test]
fn empty_pool_is_not_healthy() {
    let pool = ReplicaPool::<MockScheduler>::new();

    assert!(!ReplicaScheduler::is_healthy(&pool));
    assert_eq!(ReplicaScheduler::get_queue_depth(&pool), (0, 0));
}

#[tokio::test]
async fn test_least_loaded_selection() {
    let pool = ReplicaPool::new();

    // Add replicas with different queue depths
    pool.add_replica(0, Arc::new(MockScheduler::new((10, 5), true)));
    pool.add_replica(1, Arc::new(MockScheduler::new((2, 1), true)));
    pool.add_replica(2, Arc::new(MockScheduler::new((5, 3), true)));

    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    });

    // Execute request - should go to replica 1 (lowest queue depth of 3)
    let _ = pool.execute(request, Priority::Throughput, false).await;

    let stats = pool.stats();
    // Replica 1 should have received the request
    assert_eq!(stats[1].requests_total, 1);
    assert_eq!(stats[0].requests_total, 0);
    assert_eq!(stats[2].requests_total, 0);
}

#[tokio::test]
async fn unhealthy_replica_is_not_selected() {
    let pool = ReplicaPool::new();
    pool.add_replica(0, Arc::new(MockScheduler::new((0, 0), false)));
    pool.add_replica(1, Arc::new(MockScheduler::new((0, 0), true)));

    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    });

    let result = pool.execute(request, Priority::Throughput, false).await;
    assert!(result.is_ok());

    // The unhealthy replica is passed over, not tried and failed over from.
    let stats = pool.stats();
    assert_eq!(stats[0].requests_total, 0);
    assert_eq!(stats[1].requests_total, 1);
}

#[tokio::test]
async fn test_failover() {
    // Replica 0 has the shorter queue and looks healthy, but fails the
    // request, so replica 1 serves it.
    let failing = KvReplica::without_kv();
    failing.set_fail_requests(true);
    let serving = KvReplica::without_kv();
    serving.set_queue_depth(1);
    let pool = kv_pool(&[&failing, &serving]);

    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    });

    let result = pool.execute(request, Priority::Throughput, false).await;
    assert!(result.is_ok());

    // Both are counted: the failed attempt and the failover.
    let stats = pool.stats();
    assert_eq!(stats[0].requests_total, 1);
    assert_eq!(stats[1].requests_total, 1);
}

#[tokio::test]
async fn test_streaming_failover() {
    // Replica 0 has the shorter queue and looks healthy, but cannot start the
    // stream, so replica 1 starts it.
    let failing = KvReplica::without_kv();
    failing.set_fail_requests(true);
    let serving = KvReplica::without_kv();
    serving.set_queue_depth(1);
    let pool = kv_pool(&[&failing, &serving]);

    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    });

    let result = pool
        .infer_stream(request.clone(), Priority::LatencyCritical, false)
        .await;

    assert!(
        result.is_ok(),
        "Streaming request should succeed via failover"
    );
    let mut stream = result.unwrap();

    // Consume stream to verify it works
    let item = stream.next().await;
    assert!(item.is_some());
    assert!(item.unwrap().is_ok());

    let stats = pool.stats();
    assert_eq!(stats[0].requests_total, 1);
    assert_eq!(stats[1].requests_total, 1);
}

#[tokio::test]
async fn openai_wire_paths_skip_an_unhealthy_replica() {
    let pool = ReplicaPool::new();
    pool.add_replica(0, Arc::new(MockScheduler::new((0, 0), false)));
    pool.add_replica(1, Arc::new(MockScheduler::new((0, 0), true)));

    let unary = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        b"unary-body".to_vec(),
    )
    .with_session_id("session-a")
    .with_metadata(kapsl_engine_api::OpenAiWireMetadata {
        request_id: Some("wire-request".to_string()),
        ..Default::default()
    });
    let response = pool
        .infer_openai_wire(unary, Priority::Throughput, false)
        .await
        .expect("unary wire request should reach the healthy replica");
    assert_eq!(response.body, b"unary-body");

    let streaming = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        b"raw-sse".to_vec(),
    )
    .with_session_id("session-a");
    let mut response = pool
        .infer_openai_wire_stream(streaming, Priority::LatencyCritical, false)
        .await
        .expect("wire stream should reach the healthy replica");
    assert_eq!(response.body.next().await.unwrap().unwrap(), b"raw-sse");

    assert_eq!(pool.stats()[0].requests_total, 0);
    assert_eq!(pool.stats()[1].requests_total, 2);
}

#[tokio::test]
async fn test_queue_depth_aggregation() {
    let pool = ReplicaPool::new();

    // Add replicas with different queue depths
    pool.add_replica(0, Arc::new(MockScheduler::new((10, 5), true)));
    pool.add_replica(1, Arc::new(MockScheduler::new((2, 1), true)));
    pool.add_replica(2, Arc::new(MockScheduler::new((5, 3), true)));

    // Total high: 10 + 2 + 5 = 17
    // Total low: 5 + 1 + 3 = 9
    let (high, low) = pool.get_queue_depth();
    assert_eq!(high, 17);
    assert_eq!(low, 9);
}

#[tokio::test]
async fn test_least_loaded_prefers_lower_kv_pressure_when_paged_metrics_exist() {
    let pool = ReplicaPool::new();

    let high_pressure_metrics = kapsl_engine_api::EngineMetrics {
        kv_cache_blocks_total: 100,
        kv_cache_blocks_free: 4,
        kv_cache_bytes_capacity: 1_000,
        kv_cache_bytes_used: 960,
        ..kapsl_engine_api::EngineMetrics::default()
    };
    let low_pressure_metrics = kapsl_engine_api::EngineMetrics {
        kv_cache_blocks_total: 100,
        kv_cache_blocks_free: 32,
        kv_cache_bytes_capacity: 1_000,
        kv_cache_bytes_used: 680,
        ..kapsl_engine_api::EngineMetrics::default()
    };

    pool.add_replica(
        0,
        Arc::new(MockScheduler::with_metrics(
            (0, 0),
            true,
            high_pressure_metrics,
        )),
    );
    pool.add_replica(
        1,
        Arc::new(MockScheduler::with_metrics(
            (1, 0),
            true,
            low_pressure_metrics,
        )),
    );

    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    });

    let _ = pool.execute(request, Priority::Throughput, false).await;

    let stats = pool.stats();
    assert_eq!(stats[0].requests_total, 0);
    assert_eq!(stats[1].requests_total, 1);
}

#[tokio::test]
async fn test_failover_prefers_more_kv_headroom() {
    // Replica 0 has the most headroom, so it is tried first, and fails.
    let failing = KvReplica::with_kv_used(10);
    failing.set_fail_requests(true);
    let worse_headroom = KvReplica::with_kv_used(92);
    let better_headroom = KvReplica::with_kv_used(60);
    let pool = kv_pool(&[&failing, &worse_headroom, &better_headroom]);

    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    });

    let result = pool.execute(request, Priority::Throughput, false).await;
    assert!(result.is_ok());

    let stats = pool.stats();
    assert_eq!(stats[0].requests_total, 1);
    assert_eq!(stats[1].requests_total, 0);
    assert_eq!(stats[2].requests_total, 1);
}

/// A replica whose load, health and KV occupancy change between requests.
struct KvReplica {
    queue_depth: AtomicUsize,
    healthy: std::sync::atomic::AtomicBool,
    fail_requests: std::sync::atomic::AtomicBool,
    metrics: parking_lot::Mutex<kapsl_engine_api::EngineMetrics>,
}

impl KvReplica {
    /// A replica with a 100-block KV cache, `used_blocks` of them in use.
    fn with_kv_used(used_blocks: usize) -> Arc<Self> {
        let replica = Self::without_kv();
        replica.set_kv_used(used_blocks);
        replica
    }

    fn without_kv() -> Arc<Self> {
        Arc::new(Self {
            queue_depth: AtomicUsize::new(0),
            healthy: std::sync::atomic::AtomicBool::new(true),
            fail_requests: std::sync::atomic::AtomicBool::new(false),
            metrics: parking_lot::Mutex::new(kapsl_engine_api::EngineMetrics::default()),
        })
    }

    fn set_kv_used(&self, used_blocks: usize) {
        let mut metrics = self.metrics.lock();
        metrics.kv_cache_blocks_total = 100;
        metrics.kv_cache_blocks_free = 100 - used_blocks;
        metrics.kv_cache_bytes_capacity = 1_000;
        metrics.kv_cache_bytes_used = used_blocks * 10;
    }

    fn set_queue_depth(&self, depth: usize) {
        self.queue_depth.store(depth, Ordering::SeqCst);
    }

    fn set_healthy(&self, healthy: bool) {
        self.healthy.store(healthy, Ordering::SeqCst);
    }

    fn set_fail_requests(&self, fail: bool) {
        self.fail_requests.store(fail, Ordering::SeqCst);
    }

    fn check(&self) -> Result<(), EngineError> {
        if self.fail_requests.load(Ordering::SeqCst) {
            return Err(EngineError::backend("replica failed the request"));
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for KvReplica {
    fn get_queue_depth(&self) -> (usize, usize) {
        (0, self.queue_depth.load(Ordering::SeqCst))
    }

    fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::SeqCst)
    }

    fn get_metrics(&self) -> kapsl_engine_api::EngineMetrics {
        self.metrics.lock().clone()
    }

    async fn infer(
        &self,
        request: &InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.check()?;
        Ok(request.input.clone())
    }

    async fn infer_openai_wire(
        &self,
        request: OpenAiWireRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.check()?;
        Ok(OpenAiWireResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: request.body,
        })
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<
        std::pin::Pin<
            Box<dyn futures::Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>,
        >,
        EngineError,
    > {
        self.check()?;
        Ok(Box::pin(futures::stream::once(
            async move { Ok(request.input) },
        )))
    }
}

fn session_request(session_id: &str) -> InferenceRequest {
    InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    })
    .with_session_id(session_id)
}

/// Sends one request of `session_id` and returns the id of the replica that
/// was picked for it.
async fn route_session(pool: &ReplicaPool<KvReplica>, session_id: &str) -> u32 {
    let before = pool.stats();
    pool.execute(session_request(session_id), Priority::Throughput, false)
        .await
        .expect("request should succeed");
    let after = pool.stats();
    let served = after
        .iter()
        .zip(before.iter())
        .filter(|(after, before)| after.requests_total > before.requests_total)
        .map(|(after, _)| after.replica_id)
        .collect::<Vec<_>>();
    assert_eq!(served.len(), 1, "exactly one replica should be counted");
    served[0]
}

fn kv_pool(replicas: &[&Arc<KvReplica>]) -> ReplicaPool<KvReplica> {
    let pool = ReplicaPool::new();
    for (replica_id, replica) in replicas.iter().enumerate() {
        pool.add_replica(replica_id as u32, Arc::clone(replica));
    }
    pool
}

#[tokio::test]
async fn session_returns_to_the_replica_holding_its_kv_cache() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(10);
    let pool = kv_pool(&[&first, &second]);

    // Replica 1 is idle, so the session starts there.
    first.set_queue_depth(4);
    assert_eq!(route_session(&pool, "chat").await, 1);

    // Now replica 1 is the busier one. A new session avoids it, but the
    // session whose KV cache it holds comes back.
    first.set_queue_depth(0);
    second.set_queue_depth(4);
    assert_eq!(route_session(&pool, "other").await, 0);
    for _ in 0..3 {
        assert_eq!(route_session(&pool, "chat").await, 1);
    }
}

#[tokio::test]
async fn requests_without_a_session_stay_least_loaded() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(10);
    let pool = kv_pool(&[&first, &second]);
    first.set_queue_depth(4);
    assert_eq!(route_session(&pool, "chat").await, 1);

    second.set_queue_depth(8);
    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1, 1],
        dtype: TensorDtype::Float32,
        data: vec![0, 0, 0, 0],
    });
    pool.execute(request, Priority::Throughput, false)
        .await
        .unwrap();

    let stats = pool.stats();
    assert_eq!(stats[0].requests_total, 1);
    assert_eq!(stats[1].requests_total, 1);
}

#[tokio::test]
async fn session_leaves_a_replica_whose_kv_cache_is_nearly_full() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(40);
    let pool = kv_pool(&[&first, &second]);
    assert_eq!(route_session(&pool, "chat").await, 0);

    // 96% of replica 0's blocks are in use: the next turn could exhaust it,
    // and replica 1 has room.
    first.set_kv_used(96);
    assert_eq!(route_session(&pool, "chat").await, 1);

    // The session now lives on replica 1 and stays there after replica 0
    // drains, even though replica 0 has more headroom again.
    first.set_kv_used(5);
    assert_eq!(route_session(&pool, "chat").await, 1);
}

#[tokio::test]
async fn session_leaves_at_85_percent_only_for_a_replica_below_70_percent() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(75);
    let pool = kv_pool(&[&first, &second]);
    assert_eq!(route_session(&pool, "chat").await, 0);

    // 86% used at home, 75% elsewhere: not enough relief to pay for a move.
    first.set_kv_used(86);
    assert_eq!(route_session(&pool, "chat").await, 0);

    second.set_kv_used(69);
    assert_eq!(route_session(&pool, "chat").await, 1);
}

#[tokio::test]
async fn session_stays_when_every_replica_is_nearly_full() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(90);
    let pool = kv_pool(&[&first, &second]);
    assert_eq!(route_session(&pool, "chat").await, 0);

    // Home is at 97% and the other replica at 90%. A new session takes the
    // other replica; the session cached at home reuses its blocks there.
    first.set_kv_used(97);
    assert_eq!(route_session(&pool, "new").await, 1);
    assert_eq!(route_session(&pool, "chat").await, 0);
}

#[tokio::test]
async fn session_moves_off_an_unhealthy_replica_and_stays_moved() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(20);
    let pool = kv_pool(&[&first, &second]);
    assert_eq!(route_session(&pool, "chat").await, 0);

    first.set_healthy(false);
    assert_eq!(route_session(&pool, "chat").await, 1);

    // Replica 1 served the latest turn, so it holds the newest cache.
    first.set_healthy(true);
    assert_eq!(route_session(&pool, "chat").await, 1);
}

#[tokio::test]
async fn session_follows_a_failover_to_the_replica_that_served_it() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(20);
    let pool = kv_pool(&[&first, &second]);
    assert_eq!(route_session(&pool, "chat").await, 0);

    // Replica 0 still looks healthy but fails the request, so replica 1
    // serves it. Both are counted: one attempt, one failover.
    first.set_fail_requests(true);
    pool.execute(session_request("chat"), Priority::Throughput, false)
        .await
        .expect("failover should serve the request");
    assert_eq!(pool.stats()[0].requests_total, 2);
    assert_eq!(pool.stats()[1].requests_total, 1);

    first.set_fail_requests(false);
    assert_eq!(route_session(&pool, "chat").await, 1);
}

#[tokio::test]
async fn streamed_session_follows_a_failover() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(20);
    let pool = kv_pool(&[&first, &second]);
    assert_eq!(route_session(&pool, "chat").await, 0);

    first.set_fail_requests(true);
    let mut stream = pool
        .infer_stream(session_request("chat"), Priority::LatencyCritical, false)
        .await
        .expect("stream should start on the fallback replica");
    assert!(stream.next().await.unwrap().is_ok());

    first.set_fail_requests(false);
    assert_eq!(route_session(&pool, "chat").await, 1);
}

#[tokio::test]
async fn sessions_are_not_pinned_to_replicas_without_a_kv_cache() {
    let first = KvReplica::without_kv();
    let second = KvReplica::without_kv();
    let pool = kv_pool(&[&first, &second]);
    first.set_queue_depth(4);
    assert_eq!(route_session(&pool, "chat").await, 1);

    first.set_queue_depth(0);
    second.set_queue_depth(4);
    assert_eq!(route_session(&pool, "chat").await, 0);
}

#[tokio::test]
async fn replacement_replica_does_not_inherit_sessions() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(10);
    let pool = kv_pool(&[&first, &second]);
    first.set_queue_depth(4);
    assert_eq!(route_session(&pool, "chat").await, 1);

    // Replica id 1 is reused by a new replica, which has none of the old
    // one's caches and is the busier of the two.
    assert!(pool.remove_replica(1));
    let replacement = KvReplica::with_kv_used(10);
    replacement.set_queue_depth(8);
    pool.add_replica(1, Arc::clone(&replacement));

    assert_eq!(route_session(&pool, "chat").await, 0);
}

#[tokio::test]
async fn openai_wire_requests_share_session_routing() {
    let first = KvReplica::with_kv_used(10);
    let second = KvReplica::with_kv_used(10);
    let pool = kv_pool(&[&first, &second]);
    first.set_queue_depth(4);

    let wire_request = || {
        OpenAiWireRequest::new(
            OpenAiWireEndpoint::ChatCompletions,
            OpenAiWireFormat::Json,
            b"turn".to_vec(),
        )
        .with_session_id("chat")
    };
    pool.infer_openai_wire(wire_request(), Priority::Throughput, false)
        .await
        .unwrap();
    assert_eq!(pool.stats()[1].requests_total, 1);

    // The wire request homed the session on replica 1; both a later wire
    // request and a translated request go back to it.
    first.set_queue_depth(0);
    second.set_queue_depth(4);
    pool.infer_openai_wire(wire_request(), Priority::Throughput, false)
        .await
        .unwrap();
    assert_eq!(pool.stats()[1].requests_total, 2);
    assert_eq!(route_session(&pool, "chat").await, 1);
}
