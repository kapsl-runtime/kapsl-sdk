//! The scheduler's queues and health: engine handles released on drop,
//! the health threshold, queue depth, cancellation and closing of the
//! work queue, and metrics aggregation.

use crate::replica_pool::ReplicaScheduler;
use crate::request::Request;
use crate::scheduler::tests::{
    build_scheduler_for_queue_tests, make_inference_request, make_request, MockEngine,
};
use crate::scheduler::Scheduler;
use kapsl_engine_api::{CancellationToken, EngineError, EngineHandle, EngineMetrics};
use std::sync::Arc;
use tokio::sync::oneshot;

#[tokio::test]
async fn test_drop_scheduler_releases_executor_engine_handles() {
    let engine = Arc::new(MockEngine::new(EngineMetrics::default()));
    let engine_handle: EngineHandle = engine.clone();
    let scheduler = Scheduler::new(vec![engine_handle], 1, 1, 8, false, 1, 0, None);

    drop(scheduler);
    for _ in 0..100 {
        if Arc::strong_count(&engine) == 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }

    assert_eq!(
        Arc::strong_count(&engine),
        1,
        "executor task retained its engine after scheduler teardown"
    );
}

#[test]
fn test_is_healthy_threshold() {
    let engine_handle: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = build_scheduler_for_queue_tests(vec![engine_handle], 10, 0);

    for _ in 0..7 {
        assert!(scheduler.gpu_high_priority_queues[0]
            .try_push_drop_newest(make_request(None))
            .is_ok());
    }
    assert!(scheduler.is_healthy());

    assert!(scheduler.gpu_high_priority_queues[0]
        .try_push_drop_newest(make_request(None))
        .is_ok());
    assert!(!scheduler.is_healthy());
}

#[test]
fn test_get_queue_depth_counts_cpu_and_gpu() {
    let engine_handle: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = build_scheduler_for_queue_tests(vec![engine_handle], 5, 2);

    assert!(scheduler.gpu_high_priority_queues[0]
        .try_push_drop_newest(make_request(None))
        .is_ok());
    assert!(scheduler.gpu_low_priority_queues[0]
        .try_push_drop_newest(make_request(None))
        .is_ok());
    assert!(scheduler.gpu_low_priority_queues[0]
        .try_push_drop_newest(make_request(None))
        .is_ok());

    let (cpu_depth, gpu_depth) = scheduler.get_queue_depth();
    assert_eq!(cpu_depth, 2);
    assert_eq!(gpu_depth, 3);
}

#[tokio::test]
async fn blocked_work_queue_honors_request_cancellation() {
    use crate::gpu_executor::WorkQueue;

    let queue = WorkQueue::new(1);
    let (first_tx, _first_rx) = oneshot::channel();
    assert!(queue
        .try_push_drop_newest(Request {
            input: make_inference_request(None),
            response_tx: first_tx,
        })
        .is_ok());

    let cancellation = CancellationToken::new();
    let mut input = make_inference_request(None);
    input.cancellation = Some(cancellation.clone());
    let (response_tx, response_rx) = oneshot::channel();
    let blocked_queue = queue.clone();
    let blocked = tokio::spawn(async move {
        blocked_queue
            .push_block(Request { input, response_tx })
            .await;
    });

    tokio::task::yield_now().await;
    cancellation.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(1), blocked)
        .await
        .expect("cancellation should wake the blocked producer")
        .expect("blocked producer should not panic");
    let error = response_rx
        .await
        .expect("cancelled request should receive a response")
        .expect_err("cancelled request must not enter the queue");
    assert!(matches!(error, EngineError::Cancelled { .. }));
    assert_eq!(queue.len(), 1);
}

#[tokio::test]
async fn closing_work_queue_wakes_item_waiters() {
    use crate::gpu_executor::WorkQueue;

    let queue = WorkQueue::new(1);
    let waiting_queue = queue.clone();
    let waiter = tokio::spawn(async move { waiting_queue.wait_for_item().await });
    tokio::task::yield_now().await;
    queue.close();

    tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
        .await
        .expect("closing the queue should wake item waiters")
        .expect("item waiter should not panic");
}

#[tokio::test]
async fn closing_work_queue_rejects_queued_requests() {
    use crate::gpu_executor::WorkQueue;

    let queue = WorkQueue::new(1);
    let (response_tx, response_rx) = oneshot::channel();
    assert!(queue
        .try_push_drop_newest(Request {
            input: make_inference_request(None),
            response_tx,
        })
        .is_ok());

    queue.close();
    let error = response_rx
        .await
        .expect("queue close should resolve the request")
        .expect_err("a closed queue cannot execute pending work");
    assert!(error.is_overloaded());
    assert_eq!(queue.len(), 0);
}

#[test]
fn test_metrics_aggregation() {
    let engine_a: EngineHandle = Arc::new(MockEngine::new(EngineMetrics {
        memory_usage: 10,
        gpu_utilization: 0.2,
        throughput: 5.0,
        kv_cache_cpu_offloaded_blocks: 2,
        ..EngineMetrics::default()
    }));
    let engine_b: EngineHandle = Arc::new(MockEngine::new(EngineMetrics {
        memory_usage: 20,
        gpu_utilization: 0.6,
        throughput: 7.0,
        kv_cache_cpu_offloaded_blocks: 3,
        ..EngineMetrics::default()
    }));
    let scheduler = build_scheduler_for_queue_tests(vec![engine_a, engine_b], 5, 1);

    assert!(scheduler.gpu_high_priority_queues[0]
        .try_push_drop_newest(make_request(None))
        .is_ok());
    assert!(scheduler.gpu_low_priority_queues[0]
        .try_push_drop_newest(make_request(None))
        .is_ok());

    let metrics = ReplicaScheduler::get_metrics(&scheduler);

    assert_eq!(metrics.memory_usage, 30);
    assert_eq!(metrics.throughput, 12.0);
    assert_eq!(metrics.queue_depth, 3);
    assert_eq!(metrics.kv_cache_cpu_offloaded_blocks, 5);
    assert!((metrics.gpu_utilization - 0.4).abs() < 1e-6);
}
