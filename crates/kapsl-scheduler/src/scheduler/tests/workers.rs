//! Worker selection and the CPU pool: round-robin and sticky workers,
//! the drop-newest and blocking policies when every thread is taken,
//! cancelled waiters, pools shared between schedulers, and a stream
//! that holds its thread until dropped.

use crate::priority::Priority;
use crate::replica_pool::ReplicaScheduler;
use crate::scheduler::admission::PriorityAdmissionPermit;
use crate::scheduler::cpu_pool::CpuPool;
use crate::scheduler::tests::{
    build_scheduler_for_queue_tests, make_inference_request, MockEngine, PendingStreamEngine,
};
use crate::scheduler::{QueueOverflowPolicy, Scheduler};
use kapsl_engine_api::{CancellationToken, EngineError, EngineHandle, EngineMetrics};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

#[tokio::test]
async fn test_get_worker_index_round_robin() {
    let engine_handle: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = Scheduler::new(vec![engine_handle], 1, 3, 8, false, 1, 0, None);

    let indices = (0..4)
        .map(|_| scheduler.get_worker_index(&None))
        .collect::<Vec<_>>();

    assert_eq!(indices, vec![0, 1, 2, 0]);
}

#[tokio::test]
async fn test_get_worker_index_sticky_session() {
    let engine_handle: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = Scheduler::new(vec![engine_handle], 1, 4, 8, false, 1, 0, None);

    let session_id = Some("session-1".to_string());
    let first = scheduler.get_worker_index(&session_id);
    let second = scheduler.get_worker_index(&session_id);

    assert_eq!(first, second);
    assert!(first < scheduler.gpu_high_priority_queues.len());
}

#[tokio::test]
async fn worker_indices_map_to_their_owning_engine() {
    let first: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let second: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = Scheduler::new(
        vec![first.clone(), second.clone()],
        1,
        2,
        8,
        false,
        1,
        0,
        None,
    );

    assert!(Arc::ptr_eq(&scheduler.engine_for_worker(0), &first));
    assert!(Arc::ptr_eq(&scheduler.engine_for_worker(1), &first));
    assert!(Arc::ptr_eq(&scheduler.engine_for_worker(2), &second));
    assert!(Arc::ptr_eq(&scheduler.engine_for_worker(3), &second));
}

#[tokio::test]
async fn zero_cpu_workers_retains_rayon_auto_selection() {
    let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = Scheduler::new(vec![engine], 0, 1, 1, false, 1, 0, None);

    assert!(scheduler.cpu_pool.threads() > 0);
}

async fn hold_cpu_thread(scheduler: &Scheduler) -> PriorityAdmissionPermit {
    scheduler
        .cpu_pool
        .acquire(Priority::Throughput, QueueOverflowPolicy::DropNewest, None)
        .await
        .expect("a free CPU thread")
}

#[tokio::test]
async fn non_blocking_cpu_infer_fails_fast_when_every_thread_is_taken() {
    let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = build_scheduler_for_queue_tests(vec![engine], 1, 0);

    let held = hold_cpu_thread(&scheduler).await;
    let error = scheduler
        .try_infer(make_inference_request(None), Priority::Throughput, true)
        .await
        .unwrap_err();
    assert!(error.is_overloaded(), "{error}");
    assert_eq!(scheduler.get_queue_depth().0, 0);

    drop(held);
    scheduler
        .try_infer(make_inference_request(None), Priority::Throughput, true)
        .await
        .expect("a released thread admits the next request");
}

#[tokio::test]
async fn cpu_infer_applies_the_drop_newest_policy() {
    let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = build_scheduler_for_queue_tests(vec![engine], 1, 0)
        .with_queue_overflow_policy(QueueOverflowPolicy::DropNewest);

    let _held = hold_cpu_thread(&scheduler).await;
    let error = scheduler
        .infer(
            make_inference_request(None),
            Priority::LatencyCritical,
            true,
        )
        .await
        .unwrap_err();
    assert!(error.is_overloaded(), "{error}");
}

#[tokio::test]
async fn blocked_cpu_infer_waits_for_a_thread_and_counts_as_queued() {
    let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = Arc::new(build_scheduler_for_queue_tests(vec![engine], 1, 0));

    let held = hold_cpu_thread(&scheduler).await;
    let waiting = tokio::spawn({
        let scheduler = Arc::clone(&scheduler);
        async move {
            scheduler
                .infer(make_inference_request(None), Priority::Throughput, true)
                .await
        }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!waiting.is_finished());
    assert_eq!(scheduler.get_queue_depth().0, 1);

    drop(held);
    waiting
        .await
        .unwrap()
        .expect("admitted once the thread frees");
    assert_eq!(scheduler.get_queue_depth().0, 0);
}

#[tokio::test]
async fn cancelled_cpu_waiter_leaves_without_leaking_capacity() {
    let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = Arc::new(build_scheduler_for_queue_tests(vec![engine], 1, 0));
    let cancellation = CancellationToken::new();

    let held = hold_cpu_thread(&scheduler).await;
    let waiting = tokio::spawn({
        let scheduler = Arc::clone(&scheduler);
        let mut request = make_inference_request(None);
        request.cancellation = Some(cancellation.clone());
        async move { scheduler.infer(request, Priority::Throughput, true).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    cancellation.cancel();
    let error = waiting.await.unwrap().unwrap_err();
    assert!(matches!(error, EngineError::Cancelled { .. }));
    assert_eq!(scheduler.get_queue_depth().0, 0);
    assert_eq!(scheduler.cpu_pool.active(), 1);
    drop(held);
    assert_eq!(scheduler.cpu_pool.active(), 0);
}

#[tokio::test]
async fn schedulers_sharing_a_cpu_pool_share_its_capacity() {
    let pool = CpuPool::new(1).unwrap();
    let make = |pool: CpuPool| {
        let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
        Scheduler::new_with_cpu_pool(vec![engine], pool, 1, 1, 1, 0, None)
    };
    let first = make(pool.clone());
    let second = make(pool.clone());

    let held = hold_cpu_thread(&first).await;
    assert_eq!(pool.active(), 1);
    // The only thread is taken, whichever scheduler asks.
    let error = second
        .try_infer(make_inference_request(None), Priority::Throughput, true)
        .await
        .unwrap_err();
    assert!(error.is_overloaded(), "{error}");

    drop(held);
    second
        .try_infer(make_inference_request(None), Priority::Throughput, true)
        .await
        .expect("the shared thread is free again");
    assert_eq!(pool.active(), 0);
}

#[tokio::test]
async fn a_finished_cpu_request_frees_its_thread_before_answering() {
    // One thread, and `try_infer` never waits for it: each request is
    // admitted only if the previous one gave its thread back before its
    // caller saw the answer.
    let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let scheduler = build_scheduler_for_queue_tests(vec![engine], 1, 0);
    for round in 0..2000 {
        scheduler
            .try_infer(make_inference_request(None), Priority::Throughput, true)
            .await
            .unwrap_or_else(|error| panic!("round {round}: {error}"));
        assert_eq!(scheduler.cpu_pool.active(), 0, "round {round}");
        assert_eq!(scheduler.get_queue_depth().0, 0, "round {round}");
    }
}

#[tokio::test]
async fn shared_cpu_pool_keeps_per_scheduler_queue_depth() {
    let pool = CpuPool::new(1).unwrap();
    let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let busy = Scheduler::new_with_cpu_pool(vec![engine], pool.clone(), 1, 1, 1, 0, None);
    let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let idle = Scheduler::new_with_cpu_pool(vec![engine], pool, 1, 1, 1, 0, None);

    busy.cpu_active_count.fetch_add(1, Ordering::AcqRel);
    assert_eq!(busy.get_queue_depth().0, 1);
    assert_eq!(idle.get_queue_depth().0, 0);
}

#[tokio::test]
async fn cpu_stream_holds_a_cpu_thread_until_dropped() {
    let engine: EngineHandle = Arc::new(PendingStreamEngine);
    let scheduler = build_scheduler_for_queue_tests(vec![engine], 1, 0)
        .with_queue_overflow_policy(QueueOverflowPolicy::DropNewest);

    let stream = ReplicaScheduler::infer_stream(
        &scheduler,
        make_inference_request(None),
        Priority::Throughput,
        true,
    )
    .await
    .expect("first CPU stream should be admitted");
    assert_eq!(scheduler.get_queue_depth(), (1, 0));
    assert_eq!(scheduler.cpu_pool.active(), 1);

    let second = ReplicaScheduler::infer_stream(
        &scheduler,
        make_inference_request(None),
        Priority::Throughput,
        true,
    )
    .await;
    assert!(matches!(second, Err(ref error) if error.is_overloaded()));
    let unary = scheduler
        .try_infer(make_inference_request(None), Priority::Throughput, true)
        .await
        .unwrap_err();
    assert!(unary.is_overloaded(), "{unary}");

    drop(stream);
    assert_eq!(scheduler.get_queue_depth(), (0, 0));
    assert_eq!(scheduler.cpu_pool.active(), 0);
}
