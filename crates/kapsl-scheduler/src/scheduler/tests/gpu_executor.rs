//! The GPU executor: request coalescing for capable backends, none for
//! self-batching or non-batching ones, admission of a saturated
//! backend, and the priorities it stamps or forwards.

use crate::request::Request;
use crate::scheduler::tests::{
    make_inference_request, BatchRecordingEngine, GatedEngine, MockEngine, PriorityRecordingEngine,
};
use kapsl_engine_api::{EngineHandle, EngineMetrics};
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use tokio::sync::oneshot;

#[tokio::test]
async fn test_gpu_executor_coalesces_capable_backend() {
    use crate::gpu_executor::{GpuExecutor, WorkQueue};
    use std::time::Duration;

    let calls = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
    let engine: EngineHandle = Arc::new(BatchRecordingEngine::new(calls.clone(), 8));

    let high = WorkQueue::new(64);
    let low = WorkQueue::new(64);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let executor = GpuExecutor::new(high.clone(), low.clone(), engine, 8, 2, in_flight);

    // Enqueue a burst of latency-critical requests before the executor starts,
    // so its first greedy drain sees all of them already queued.
    let mut receivers = Vec::new();
    for _ in 0..6 {
        let (response_tx, response_rx) = oneshot::channel();
        high.push_block(Request {
            input: make_inference_request(None),
            response_tx,
        })
        .await;
        receivers.push(response_rx);
    }

    tokio::spawn(executor.run());

    for rx in receivers {
        let output = tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .expect("executor did not respond in time")
            .expect("response channel dropped")
            .expect("inference failed");
        assert_eq!(output.shape, vec![1]);
    }

    let recorded = calls.lock().unwrap().clone();
    assert_eq!(
        recorded.iter().sum::<usize>(),
        6,
        "every request must be dispatched exactly once, got {:?}",
        recorded
    );
    assert!(
        recorded.iter().any(|&n| n > 1),
        "expected the executor to coalesce a capable backend, got {:?}",
        recorded
    );
}

#[tokio::test]
async fn test_gpu_executor_uses_policy_queue_delay_for_request_coalescing_backend() {
    use crate::gpu_executor::{GpuExecutor, WorkQueue};
    use std::time::Duration;

    let calls = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
    let engine: EngineHandle = Arc::new(BatchRecordingEngine::new_with_policy_delay(
        calls.clone(),
        8,
        60,
    ));

    let high = WorkQueue::new(64);
    let low = WorkQueue::new(64);
    // Simulate concurrent load so the adaptive coalescing window is allowed to
    // wait for a near-term straggler.
    let in_flight = Arc::new(AtomicUsize::new(1));
    let executor = GpuExecutor::new(high.clone(), low.clone(), engine, 8, 0, in_flight);

    let (tx1, rx1) = oneshot::channel();
    high.push_block(Request {
        input: make_inference_request(None),
        response_tx: tx1,
    })
    .await;

    tokio::spawn(executor.run());

    tokio::time::sleep(Duration::from_millis(10)).await;
    let (tx2, rx2) = oneshot::channel();
    high.push_block(Request {
        input: make_inference_request(None),
        response_tx: tx2,
    })
    .await;

    for rx in [rx1, rx2] {
        tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .expect("executor did not respond in time")
            .expect("response channel dropped")
            .expect("inference failed");
    }

    let recorded = calls.lock().unwrap().clone();
    assert!(
        recorded.contains(&2),
        "policy queue_delay_ms should allow the executor to coalesce the straggler, got {:?}",
        recorded
    );
}

#[tokio::test]
async fn test_gpu_executor_never_coalesces_self_batching_backend() {
    use crate::gpu_executor::{GpuExecutor, WorkQueue};
    use std::time::Duration;

    // A backend advertising max_batch() == 8 but self_batches() == true must
    // never be routed through infer_batch: it multiplexes internally, so every
    // request has to be dispatched individually (recorded call size 1).
    let calls = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
    let engine: EngineHandle = Arc::new(BatchRecordingEngine::new_self_batching(calls.clone(), 8));

    let high = WorkQueue::new(64);
    let low = WorkQueue::new(64);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let executor = GpuExecutor::new(high.clone(), low.clone(), engine, 8, 2, in_flight);

    // Burst on the low-priority queue too, where the single-dispatch path would
    // otherwise accumulate a serial infer_batch group.
    let mut receivers = Vec::new();
    for _ in 0..6 {
        let (response_tx, response_rx) = oneshot::channel();
        low.push_block(Request {
            input: make_inference_request(None),
            response_tx,
        })
        .await;
        receivers.push(response_rx);
    }

    tokio::spawn(executor.run());

    for rx in receivers {
        tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .expect("executor did not respond in time")
            .expect("response channel dropped")
            .expect("inference failed");
    }

    let recorded = calls.lock().unwrap().clone();
    assert_eq!(
        recorded.iter().sum::<usize>(),
        6,
        "every request must be dispatched exactly once, got {:?}",
        recorded
    );
    assert!(
        recorded.iter().all(|&n| n == 1),
        "self-batching backend must never be coalesced, got {:?}",
        recorded
    );
}

#[tokio::test]
async fn test_gpu_executor_dispatches_throughput_singly_for_non_batching_backend() {
    use crate::gpu_executor::{GpuExecutor, WorkQueue};
    use std::time::Duration;

    // max_batch() == 1 and no self-batching: the policy is `none`. Throughput
    // requests used to be held for queue_delay and grouped into one serial
    // `infer_batch` call that failed as a whole; each must run on its own.
    let calls = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
    let engine: EngineHandle = Arc::new(BatchRecordingEngine::new(calls.clone(), 1));

    let high = WorkQueue::new(64);
    let low = WorkQueue::new(64);
    let in_flight = Arc::new(AtomicUsize::new(0));
    // A micro-batch size and queue delay that would have formed a group.
    let executor = GpuExecutor::new(high.clone(), low.clone(), engine, 4, 50, in_flight);

    let mut receivers = Vec::new();
    for _ in 0..4 {
        let (response_tx, response_rx) = oneshot::channel();
        low.push_block(Request {
            input: make_inference_request(None),
            response_tx,
        })
        .await;
        receivers.push(response_rx);
    }

    tokio::spawn(executor.run());

    for rx in receivers {
        tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .expect("executor did not respond in time")
            .expect("response channel dropped")
            .expect("inference failed");
    }

    let recorded = calls.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec![1, 1, 1, 1],
        "a non-batching backend must get each throughput request on its own, got {:?}",
        recorded
    );
}

#[tokio::test]
async fn test_gpu_executor_admission_gates_saturated_self_batching_backend() {
    use crate::gpu_executor::{GpuExecutor, WorkQueue};
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    // Free-KV headroom = 50%: with kv_total=100, free=0 (saturated) blocks
    // admission, free=100 (unsaturated) allows it.
    let gated = Arc::new(GatedEngine::new(100));
    let engine: EngineHandle = gated.clone();

    let high = WorkQueue::new(64);
    let low = WorkQueue::new(64);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let executor = GpuExecutor::new(high.clone(), low.clone(), engine, 8, 2, in_flight)
        .with_admission_min_free_pct(50);

    // First request: admitted even though saturated, because nothing is in
    // flight yet (liveness escape). Its infer() then blocks, holding in_flight.
    let (tx1, _rx1) = oneshot::channel();
    high.push_block(Request {
        input: make_inference_request(None),
        response_tx: tx1,
    })
    .await;

    tokio::spawn(executor.run());

    // Wait until req1 is actually running inside infer().
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while gated.started.load(Ordering::SeqCst) < 1 {
        assert!(std::time::Instant::now() < deadline, "req1 never started");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    // Second request arrives while the backend is saturated AND req1 is in
    // flight: it must be held in the queue, not dispatched.
    let (tx2, rx2) = oneshot::channel();
    high.push_block(Request {
        input: make_inference_request(None),
        response_tx: tx2,
    })
    .await;

    tokio::time::sleep(Duration::from_millis(40)).await;
    assert_eq!(
        gated.started.load(Ordering::SeqCst),
        1,
        "saturated self-batching backend must not admit a second request"
    );

    // Free the KV cache: admission should now let req2 through even though req1
    // is still in flight (proves the gate keys on occupancy, not just in_flight).
    gated.saturated.store(false, Ordering::SeqCst);
    while gated.started.load(Ordering::SeqCst) < 2 {
        assert!(
            std::time::Instant::now() < deadline,
            "req2 not admitted after KV freed"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }

    // Drain: release both blocked infers and confirm req2 completes.
    gated.release_all();
    tokio::time::timeout(Duration::from_secs(5), rx2)
        .await
        .expect("req2 did not respond in time")
        .expect("response channel dropped")
        .expect("inference failed");
}

#[tokio::test]
async fn test_gpu_executor_stamps_queue_priority_for_self_batching_backend() {
    use crate::gpu_executor::{GpuExecutor, WorkQueue};
    use std::time::Duration;

    let seen = Arc::new(std::sync::Mutex::new(Vec::<Option<u8>>::new()));
    let engine: EngineHandle = Arc::new(PriorityRecordingEngine::continuous(seen.clone()));

    let high = WorkQueue::new(64);
    let low = WorkQueue::new(64);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let executor = GpuExecutor::new(high.clone(), low.clone(), engine, 8, 2, in_flight);

    // One request on each queue, priority left unset so we observe the stamp.
    let (htx, hrx) = oneshot::channel();
    high.push_block(Request {
        input: make_inference_request(None),
        response_tx: htx,
    })
    .await;
    let (ltx, lrx) = oneshot::channel();
    low.push_block(Request {
        input: make_inference_request(None),
        response_tx: ltx,
    })
    .await;

    tokio::spawn(executor.run());

    for rx in [hrx, lrx] {
        tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .expect("executor did not respond in time")
            .expect("response channel dropped")
            .expect("inference failed");
    }

    let mut recorded = seen.lock().unwrap().clone();
    recorded.sort();
    assert_eq!(
        recorded,
        vec![Some(0), Some(1)],
        "high-queue request must be stamped priority 0 and low-queue 1, got {:?}",
        recorded
    );
}

#[tokio::test]
async fn test_gpu_executor_forwards_priority_without_coalescing_delegated_backend() {
    use crate::gpu_executor::{GpuExecutor, WorkQueue};
    use std::time::Duration;

    let seen = Arc::new(std::sync::Mutex::new(Vec::<Option<u8>>::new()));
    let engine: EngineHandle = Arc::new(PriorityRecordingEngine::delegated(seen.clone()));

    let high = WorkQueue::new(64);
    let low = WorkQueue::new(64);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let executor = GpuExecutor::new(high.clone(), low.clone(), engine, 8, 2, in_flight);

    let mut receivers = Vec::new();
    let (high_tx, high_rx) = oneshot::channel();
    high.push_block(Request {
        input: make_inference_request(None),
        response_tx: high_tx,
    })
    .await;
    receivers.push(high_rx);

    for _ in 0..4 {
        let (response_tx, response_rx) = oneshot::channel();
        low.push_block(Request {
            input: make_inference_request(None),
            response_tx,
        })
        .await;
        receivers.push(response_rx);
    }

    tokio::spawn(executor.run());

    for rx in receivers {
        tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .expect("executor did not respond in time")
            .expect("response channel dropped")
            .expect("inference failed");
    }

    let mut recorded = seen.lock().unwrap().clone();
    recorded.sort();
    assert_eq!(
        recorded,
        vec![Some(0), Some(1), Some(1), Some(1), Some(1)],
        "delegated requests must be dispatched singly with parent queue priority, got {:?}",
        recorded
    );
}

#[tokio::test]
async fn test_gpu_executor_no_batch_for_non_capable_backend() {
    use crate::gpu_executor::{GpuExecutor, WorkQueue};
    use std::time::Duration;

    // MockEngine keeps the default max_batch() == 1, so high-priority requests
    // must stay on the single-dispatch path even when a burst is queued.
    let engine: EngineHandle = Arc::new(MockEngine::new(EngineMetrics::default()));
    let high = WorkQueue::new(64);
    let low = WorkQueue::new(64);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let executor = GpuExecutor::new(high.clone(), low.clone(), engine, 8, 2, in_flight);

    let mut receivers = Vec::new();
    for _ in 0..4 {
        let (response_tx, response_rx) = oneshot::channel();
        high.push_block(Request {
            input: make_inference_request(None),
            response_tx,
        })
        .await;
        receivers.push(response_rx);
    }

    tokio::spawn(executor.run());

    for rx in receivers {
        tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .expect("executor did not respond in time")
            .expect("response channel dropped")
            .expect("inference failed");
    }
}
