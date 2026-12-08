//! Cooperative cancellation of a request: the token a caller cancels and
//! the future an engine waits on.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

#[derive(Debug, Default)]
struct CancellationState {
    cancelled: AtomicBool,
    next_waiter_id: AtomicU64,
    waiters: Mutex<Vec<(u64, Waker)>>,
}

#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    state: Arc<CancellationState>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        if self.state.cancelled.swap(true, Ordering::SeqCst) {
            return;
        }
        let waiters = {
            let mut waiters = self
                .state
                .waiters
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *waiters)
        };
        for (_, waiter) in waiters {
            waiter.wake();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::SeqCst)
    }

    /// Wait until cancellation without polling or retaining a dropped task.
    pub fn cancelled(&self) -> impl Future<Output = ()> + Send + 'static {
        CancellationWaiter {
            state: Arc::clone(&self.state),
            waiter_id: self.state.next_waiter_id.fetch_add(1, Ordering::Relaxed),
            registered: false,
        }
    }
}

struct CancellationWaiter {
    state: Arc<CancellationState>,
    waiter_id: u64,
    registered: bool,
}

impl Future for CancellationWaiter {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        if self.state.cancelled.load(Ordering::SeqCst) {
            return Poll::Ready(());
        }
        let mut waiters = self
            .state
            .waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.state.cancelled.load(Ordering::SeqCst) {
            return Poll::Ready(());
        }
        if let Some((_, waiter)) = waiters
            .iter_mut()
            .find(|(waiter_id, _)| *waiter_id == self.waiter_id)
        {
            if !waiter.will_wake(context.waker()) {
                *waiter = context.waker().clone();
            }
        } else {
            waiters.push((self.waiter_id, context.waker().clone()));
        }
        drop(waiters);
        self.registered = true;
        Poll::Pending
    }
}

impl Drop for CancellationWaiter {
    fn drop(&mut self) {
        if !self.registered {
            return;
        }
        let mut waiters = self
            .state
            .waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        waiters.retain(|(waiter_id, _)| *waiter_id != self.waiter_id);
    }
}
