//! The memory admission a request carries: a reservation that is
//! released when its guard is dropped.

use crate::EngineError;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// One-shot hook used by a self-scheduling backend to acquire request memory
/// only after it has assigned an execution slot.
///
/// The returned guard owns the runtime lease. Backends must hold it until the
/// slot's backing memory has been released; dropping it returns the reservation
/// to the runtime authority.
#[derive(Clone)]
pub struct RequestMemoryAdmission {
    inner: Arc<RequestMemoryAdmissionInner>,
}

struct RequestMemoryAdmissionInner {
    acquired: AtomicBool,
    acquire:
        Box<dyn Fn() -> Result<RequestMemoryAdmissionGuard, EngineError> + Send + Sync + 'static>,
}

impl RequestMemoryAdmission {
    pub fn new<F, T>(acquire: F) -> Self
    where
        F: Fn() -> Result<T, EngineError> + Send + Sync + 'static,
        T: Send + 'static,
    {
        Self {
            inner: Arc::new(RequestMemoryAdmissionInner {
                acquired: AtomicBool::new(false),
                acquire: Box::new(move || acquire().map(RequestMemoryAdmissionGuard::new)),
            }),
        }
    }

    /// Acquire this request's memory exactly once.
    pub fn acquire(&self) -> Result<RequestMemoryAdmissionGuard, EngineError> {
        if self.inner.acquired.swap(true, Ordering::AcqRel) {
            return Err(EngineError::backend(
                "request memory admission was acquired more than once",
            ));
        }
        (self.inner.acquire)()
    }
}

impl fmt::Debug for RequestMemoryAdmission {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RequestMemoryAdmission")
            .field("acquired", &self.inner.acquired.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

/// Opaque request-lifetime memory lease returned by
/// [`RequestMemoryAdmission::acquire`].
pub struct RequestMemoryAdmissionGuard {
    _lease: Box<dyn Send + 'static>,
}

impl RequestMemoryAdmissionGuard {
    fn new<T: Send + 'static>(lease: T) -> Self {
        Self {
            _lease: Box::new(lease),
        }
    }
}

impl fmt::Debug for RequestMemoryAdmissionGuard {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RequestMemoryAdmissionGuard")
            .finish_non_exhaustive()
    }
}
