//! `BatchingPolicy`: whether and how an engine's requests may be
//! batched.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchingMode {
    /// Do not intentionally coalesce requests in the outer scheduler.
    None,
    /// Stack compatible independent requests and execute them via `infer_batch`.
    RequestCoalescing,
    /// Backend owns active-sequence/token batching internally.
    Continuous,
    /// Backend or downstream service owns batching; the local scheduler should
    /// avoid request-level coalescing.
    Delegated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchingPolicy {
    pub mode: BatchingMode,
    pub max_requests: usize,
    pub queue_delay_ms: Option<u64>,
    pub max_batched_tokens: Option<usize>,
    pub supports_priority: bool,
}

impl BatchingPolicy {
    pub fn none() -> Self {
        Self {
            mode: BatchingMode::None,
            max_requests: 1,
            queue_delay_ms: None,
            max_batched_tokens: None,
            supports_priority: false,
        }
    }

    pub fn request_coalescing(max_requests: usize) -> Self {
        Self {
            mode: BatchingMode::RequestCoalescing,
            max_requests: max_requests.max(1),
            queue_delay_ms: None,
            max_batched_tokens: None,
            supports_priority: false,
        }
    }

    pub fn continuous(max_requests: usize) -> Self {
        Self {
            mode: BatchingMode::Continuous,
            max_requests: max_requests.max(1),
            queue_delay_ms: None,
            max_batched_tokens: None,
            supports_priority: false,
        }
    }

    pub fn delegated() -> Self {
        Self {
            mode: BatchingMode::Delegated,
            max_requests: 1,
            queue_delay_ms: None,
            max_batched_tokens: None,
            supports_priority: false,
        }
    }

    pub fn with_queue_delay_ms(mut self, queue_delay_ms: u64) -> Self {
        self.queue_delay_ms = Some(queue_delay_ms);
        self
    }

    pub fn with_priority_support(mut self) -> Self {
        self.supports_priority = true;
        self
    }

    pub fn from_legacy(max_batch: usize, self_batches: bool) -> Self {
        if self_batches {
            Self::continuous(max_batch.max(1)).with_priority_support()
        } else if max_batch > 1 {
            Self::request_coalescing(max_batch)
        } else {
            Self::none()
        }
    }
}
