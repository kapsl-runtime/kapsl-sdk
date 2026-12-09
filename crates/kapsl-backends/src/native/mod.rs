//! Native CUDA inference backend — continuous-batching scheduler.
//!
//! # Architecture
//!
//! A dedicated OS thread ("scheduler") owns `BackendInner` exclusively and
//! runs a tight loop:
//!
//! 1. Drain pending `SchedulerCmd::Request` messages from the inbox channel.
//!    For each new request run prefill and add the sequence to the active set.
//! 2. If the active set is non-empty, call `batch_decode_compute` once to
//!    advance ALL active sequences by one token in a single batched forward pass.
//! 3. Emit generated tokens, check EOS / max-tokens, remove finished sequences.
//!
//! `NativeBackend::infer()` and `infer_stream()` post requests to the scheduler
//! and wait on a `tokio::sync::oneshot` or `mpsc` channel for results.
//! The mutex is held for < 1 µs (to clone the sender), never during GPU compute.

#[cfg(feature = "native")]
#[path = "inner/mod.rs"]
mod inner;

#[cfg(feature = "native")]
pub use inner::NativeBackend;

#[cfg(all(feature = "native", test))]
#[path = "hotswap_tests.rs"]
mod native_hotswap_tests;
