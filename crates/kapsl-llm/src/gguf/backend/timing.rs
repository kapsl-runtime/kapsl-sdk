//! Opt-in stage timing of the scheduler loop: the counters, the guard that
//! feeds them and the periodic log line.

use crate::gguf_backend::{
    GGUF_TIMING_ENV, GGUF_TIMING_LOG_EVERY_DEFAULT, GGUF_TIMING_LOG_EVERY_ENV,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_BATCH_BUILD_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_BATCH_BUILD_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_DECODE_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_DECODE_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_SAMPLE_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_SAMPLE_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_PIECE_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_PIECE_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_EMIT_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_EMIT_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_KV_RESERVE_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_KV_RESERVE_US: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_KV_FAST_PATH_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_KV_EXTEND_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
pub(super) static GGUF_TIMING_KV_LOOKUP_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "gguf")]
static GGUF_TIMING_LAST_LOGGED_SAMPLE_CALLS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "gguf")]
fn gguf_timing_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(GGUF_TIMING_ENV)
            .ok()
            .map(|v| {
                let v = v.trim().to_ascii_lowercase();
                !matches!(v.as_str(), "" | "0" | "false" | "no" | "off")
            })
            .unwrap_or(false)
    })
}

#[cfg(feature = "gguf")]
fn gguf_timing_log_every() -> u64 {
    static LOG_EVERY: OnceLock<u64> = OnceLock::new();
    *LOG_EVERY.get_or_init(|| {
        std::env::var(GGUF_TIMING_LOG_EVERY_ENV)
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(GGUF_TIMING_LOG_EVERY_DEFAULT)
    })
}

#[cfg(feature = "gguf")]
fn gguf_timing_elapsed_us(start: Instant) -> u64 {
    start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

#[cfg(feature = "gguf")]
fn gguf_timing_record(calls: &AtomicU64, micros: &AtomicU64, start: Instant) {
    calls.fetch_add(1, Ordering::Relaxed);
    micros.fetch_add(gguf_timing_elapsed_us(start), Ordering::Relaxed);
}

#[cfg(feature = "gguf")]
pub(super) struct GgufTimingGuard {
    calls: &'static AtomicU64,
    micros: &'static AtomicU64,
    start: Option<Instant>,
}

#[cfg(feature = "gguf")]
impl GgufTimingGuard {
    pub(super) fn new(calls: &'static AtomicU64, micros: &'static AtomicU64) -> Self {
        Self {
            calls,
            micros,
            start: gguf_timing_enabled().then(Instant::now),
        }
    }
}

#[cfg(feature = "gguf")]
impl Drop for GgufTimingGuard {
    fn drop(&mut self) {
        if let Some(start) = self.start.take() {
            gguf_timing_record(self.calls, self.micros, start);
        }
    }
}

#[cfg(feature = "gguf")]
fn gguf_timing_avg_us(calls: u64, micros: u64) -> f64 {
    if calls == 0 {
        0.0
    } else {
        micros as f64 / calls as f64
    }
}

#[cfg(feature = "gguf")]
pub(super) fn gguf_timing_maybe_log(force: bool) {
    if !gguf_timing_enabled() {
        return;
    }

    let sample_calls = GGUF_TIMING_SAMPLE_CALLS.load(Ordering::Relaxed);
    if sample_calls == 0 {
        return;
    }

    let log_every = gguf_timing_log_every();
    let last = GGUF_TIMING_LAST_LOGGED_SAMPLE_CALLS.load(Ordering::Relaxed);
    if !force && sample_calls / log_every == last / log_every {
        return;
    }
    GGUF_TIMING_LAST_LOGGED_SAMPLE_CALLS.store(sample_calls, Ordering::Relaxed);

    let batch_calls = GGUF_TIMING_BATCH_BUILD_CALLS.load(Ordering::Relaxed);
    let batch_us = GGUF_TIMING_BATCH_BUILD_US.load(Ordering::Relaxed);
    let decode_calls = GGUF_TIMING_DECODE_CALLS.load(Ordering::Relaxed);
    let decode_us = GGUF_TIMING_DECODE_US.load(Ordering::Relaxed);
    let sample_us = GGUF_TIMING_SAMPLE_US.load(Ordering::Relaxed);
    let piece_calls = GGUF_TIMING_PIECE_CALLS.load(Ordering::Relaxed);
    let piece_us = GGUF_TIMING_PIECE_US.load(Ordering::Relaxed);
    let emit_calls = GGUF_TIMING_EMIT_CALLS.load(Ordering::Relaxed);
    let emit_us = GGUF_TIMING_EMIT_US.load(Ordering::Relaxed);
    let kv_calls = GGUF_TIMING_KV_RESERVE_CALLS.load(Ordering::Relaxed);
    let kv_us = GGUF_TIMING_KV_RESERVE_US.load(Ordering::Relaxed);
    let kv_fast = GGUF_TIMING_KV_FAST_PATH_CALLS.load(Ordering::Relaxed);
    let kv_extend = GGUF_TIMING_KV_EXTEND_CALLS.load(Ordering::Relaxed);
    let kv_lookup = GGUF_TIMING_KV_LOOKUP_CALLS.load(Ordering::Relaxed);

    eprintln!(
        "[gguf-timing] calls batch={} decode={} sample={} piece={} emit={} kv={} \
         avg_us batch={:.1} decode={:.1} sample={:.1} piece={:.1} emit={:.1} kv={:.1} \
         kv_paths fast={} extend={} lookup={}",
        batch_calls,
        decode_calls,
        sample_calls,
        piece_calls,
        emit_calls,
        kv_calls,
        gguf_timing_avg_us(batch_calls, batch_us),
        gguf_timing_avg_us(decode_calls, decode_us),
        gguf_timing_avg_us(sample_calls, sample_us),
        gguf_timing_avg_us(piece_calls, piece_us),
        gguf_timing_avg_us(emit_calls, emit_us),
        gguf_timing_avg_us(kv_calls, kv_us),
        kv_fast,
        kv_extend,
        kv_lookup,
    );
}
