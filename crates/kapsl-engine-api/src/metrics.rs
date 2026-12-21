//! `EngineMetrics`: the counters and gauges an engine reports about
//! itself.

use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineMetrics {
    pub inference_time: f64,
    pub memory_usage: usize,
    pub gpu_utilization: f64,
    pub throughput: f64,
    pub batch_size: usize,
    pub queue_depth: usize,
    pub error_rate: f64,
    pub collected_at_ms: u64,
    pub kv_cache_bytes_used: usize,
    pub kv_cache_bytes_capacity: usize,
    pub kv_cache_blocks_total: usize,
    pub kv_cache_blocks_free: usize,
    pub kv_cache_sequences: usize,
    pub kv_cache_evicted_blocks: u64,
    pub kv_cache_evicted_sequences: u64,
    pub kv_cache_packed_layers: usize,
    pub kv_cache_cpu_offloaded_blocks: u64,
    pub prompt_tokens_total: u64,
    pub generated_tokens_total: u64,
    pub decode_steps_total: u64,
    pub decode_tokens_evaluated_total: u64,
    pub kv_partial_reuse_hits_total: u64,
    pub kv_partial_reuse_tokens_saved_total: u64,
    /// Operational health of the engine: 0 = healthy, 1 = degraded, 2 = dead.
    /// Reported from the cross-model scheduler's per-engine health state.
    pub engine_health: u8,
    pub onnx_session_pool_total: usize,
    pub onnx_session_pool_idle: usize,
    pub onnx_session_pool_waits_total: u64,
    pub onnx_session_pool_wait_seconds_total: f64,
}

impl EngineMetrics {
    pub fn new() -> Self {
        Self {
            inference_time: 0.0,
            memory_usage: 0,
            gpu_utilization: 0.0,
            throughput: 0.0,
            batch_size: 0,
            queue_depth: 0,
            error_rate: 0.0,
            collected_at_ms: Self::now_ms(),
            kv_cache_bytes_used: 0,
            kv_cache_bytes_capacity: 0,
            kv_cache_blocks_total: 0,
            kv_cache_blocks_free: 0,
            kv_cache_sequences: 0,
            kv_cache_evicted_blocks: 0,
            kv_cache_evicted_sequences: 0,
            kv_cache_packed_layers: 0,
            kv_cache_cpu_offloaded_blocks: 0,
            prompt_tokens_total: 0,
            generated_tokens_total: 0,
            decode_steps_total: 0,
            decode_tokens_evaluated_total: 0,
            kv_partial_reuse_hits_total: 0,
            kv_partial_reuse_tokens_saved_total: 0,
            engine_health: 0,
            onnx_session_pool_total: 0,
            onnx_session_pool_idle: 0,
            onnx_session_pool_waits_total: 0,
            onnx_session_pool_wait_seconds_total: 0.0,
        }
    }

    pub fn refresh_timestamp(&mut self) {
        self.collected_at_ms = Self::now_ms();
    }

    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }
}

impl Default for EngineMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// How busy a backend's pool of inference sessions is.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SessionPoolMetrics {
    /// Sessions in the pool.
    pub total: usize,
    /// Sessions that serve no request at the moment.
    pub idle: usize,
    /// Requests that had to wait for a session.
    pub waits_total: u64,
    /// How long those requests waited, in seconds.
    pub wait_seconds_total: f64,
}

impl EngineMetrics {
    /// The backend's pool of inference sessions. All zero for a backend
    /// that has none.
    ///
    /// The fields behind it are called `onnx_session_pool_*`, after the first
    /// backend that had such a pool. They keep those names, which are also
    /// the JSON keys a backend pack reports them under. Code that serves any
    /// backend reads and writes the figures here.
    pub fn session_pool(&self) -> SessionPoolMetrics {
        SessionPoolMetrics {
            total: self.onnx_session_pool_total,
            idle: self.onnx_session_pool_idle,
            waits_total: self.onnx_session_pool_waits_total,
            wait_seconds_total: self.onnx_session_pool_wait_seconds_total,
        }
    }

    /// Set the figures of the backend's pool of inference sessions.
    pub fn set_session_pool(&mut self, pool: SessionPoolMetrics) {
        self.onnx_session_pool_total = pool.total;
        self.onnx_session_pool_idle = pool.idle;
        self.onnx_session_pool_waits_total = pool.waits_total;
        self.onnx_session_pool_wait_seconds_total = pool.wait_seconds_total;
    }
}
