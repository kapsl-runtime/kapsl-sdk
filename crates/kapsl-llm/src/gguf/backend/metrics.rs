//! Engine metrics written by the GGUF scheduler loop.

use crate::gguf_backend::{ActiveSeq, GgufRequest, GgufServingConfig, PendingPrefill};
use kapsl_engine_api::EngineMetrics;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

#[cfg(feature = "gguf")]
pub(super) fn record_gguf_token_metrics(
    metrics: &Arc<Mutex<EngineMetrics>>,
    prompt_tokens: usize,
    generated_tokens: usize,
) {
    if let Ok(mut snapshot) = metrics.lock() {
        snapshot.prompt_tokens_total = snapshot
            .prompt_tokens_total
            .saturating_add(prompt_tokens as u64);
        snapshot.generated_tokens_total = snapshot
            .generated_tokens_total
            .saturating_add(generated_tokens as u64);
        snapshot.refresh_timestamp();
    }
}

#[cfg(feature = "gguf")]
pub(super) fn record_gguf_decode_work_metrics(
    metrics: &Arc<Mutex<EngineMetrics>>,
    steps: u64,
    tokens_evaluated: u64,
) {
    if steps == 0 && tokens_evaluated == 0 {
        return;
    }
    if let Ok(mut snapshot) = metrics.lock() {
        snapshot.decode_steps_total = snapshot.decode_steps_total.saturating_add(steps);
        snapshot.decode_tokens_evaluated_total = snapshot
            .decode_tokens_evaluated_total
            .saturating_add(tokens_evaluated);
        snapshot.refresh_timestamp();
    }
}

#[cfg(feature = "gguf")]
pub(super) fn record_gguf_partial_reuse_metrics(
    metrics: &Arc<Mutex<EngineMetrics>>,
    hits: u64,
    tokens_saved: u64,
) {
    if hits == 0 && tokens_saved == 0 {
        return;
    }
    if let Ok(mut snapshot) = metrics.lock() {
        snapshot.kv_partial_reuse_hits_total =
            snapshot.kv_partial_reuse_hits_total.saturating_add(hits);
        snapshot.kv_partial_reuse_tokens_saved_total = snapshot
            .kv_partial_reuse_tokens_saved_total
            .saturating_add(tokens_saved);
        snapshot.refresh_timestamp();
    }
}

#[cfg(feature = "gguf")]
pub(super) fn update_gguf_metrics(
    metrics: &Arc<Mutex<EngineMetrics>>,
    config: GgufServingConfig,
    waiting: &VecDeque<GgufRequest>,
    pending: &VecDeque<PendingPrefill>,
    active: &[ActiveSeq],
    batch_tokens: usize,
) {
    let total_cells = config.total_ctx();
    let used_cells = if config.uses_state_space_memory {
        // Recurrent/hybrid memory holds one constant-size state per active
        // sequence, not a per-token cell — the position-scaled formula below
        // would report KV usage growing as generation progresses even though
        // real memory stays flat, which would feed a false pressure signal to
        // autoscaling/admission. Approximate as one used cell per in-flight
        // sequence instead.
        pending.len().saturating_add(active.len()).min(total_cells)
    } else {
        let pending_cells = pending
            .iter()
            .map(|pref| pref.next_token.min(pref.tokens.len()))
            .sum::<usize>();
        let active_cells = active
            .iter()
            .map(|seq| seq.pos.max(0) as usize)
            .sum::<usize>();
        pending_cells.saturating_add(active_cells).min(total_cells)
    };
    let capacity_bytes = total_cells.saturating_mul(config.kv_bytes_per_cell);

    if let Ok(mut snapshot) = metrics.lock() {
        snapshot.batch_size = batch_tokens;
        snapshot.queue_depth = waiting.len() + pending.len();
        snapshot.kv_cache_blocks_total = total_cells;
        snapshot.kv_cache_blocks_free = total_cells.saturating_sub(used_cells);
        snapshot.kv_cache_sequences = pending.len() + active.len();
        snapshot.kv_cache_bytes_capacity = capacity_bytes;
        snapshot.kv_cache_bytes_used = used_cells.saturating_mul(config.kv_bytes_per_cell);
        snapshot.refresh_timestamp();
    }
}
