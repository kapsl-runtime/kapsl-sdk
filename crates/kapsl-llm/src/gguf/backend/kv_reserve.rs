//! The callbacks llama.cpp makes into the shared KV pool: reserve (single
//! sequence, windowed and multi-sequence), restore from CPU, commit, release
//! and touch.

use crate::gguf_backend::{
    block_table_ptr, htod_sync_copy, windowed_layer_capacity, CpuEvictedState, GgufMultiSeqState,
    GgufSharedKvPoolState, GgufSharedKvReservation, GgufWindowedKvConfig, GgufWindowedReservation,
    GGUF_TIMING_KV_EXTEND_CALLS, GGUF_TIMING_KV_FAST_PATH_CALLS,
};
use kapsl_hal::gpu_arena::GpuBlockPool;
use kapsl_hal::prefix_cache::PrefixBlockCache;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

// ── CPU-eviction needs-restore callback ──────────────────────────────────────

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) unsafe extern "C" fn gguf_kapsl_kv_needs_restore(
    user_data: *mut std::ffi::c_void,
    _session_id: u64,
) -> u32 {
    if user_data.is_null() {
        return 0;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);
    match &*state.evicted.lock().unwrap() {
        Some(e) => {
            let block_size = state.handle.pool.block_size().max(1);
            (e.n_logical_at_eviction * block_size) as u32
        }
        None => 0,
    }
}

// ── Block allocation helper ───────────────────────────────────────────────────

/// Allocate `n_needed` blocks from the pool.
///
/// On first-pass failure, evicts the oldest zero-refcount prefix-cache entries
/// to free GPU blocks, then retries.  Drains and returns `false` when blocks
/// cannot be obtained even after eviction.
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn alloc_blocks_with_cache_eviction(
    state: &GgufSharedKvPoolState,
    n_needed: usize,
    out: &mut Vec<u32>,
) -> bool {
    // First pass: allocate as many blocks as are immediately available.
    while out.len() < n_needed {
        match state.handle.pool.alloc_block() {
            Ok(b) => out.push(b),
            Err(_) => break,
        }
    }
    if out.len() == n_needed {
        return true;
    }

    // Evict LRU zero-refcount prefix-cache entries to reclaim GPU blocks.
    let still_needed = n_needed - out.len();
    if let Some(cache) = &state.prefix_cache {
        if let Ok(mut c) = cache.lock() {
            let freed = c.evict_lru_for_device(state.device_id, still_needed);
            for (p, ids) in freed {
                for id in ids {
                    p.free_block(id);
                }
            }
        }
    }

    // Second pass after eviction.
    while out.len() < n_needed {
        match state.handle.pool.alloc_block() {
            Ok(b) => out.push(b),
            Err(_) => {
                for b in out.drain(..) {
                    state.handle.pool.free_block(b);
                }
                return false;
            }
        }
    }
    true
}

// ── Windowed (Phase 2) reserve handler ───────────────────────────────────────

/// Reserve or grow the single-sequence windowed reservation.
///
/// Serves both the `reserve` and `reserve_prefix` callbacks when
/// `state.windowed` is set (prefix hits are always 0 in windowed mode: ring
/// blocks are overwritten in place, so cached prefixes would go stale).
/// Returns `(block_table_device_ptr, n_logical_blocks)` on success.
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn gguf_windowed_reserve_impl(
    state: &GgufSharedKvPoolState,
    windowed: &GgufWindowedKvConfig,
    tokens_needed: usize,
) -> Option<(*mut u32, usize)> {
    let pool = &state.handle.pool;
    let block_size = pool.block_size().max(1);
    let logical = tokens_needed.div_ceil(block_size).max(1);
    if logical > state.max_blocks_per_seq {
        return None;
    }

    let mut inner = state.windowed_inner.lock().unwrap();

    // Fast path: the current reservation already covers the request.
    if inner.block_table.is_some() && inner.n_logical_blocks >= logical {
        inner.n_tokens_reserved = inner.n_tokens_reserved.max(tokens_needed);
        let ptr = block_table_ptr(inner.block_table.as_ref()?);
        GGUF_TIMING_KV_FAST_PATH_CALLS.fetch_add(1, Ordering::Relaxed);
        return Some((ptr, inner.n_logical_blocks));
    }

    // Grow every layer to its (ring-capped) target, all-or-nothing. Existing
    // blocks keep their KV data; only the extension is freshly allocated.
    if inner.layers.is_empty() {
        inner.layers = vec![Vec::new(); state.n_layers];
    }
    let targets: Vec<usize> = (0..state.n_layers)
        .map(|il| windowed_layer_capacity(logical, windowed.layer_window(il)))
        .collect();
    let prev_lens: Vec<usize> = inner.layers.iter().map(|v| v.len()).collect();
    let total_needed: usize = targets
        .iter()
        .zip(&prev_lens)
        .map(|(t, c)| t.saturating_sub(*c))
        .sum();
    let mut fresh: Vec<u32> = Vec::with_capacity(total_needed);
    if total_needed > 0 && !alloc_blocks_with_cache_eviction(state, total_needed, &mut fresh) {
        return None;
    }
    let mut next = 0usize;
    for (layer, (&target, &prev)) in targets.iter().zip(&prev_lens).enumerate() {
        let take = target.saturating_sub(prev);
        inner.layers[layer].extend_from_slice(&fresh[next..next + take]);
        next += take;
    }

    // Rebuild the host table. Full layers index directly; SWA layers wrap
    // around their ring so logical position P reuses ring slot P % ring_len —
    // recycling a physical block exactly when it falls out of the window.
    let mut host_table = vec![0u32; state.n_layers * state.max_blocks_per_seq];
    for (layer, blocks) in inner.layers.iter().enumerate() {
        for pos in 0..logical {
            host_table[layer * state.max_blocks_per_seq + pos] = blocks[pos % blocks.len()];
        }
    }

    let table = match htod_sync_copy(pool.device(), &host_table) {
        Ok(t) => t,
        Err(_) => {
            // Roll back the extension; established blocks keep their KV data.
            for (layer, &prev) in prev_lens.iter().enumerate() {
                for b in inner.layers[layer].drain(prev..) {
                    pool.free_block(b);
                }
            }
            return None;
        }
    };
    let table_ptr = block_table_ptr(&table);

    inner.block_table = Some(table);
    inner.n_logical_blocks = logical;
    inner.n_tokens_reserved = tokens_needed;
    GGUF_TIMING_KV_EXTEND_CALLS.fetch_add(1, Ordering::Relaxed);
    Some((table_ptr, logical))
}

// ── CPU-restore helper ────────────────────────────────────────────────────────

/// Re-allocate GPU blocks and upload KV data from a `CpuEvictedState`.
///
/// `logical_blocks` is the total number of logical positions the caller needs.
/// `n_prefix_hits` cached positions (from the prefix cache) are placed first in
/// the block table; restored + fresh positions follow.
///
/// On success, updates `inner` and writes the output pointers.
/// On allocation failure, restores the evicted state so a future call can retry.
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn gguf_restore_from_cpu(
    state: &GgufSharedKvPoolState,
    evicted: CpuEvictedState,
    logical_blocks: usize,
    n_prefix_hits: usize,
    prefix_hit_block_ids: &[Vec<u32>], // per-hit, per-layer block ids; len == n_prefix_hits
    block_table_device_out: *mut *mut u32,
    n_logical_out: *mut u32,
    n_prefix_hits_out: *mut u32, // may be null for non-prefix path
) -> bool {
    let n_layers = state.n_layers;
    let pool = &state.handle.pool;
    let n_new = logical_blocks.saturating_sub(n_prefix_hits);
    let n_restore = n_new.min(evicted.n_logical);
    let n_fresh = n_new.saturating_sub(n_restore);
    let total_phys = n_new * n_layers;

    let mut new_blocks: Vec<u32> = Vec::with_capacity(total_phys);
    if !alloc_blocks_with_cache_eviction(state, total_phys, &mut new_blocks) {
        *state.evicted.lock().unwrap() = Some(evicted);
        return false;
    }

    // Upload saved KV data for the restored positions.
    for layer in 0..n_layers {
        for pos in 0..n_restore {
            let block_id = new_blocks[layer * n_new + pos];
            let cpu_slot = evicted.slots[layer * evicted.n_logical + pos];
            if let Ok(data) = evicted.store.load_block(cpu_slot) {
                let half = data.len() / 2;
                if pool
                    .upload_block(block_id, &data[..half], &data[half..])
                    .is_err()
                {
                    for b in new_blocks {
                        pool.free_block(b);
                    }
                    *state.evicted.lock().unwrap() = Some(evicted);
                    return false;
                }
            }
        }
    }
    // `n_fresh` positions (after the restored ones) start with uninitialized
    // KV data — llama.cpp will overwrite them during the forward pass.

    // Build block table: prefix-hit blocks first, then restored+fresh blocks.
    let mut host_table = vec![0u32; n_layers * state.max_blocks_per_seq];
    for layer in 0..n_layers {
        for (hit_pos, block_ids) in prefix_hit_block_ids.iter().enumerate() {
            let blk = block_ids
                .get(layer)
                .copied()
                .unwrap_or_else(|| block_ids.first().copied().unwrap_or(0));
            host_table[layer * state.max_blocks_per_seq + hit_pos] = blk;
        }
        for pos in 0..n_new {
            host_table[layer * state.max_blocks_per_seq + n_prefix_hits + pos] =
                new_blocks[layer * n_new + pos];
        }
    }

    let table = match htod_sync_copy(pool.device(), &host_table) {
        Ok(t) => t,
        Err(_) => {
            for b in new_blocks {
                pool.free_block(b);
            }
            *state.evicted.lock().unwrap() = Some(evicted);
            return false;
        }
    };
    let table_ptr = block_table_ptr(&table);

    let mut inner = state.inner.lock().unwrap();
    gguf_release_reservation_inner(&mut inner, &state.prefix_cache, pool, n_layers);
    inner.owned_blocks = new_blocks;
    inner.n_new_logical = n_new;
    inner.n_promoted_logical = 0;
    inner.all_hashes = Vec::new();
    inner.n_prefix_hits = n_prefix_hits;
    inner.model_fingerprint = state.model_fingerprint;
    inner.block_table = Some(table);
    inner.block_table_host = host_table;
    inner.n_logical_blocks = logical_blocks;
    inner.n_tokens_reserved = logical_blocks.saturating_mul(state.handle.pool.block_size().max(1));

    unsafe {
        *block_table_device_out = table_ptr;
        *n_logical_out = logical_blocks as u32;
        if !n_prefix_hits_out.is_null() {
            *n_prefix_hits_out = n_prefix_hits as u32;
        }
    }
    log::info!(
        "[gguf] restored {} positions from CPU ({} fresh) to GPU after eviction",
        n_restore,
        n_fresh
    );
    true
}

// ── Reserve callback (no prefix cache) ───────────────────────────────────────

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) unsafe extern "C" fn gguf_kapsl_kv_reserve(
    user_data: *mut std::ffi::c_void,
    _session_id: u64,
    tokens_needed: u32,
    block_table_device_out: *mut *mut u32,
    n_blocks_out: *mut u32,
) -> bool {
    if user_data.is_null() || block_table_device_out.is_null() || n_blocks_out.is_null() {
        return false;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);

    // ── Windowed (Phase 2) path ───────────────────────────────────────────
    if let Some(windowed) = &state.windowed {
        return match gguf_windowed_reserve_impl(state, windowed, tokens_needed as usize) {
            Some((table_ptr, logical)) => {
                *block_table_device_out = table_ptr;
                *n_blocks_out = logical as u32;
                true
            }
            None => false,
        };
    }

    let block_size = state.handle.pool.block_size().max(1);
    let logical_blocks = (tokens_needed as usize).div_ceil(block_size).max(1);
    if logical_blocks > state.max_blocks_per_seq {
        return false;
    }

    // ── Restore path: re-upload CPU-evicted blocks ────────────────────────
    let evicted_opt = state.evicted.lock().unwrap().take();
    if let Some(evicted) = evicted_opt {
        return gguf_restore_from_cpu(
            state,
            evicted,
            logical_blocks,
            0,
            &[],
            block_table_device_out,
            n_blocks_out,
            std::ptr::null_mut(),
        );
    }

    // ── Fresh allocation ──────────────────────────────────────────────────
    let needed_physical = logical_blocks.saturating_mul(state.n_layers);
    if needed_physical > state.handle.cap() {
        return false;
    }

    let mut new_blocks = Vec::with_capacity(needed_physical);
    if !alloc_blocks_with_cache_eviction(state, needed_physical, &mut new_blocks) {
        return false;
    }

    let mut host_table = vec![0u32; state.n_layers * state.max_blocks_per_seq];
    for layer in 0..state.n_layers {
        for pos in 0..logical_blocks {
            host_table[layer * state.max_blocks_per_seq + pos] =
                new_blocks[layer * logical_blocks + pos];
        }
    }
    let table = match htod_sync_copy(state.handle.pool.device(), &host_table) {
        Ok(t) => t,
        Err(_) => {
            for b in new_blocks {
                state.handle.pool.free_block(b);
            }
            return false;
        }
    };
    let table_ptr = block_table_ptr(&table);

    let mut inner = state.inner.lock().unwrap();
    gguf_release_reservation_inner(
        &mut inner,
        &state.prefix_cache,
        &state.handle.pool,
        state.n_layers,
    );
    inner.owned_blocks = new_blocks;
    inner.n_new_logical = logical_blocks;
    inner.n_promoted_logical = 0;
    inner.all_hashes = Vec::new();
    inner.n_prefix_hits = 0;
    inner.model_fingerprint = state.model_fingerprint;
    inner.block_table = Some(table);
    inner.block_table_host = host_table;
    inner.n_logical_blocks = logical_blocks;
    inner.n_tokens_reserved = tokens_needed as usize;

    *block_table_device_out = table_ptr;
    *n_blocks_out = logical_blocks as u32;
    true
}

// ── Multi-sequence reserve callback ──────────────────────────────────────────
//
// Reserves blocks for ONE sequence slot (keyed by seq_id) in the combined block
// table, growing the slot's per-layer block ownership as the sequence's context
// grows. Block ownership is persistent across decode steps (never freed until
// the sequence is released) so KV data survives. The combined table upload is
// deferred to `gguf_kapsl_kv_commit_seq` so one decode batch performs at most
// one H2D copy.
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) unsafe extern "C" fn gguf_kapsl_kv_reserve_seq(
    user_data: *mut std::ffi::c_void,
    seq_id: u64,
    tokens_needed: u32,
    block_table_device_out: *mut *mut u32,
    n_blocks_out: *mut u32,
) -> bool {
    if user_data.is_null() || block_table_device_out.is_null() || n_blocks_out.is_null() {
        return false;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);
    let block_size = state.handle.pool.block_size().max(1);
    let logical = (tokens_needed as usize).div_ceil(block_size).max(1);
    if logical > state.max_blocks_per_seq {
        return false;
    }
    let slot = seq_id as usize;
    if slot >= state.n_seq_slots {
        return false;
    }
    let n_layers = state.n_layers;
    let seq_stride = n_layers * state.max_blocks_per_seq;

    let mut m = state.multi.lock().unwrap();

    // Grow this sequence's per-layer block ownership to cover `logical`
    // blocks, all-or-nothing to keep the slot consistent on allocation
    // failure. Without windowing every layer's target is `logical` and the
    // ring mapping below degenerates to the identity; with windowing (Phase 2)
    // SWA layers cap at the ring size and their table entries wrap around.
    let have = m.seq_logical.get(&seq_id).copied().unwrap_or_else(|| {
        m.sessions
            .get(&seq_id)
            .map(|owned| owned.iter().map(|v| v.len()).min().unwrap_or(0))
            .unwrap_or(0)
    });
    if logical > have {
        let targets: Vec<usize> = (0..n_layers)
            .map(|il| {
                windowed_layer_capacity(
                    logical,
                    state.windowed.as_ref().and_then(|w| w.layer_window(il)),
                )
            })
            .collect();
        let cur_lens: Vec<usize> = m
            .sessions
            .get(&seq_id)
            .map(|owned| owned.iter().map(|v| v.len()).collect())
            .unwrap_or_else(|| vec![0; n_layers]);
        let total_needed: usize = targets
            .iter()
            .zip(&cur_lens)
            .map(|(t, c)| t.saturating_sub(*c))
            .sum();
        let mut fresh: Vec<u32> = Vec::with_capacity(total_needed);
        if total_needed > 0 && !alloc_blocks_with_cache_eviction(state, total_needed, &mut fresh) {
            return false;
        }
        let owned = m
            .sessions
            .entry(seq_id)
            .or_insert_with(|| vec![Vec::new(); n_layers]);
        let mut next = 0usize;
        for layer in 0..n_layers {
            let take = targets[layer].saturating_sub(owned[layer].len());
            owned[layer].extend_from_slice(&fresh[next..next + take]);
            next += take;
        }
        {
            let GgufMultiSeqState {
                sessions,
                combined_host,
                combined_dirty,
                seq_logical,
                ..
            } = &mut *m;
            let owned = &sessions[&seq_id];
            let base = slot * seq_stride;
            for layer in 0..n_layers {
                let layer_base = base + layer * state.max_blocks_per_seq;
                let blocks = &owned[layer];
                for l in 0..logical {
                    combined_host[layer_base + l] = blocks[l % blocks.len()];
                }
            }
            *combined_dirty = true;
            seq_logical.insert(seq_id, logical);
        }
    }

    *block_table_device_out = m
        .combined_device
        .as_ref()
        .map(block_table_ptr)
        .unwrap_or(std::ptr::null_mut());
    *n_blocks_out = logical as u32;
    true
}

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) unsafe extern "C" fn gguf_kapsl_kv_commit_seq(
    user_data: *mut std::ffi::c_void,
    block_table_device_out: *mut *mut u32,
) -> bool {
    if user_data.is_null() || block_table_device_out.is_null() {
        return false;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);
    let mut m = state.multi.lock().unwrap();

    if m.combined_dirty || m.combined_device.is_none() {
        let table = match htod_sync_copy(state.handle.pool.device(), &m.combined_host) {
            Ok(t) => t,
            Err(_) => return false,
        };
        m.combined_device = Some(table);
        m.combined_dirty = false;
    }

    let Some(table) = m.combined_device.as_ref() else {
        return false;
    };
    *block_table_device_out = block_table_ptr(table);
    true
}

// ── Release callback ──────────────────────────────────────────────────────────

/// Inline release logic, callable with explicit pool access.
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn gguf_release_reservation_inner(
    inner: &mut GgufSharedKvReservation,
    prefix_cache: &Option<Arc<Mutex<PrefixBlockCache>>>,
    pool: &Arc<GpuBlockPool>,
    n_layers: usize,
) {
    // Release prefix cache borrows.
    if let Some(cache) = prefix_cache {
        if let Ok(mut c) = cache.lock() {
            let n_borrow = inner.n_prefix_hits + inner.n_promoted_logical;
            let fp = inner.model_fingerprint;
            for &hash in inner.all_hashes.get(..n_borrow).unwrap_or(&[]) {
                c.release(fp, hash);
            }
        }
    }
    // Free un-promoted owned blocks.
    let n_new = inner.n_new_logical;
    for layer in 0..n_layers {
        for pos in inner.n_promoted_logical..n_new {
            let idx = layer * n_new + pos;
            if let Some(&block) = inner.owned_blocks.get(idx) {
                pool.free_block(block);
            }
        }
    }
    *inner = GgufSharedKvReservation::default();
}

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) unsafe extern "C" fn gguf_kapsl_kv_release(
    user_data: *mut std::ffi::c_void,
    session_id: u64,
) {
    if user_data.is_null() {
        return;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);

    // Multi-sequence path: free this sequence slot's persistent blocks and clear
    // its block-table region so a future request reusing the seq_id starts fresh.
    // No-op in single-sequence mode (sessions is empty).
    {
        let mut m = state.multi.lock().unwrap();
        m.seq_logical.remove(&session_id);
        if let Some(owned) = m.sessions.remove(&session_id) {
            for layer in owned {
                for b in layer {
                    state.handle.pool.free_block(b);
                }
            }
            let slot = session_id as usize;
            if slot < state.n_seq_slots {
                let seq_stride = state.n_layers * state.max_blocks_per_seq;
                let base = slot * seq_stride;
                for x in &mut m.combined_host[base..base + seq_stride] {
                    *x = 0;
                }
                m.combined_dirty = true;
            }
        }
    }

    // Windowed (Phase 2) reservation: free every per-layer block.
    {
        let mut w = state.windowed_inner.lock().unwrap();
        for layer in std::mem::take(&mut w.layers) {
            for b in layer {
                state.handle.pool.free_block(b);
            }
        }
        *w = GgufWindowedReservation::default();
    }

    let mut inner = state.inner.lock().unwrap();
    gguf_release_reservation_inner(
        &mut inner,
        &state.prefix_cache,
        &state.handle.pool,
        state.n_layers,
    );
}

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) unsafe extern "C" fn gguf_kapsl_kv_touch(
    user_data: *mut std::ffi::c_void,
    _session_id: u64,
) -> bool {
    !user_data.is_null()
}
