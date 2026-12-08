//! The reserve callback of the shared KV pool when the prefix cache is on.

use crate::gguf_backend::{
    alloc_blocks_with_cache_eviction, block_table_ptr, gguf_kapsl_kv_reserve,
    gguf_release_reservation_inner, gguf_restore_from_cpu, gguf_windowed_reserve_impl,
    htod_sync_copy, record_gguf_decode_work_metrics, record_gguf_partial_reuse_metrics,
    GgufSharedKvPoolState, GgufTimingGuard, GGUF_TIMING_KV_EXTEND_CALLS,
    GGUF_TIMING_KV_FAST_PATH_CALLS, GGUF_TIMING_KV_LOOKUP_CALLS, GGUF_TIMING_KV_RESERVE_CALLS,
    GGUF_TIMING_KV_RESERVE_US,
};
use kapsl_hal::prefix_cache::PrefixBlockCache;
use std::sync::atomic::Ordering;

// ── Reserve callback (with prefix cache) ─────────────────────────────────────

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) unsafe extern "C" fn gguf_kapsl_kv_reserve_prefix(
    user_data: *mut std::ffi::c_void,
    _session_id: u64,
    tokens: *const i32,
    n_tokens: u32,
    block_table_device_out: *mut *mut u32,
    n_logical_blocks_out: *mut u32,
    n_prefix_hits_out: *mut u32,
) -> bool {
    let _timing = GgufTimingGuard::new(&GGUF_TIMING_KV_RESERVE_CALLS, &GGUF_TIMING_KV_RESERVE_US);
    if user_data.is_null()
        || tokens.is_null()
        || block_table_device_out.is_null()
        || n_logical_blocks_out.is_null()
        || n_prefix_hits_out.is_null()
    {
        return false;
    }
    let state = &*(user_data as *mut GgufSharedKvPoolState);

    // ── Windowed (Phase 2) path ───────────────────────────────────────────
    // No prefix lookup or promotion: ring blocks are overwritten in place as
    // the context slides, so cached prefixes would silently go stale.
    if let Some(windowed) = &state.windowed {
        let previous_tokens = state.windowed_inner.lock().unwrap().n_tokens_reserved;
        return match gguf_windowed_reserve_impl(state, windowed, n_tokens as usize) {
            Some((table_ptr, logical)) => {
                unsafe {
                    *block_table_device_out = table_ptr;
                    *n_logical_blocks_out = logical as u32;
                    *n_prefix_hits_out = 0;
                }
                if previous_tokens > 0 {
                    let delta = (n_tokens as usize).saturating_sub(previous_tokens).max(1);
                    record_gguf_decode_work_metrics(&state.metrics, 1, delta as u64);
                }
                true
            }
            None => false,
        };
    }

    let Some(cache) = &state.prefix_cache else {
        // Prefix cache disabled — fall back to plain reserve.
        return gguf_kapsl_kv_reserve(
            user_data,
            _session_id,
            n_tokens,
            block_table_device_out,
            n_logical_blocks_out,
        );
    };

    let token_slice = std::slice::from_raw_parts(tokens, n_tokens as usize);
    let block_size = state.handle.pool.block_size().max(1);
    let fp = state.model_fingerprint;

    let n_logical = (n_tokens as usize).div_ceil(block_size).max(1);
    if n_logical > state.max_blocks_per_seq {
        return false;
    }
    let n_tokens_usize = n_tokens as usize;
    let n_complete_blocks = n_tokens_usize / block_size;
    let mut computed_hashes: Option<Vec<u64>> = None;

    // 1. Same-session decode usually grows one token at a time. If the current
    // reservation already covers the requested logical block count, keep its
    // block table. Only refresh hashes when another full block has completed;
    // otherwise avoid re-hashing the entire growing token prefix on every token.
    if state.evicted.lock().unwrap().is_none() {
        let mut inner = state.inner.lock().unwrap();
        let had_reservation = inner.block_table.is_some() && inner.n_logical_blocks > 0;
        if inner.n_logical_blocks >= n_logical {
            let previous_tokens = inner.n_tokens_reserved;
            let delta_tokens = n_tokens_usize.saturating_sub(previous_tokens).max(1);
            let complete_prefix_tokens = inner.n_prefix_hits.saturating_mul(block_size);
            let would_evaluate = n_tokens_usize.saturating_sub(complete_prefix_tokens);
            let saved_tokens = would_evaluate.saturating_sub(delta_tokens);
            if inner.model_fingerprint != fp || inner.all_hashes.len() < n_complete_blocks {
                let all_hashes = computed_hashes.get_or_insert_with(|| {
                    PrefixBlockCache::compute_prefix_hashes_i32(fp, token_slice, block_size)
                });
                inner.all_hashes = all_hashes.clone();
            }
            inner.model_fingerprint = fp;
            inner.n_tokens_reserved = inner.n_tokens_reserved.max(n_tokens_usize);
            let table_ptr = match inner.block_table.as_ref() {
                Some(table) => block_table_ptr(table),
                None => {
                    return false;
                }
            };
            unsafe {
                *block_table_device_out = table_ptr;
                *n_logical_blocks_out = inner.n_logical_blocks as u32;
                *n_prefix_hits_out = inner.n_prefix_hits as u32;
            }
            record_gguf_decode_work_metrics(&state.metrics, 1, delta_tokens as u64);
            record_gguf_partial_reuse_metrics(&state.metrics, 1, saved_tokens as u64);
            GGUF_TIMING_KV_FAST_PATH_CALLS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if had_reservation
            && n_logical > inner.n_logical_blocks
            && inner.block_table_host.len() == state.n_layers * state.max_blocks_per_seq
        {
            let previous_tokens = inner.n_tokens_reserved;
            let delta_tokens = n_tokens_usize.saturating_sub(previous_tokens).max(1);
            let complete_prefix_tokens = inner.n_prefix_hits.saturating_mul(block_size);
            let would_evaluate = n_tokens_usize.saturating_sub(complete_prefix_tokens);
            let saved_tokens = would_evaluate.saturating_sub(delta_tokens);
            let old_logical = inner.n_logical_blocks;
            let old_n_new = inner.n_new_logical;
            let additional_logical = n_logical.saturating_sub(old_logical);
            let needed_phys = additional_logical.saturating_mul(state.n_layers);

            let mut added_blocks = Vec::with_capacity(needed_phys);
            if !alloc_blocks_with_cache_eviction(state, needed_phys, &mut added_blocks) {
                return false;
            }

            let new_n_new = old_n_new.saturating_add(additional_logical);
            let mut owned_blocks = vec![0u32; new_n_new.saturating_mul(state.n_layers)];
            for layer in 0..state.n_layers {
                for pos in 0..old_n_new {
                    owned_blocks[layer * new_n_new + pos] =
                        inner.owned_blocks[layer * old_n_new + pos];
                }
                for pos in 0..additional_logical {
                    owned_blocks[layer * new_n_new + old_n_new + pos] =
                        added_blocks[layer * additional_logical + pos];
                }
            }

            let mut host_table = inner.block_table_host.clone();
            for layer in 0..state.n_layers {
                for pos in 0..additional_logical {
                    host_table[layer * state.max_blocks_per_seq + old_logical + pos] =
                        added_blocks[layer * additional_logical + pos];
                }
            }

            let table = match htod_sync_copy(state.handle.pool.device(), &host_table) {
                Ok(table) => table,
                Err(_) => {
                    for block in added_blocks {
                        state.handle.pool.free_block(block);
                    }
                    return false;
                }
            };
            let table_ptr = block_table_ptr(&table);

            inner.owned_blocks = owned_blocks;
            inner.n_new_logical = new_n_new;
            if inner.model_fingerprint != fp || inner.all_hashes.len() < n_complete_blocks {
                let all_hashes = computed_hashes.get_or_insert_with(|| {
                    PrefixBlockCache::compute_prefix_hashes_i32(fp, token_slice, block_size)
                });
                inner.all_hashes = all_hashes.clone();
            }
            inner.model_fingerprint = fp;
            inner.block_table = Some(table);
            inner.block_table_host = host_table;
            inner.n_logical_blocks = n_logical;
            inner.n_tokens_reserved = n_tokens_usize;

            unsafe {
                *block_table_device_out = table_ptr;
                *n_logical_blocks_out = inner.n_logical_blocks as u32;
                *n_prefix_hits_out = inner.n_prefix_hits as u32;
            }
            record_gguf_decode_work_metrics(&state.metrics, 1, delta_tokens as u64);
            record_gguf_partial_reuse_metrics(&state.metrics, 1, saved_tokens as u64);
            GGUF_TIMING_KV_EXTEND_CALLS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }

    // 2. Compute chained hashes for all complete prefix blocks only after the
    // same-session fast path misses.
    let all_hashes = computed_hashes.unwrap_or_else(|| {
        PrefixBlockCache::compute_prefix_hashes_i32(fp, token_slice, block_size)
    });

    // 3. Lookup prefix cache — collect a contiguous run of hits.
    let hits = {
        let mut c = match cache.lock() {
            Ok(c) => c,
            Err(_) => return false,
        };
        c.lookup(fp, &all_hashes)
    };
    GGUF_TIMING_KV_LOOKUP_CALLS.fetch_add(1, Ordering::Relaxed);
    let n_hits = hits.len();
    let previous_tokens = {
        let inner = state.inner.lock().unwrap();
        inner.n_tokens_reserved
    };
    if previous_tokens > 0 && n_tokens_usize > previous_tokens {
        let complete_prefix_tokens = n_hits.saturating_mul(block_size);
        let evaluated_tokens = n_tokens_usize.saturating_sub(complete_prefix_tokens).max(1);
        record_gguf_decode_work_metrics(&state.metrics, 1, evaluated_tokens as u64);
    }

    // 4. Check for CPU-evicted state: use restore path if available.
    let evicted_opt = state.evicted.lock().unwrap().take();
    if let Some(evicted) = evicted_opt {
        // Build the per-hit block-id lists for the restore helper.
        let hit_block_ids: Vec<Vec<u32>> = hits.iter().map(|h| h.block_ids.clone()).collect();
        return gguf_restore_from_cpu(
            state,
            evicted,
            n_logical,
            n_hits,
            &hit_block_ids,
            block_table_device_out,
            n_logical_blocks_out,
            n_prefix_hits_out,
        );
    }

    // 5. Allocate fresh blocks for positions that missed the cache.
    let n_new = n_logical.saturating_sub(n_hits);
    let needed_phys = n_new.saturating_mul(state.n_layers);
    if needed_phys > state.handle.cap() {
        return false;
    }

    let mut new_blocks: Vec<u32> = Vec::with_capacity(needed_phys);
    if !alloc_blocks_with_cache_eviction(state, needed_phys, &mut new_blocks) {
        // Release prefix borrows before failing.
        if let Ok(mut c) = cache.lock() {
            for h in &hits {
                c.release(fp, h.block_hash);
            }
        }
        return false;
    }

    // 6. Build the block table: cached blocks first, then new blocks.
    let mut host_table = vec![0u32; state.n_layers * state.max_blocks_per_seq];
    for layer in 0..state.n_layers {
        for (hit_pos, hit) in hits.iter().enumerate() {
            let blk = hit
                .block_ids
                .get(layer)
                .copied()
                .unwrap_or_else(|| hit.block_ids.first().copied().unwrap_or(0));
            host_table[layer * state.max_blocks_per_seq + hit_pos] = blk;
        }
        for new_pos in 0..n_new {
            host_table[layer * state.max_blocks_per_seq + n_hits + new_pos] =
                new_blocks[layer * n_new + new_pos];
        }
    }

    let table = match htod_sync_copy(state.handle.pool.device(), &host_table) {
        Ok(t) => t,
        Err(_) => {
            for b in new_blocks {
                state.handle.pool.free_block(b);
            }
            if let Ok(mut c) = cache.lock() {
                for h in &hits {
                    c.release(fp, h.block_hash);
                }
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
    inner.n_new_logical = n_new;
    inner.n_promoted_logical = 0;
    inner.all_hashes = all_hashes;
    inner.n_prefix_hits = n_hits;
    inner.model_fingerprint = fp;
    inner.block_table = Some(table);
    inner.block_table_host = host_table;
    inner.n_logical_blocks = n_logical;
    inner.n_tokens_reserved = n_tokens_usize;

    *block_table_device_out = table_ptr;
    *n_logical_blocks_out = n_logical as u32;
    *n_prefix_hits_out = n_hits as u32;
    true
}
