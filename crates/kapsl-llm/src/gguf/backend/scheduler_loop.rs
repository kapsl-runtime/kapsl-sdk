//! The scheduler thread: one llama.cpp context that multiplexes every
//! concurrent request through one batched decode loop.

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
use crate::gguf_backend::GgufActiveKvPool;
use crate::gguf_backend::{
    coalesce_exact_prompt_copies, fail_pending_prefill, finish_or_activate_prefilled_sequence,
    gguf_cpu_threads, gguf_ssm_state_cache_config, gguf_timing_maybe_log, maybe_snapshot_ssm_state,
    prune_cancelled_prefill, record_gguf_decode_work_metrics, record_gguf_partial_reuse_metrics,
    record_gguf_token_metrics, release_sequence_slot, report_generation, restore_ssm_state,
    sequence_needs_kv_after_first, snapshot_ssm_session_state, token_piece_bytes,
    tokens_until_context_is_full, update_gguf_metrics, ActiveSeq, ComputeMemorySlot, ContextMemory,
    GgufBackendSamplers, GgufEmitResult, GgufEndTokens, GgufRequest, GgufServingConfig,
    GgufTimingGuard, GgufWeights, PendingPrefill, SsmStateCache, GGUF_THREADS_ENV,
    GGUF_TIMING_BATCH_BUILD_CALLS, GGUF_TIMING_BATCH_BUILD_US, GGUF_TIMING_DECODE_CALLS,
    GGUF_TIMING_DECODE_US,
};
use crate::gguf_sequence_admission::RequestGuard;
use kapsl_engine_api::{EngineError, EngineMetrics, GenerationFinishReason};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_AUTO;
use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::time::Instant;

/// Index of the highest-priority (lowest value) item, breaking ties toward the
/// earliest position so requests at the same priority keep FIFO order. Returns
/// `None` for an empty iterator.
#[cfg(feature = "gguf")]
pub(super) fn highest_priority_index<I: IntoIterator<Item = u8>>(priorities: I) -> Option<usize> {
    priorities
        .into_iter()
        .enumerate()
        .min_by_key(|&(idx, priority)| (priority, idx))
        .map(|(idx, _)| idx)
}

/// Runs on a dedicated OS thread. Holds the single `LlamaContext` and multiplexes
/// all concurrent requests through one batched decode loop, matching the vLLM
/// continuous-batching pattern.
#[cfg(feature = "gguf")]
pub(super) fn run_scheduler(
    weights: &GgufWeights,
    request_rx: std_mpsc::Receiver<GgufRequest>,
    config: GgufServingConfig,
    metrics: Arc<Mutex<EngineMetrics>>,
    ready_tx: std_mpsc::SyncSender<Result<(), String>>,
    compute_memory: ComputeMemorySlot,
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    mut shared_kv_pool: Option<GgufActiveKvPool>,
) {
    let model = &weights.model;
    #[allow(unused_mut)]
    let mut config = config;
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    if shared_kv_pool.is_some() && config.exact_prompt_kv_reuse {
        log::warn!("[gguf] exact prompt KV reuse is unsupported by shared-KV; disabling it");
        config.exact_prompt_kv_reuse = false;
    }
    let total_ctx = config.total_ctx();
    let n_ctx = match NonZeroU32::new(total_ctx as u32) {
        Some(v) => v,
        None => {
            log::error!("[gguf] invalid total_ctx=0");
            let _ = ready_tx.send(Err("invalid GGUF total context size".to_string()));
            return;
        }
    };
    let n_batch = config.n_batch();

    #[allow(unused_mut)]
    let mut ctx_params = LlamaContextParams::default()
        .with_n_ctx(Some(n_ctx))
        .with_n_batch(n_batch)
        .with_n_ubatch(n_batch)
        .with_n_seq_max(config.max_concurrent as u32)
        .with_offload_kqv(true)
        .with_flash_attention_policy(LLAMA_FLASH_ATTN_TYPE_AUTO);
    // One count for both: the scheduler decodes several sequences per step,
    // which llama.cpp runs on the batch threads, and a lone sequence on the
    // others.
    if let Some(threads) = gguf_cpu_threads(std::env::var(GGUF_THREADS_ENV).ok().as_deref()) {
        ctx_params = ctx_params
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
    }
    let cpu_threads = ctx_params.n_threads();
    #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
    if let Some(pool) = shared_kv_pool.as_mut() {
        ctx_params = unsafe { ctx_params.with_kapsl_kv_pool_raw(pool.desc_ptr(), 1) };
        pool.log_attachment();
    }

    let mut ctx = match model.new_context(&weights.backend, ctx_params) {
        Ok(c) => c,
        Err(e) => {
            log::error!("[gguf] Failed to create shared context: {e}");
            let _ = ready_tx.send(Err(format!("GGUF context creation failed: {e}")));
            return;
        }
    };
    log::info!(
        "[gguf] Shared context ready (n_ctx={total_ctx}, max_concurrent={})",
        config.max_concurrent
    );
    log::info!("[gguf] CPU threads={cpu_threads}");
    log::info!("[gguf] Prefill chunk size={}", config.prefill_chunk_size);
    log::info!(
        "[gguf] Exact prompt KV reuse={}",
        config.exact_prompt_kv_reuse
    );
    log::info!(
        "[gguf] Estimated KV capacity={} MiB ({} bytes/cell)",
        total_ctx.saturating_mul(config.kv_bytes_per_cell) / (1024 * 1024),
        config.kv_bytes_per_cell
    );
    let end_tokens = GgufEndTokens::from_model(model);
    let mut samplers = GgufBackendSamplers::new(model, config.max_concurrent, end_tokens.clone());
    // Pre-install a sampler for every seq slot up front so the installed-sampler
    // set (and thus the compute-graph topology) is stable from the first decode.
    // `set_sampler` flips `sched_need_reserve`, forcing a worst-case
    // `sched_reserve()` (sized for n_seq_max); installing lazily and clearing on
    // retire churned that reservation on every request. Keeping all slots
    // installed for the context lifetime makes it a one-time warmup cost, and
    // `build_sampling` already routes inactive installed samplers to row 0.
    for seq_id in 0..config.max_concurrent as i32 {
        if !samplers.set_for_sequence(&mut ctx, seq_id, false) {
            log::warn!("[gguf] failed to pre-install sampler for seq slot {seq_id}");
        }
    }
    // The sampler set is final, so reserve the steady-state compute buffers now
    // (llama.cpp would otherwise do it lazily on the first decode) and publish
    // their size for memory accounting before the model reports ready.
    ctx.reserve_compute_buffers();
    let published = ContextMemory {
        compute: ctx.device_compute_memory(),
        kv: ctx.device_context_memory(),
        host: ctx.host_memory(),
    };
    log::info!(
        "[gguf] Compute buffers per device: {:?}; KV per device: {:?}; host-resident (model, kv, compute): {:?}",
        published.compute,
        published.kv,
        published.host
    );
    if let Ok(mut slot) = compute_memory.lock() {
        *slot = published;
    }
    let batch_cap = n_batch as usize;
    let mut batch = LlamaBatch::new(batch_cap, 1);

    // Recurrent-state checkpoint cache for SSM/hybrid models (Phase 4),
    // opt-in via KAPSL_GGUF_SSM_STATE_CACHE. None for attention models (they
    // have the block-level prefix cache) and when the flag is off.
    let mut ssm_cache: Option<SsmStateCache> = gguf_ssm_state_cache_config(config);

    // A recurrent state has the same size after any number of tokens.
    let context_limit = (!model.is_recurrent()).then_some(config.ctx_per_seq);

    // seq_id pool: 0..max_concurrent are valid sequence identifiers for the KV cache.
    let mut available_ids: Vec<i32> = (0..config.max_concurrent as i32).rev().collect();
    let mut waiting: VecDeque<GgufRequest> = VecDeque::new();
    let mut pending: VecDeque<PendingPrefill> = VecDeque::new();
    let mut active: Vec<ActiveSeq> = Vec::with_capacity(config.max_concurrent);
    update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
    if ready_tx.send(Ok(())).is_err() {
        log::warn!("[gguf] loader dropped before scheduler readiness was reported");
        return;
    }

    'main: loop {
        // ── 1. Drain the request channel ──────────────────────────────────────
        loop {
            match request_rx.try_recv() {
                Ok(req) => waiting.push_back(req),
                Err(std_mpsc::TryRecvError::Empty) => break,
                Err(std_mpsc::TryRecvError::Disconnected) => {
                    // Backend unloaded. Finish in-flight work then exit.
                    if waiting.is_empty() && pending.is_empty() && active.is_empty() {
                        break 'main;
                    }
                    break; // keep processing existing work
                }
            }
        }

        // ── 2. Promote waiting → pending (assign seq_id) ─────────────────────
        // Cancellation reaches queued requests even when every slot is busy.
        waiting.retain(|req| {
            if req.admission.is_cancelled() {
                req.response
                    .send_error(EngineError::cancelled("GGUF queued request cancelled"));
                false
            } else {
                true
            }
        });
        if pending.iter().any(|pref| {
            pref.memory_guard
                .as_ref()
                .is_some_and(RequestGuard::is_cancelled)
                || pref.copies.iter().any(|copy| {
                    copy.memory_guard
                        .as_ref()
                        .is_some_and(RequestGuard::is_cancelled)
                })
        }) {
            let mut live_prefills = VecDeque::with_capacity(pending.len());
            for pref in pending.drain(..) {
                if let Some(pref) = prune_cancelled_prefill(pref, |seq_id| {
                    release_sequence_slot(&mut ctx, &mut available_ids, seq_id)
                }) {
                    live_prefills.push_back(pref);
                }
            }
            pending = live_prefills;
        }
        let mut index = 0;
        while index < active.len() {
            if active[index]
                ._memory_guard
                .as_ref()
                .is_some_and(RequestGuard::is_cancelled)
            {
                let mut seq = active.remove(index);
                release_sequence_slot(&mut ctx, &mut available_ids, seq.seq_id);
                drop(seq._memory_guard.take());
                seq.response
                    .send_error(EngineError::cancelled("GGUF active request cancelled"));
            } else {
                index += 1;
            }
        }
        // Priority-aware, not strict FIFO: pull the lowest-priority-value
        // (latency-critical first) waiting request, breaking ties toward the
        // earliest arrival so requests at the same level keep FIFO order.
        while !available_ids.is_empty() {
            let Some(idx) = highest_priority_index(waiting.iter().map(|r| r.priority)) else {
                break;
            };
            let req = waiting.remove(idx).expect("index came from waiting");
            let seq_id = available_ids.pop().unwrap();

            if req.tokens.len() as u32 > config.ctx_per_seq {
                req.response.send_error(EngineError::invalid_input(format!(
                    "prompt has {} tokens, exceeding ctx_per_seq={}",
                    req.tokens.len(),
                    config.ctx_per_seq
                )));
                available_ids.push(seq_id);
                continue;
            }
            if req.tokens.is_empty() {
                req.response
                    .send_error(EngineError::invalid_input("prompt has no tokens"));
                available_ids.push(seq_id);
                continue;
            }
            let memory_guard = match req.admission.acquire(seq_id as u32) {
                Ok(guard) => Some(guard),
                Err(error) => {
                    req.response.send_error(error);
                    available_ids.push(seq_id);
                    continue;
                }
            };
            if !samplers.set_for_sequence(&mut ctx, seq_id, req.min_tokens > 0) {
                drop(memory_guard);
                req.response
                    .send_error(EngineError::backend("failed to install sampler"));
                available_ids.push(seq_id);
                continue;
            }

            // Skip prompt tokens already absorbed by a cached recurrent-state
            // snapshot (the session's resume state, else the longest chunk
            // checkpoint). 0 when the cache is off, missed, or failed (a
            // failed restore clears the seq slot so a full prefill stays
            // correct).
            let next_token = match ssm_cache.as_mut() {
                Some(cache) => {
                    let restored = restore_ssm_state(
                        &mut ctx,
                        cache,
                        req.session_id.as_deref(),
                        &req.tokens,
                        seq_id,
                    );
                    if restored > 0 {
                        record_gguf_partial_reuse_metrics(&metrics, 1, restored as u64);
                    }
                    restored
                }
                None => 0,
            };

            let max_tokens =
                tokens_until_context_is_full(req.max_tokens, req.tokens.len(), context_limit);
            pending.push_back(PendingPrefill {
                seq_id,
                tokens: req.tokens,
                next_token,
                max_tokens,
                min_tokens: req.min_tokens,
                session_id: req.session_id,
                memory_guard,
                response: req.response,
                copies: Vec::new(),
            });
        }
        update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);

        // ── 3. If completely idle, block for the next request ─────────────────
        if waiting.is_empty() && pending.is_empty() && active.is_empty() {
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            if let Some(pool) = shared_kv_pool.as_mut() {
                pool.on_idle();
            }
            match request_rx.recv() {
                Ok(req) => waiting.push_back(req),
                Err(_) => break 'main,
            }
            if !config.queue_delay.is_zero() {
                let deadline = Instant::now() + config.queue_delay;
                while waiting.len() < config.max_concurrent {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    match request_rx.recv_timeout(deadline.saturating_duration_since(now)) {
                        Ok(req) => waiting.push_back(req),
                        Err(std_mpsc::RecvTimeoutError::Timeout) => break,
                        Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            }
            update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
            continue;
        }

        // ── 4. Build batch: multiple prefills (if any) + all active decode tokens ───
        // Reserve `active.len()` slots for decode tokens so prefills don't crowd them out.
        let batch_build_timing =
            GgufTimingGuard::new(&GGUF_TIMING_BATCH_BUILD_CALLS, &GGUF_TIMING_BATCH_BUILD_US);
        batch.clear();
        let prefill_budget = batch_cap.saturating_sub(active.len());
        let mut completed_prefills: Vec<(PendingPrefill, i32)> = Vec::new();
        let mut partial_prefills: Vec<PendingPrefill> = Vec::new();

        while !pending.is_empty() {
            let prefill_slots_used = batch.n_tokens().max(0) as usize;
            if prefill_slots_used >= prefill_budget {
                break;
            }

            let slots_remaining = prefill_budget - prefill_slots_used;
            let mut pref = pending.pop_front().unwrap();
            if config.exact_prompt_kv_reuse {
                coalesce_exact_prompt_copies(&mut pref, &mut pending);
            }

            let remaining_prompt = pref.tokens.len().saturating_sub(pref.next_token);
            let chunk_len = remaining_prompt
                .min(config.prefill_chunk_size)
                .min(slots_remaining);

            if chunk_len == 0 {
                pending.push_front(pref);
                break;
            }

            let start = pref.next_token;
            let end = start + chunk_len;
            let mut last_prompt_batch_pos = None;
            let mut add_ok = true;
            for idx in start..end {
                let is_last_prompt_token = idx + 1 == pref.tokens.len();
                let batch_pos = batch.n_tokens();
                if batch
                    .add(
                        pref.tokens[idx],
                        idx as i32,
                        &[pref.seq_id],
                        is_last_prompt_token,
                    )
                    .is_err()
                {
                    add_ok = false;
                    break;
                }
                if is_last_prompt_token {
                    last_prompt_batch_pos = Some(batch_pos);
                }
            }

            if add_ok {
                pref.next_token = end;
                if pref.next_token == pref.tokens.len() {
                    if let Some(last_pos) = last_prompt_batch_pos {
                        completed_prefills.push((pref, last_pos));
                    } else {
                        fail_pending_prefill(
                            &mut ctx,
                            &mut available_ids,
                            pref,
                            "empty prefill batch",
                        );
                    }
                } else {
                    partial_prefills.push(pref);
                }
            } else {
                fail_pending_prefill(
                    &mut ctx,
                    &mut available_ids,
                    pref,
                    "batch capacity exceeded",
                );
            }
        }

        let mut decode_batch_positions: Vec<i32> = Vec::with_capacity(active.len());
        for seq in &active {
            let pos = batch.n_tokens();
            if batch
                .add(seq.last_token, seq.pos, &[seq.seq_id], true)
                .is_ok()
            {
                decode_batch_positions.push(pos);
            } else {
                decode_batch_positions.push(-1); // skipped this step
            }
        }
        drop(batch_build_timing);

        if batch.n_tokens() == 0 {
            update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
            continue;
        }
        update_gguf_metrics(
            &metrics,
            config,
            &waiting,
            &pending,
            &active,
            batch.n_tokens().max(0) as usize,
        );

        // ── 5. Execute one forward pass for all sequences in the batch ────────
        let decode_timing = GgufTimingGuard::new(&GGUF_TIMING_DECODE_CALLS, &GGUF_TIMING_DECODE_US);
        let decode_result = ctx.decode(&mut batch);
        drop(decode_timing);
        if let Err(e) = decode_result {
            log::error!("[gguf] decode error: {e}");
            for mut seq in active.drain(..) {
                release_sequence_slot(&mut ctx, &mut available_ids, seq.seq_id);
                drop(seq._memory_guard.take());
                seq.response
                    .send_error(EngineError::backend("decode failed"));
            }
            for pref in partial_prefills.drain(..) {
                fail_pending_prefill(&mut ctx, &mut available_ids, pref, "decode failed");
            }
            for (pref, _) in completed_prefills.drain(..) {
                fail_pending_prefill(&mut ctx, &mut available_ids, pref, "decode failed");
            }
            update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
            continue;
        }
        record_gguf_decode_work_metrics(&metrics, 1, batch.n_tokens().max(0) as u64);

        for pref in partial_prefills.drain(..) {
            // Prefill pauses exactly on chunk boundaries, which is where
            // recurrent-state checkpoints live; the state now covers
            // tokens[..next_token].
            if let Some(cache) = ssm_cache.as_mut() {
                maybe_snapshot_ssm_state(&ctx, cache, &pref.tokens, pref.next_token, pref.seq_id);
            }
            pending.push_back(pref);
        }
        // Completed prefills whose prompt length lands exactly on a chunk
        // boundary produce that boundary's checkpoint here (the partial loop
        // never sees them). Session requests additionally save the post-prompt
        // state as a session resume point: unlike the post-retirement snapshot
        // it survives reply-seam retokenization drift, because the next turn's
        // prompt begins with this prompt's text verbatim.
        if let Some(cache) = ssm_cache.as_mut() {
            for (pref, _) in completed_prefills.iter() {
                maybe_snapshot_ssm_state(&ctx, cache, &pref.tokens, pref.next_token, pref.seq_id);
                if let Some(sid) = pref.session_id.as_deref() {
                    snapshot_ssm_session_state(&ctx, cache, sid, &pref.tokens, pref.seq_id);
                }
            }
        }

        // ── 5b. Promote newly computed prefix KV blocks to cache ──────────────
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        if let Some(pool) = shared_kv_pool.as_mut() {
            pool.promote_if_pending();
        }

        // ── 6. Sample each newly prefilled sequence and move it to active ──────
        for (pref, last_pos) in completed_prefills.drain(..) {
            let Some(mut pref) = prune_cancelled_prefill(pref, |seq_id| {
                release_sequence_slot(&mut ctx, &mut available_ids, seq_id)
            }) else {
                continue;
            };
            if pref.next_token == 0 {
                pending.push_back(pref);
                continue;
            }
            // EOS is skipped during greedy sampling when min_tokens > 0, so first_tok is
            // guaranteed to be a real content token whenever min_tokens is nonzero.
            let first_tok = samplers.sample_token(&ctx, last_pos);
            let prompt_len = pref.tokens.len() as i32;

            let emits_first_piece =
                pref.max_tokens > 0 && !(end_tokens.contains(first_tok) && pref.min_tokens <= 0);
            let copy_emits_first_piece = pref.copies.iter().any(|copy| {
                copy.max_tokens > 0 && !(end_tokens.contains(first_tok) && copy.min_tokens <= 0)
            });

            let first_piece = if emits_first_piece || copy_emits_first_piece {
                match token_piece_bytes(model, first_tok) {
                    Ok(piece) => Some(piece),
                    Err(e) => {
                        release_sequence_slot(&mut ctx, &mut available_ids, pref.seq_id);
                        drop(pref.memory_guard.take());
                        pref.response.send_error(e);
                        for copy in pref.copies.drain(..) {
                            release_sequence_slot(&mut ctx, &mut available_ids, copy.seq_id);
                            drop(copy.memory_guard);
                            copy.response
                                .send_error(EngineError::backend("token decode failed"));
                        }
                        continue;
                    }
                }
            } else {
                None
            };

            let mut ready_copies = Vec::with_capacity(pref.copies.len());
            for copy in pref.copies.drain(..) {
                if sequence_needs_kv_after_first(
                    copy.max_tokens,
                    copy.min_tokens,
                    first_tok,
                    &end_tokens,
                ) {
                    if let Err(e) = ctx.copy_kv_cache_seq(
                        pref.seq_id,
                        copy.seq_id,
                        Some(0),
                        Some(prompt_len as u32),
                    ) {
                        log::warn!(
                            "[gguf] exact prompt KV copy failed from seq={} to seq={}: {e}",
                            pref.seq_id,
                            copy.seq_id
                        );
                        release_sequence_slot(&mut ctx, &mut available_ids, copy.seq_id);
                        drop(copy.memory_guard);
                        copy.response
                            .send_error(EngineError::backend("KV cache copy failed"));
                        continue;
                    }
                }
                ready_copies.push(copy);
            }

            let suppress_eos_sampler = pref.min_tokens > 1;
            if !suppress_eos_sampler && !samplers.set_for_sequence(&mut ctx, pref.seq_id, false) {
                release_sequence_slot(&mut ctx, &mut available_ids, pref.seq_id);
                drop(pref.memory_guard.take());
                pref.response
                    .send_error(EngineError::backend("failed to install sampler"));
                for copy in ready_copies {
                    release_sequence_slot(&mut ctx, &mut available_ids, copy.seq_id);
                    drop(copy.memory_guard);
                    copy.response
                        .send_error(EngineError::backend("failed to install leader sampler"));
                }
                continue;
            }

            // Absorbed-token tracking for SSM session resume snapshots: the
            // leader takes the prompt Vec, copies (identical prompt) clone it.
            let absorbed_for_copies: Vec<LlamaToken> =
                if ssm_cache.is_some() && !ready_copies.is_empty() {
                    pref.tokens.clone()
                } else {
                    Vec::new()
                };
            let leader_absorbed = if ssm_cache.is_some() {
                std::mem::take(&mut pref.tokens)
            } else {
                Vec::new()
            };

            finish_or_activate_prefilled_sequence(
                &metrics,
                &mut ctx,
                &mut available_ids,
                &mut active,
                pref.seq_id,
                prompt_len,
                pref.max_tokens,
                pref.min_tokens,
                pref.response,
                &end_tokens,
                first_tok,
                first_piece.as_deref(),
                suppress_eos_sampler,
                pref.session_id.take(),
                leader_absorbed,
                pref.memory_guard.take(),
            );

            for copy in ready_copies {
                let copy_suppress_eos_sampler = copy.min_tokens > 1;
                if !copy_suppress_eos_sampler
                    && !samplers.set_for_sequence(&mut ctx, copy.seq_id, false)
                {
                    release_sequence_slot(&mut ctx, &mut available_ids, copy.seq_id);
                    drop(copy.memory_guard);
                    copy.response
                        .send_error(EngineError::backend("failed to install sampler"));
                    continue;
                }

                finish_or_activate_prefilled_sequence(
                    &metrics,
                    &mut ctx,
                    &mut available_ids,
                    &mut active,
                    copy.seq_id,
                    prompt_len,
                    copy.max_tokens,
                    copy.min_tokens,
                    copy.response,
                    &end_tokens,
                    first_tok,
                    first_piece.as_deref(),
                    copy_suppress_eos_sampler,
                    copy.session_id,
                    absorbed_for_copies.clone(),
                    copy.memory_guard,
                );
            }
        }

        // ── 7. Sample each active sequence and advance or retire it ──────────
        let mut to_retire: Vec<usize> = Vec::new();
        for (i, (seq, &batch_pos)) in active
            .iter_mut()
            .zip(decode_batch_positions.iter())
            .enumerate()
        {
            if seq
                ._memory_guard
                .as_ref()
                .is_some_and(RequestGuard::is_cancelled)
            {
                seq.error = Some(EngineError::cancelled(
                    "GGUF request cancelled during decode",
                ));
                to_retire.push(i);
                continue;
            }
            if batch_pos < 0 {
                continue; // this sequence was not in the batch this step
            }

            // This step's decode absorbed the token fed back at batch-build
            // time into the recurrent state. Non-empty only while the SSM
            // state cache tracks this sequence (it starts as the prompt).
            if !seq.absorbed.is_empty() {
                seq.absorbed.push(seq.last_token);
            }

            // The active sampler chain suppresses EOS until min_tokens is reached.
            let next_tok = samplers.sample_token(&ctx, batch_pos);
            seq.pos += 1;

            let eos_and_ready = end_tokens.contains(next_tok) && seq.n_generated >= seq.min_tokens;
            let next_generated = seq.n_generated + 1;
            let max_reached = next_generated >= seq.max_tokens;
            // A chat stop-marker may only retire the sequence once the
            // min_tokens floor is met — mirrors the EOS gate above.
            let may_stop = seq.n_generated >= seq.min_tokens;

            if eos_and_ready || max_reached {
                if eos_and_ready {
                    to_retire.push(i);
                } else {
                    let piece = match token_piece_bytes(model, next_tok) {
                        Ok(piece) => piece,
                        Err(e) => {
                            seq.error = Some(e);
                            to_retire.push(i);
                            continue;
                        }
                    };
                    match seq.stop_filter.push_piece(
                        &seq.response,
                        &mut seq.output,
                        piece,
                        may_stop,
                    ) {
                        emitted @ (GgufEmitResult::Continue | GgufEmitResult::Stopped) => {
                            seq.last_token = next_tok;
                            seq.n_generated = next_generated;
                            // A stop marker in the last allowed token still
                            // ends the reply by itself.
                            if matches!(emitted, GgufEmitResult::Continue) {
                                seq.finish_reason = GenerationFinishReason::Length;
                            }
                        }
                        GgufEmitResult::Disconnected => {}
                    }
                    to_retire.push(i);
                }
            } else {
                let piece = match token_piece_bytes(model, next_tok) {
                    Ok(piece) => piece,
                    Err(e) => {
                        seq.error = Some(e);
                        to_retire.push(i);
                        continue;
                    }
                };
                match seq
                    .stop_filter
                    .push_piece(&seq.response, &mut seq.output, piece, may_stop)
                {
                    GgufEmitResult::Disconnected => {
                        to_retire.push(i);
                    }
                    GgufEmitResult::Stopped => {
                        seq.last_token = next_tok;
                        seq.n_generated = next_generated;
                        to_retire.push(i);
                    }
                    GgufEmitResult::Continue => {
                        seq.last_token = next_tok;
                        seq.n_generated = next_generated;
                        if seq.suppress_eos_sampler && next_generated >= seq.min_tokens {
                            if samplers.set_for_sequence(&mut ctx, seq.seq_id, false) {
                                seq.suppress_eos_sampler = false;
                            } else {
                                seq.error = Some(EngineError::backend("failed to install sampler"));
                                to_retire.push(i);
                            }
                        }
                    }
                }
            }
        }

        for &i in to_retire.iter().rev() {
            let mut done = active.remove(i);
            // Save the retiring state as the session's resume point before the
            // slot release clears it. Error retirements are excluded — their
            // state may not match the absorbed-token record.
            if let (Some(cache), Some(sid), true) = (
                ssm_cache.as_mut(),
                done.session_id.as_deref(),
                done.error.is_none(),
            ) {
                snapshot_ssm_session_state(&ctx, cache, sid, &done.absorbed, done.seq_id);
            }
            release_sequence_slot(&mut ctx, &mut available_ids, done.seq_id);
            if done.error.is_none() {
                report_generation(
                    done._memory_guard.as_ref(),
                    done.finish_reason,
                    done.prompt_tokens,
                    done.n_generated.max(0) as usize,
                );
            }
            drop(done._memory_guard.take());
            if let Some(error) = done.error {
                done.response.send_error(error);
            } else {
                let mut done = done;
                if !done.stop_filter.flush(&done.response, &mut done.output) {
                    continue;
                }
                record_gguf_token_metrics(
                    &metrics,
                    done.prompt_tokens,
                    done.n_generated.max(0) as usize,
                );
                done.response.finish(done.output);
            }
        }
        update_gguf_metrics(&metrics, config, &waiting, &pending, &active, 0);
        gguf_timing_maybe_log(false);
    }

    gguf_timing_maybe_log(true);
    log::info!("[gguf] Scheduler thread exiting");
}
