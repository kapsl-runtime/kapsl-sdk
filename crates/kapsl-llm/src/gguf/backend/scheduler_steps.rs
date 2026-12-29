//! Steps of the scheduler loop on one sequence: activation after prefill,
//! slot release, exact-prompt coalescing and cancellation.

use crate::gguf_backend::{
    record_gguf_token_metrics, ActiveSeq, GgufEmitResult, GgufEndTokens, GgufResponse,
    GgufStopFilter, PendingPrefill, PendingPrefillCopy,
};
use crate::gguf_sequence_admission::RequestGuard;
use kapsl_engine_api::{EngineError, EngineMetrics, GenerationFinishReason, GenerationOutcome};
use llama_cpp_2::token::LlamaToken;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

#[cfg(feature = "gguf")]
pub(super) fn sequence_needs_kv_after_first(
    max_tokens: i32,
    min_tokens: i32,
    first_tok: LlamaToken,
    end_tokens: &GgufEndTokens,
) -> bool {
    max_tokens > 1 && !(end_tokens.contains(first_tok) && min_tokens <= 0)
}

/// How many of the `max_tokens` a sequence may generate before its context is
/// full. The last token needs no room: it is never fed back. A sequence that
/// went on would ask the KV pool for a block past its limit, and that fails
/// the decode of every sequence in the batch.
///
/// `context` is `None` for a model whose memory does not grow with the tokens.
#[cfg(feature = "gguf")]
pub(super) fn tokens_until_context_is_full(
    max_tokens: i32,
    prompt_tokens: usize,
    context: Option<u32>,
) -> i32 {
    let Some(context) = context else {
        return max_tokens;
    };
    let room = (context as usize)
        .saturating_sub(prompt_tokens)
        .saturating_add(1);
    max_tokens.min(i32::try_from(room).unwrap_or(i32::MAX))
}

#[cfg(feature = "gguf")]
pub(super) fn release_sequence_slot(
    ctx: &mut llama_cpp_2::context::LlamaContext,
    available_ids: &mut Vec<i32>,
    seq_id: i32,
) {
    if let Ok(seq_id_u32) = u32::try_from(seq_id) {
        let _ = ctx.clear_kv_cache_seq(Some(seq_id_u32), None, None);
    }
    available_ids.push(seq_id);
}

/// Report a finished generation to the caller. Goes before the request's guard
/// is dropped and before its terminal response.
#[cfg(feature = "gguf")]
pub(super) fn report_generation(
    memory_guard: Option<&RequestGuard>,
    finish_reason: GenerationFinishReason,
    prompt_tokens: usize,
    completion_tokens: usize,
) {
    if let Some(guard) = memory_guard {
        guard.report_generation(GenerationOutcome::new(
            finish_reason,
            prompt_tokens as u64,
            completion_tokens as u64,
        ));
    }
}

#[cfg(feature = "gguf")]
// Sequence activation keeps the llama context and all per-request state
// together; splitting these arguments would only move them into a transient
// parameter bag at this internal boundary.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_or_activate_prefilled_sequence(
    metrics: &Arc<Mutex<EngineMetrics>>,
    ctx: &mut llama_cpp_2::context::LlamaContext,
    available_ids: &mut Vec<i32>,
    active: &mut Vec<ActiveSeq>,
    seq_id: i32,
    prompt_len: i32,
    max_tokens: i32,
    min_tokens: i32,
    response: GgufResponse,
    end_tokens: &GgufEndTokens,
    first_tok: LlamaToken,
    first_piece: Option<&[u8]>,
    suppress_eos_sampler: bool,
    session_id: Option<String>,
    absorbed: Vec<LlamaToken>,
    memory_guard: Option<RequestGuard>,
) {
    if memory_guard
        .as_ref()
        .is_some_and(RequestGuard::is_cancelled)
    {
        release_sequence_slot(ctx, available_ids, seq_id);
        drop(memory_guard);
        response.send_error(EngineError::cancelled(
            "GGUF request cancelled after prefill",
        ));
        return;
    }
    let mut output = Vec::with_capacity((max_tokens.max(0) as usize).saturating_mul(4));
    let mut stop_filter = GgufStopFilter::new();
    let prompt_tokens = prompt_len.max(0) as usize;

    if max_tokens <= 0 || (end_tokens.contains(first_tok) && min_tokens <= 0) {
        let finish_reason = if max_tokens <= 0 {
            GenerationFinishReason::Length
        } else {
            GenerationFinishReason::Stop
        };
        release_sequence_slot(ctx, available_ids, seq_id);
        report_generation(memory_guard.as_ref(), finish_reason, prompt_tokens, 0);
        drop(memory_guard);
        record_gguf_token_metrics(metrics, prompt_tokens, 0);
        response.finish(output);
        return;
    }

    let Some(piece) = first_piece else {
        release_sequence_slot(ctx, available_ids, seq_id);
        drop(memory_guard);
        response.send_error(EngineError::backend("missing first token piece"));
        return;
    };

    // The first generated token sits at generated-count 0, so it may only stop
    // on a marker once the min_tokens floor is already satisfied.
    let first_may_stop = min_tokens <= 0;
    match stop_filter.push_piece(&response, &mut output, piece.to_vec(), first_may_stop) {
        GgufEmitResult::Continue => {}
        GgufEmitResult::Stopped => {
            release_sequence_slot(ctx, available_ids, seq_id);
            report_generation(
                memory_guard.as_ref(),
                GenerationFinishReason::Stop,
                prompt_tokens,
                1,
            );
            drop(memory_guard);
            record_gguf_token_metrics(metrics, prompt_tokens, 1);
            response.finish(output);
            return;
        }
        GgufEmitResult::Disconnected => {
            release_sequence_slot(ctx, available_ids, seq_id);
            drop(memory_guard);
            return;
        }
    }

    if max_tokens <= 1 {
        if !stop_filter.flush(&response, &mut output) {
            release_sequence_slot(ctx, available_ids, seq_id);
            drop(memory_guard);
            return;
        }
        release_sequence_slot(ctx, available_ids, seq_id);
        report_generation(
            memory_guard.as_ref(),
            GenerationFinishReason::Length,
            prompt_tokens,
            1,
        );
        drop(memory_guard);
        record_gguf_token_metrics(metrics, prompt_tokens, 1);
        response.finish(output);
    } else {
        active.push(ActiveSeq {
            seq_id,
            pos: prompt_len,
            prompt_tokens,
            n_generated: 1,
            max_tokens,
            min_tokens,
            suppress_eos_sampler,
            last_token: first_tok,
            output,
            stop_filter,
            response,
            finish_reason: GenerationFinishReason::Stop,
            error: None,
            session_id,
            absorbed,
            _memory_guard: memory_guard,
        });
    }
}

#[cfg(feature = "gguf")]
pub(super) fn coalesce_exact_prompt_copies(
    pref: &mut PendingPrefill,
    pending: &mut VecDeque<PendingPrefill>,
) {
    if pref.next_token != 0 || !pref.copies.is_empty() || pending.is_empty() {
        return;
    }

    let mut rest = VecDeque::with_capacity(pending.len());
    while let Some(candidate) = pending.pop_front() {
        if candidate.next_token == 0
            && candidate.copies.is_empty()
            && candidate.min_tokens == pref.min_tokens
            && candidate.tokens == pref.tokens
        {
            pref.copies.push(PendingPrefillCopy {
                seq_id: candidate.seq_id,
                max_tokens: candidate.max_tokens,
                min_tokens: candidate.min_tokens,
                session_id: candidate.session_id,
                memory_guard: candidate.memory_guard,
                response: candidate.response,
            });
        } else {
            rest.push_back(candidate);
        }
    }

    *pending = rest;
}

#[cfg(feature = "gguf")]
pub(super) fn fail_pending_prefill(
    ctx: &mut llama_cpp_2::context::LlamaContext,
    available_ids: &mut Vec<i32>,
    mut pref: PendingPrefill,
    message: &'static str,
) {
    release_sequence_slot(ctx, available_ids, pref.seq_id);
    drop(pref.memory_guard.take());
    pref.response.send_error(EngineError::backend(message));

    for copy in pref.copies.drain(..) {
        release_sequence_slot(ctx, available_ids, copy.seq_id);
        drop(copy.memory_guard);
        copy.response.send_error(EngineError::backend(message));
    }
}

#[cfg(feature = "gguf")]
pub(super) fn prune_cancelled_prefill(
    mut pref: PendingPrefill,
    mut release: impl FnMut(i32),
) -> Option<PendingPrefill> {
    pref.copies.retain_mut(|copy| {
        if copy
            .memory_guard
            .as_ref()
            .is_some_and(RequestGuard::is_cancelled)
        {
            release(copy.seq_id);
            drop(copy.memory_guard.take());
            copy.response
                .send_error(EngineError::cancelled("GGUF prefill copy cancelled"));
            false
        } else {
            true
        }
    });
    if !pref
        .memory_guard
        .as_ref()
        .is_some_and(RequestGuard::is_cancelled)
    {
        return Some(pref);
    }
    release(pref.seq_id);
    drop(pref.memory_guard.take());
    pref.response
        .send_error(EngineError::cancelled("GGUF prefill cancelled"));
    if pref.copies.is_empty() {
        return None;
    }
    // Followers have their own admission and cancellation. If their leader
    // stops, restart the shared prompt under one surviving follower's slot.
    let leader = pref.copies.remove(0);
    Some(PendingPrefill {
        seq_id: leader.seq_id,
        tokens: pref.tokens,
        next_token: 0,
        max_tokens: leader.max_tokens,
        min_tokens: leader.min_tokens,
        session_id: leader.session_id,
        memory_guard: leader.memory_guard,
        response: leader.response,
        copies: pref.copies,
    })
}
