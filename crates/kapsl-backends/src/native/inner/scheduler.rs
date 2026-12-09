//! The scheduler thread: the sequences it is decoding, the commands it
//! takes, prefill of a new request, and the loop that advances every
//! active sequence one token per step.

use crate::native::inner::{
    token_to_packet, BackendInner, SampleParams, SessionState, StagedF16Weights, MAX_BATCH,
};
use kapsl_engine_api::{BinaryTensorPacket, EngineError};
use std::collections::HashSet;

// ── Active sequence in the scheduler ─────────────────────────────────

pub(super) struct ActiveDecodeSeq {
    /// Token to emit this step AND use as input for this step's forward pass.
    pub(super) next_token: u32,
    pub(super) block_tables: Vec<Vec<i32>>,
    /// Number of KV positions currently filled (attention attends to [0..context_len-1]).
    pub(super) context_len: usize,
    generated: Vec<u32>,
    max_new_tokens: u32,
    eos: Option<u32>,
    pub(super) sp: SampleParams,
    session_id: Option<String>,
    cancel: Option<kapsl_engine_api::CancellationToken>,
    stream_tx: Option<tokio::sync::mpsc::Sender<Result<BinaryTensorPacket, EngineError>>>,
    result_tx: tokio::sync::oneshot::Sender<Result<Vec<u32>, EngineError>>,
}

impl ActiveDecodeSeq {
    fn finish(self, result: Result<Vec<u32>, EngineError>) {
        let _ = self.result_tx.send(result);
    }
}

/// Save session KV state (if stateful) and finish the sequence.
/// Frees paged blocks for stateless sequences.
fn finish_seq(
    done: ActiveDecodeSeq,
    inner: &mut BackendInner,
    active_sessions: &mut HashSet<String>,
) {
    if let Some(sid) = &done.session_id {
        active_sessions.remove(sid);
    }
    let generated = done.generated.clone();
    if let Some(sid) = done.session_id.clone() {
        inner.sessions.insert(
            sid,
            SessionState {
                block_tables: done.block_tables.clone(),
                context_len: done.context_len,
            },
        );
        done.finish(Ok(generated));
    } else {
        let bt = done.block_tables.clone();
        done.finish(Ok(generated));
        inner.free_block_tables(&bt);
    }
}

// ── Scheduler protocol ────────────────────────────────────────────────

pub(super) struct SchedulerRequest {
    pub(super) prompt_ids: Vec<u32>,
    pub(super) max_new_tokens: u32,
    pub(super) eos: Option<u32>,
    pub(super) sp: SampleParams,
    pub(super) session_id: Option<String>,
    pub(super) cancel: Option<kapsl_engine_api::CancellationToken>,
    pub(super) stream_tx:
        Option<tokio::sync::mpsc::Sender<Result<BinaryTensorPacket, EngineError>>>,
    pub(super) result_tx: tokio::sync::oneshot::Sender<Result<Vec<u32>, EngineError>>,
}

pub(super) enum SchedulerCmd {
    Request(SchedulerRequest),
    /// Store f16-converted CPU weights ready for GPU swap.
    StoreStaged {
        staged: StagedF16Weights,
        reply: tokio::sync::oneshot::Sender<()>,
    },
    /// Activate staged weights; fails all active sequences.
    Swap {
        reply: tokio::sync::oneshot::Sender<Result<(), EngineError>>,
    },
}

// ── Scheduler thread ──────────────────────────────────────────────────

/// Run prefill for a new request.  Returns `None` and sends the error
/// via `req.result_tx` if prefill fails.
fn prefill_request(inner: &mut BackendInner, req: SchedulerRequest) -> Option<ActiveDecodeSeq> {
    if req.prompt_ids.is_empty() {
        let _ = req.result_tx.send(Ok(Vec::new()));
        return None;
    }

    // Resolve or create session state.
    let session_id = req.session_id.clone();
    let mut session = session_id
        .as_deref()
        .and_then(|sid| inner.sessions.remove(sid))
        .unwrap_or(SessionState {
            block_tables: Vec::new(),
            context_len: 0,
        });

    // Ensure blocks for all prompt positions.
    for i in 0..req.prompt_ids.len() {
        if let Err(e) = inner.ensure_block(&mut session.block_tables, session.context_len + i) {
            inner.free_block_tables(&session.block_tables);
            let _ = req.result_tx.send(Err(e));
            return None;
        }
    }

    let start_pos = session.context_len as u32;
    let first_token = if req.sp.is_greedy() {
        inner.forward_prefill_greedy(&req.prompt_ids, start_pos, &session.block_tables)
    } else {
        // Two separate statements so the &mut inner borrow from forward_prefill
        // is fully released before inner.sample() borrows it again.
        let logits = inner.forward_prefill(&req.prompt_ids, start_pos, &session.block_tables);
        logits.map(|ls| inner.sample(&ls, &req.sp))
    };

    let first_token = match first_token {
        Ok(t) => t,
        Err(e) => {
            inner.free_block_tables(&session.block_tables);
            let _ = req.result_tx.send(Err(e));
            return None;
        }
    };

    session.context_len += req.prompt_ids.len();

    Some(ActiveDecodeSeq {
        next_token: first_token,
        block_tables: session.block_tables,
        context_len: session.context_len,
        generated: Vec::new(),
        max_new_tokens: req.max_new_tokens,
        eos: req.eos,
        sp: req.sp,
        session_id,
        cancel: req.cancel,
        stream_tx: req.stream_tx,
        result_tx: req.result_tx,
    })
}

fn dispatch_cmd(
    cmd: SchedulerCmd,
    inner: &mut BackendInner,
    active: &mut Vec<ActiveDecodeSeq>,
    active_sessions: &mut HashSet<String>,
) {
    match cmd {
        SchedulerCmd::Request(req) => {
            if let Some(sid) = &req.session_id {
                if active_sessions.contains(sid) {
                    let _ = req.result_tx.send(Err(EngineError::backend(
                        "session is already active; previous generation still in progress",
                    )));
                    return;
                }
            }
            if let Some(seq) = prefill_request(inner, req) {
                if let Some(sid) = &seq.session_id {
                    active_sessions.insert(sid.clone());
                }
                active.push(seq);
            }
        }
        SchedulerCmd::StoreStaged { staged, reply } => {
            inner.staged = Some(staged);
            let _ = reply.send(());
        }
        SchedulerCmd::Swap { reply } => {
            for seq in active.drain(..) {
                if let Some(sid) = &seq.session_id {
                    active_sessions.remove(sid);
                }
                seq.finish(Err(EngineError::backend("model swapped; retry request")));
            }
            let _ = reply.send(inner.activate_staged());
        }
    }
}

pub(super) fn run_scheduler(
    mut inner: BackendInner,
    inbox: std::sync::mpsc::Receiver<SchedulerCmd>,
) {
    let mut active: Vec<ActiveDecodeSeq> = Vec::new();
    // Sessions currently held by an active decode sequence (cannot be re-entered).
    let mut active_sessions: HashSet<String> = HashSet::new();

    loop {
        // ── Drain pending commands ────────────────────────────────────

        // When idle, block until at least one command arrives.
        if active.is_empty() {
            match inbox.recv() {
                Ok(cmd) => dispatch_cmd(cmd, &mut inner, &mut active, &mut active_sessions),
                Err(_) => return, // all senders dropped = shutdown
            }
        }

        // Non-blocking drain of the remaining backlog (up to MAX_BATCH).
        while active.len() < MAX_BATCH {
            match inbox.try_recv() {
                Ok(cmd) => dispatch_cmd(cmd, &mut inner, &mut active, &mut active_sessions),
                Err(_) => break,
            }
        }

        if active.is_empty() {
            continue;
        }

        // ── Pre-decode: EOS / cancel check ───────────────────────────
        //
        // If next_token is EOS or the request is cancelled, finish the
        // sequence without emitting the EOS token (matches original semantics).

        let mut i = 0;
        while i < active.len() {
            let seq = &active[i];
            let is_eos = seq.eos.map_or(false, |e| seq.next_token == e);
            let is_cancelled = seq.cancel.as_ref().map_or(false, |c| c.is_cancelled());

            if is_eos || is_cancelled {
                let done = active.swap_remove(i);
                finish_seq(done, &mut inner, &mut active_sessions);
            } else {
                i += 1;
            }
        }

        if active.is_empty() {
            continue;
        }

        // ── Ensure blocks for this decode step ────────────────────────
        //
        // Each seq needs a block at position `context_len` (where
        // next_token will be written by the forward pass).

        i = 0;
        while i < active.len() {
            let pos = active[i].context_len;
            let bt = &mut active[i].block_tables;
            if let Err(e) = inner.ensure_block(bt, pos) {
                let done = active.swap_remove(i);
                if let Some(sid) = &done.session_id {
                    active_sessions.remove(sid);
                }
                let bt = done.block_tables.clone();
                done.finish(Err(e));
                inner.free_block_tables(&bt);
            } else {
                active[i].context_len += 1;
                i += 1;
            }
        }

        if active.is_empty() {
            continue;
        }

        // ── Batched forward pass ──────────────────────────────────────
        //
        // Processes each seq's next_token, writes K/V to paged pool,
        // returns one output token per sequence.

        let output_tokens = match inner.batch_decode_compute(&active) {
            Ok(t) => t,
            Err(e) => {
                let err_str = format!("{e}");
                for done in active.drain(..) {
                    if let Some(sid) = &done.session_id {
                        active_sessions.remove(sid);
                    }
                    let bt = done.block_tables.clone();
                    done.finish(Err(EngineError::backend(err_str.clone())));
                    inner.free_block_tables(&bt);
                }
                continue;
            }
        };

        // ── Post-decode: emit input token, update next_token ──────────
        //
        // We emit the INPUT token (next_token before the forward pass)
        // since that is what the forward pass just placed into the KV cache.
        // The OUTPUT token becomes the next next_token.

        i = 0;
        while i < active.len() {
            let input_tok = active[i].next_token;
            let output_tok = output_tokens[i];

            // Emit the input token.
            active[i].generated.push(input_tok);
            let stream_closed = if let Some(tx) = &active[i].stream_tx {
                tx.blocking_send(Ok(token_to_packet(input_tok))).is_err()
            } else {
                false
            };

            // Advance to the output token for the next step.
            active[i].next_token = output_tok;

            let is_done = stream_closed
                || active[i].generated.len() >= active[i].max_new_tokens as usize
                || active[i]
                    .cancel
                    .as_ref()
                    .map_or(false, |c| c.is_cancelled());

            if is_done {
                let done = active.swap_remove(i);
                finish_seq(done, &mut inner, &mut active_sessions);
            } else {
                i += 1;
            }
        }
    }
}
