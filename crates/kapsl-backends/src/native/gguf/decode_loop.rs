//! The decode loop of one request, and the coordinator that batches
//! the decode steps of concurrent requests.

use crate::gguf_native::inner::{BackendInner, SampleParams, SessionState};
use kapsl_engine_api::EngineError;
use llama_cpp_2::model::Special;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

// ── Batch decode coordinator ──────────────────────────────────────────────

pub(super) struct DecodeState {
    pub(super) current_token: u32,
    pub(super) block_tables: Vec<Vec<i32>>, // [num_layers][num_blocks]
    pub(super) context_len: usize,
    pub(super) max_remaining: u32,
    pub(super) eos: u32,
    pub(super) session_id: Option<String>,
    pub(super) tx: std::sync::mpsc::SyncSender<Result<String, EngineError>>,
}

pub(super) struct BatchDecodeCoordinator {
    submit_tx: std::sync::mpsc::Sender<DecodeState>,
    active_count: Arc<AtomicUsize>,
}

impl BatchDecodeCoordinator {
    pub(super) fn spawn(inner: Arc<Mutex<Option<BackendInner>>>) -> Self {
        let (submit_tx, submit_rx) = std::sync::mpsc::channel::<DecodeState>();
        let active_count = Arc::new(AtomicUsize::new(0));
        let active_count_thread = Arc::clone(&active_count);
        std::thread::Builder::new()
            .name("gguf-native-dec".into())
            .spawn(move || {
                let mut active: Vec<DecodeState> = Vec::new();
                loop {
                    // Wait for at least one slot when idle
                    if active.is_empty() {
                        match submit_rx.recv() {
                            Ok(s) => active.push(s),
                            Err(_) => return,
                        }
                    }
                    // Drain any additional newly submitted slots
                    loop {
                        match submit_rx.try_recv() {
                            Ok(s) => active.push(s),
                            Err(_) => break,
                        }
                    }
                    active_count_thread.store(active.len(), Ordering::Relaxed);

                    let mut guard = inner.lock().unwrap();
                    match guard.as_mut() {
                        Some(b) => Self::step(b, &mut active),
                        None => {
                            for s in active.drain(..) {
                                let _ = s.tx.send(Err(EngineError::ModelNotLoaded));
                            }
                        }
                    }
                    active_count_thread.store(active.len(), Ordering::Relaxed);
                }
            })
            .expect("spawn gguf-native-dec");
        Self {
            submit_tx,
            active_count,
        }
    }

    pub(super) fn active_count(&self) -> usize {
        self.active_count.load(Ordering::Relaxed)
    }

    pub(super) fn submit(&self, state: DecodeState) {
        let _ = self.submit_tx.send(state);
    }

    fn step(b: &mut BackendInner, active: &mut Vec<DecodeState>) {
        // Remove completed slots (EOS or exhausted budget)
        let mut i = 0;
        while i < active.len() {
            let s = &active[i];
            if s.current_token == s.eos || s.max_remaining == 0 {
                let s = active.remove(i);
                if let Some(sid) = s.session_id {
                    b.sessions.insert(
                        sid,
                        SessionState {
                            block_tables: s.block_tables,
                            context_len: s.context_len,
                        },
                    );
                } else {
                    b.free_block_tables(&s.block_tables);
                }
            } else {
                i += 1;
            }
        }
        if active.is_empty() {
            return;
        }

        // Emit current tokens and prepare next step
        let mut failed: Vec<usize> = Vec::new();
        for (i, s) in active.iter_mut().enumerate() {
            let piece = b.token_to_str(s.current_token);
            if s.tx.send(Ok(piece)).is_err() {
                failed.push(i);
                continue;
            }
            match b.ensure_block(&mut s.block_tables, s.context_len) {
                Ok(()) => {
                    s.context_len += 1;
                    s.max_remaining -= 1;
                }
                Err(e) => {
                    let _ = s.tx.send(Err(e));
                    failed.push(i);
                }
            }
        }
        for i in failed.into_iter().rev() {
            let s = active.remove(i);
            b.free_block_tables(&s.block_tables);
        }
        if active.is_empty() {
            return;
        }

        // Run one batched decode step
        let tokens: Vec<u32> = active.iter().map(|s| s.current_token).collect();
        let bts: Vec<&Vec<Vec<i32>>> = active.iter().map(|s| &s.block_tables).collect();
        let ctxs: Vec<usize> = active.iter().map(|s| s.context_len).collect();
        match b.forward_batch_decode_greedy(&tokens, &bts, &ctxs) {
            Ok(next) => {
                for (s, nt) in active.iter_mut().zip(next) {
                    s.current_token = nt;
                }
            }
            Err(e) => {
                let msg = format!("{e}");
                for s in active.drain(..) {
                    let _ = s.tx.send(Err(EngineError::backend(msg.clone())));
                    b.free_block_tables(&s.block_tables);
                }
            }
        }
    }
}

impl BackendInner {
    // ── Decode loop ───────────────────────────────────────────────────────

    fn token_to_str(&self, tok: u32) -> String {
        use llama_cpp_2::token::LlamaToken;
        self.llm_model
            .token_to_str(LlamaToken(tok as i32), Special::Tokenize)
            .unwrap_or_default()
    }

    /// Runs prefill + decode, yielding detokenized text pieces.
    ///
    /// If `tx` is `Some`, each piece is sent immediately for streaming.
    /// For stateless calls, pass a local `SessionState` and free its blocks after return.
    pub(super) fn run_decode(
        &mut self,
        prompt_ids: &[u32],
        session: &mut SessionState,
        max_new_tokens: u32,
        sp: &SampleParams,
        cancel: Option<&kapsl_engine_api::CancellationToken>,
        tx: Option<&std::sync::mpsc::Sender<Result<String, EngineError>>>,
    ) -> Result<String, EngineError> {
        if prompt_ids.is_empty() {
            return Ok(String::new());
        }

        let block_tables = &mut session.block_tables;
        let context_len_ref = &mut session.context_len;

        for i in 0..prompt_ids.len() {
            self.ensure_block(block_tables, *context_len_ref + i)?;
        }

        let start_position = *context_len_ref as u32;
        let greedy = sp.temperature < 1e-6;

        let mut next = if greedy {
            self.forward_prefill_greedy(prompt_ids, start_position, block_tables)?
        } else {
            let logits = self.forward_prefill(prompt_ids, start_position, block_tables)?;
            self.sample(&logits, sp)
        };
        *context_len_ref += prompt_ids.len();

        let eos = self.eos_token as u32;
        let mut out = String::new();

        for _ in 0..max_new_tokens {
            if cancel.map_or(false, |c| c.is_cancelled()) {
                break;
            }
            if next == eos {
                break;
            }

            let piece = self.token_to_str(next);
            if let Some(tx) = tx {
                if tx.send(Ok(piece.clone())).is_err() {
                    break;
                }
            }
            out.push_str(&piece);

            self.ensure_block(block_tables, *context_len_ref)?;
            *context_len_ref += 1;
            let position = (*context_len_ref - 1) as u32;

            next = if greedy {
                self.forward_one_token_greedy(next, block_tables, *context_len_ref, position)?
            } else {
                let logits =
                    self.forward_one_token(next, block_tables, *context_len_ref, position)?;
                self.sample(&logits, sp)
            };
        }

        Ok(out)
    }
}
