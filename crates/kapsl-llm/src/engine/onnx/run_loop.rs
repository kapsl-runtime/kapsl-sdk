//! The engine loop: taking requests, scheduling sequence groups,
//! choosing the execution path of each step, and cancelling or failing
//! groups.

use crate::engine::{now_millis, panic_message, LLMEngine};
use crate::sequence::{FinishReason, Sequence, SequenceGroup, SequenceGroupOutput, SequenceStatus};
use futures::FutureExt;
use kapsl_engine_api::EngineError;
use std::collections::HashSet;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

impl LLMEngine {
    pub async fn run_loop(&mut self) {
        loop {
            // Heartbeat for the watchdog: record that the loop is alive this tick.
            self.heartbeat.store(now_millis(), Ordering::Relaxed);
            // Execute commands selected by the cross-engine arbiter before this
            // engine can reacquire any donated blocks in its own schedule pass.
            self.service_global_preemptions();

            // Circuit breaker: when open, fail fast until the cooldown elapses,
            // then let a single half-open trial batch through.
            let circuit_trial = self.circuit_breaker_allows_attempt();
            let circuit_blocking = self.circuit_open && !circuit_trial;

            while let Ok(mut req) = self.request_rx.try_recv() {
                // Reject immediately without allocating KV blocks for this model
                // while the breaker is open and still cooling down.
                if circuit_blocking {
                    let _ = req.response_tx.try_send(SequenceGroupOutput {
                        request_id: req.request_id.clone(),
                        text: "Model temporarily unavailable: circuit breaker open".to_string(),
                        finish_reason: Some(FinishReason::Error),
                    });
                    continue;
                }
                let session_id = req.session_id.clone();
                let (prompt, req_seq_arc) = {
                    let seq_arc = req.sequences.values().next().unwrap();
                    let seq = seq_arc.lock().unwrap();
                    (seq.prompt.clone(), seq_arc.clone())
                };

                let existing_seq_arc = session_id.as_ref().and_then(|session_key| {
                    let arc = self.sessions.get(session_key).cloned()?;
                    let (cur_len, sequence_id) = {
                        let sequence = arc.lock().unwrap();
                        (sequence.get_len(), sequence.sequence_id)
                    };
                    if cur_len >= self.max_session_tokens {
                        log::info!(
                            "Session '{}' reached max context ({} tokens); starting fresh.",
                            session_key,
                            cur_len
                        );
                        self.sessions.remove(session_key);
                        if self.device_kv_enabled {
                            self.device_kv_cache.remove(&sequence_id);
                        }
                        None
                    } else {
                        Some(arc)
                    }
                });

                let tokenizer = self.tokenizer.as_ref().unwrap();
                let encoded = tokenizer.encode(prompt, false).unwrap();
                let mut token_ids = encoded.get_ids().to_vec();
                if let Some(bos_id) = self.prepend_bos_token_id {
                    if existing_seq_arc.is_some() {
                        if token_ids.first().copied() == Some(bos_id) {
                            token_ids.remove(0);
                        }
                    } else if token_ids.first().copied() != Some(bos_id) {
                        token_ids.insert(0, bos_id);
                    }
                }

                // Fail-fast validation: ensure tokenizer ids are within detected model vocab_size (if known).
                if let Some(vocab) = self.vocab_size {
                    if let Some(&max_id) = token_ids.iter().max() {
                        if (max_id as usize) >= vocab {
                            log::error!("Tokenizer produced out-of-range token id {} >= model vocab_size {}. Rejecting request.", max_id, vocab);
                            // Notify client via response channel with helpful message (best-effort)
                            let _ = req.response_tx.try_send(SequenceGroupOutput {
                                request_id: req.request_id.clone(),
                                text: format!(
                                    "Tokenizer produced out-of-range token id {} (model vocab {})",
                                    max_id, vocab
                                ),
                                finish_reason: Some(FinishReason::Error),
                            });
                            // Skip scheduling this request
                            continue;
                        }
                    }
                }

                let prompt_len = token_ids.len();
                let max_new_tokens = req.sampling_params.max_tokens;
                if let Some(existing_seq_arc) = existing_seq_arc {
                    let (existing_seq_id, context_tokens) = {
                        let seq = existing_seq_arc.lock().unwrap();
                        (seq.sequence_id, seq.get_len())
                    };
                    if let Err(engine_err) =
                        self.check_trt_profile_fit(context_tokens, prompt_len, max_new_tokens)
                    {
                        let group = Arc::new(Mutex::new(req));
                        self.fail_groups_with_error(&[group], &engine_err);
                        continue;
                    }
                    let has_live_sequence =
                        self.use_kv_cache && self.persistent_kv_has_sequence(existing_seq_id);
                    if let Err(engine_err) = self.enforce_kv_admission(
                        &req.request_id,
                        session_id.as_deref(),
                        prompt_len,
                        max_new_tokens,
                        has_live_sequence,
                    ) {
                        let group = Arc::new(Mutex::new(req));
                        self.fail_groups_with_error(&[group], &engine_err);
                        continue;
                    }

                    let (seq_id, new_len) = {
                        let mut seq = existing_seq_arc.lock().unwrap();
                        seq.output_token_ids.extend(token_ids.clone());
                        seq.generated_this_turn = 0;
                        seq.reset_decode_stream();
                        seq.status = SequenceStatus::Waiting;
                        (seq.sequence_id, seq.get_len())
                    };
                    let base_seed = req
                        .sampling_params
                        .seed
                        .unwrap_or_else(|| Self::fnv1a_hash64(req.request_id.as_bytes()));
                    let rng_state =
                        Self::splitmix64(base_seed ^ seq_id.wrapping_mul(0x9e3779b97f4a7c15));
                    {
                        let mut seq = existing_seq_arc.lock().unwrap();
                        seq.rng_state = rng_state;
                    }

                    if self.use_kv_cache && !self.persistent_kv_has_sequence(seq_id) {
                        // Pass token_ids for prefix matching
                        match self.allocate_persistent_kv_sequence(seq_id, &token_ids, req.priority)
                        {
                            Ok(cached_len) => {
                                // If we reused KV cache, we should update the sequence state
                                // so that the next step skips these tokens.
                                let mut seq = existing_seq_arc.lock().unwrap();
                                seq.kv_cached_len = cached_len;
                            }
                            Err(err) => {
                                let engine_err = EngineError::resource_exhausted(err.to_string());
                                if let Some(session_key) = session_id.clone() {
                                    self.sessions.remove(&session_key);
                                }
                                let group = Arc::new(Mutex::new(req));
                                self.fail_groups_with_error(&[group], &engine_err);
                                continue;
                            }
                        }
                    }
                    self.set_persistent_kv_priority(seq_id, req.priority);

                    req.sequences.clear();
                    req.sequences.insert(seq_id, existing_seq_arc);
                    req.reset_cache_for_single_seq(seq_id, new_len, SequenceStatus::Waiting);
                    self.scheduler.add_sequence_group(req);
                    continue;
                }

                if let Err(engine_err) = self
                    .check_trt_profile_fit(0, prompt_len, max_new_tokens)
                    .and_then(|()| {
                        self.enforce_kv_admission(
                            &req.request_id,
                            session_id.as_deref(),
                            prompt_len,
                            max_new_tokens,
                            false,
                        )
                    })
                {
                    let group = Arc::new(Mutex::new(req));
                    self.fail_groups_with_error(&[group], &engine_err);
                    continue;
                }

                let seq_id = self.next_sequence_id.fetch_add(1, Ordering::SeqCst);
                let base_seed = req
                    .sampling_params
                    .seed
                    .unwrap_or_else(|| Self::fnv1a_hash64(req.request_id.as_bytes()));
                let rng_state =
                    Self::splitmix64(base_seed ^ seq_id.wrapping_mul(0x9e3779b97f4a7c15));
                {
                    let mut seq = req_seq_arc.lock().unwrap();
                    seq.sequence_id = seq_id;
                    seq.prompt_token_ids = token_ids.clone();
                    seq.output_token_ids.clear();
                    seq.generated_this_turn = 0;
                    seq.reset_decode_stream();
                    seq.kv_cached_len = 0;
                    seq.rng_state = rng_state;
                    seq.status = SequenceStatus::Waiting;
                }

                if let Some(session_key) = session_id.as_ref() {
                    {
                        let mut seq = req_seq_arc.lock().unwrap();
                        seq.generated_this_turn = 0;
                        seq.output_token_ids.clear();
                        seq.reset_decode_stream();
                    }
                    self.sessions
                        .insert(session_key.clone(), req_seq_arc.clone());
                }
                if self.use_kv_cache {
                    match self.allocate_persistent_kv_sequence(seq_id, &token_ids, req.priority) {
                        Ok(cached_len) => {
                            let mut seq = req_seq_arc.lock().unwrap();
                            seq.kv_cached_len = cached_len;
                        }
                        Err(err) => {
                            let engine_err = EngineError::resource_exhausted(err.to_string());
                            if let Some(session_key) = session_id.as_ref() {
                                self.sessions.remove(session_key);
                            }
                            let group = Arc::new(Mutex::new(req));
                            self.fail_groups_with_error(&[group], &engine_err);
                            continue;
                        }
                    }
                }

                // Move token_ids after using them
                {
                    let mut seq = req_seq_arc.lock().unwrap();
                    seq.prompt_token_ids = token_ids;
                }

                req.sequences.clear();
                req.sequences.insert(seq_id, req_seq_arc);
                req.reset_cache_for_single_seq(seq_id, prompt_len, SequenceStatus::Waiting);
                self.scheduler.add_sequence_group(req);
            }

            // `try_recv` reports disconnection through its error, so the loop
            // above alone cannot distinguish an idle open channel from one
            // whose final sender was dropped by `LLMBackend::unload`.  Once all
            // accepted work has drained, terminate the task so unload can wait
            // for ORT/CUDA resource destruction without hanging forever.
            let active_ids = self.scheduler.active_sequence_ids();
            if self.request_rx.is_closed() && active_ids.is_empty() {
                log::debug!("LLM request channel closed; stopping engine loop");
                break;
            }

            // While the breaker is open and cooling down, do no work this round.
            if circuit_blocking {
                tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
                continue;
            }

            if self.use_kv_cache && !self.device_kv_enabled {
                self.kv_cache.set_active_sequences(&active_ids);
            }

            let outputs = self.scheduler.schedule();
            self.release_preempted_kv_sequences(&outputs.preempted_sequence_ids);
            self.report_preemption_state();
            if let (Some(reporter), Some(request)) =
                (self.health_reporter.as_ref(), outputs.preemption_request)
            {
                if let Some(donor) =
                    reporter.route_preemption(request.blocks_needed, request.request_priority)
                {
                    log::debug!(
                        "[kv-preemption] engine {} requested {} blocks from engine {} (priority {})",
                        reporter.engine_id,
                        request.blocks_needed,
                        donor,
                        request.request_priority,
                    );
                }
            }
            if outputs.scheduled_seq_groups.is_empty() {
                tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
                continue;
            }

            if let Err(error) = self.ensure_scheduled_kv_sequences(&outputs.scheduled_seq_groups) {
                self.fail_groups_with_error(&outputs.scheduled_seq_groups, &error);
                let finished = self.scheduler.free_finished_sequences();
                for sequence_id in finished {
                    self.remove_persistent_kv_sequence(sequence_id);
                }
                self.update_kv_cache_metrics();
                continue;
            }

            // Run the step inside a panic boundary so a panic deep in inference
            // (e.g. an unexpected unwrap in tensor code) fails only this batch
            // and counts toward the circuit breaker, instead of unwinding and
            // killing the whole engine task.
            let step_result = AssertUnwindSafe(self.execute_step(&outputs.scheduled_seq_groups))
                .catch_unwind()
                .await;
            match step_result {
                Ok(Ok(())) => self.on_execute_success(),
                Ok(Err(e)) => {
                    log::error!("Execution error: {}", e);
                    if self.try_recover_from_coreml_failure(&e).await {
                        log::warn!(
                            "Current batch failed due to provider error; future requests will run on CPU."
                        );
                    }
                    self.fail_groups_with_error(&outputs.scheduled_seq_groups, &e);
                    self.on_execute_failure();
                }
                Err(panic) => {
                    let msg = panic_message(panic.as_ref());
                    log::error!(
                        "Execution step panicked: {}; failing batch and counting toward circuit breaker.",
                        msg
                    );
                    let err = EngineError::backend(format!("inference panicked: {}", msg));
                    self.fail_groups_with_error(&outputs.scheduled_seq_groups, &err);
                    self.on_execute_failure();
                }
            }

            let finished_ids = self.scheduler.free_finished_sequences();
            if self.use_kv_cache {
                for seq_id in finished_ids {
                    self.remove_persistent_kv_sequence(seq_id);
                }
                let evicted = if self.device_kv_enabled {
                    Vec::new()
                } else {
                    self.kv_cache.drain_evicted_sequences()
                };
                if !evicted.is_empty() {
                    let evicted_set: HashSet<u64> = evicted.into_iter().collect();
                    self.sessions.retain(|_, seq_arc| {
                        let seq = seq_arc.lock().unwrap();
                        !evicted_set.contains(&seq.sequence_id)
                    });
                }
                if !self.device_kv_enabled {
                    self.kv_cache.clear_active_sequences();
                }
            }

            self.update_kv_cache_metrics();

            // Ensure streaming consumers can make progress even when decode loops are hot.
            tokio::task::yield_now().await;
        }
    }

    fn fail_groups_with_error(&self, groups: &[Arc<Mutex<SequenceGroup>>], err: &EngineError) {
        let err_text = format!("LLM execution error: {}", err);
        for group_arc in groups {
            let (request_id, response_tx, seqs) = {
                let group = group_arc.lock().unwrap();
                (
                    group.request_id.clone(),
                    group.response_tx.clone(),
                    group.sequences.values().cloned().collect::<Vec<_>>(),
                )
            };

            for seq_arc in seqs {
                let (old_status, new_status) = {
                    let mut seq = seq_arc.lock().unwrap();
                    let old_status = seq.status;
                    if !seq.is_finished() {
                        seq.status = SequenceStatus::Finished(FinishReason::Error);
                    }
                    (old_status, seq.status)
                };
                if old_status != new_status {
                    let mut group = group_arc.lock().unwrap();
                    group.update_seq_status(old_status, new_status);
                }
            }

            let _ = response_tx.try_send(SequenceGroupOutput {
                request_id,
                text: err_text.clone(),
                finish_reason: Some(FinishReason::Error),
            });
        }
    }

    pub(super) fn cancel_group_if_needed(group_arc: &Arc<Mutex<SequenceGroup>>) -> bool {
        let cancellation = {
            let group = group_arc.lock().unwrap();
            group.cancellation.clone()
        };

        let Some(token) = cancellation else {
            return false;
        };
        if !token.is_cancelled() {
            return false;
        }

        let (request_id, response_tx, seqs, already_finished) = {
            let group = group_arc.lock().unwrap();
            (
                group.request_id.clone(),
                group.response_tx.clone(),
                group.sequences.values().cloned().collect::<Vec<_>>(),
                group.is_finished(),
            )
        };
        if already_finished {
            return true;
        }

        let mut status_updates = Vec::new();
        for seq_arc in &seqs {
            let (old_status, new_status) = {
                let mut seq = seq_arc.lock().unwrap();
                let old_status = seq.status;
                if !seq.is_finished() {
                    seq.status = SequenceStatus::Finished(FinishReason::Cancelled);
                }
                (old_status, seq.status)
            };
            if old_status != new_status {
                status_updates.push((old_status, new_status));
            }
        }

        if !status_updates.is_empty() {
            let mut group = group_arc.lock().unwrap();
            for (old_status, new_status) in status_updates {
                group.update_seq_status(old_status, new_status);
            }
        }

        // Wake any waiting response stream so it can observe cancellation promptly.
        let _ = response_tx.try_send(SequenceGroupOutput {
            request_id,
            text: String::new(),
            finish_reason: Some(FinishReason::Cancelled),
        });

        true
    }

    pub(super) fn compute_input_tokens(seq: &Sequence, use_kv_cache: bool) -> Vec<u32> {
        if use_kv_cache {
            let prompt_len = seq.prompt_token_ids.len();
            let start = seq.kv_cached_len;
            if start < prompt_len {
                let mut tokens = seq.prompt_token_ids[start..].to_vec();
                tokens.extend_from_slice(&seq.output_token_ids);
                tokens
            } else {
                let start_out = start.saturating_sub(prompt_len);
                seq.output_token_ids[start_out..].to_vec()
            }
        } else {
            let mut tokens = seq.prompt_token_ids.clone();
            tokens.extend(seq.output_token_ids.iter().copied());
            tokens
        }
    }

    pub(super) fn group_is_batched_decode_eligible(
        group_arc: &Arc<Mutex<SequenceGroup>>,
        use_kv_cache: bool,
    ) -> bool {
        if !use_kv_cache {
            return false;
        }

        let (seqs, already_finished, cancelled) = {
            let group = group_arc.lock().unwrap();
            (
                group.sequences.values().cloned().collect::<Vec<_>>(),
                group.is_finished(),
                group
                    .cancellation
                    .as_ref()
                    .is_some_and(|token| token.is_cancelled()),
            )
        };
        if already_finished || cancelled {
            return false;
        }

        let mut active_count = 0usize;
        for seq_arc in seqs {
            let seq = seq_arc.lock().unwrap();
            if seq.is_finished() {
                continue;
            }
            active_count += 1;
            if seq.get_len() <= 1 || Self::compute_input_tokens(&seq, true).len() != 1 {
                return false;
            }
        }

        active_count > 0
    }
}
