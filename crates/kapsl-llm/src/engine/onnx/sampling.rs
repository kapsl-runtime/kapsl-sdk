//! From logits to text: sampling the next token, the seeded random
//! source, incremental detokenization and emitting the delta.

use crate::engine::{extract_tensor_f32, LLMEngine};
use crate::sequence::{
    FinishReason, SamplingParams, Sequence, SequenceGroup, SequenceGroupOutput, SequenceStatus,
};
use kapsl_engine_api::EngineError;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

impl LLMEngine {
    pub(super) fn fnv1a_hash64(bytes: &[u8]) -> u64 {
        const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
        const FNV_PRIME: u64 = 0x100000001b3;

        let mut hash = FNV_OFFSET_BASIS;
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }

    /// Sample the next token for one sequence from a completed forward pass and
    /// publish it: slice the final-position logits, apply the repetition penalty,
    /// sample, append to the sequence, and emit the incremental output.
    ///
    /// Shared verbatim by `execute_step` and `execute_pipeline_step`. Takes
    /// `outputs` by value so the session outputs are released before the
    /// tokenizer decode, exactly as the inlined copies did.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sample_and_emit(
        outputs: ort::session::SessionOutputs<'_>,
        vocab_size: Option<usize>,
        tokenizer: &Tokenizer,
        group_arc: &Arc<Mutex<SequenceGroup>>,
        seq_arc: &Arc<Mutex<Sequence>>,
        seq_id: u64,
        use_kv_cache: bool,
        input_len: usize,
    ) -> Result<(), EngineError> {
        let (logits_shape, logits_data) = {
            let logits = outputs
                .get("logits")
                .ok_or_else(|| EngineError::backend("Missing logits output".to_string()))?;
            extract_tensor_f32(logits, "logits")?
        };
        let mut vocab = logits_shape.last().copied().filter(|v| *v > 0);
        if vocab.is_none() {
            if let Some(vs) = vocab_size {
                if vs > 0 && logits_data.len() % vs == 0 {
                    vocab = Some(vs);
                }
            }
        }
        let seq_len = if logits_shape.len() >= 2 {
            logits_shape
                .get(logits_shape.len() - 2)
                .copied()
                .filter(|v| *v > 0)
        } else {
            None
        };
        let (start, end) = if let Some(vocab) = vocab {
            let seq = seq_len.unwrap_or_else(|| logits_data.len() / vocab).max(1);
            let start = (seq - 1) * vocab;
            (start, start + vocab)
        } else {
            (0, logits_data.len())
        };
        let (request_id, response_tx, sampling_params) = {
            let group = group_arc.lock().unwrap();
            (
                group.request_id.clone(),
                group.response_tx.clone(),
                group.sampling_params.clone(),
            )
        };
        let mut logits_slice = if end <= logits_data.len() {
            logits_data[start..end].to_vec()
        } else {
            logits_data.to_vec()
        };
        drop(outputs);
        let (token_ids_for_penalty, generated_this_turn, mut rng_state) = {
            let seq = seq_arc.lock().unwrap();
            let token_ids = (sampling_params.repetition_penalty > 1.0).then(|| {
                seq.prompt_token_ids
                    .iter()
                    .chain(seq.output_token_ids.iter())
                    .copied()
                    .collect::<Vec<u32>>()
            });
            (token_ids, seq.generated_this_turn, seq.rng_state)
        };
        if let Some(token_ids) = token_ids_for_penalty {
            let penalty = sampling_params.repetition_penalty;
            for token_id in token_ids {
                let idx = token_id as usize;
                if idx < logits_slice.len() {
                    let val = logits_slice[idx];
                    logits_slice[idx] = if val > 0.0 {
                        val / penalty
                    } else {
                        val * penalty
                    };
                }
            }
        }
        let next = Self::sample_next_token(
            &logits_slice,
            &sampling_params,
            generated_this_turn,
            &mut rng_state,
        );

        {
            let mut finish_reason = None;
            let (old_len, old_status, new_len, new_status, outcome, text) = {
                let mut seq = seq_arc.lock().unwrap();
                let old_len = seq.get_len();
                let old_status = seq.status;

                if use_kv_cache {
                    seq.kv_cached_len = seq.kv_cached_len.saturating_add(input_len);
                }

                seq.rng_state = rng_state;
                seq.append_token_id(next, 0.0);
                if sampling_params.stop_token_ids.contains(&next)
                    && seq.generated_this_turn >= sampling_params.min_tokens
                {
                    seq.status = SequenceStatus::Finished(FinishReason::Stop);
                    finish_reason = Some(FinishReason::Stop);
                } else if seq.generated_this_turn >= sampling_params.max_tokens {
                    seq.status = SequenceStatus::Finished(FinishReason::Length);
                    finish_reason = Some(FinishReason::Length);
                }

                let text = Self::decode_next_token(tokenizer, &mut seq, next);
                (
                    old_len,
                    old_status,
                    seq.get_len(),
                    seq.status,
                    seq.generation_outcome(),
                    text,
                )
            };

            if old_len != new_len || old_status != new_status {
                let mut group = group_arc.lock().unwrap();
                if old_len != new_len {
                    group.update_seq_len(seq_id, new_len);
                }
                if old_status != new_status {
                    group.update_seq_status(old_status, new_status);
                }
                if let Some(outcome) = outcome {
                    group.report_generation(outcome);
                }
            }

            let _ = response_tx.try_send(SequenceGroupOutput {
                request_id,
                text,
                finish_reason,
            });
        }
        Ok(())
    }

    pub(super) fn decode_next_token(
        tokenizer: &Tokenizer,
        seq: &mut Sequence,
        token_id: u32,
    ) -> String {
        if seq.decode_stream.uses_cumulative_fallback() {
            return Self::decode_cumulative_delta(tokenizer, seq, token_id);
        }

        let mut text = match seq.decode_stream.step(tokenizer, token_id) {
            Ok(Some(delta)) => {
                seq.decode_stream_prefix.push_str(&delta);
                delta
            }
            Ok(None) => String::new(),
            Err(err) => {
                log::warn!("Incremental tokenizer decode failed: {}", err);
                seq.decode_stream.enter_cumulative_fallback();
                return Self::decode_cumulative_delta(tokenizer, seq, token_id);
            }
        };

        // The bounded stream intentionally withholds an incomplete byte-level
        // token. Reconcile once at completion to flush any remaining suffix and
        // provide a correctness check without cumulatively decoding every step.
        if seq.is_finished() {
            text.push_str(&Self::decode_cumulative_delta(tokenizer, seq, token_id));
        }
        text
    }

    fn decode_cumulative_delta(tokenizer: &Tokenizer, seq: &mut Sequence, token_id: u32) -> String {
        let generated_start = seq
            .output_token_ids
            .len()
            .saturating_sub(seq.generated_this_turn);
        let decoded = match tokenizer.decode(&seq.output_token_ids[generated_start..], true) {
            Ok(decoded) => decoded,
            Err(err) => {
                log::warn!("Cumulative tokenizer decode failed: {}", err);
                return String::new();
            }
        };

        match decoded.strip_prefix(&seq.decode_stream_prefix) {
            Some(delta) => {
                let delta = delta.to_string();
                seq.decode_stream_prefix = decoded;
                delta
            }
            None => {
                // A decoder must never make already-streamed bytes retractable.
                // Returning no new bytes is safer than duplicating the output.
                log::warn!(
                    "Incremental tokenizer decode rewrote an emitted prefix after token {}",
                    token_id
                );
                String::new()
            }
        }
    }

    pub(super) fn splitmix64(x: u64) -> u64 {
        let mut z = x.wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_f32(rng_state: &mut u64) -> f32 {
        *rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let val = (*rng_state >> 32) as u32;
        (val as f32) / (u32::MAX as f32)
    }

    pub(super) fn sample_next_token(
        logits: &[f32],
        params: &SamplingParams,
        generated_tokens: usize,
        rng_state: &mut u64,
    ) -> u32 {
        if logits.is_empty() {
            return 0;
        }

        // Hugging Face-style min_new_tokens is a floor on decoded content. The
        // optimistic path samples normally and only performs a filtered rescan
        // when a stop token would actually enter the candidate set.
        let suppress_stop_tokens =
            generated_tokens < params.min_tokens && !params.stop_token_ids.is_empty();

        let temperature = params.temperature;
        if temperature <= 0.0 {
            let next = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            if !suppress_stop_tokens || !params.stop_token_ids.contains(&next) {
                return next;
            }

            return logits
                .iter()
                .enumerate()
                .filter(|(index, _)| !params.stop_token_ids.contains(&(*index as u32)))
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
        }

        let mut top_k = if params.top_k == 0 {
            logits.len()
        } else {
            params.top_k.min(logits.len())
        };
        if top_k == 0 {
            top_k = 1;
        }

        // With an unbounded top-k every in-vocabulary stop token is guaranteed
        // to enter the candidates, so filter during the first scan. For the
        // usual small top-k, avoid per-logit stop membership checks unless a
        // stop token actually reaches the candidate set.
        let initial_suppression = (suppress_stop_tokens && top_k == logits.len())
            .then_some(params.stop_token_ids.as_slice());
        let mut top = Self::collect_top_candidates(logits, temperature, top_k, initial_suppression);
        if initial_suppression.is_none()
            && suppress_stop_tokens
            && top
                .iter()
                .any(|(index, _)| params.stop_token_ids.contains(&(*index as u32)))
        {
            top = Self::collect_top_candidates(
                logits,
                temperature,
                top_k,
                Some(&params.stop_token_ids),
            );
        }

        if top.is_empty() {
            return 0;
        }

        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let top_p = params.top_p.clamp(0.0, 1.0);
        if top_p < 1.0 && top.len() > 1 {
            let max_logit = top[0].1;
            let mut exp_vals: Vec<f32> = Vec::with_capacity(top.len());
            let mut sum = 0.0;
            for &(_, l) in &top {
                let v = (l - max_logit).exp();
                exp_vals.push(v);
                sum += v;
            }

            let mut cumulative = 0.0;
            let mut cutoff = top.len();
            for (i, v) in exp_vals.iter().enumerate() {
                cumulative += v / sum;
                if cumulative >= top_p {
                    cutoff = i + 1;
                    break;
                }
            }
            top.truncate(cutoff);
        }

        let max_logit = top[0].1;
        let mut exp_vals: Vec<f32> = Vec::with_capacity(top.len());
        let mut sum = 0.0;
        for &(_, l) in &top {
            let v = (l - max_logit).exp();
            exp_vals.push(v);
            sum += v;
        }

        let mut draw = Self::next_f32(rng_state) * sum;
        for ((idx, _), v) in top.iter().zip(exp_vals.iter()) {
            if draw <= *v {
                return *idx as u32;
            }
            draw -= v;
        }

        top[0].0 as u32
    }

    fn collect_top_candidates(
        logits: &[f32],
        temperature: f32,
        top_k: usize,
        suppressed_token_ids: Option<&[u32]>,
    ) -> Vec<(usize, f32)> {
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(top_k);
        for (idx, &logit) in logits.iter().enumerate() {
            if suppressed_token_ids.is_some_and(|token_ids| token_ids.contains(&(idx as u32))) {
                continue;
            }
            let scaled = logit / temperature;
            if top.len() < top_k {
                top.push((idx, scaled));
                if top.len() == top_k {
                    top.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                }
            } else if scaled > top[0].1 {
                top[0] = (idx, scaled);
                top.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            }
        }
        top
    }
}
