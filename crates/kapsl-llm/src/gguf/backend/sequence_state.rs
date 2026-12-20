//! What the scheduler thread holds per request: the request and its reply
//! channel, a sequence awaiting prefill, a decoding sequence, and the
//! per-slot sampler chains.

use crate::gguf_backend::{
    GgufEndTokens, GgufStopFilter, GgufTimingGuard, GGUF_TIMING_EMIT_CALLS, GGUF_TIMING_EMIT_US,
    GGUF_TIMING_SAMPLE_CALLS, GGUF_TIMING_SAMPLE_US,
};
use crate::gguf_sequence_admission::{RequestAdmission, RequestGuard};
use kapsl_engine_api::{EngineError, GenerationFinishReason};
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use std::sync::mpsc as std_mpsc;

/// A request submitted to the scheduler thread.
#[cfg(feature = "gguf")]
pub(super) struct GgufRequest {
    pub(super) tokens: Vec<LlamaToken>,
    pub(super) max_tokens: i32,
    pub(super) min_tokens: i32,
    /// Resolved scheduling priority (0 = latency-critical, higher = lower).
    /// Drives priority-aware promotion out of the `waiting` queue.
    pub(super) priority: u8,
    /// Client session key, used for SSM session resume-state snapshots.
    pub(super) session_id: Option<String>,
    /// Runtime authority hook. It remains unacquired while this request waits
    /// in the priority queue and is consumed only after a sequence ID is
    /// assigned.
    pub(super) admission: RequestAdmission,
    pub(super) response: GgufResponse,
}

#[cfg(feature = "gguf")]
pub(super) enum GgufResponse {
    Final(std_mpsc::Sender<Result<Vec<u8>, EngineError>>),
    Stream(std_mpsc::Sender<Result<Vec<u8>, EngineError>>),
}

#[cfg(feature = "gguf")]
impl GgufResponse {
    pub(super) fn emit_bytes(&self, output: &mut Vec<u8>, bytes: Vec<u8>) -> bool {
        if bytes.is_empty() {
            return true;
        }
        let _timing = GgufTimingGuard::new(&GGUF_TIMING_EMIT_CALLS, &GGUF_TIMING_EMIT_US);
        match self {
            Self::Final(_) => {
                output.extend_from_slice(&bytes);
                true
            }
            Self::Stream(tx) => tx.send(Ok(bytes)).is_ok(),
        }
    }

    pub(super) fn finish(self, output: Vec<u8>) {
        if let Self::Final(tx) = self {
            let _ = tx.send(Ok(output));
        }
    }

    pub(super) fn send_error(&self, error: EngineError) {
        match self {
            Self::Final(tx) | Self::Stream(tx) => {
                let _ = tx.send(Err(error));
            }
        }
    }
}

/// A request that has been tokenized and assigned a sequence slot, awaiting prefill.
#[cfg(feature = "gguf")]
pub(super) struct PendingPrefill {
    pub(super) seq_id: i32,
    pub(super) tokens: Vec<LlamaToken>,
    pub(super) next_token: usize,
    pub(super) max_tokens: i32,
    pub(super) min_tokens: i32,
    pub(super) session_id: Option<String>,
    pub(super) memory_guard: Option<RequestGuard>,
    pub(super) response: GgufResponse,
    pub(super) copies: Vec<PendingPrefillCopy>,
}

#[cfg(feature = "gguf")]
pub(super) struct PendingPrefillCopy {
    pub(super) seq_id: i32,
    pub(super) max_tokens: i32,
    pub(super) min_tokens: i32,
    pub(super) session_id: Option<String>,
    pub(super) memory_guard: Option<RequestGuard>,
    pub(super) response: GgufResponse,
}

/// A sequence in the decode phase.
#[cfg(feature = "gguf")]
pub(super) struct ActiveSeq {
    pub(super) seq_id: i32,
    /// Next KV-cache position to write.
    pub(super) pos: i32,
    pub(super) prompt_tokens: usize,
    pub(super) n_generated: i32,
    pub(super) max_tokens: i32,
    pub(super) min_tokens: i32,
    pub(super) suppress_eos_sampler: bool,
    /// Token to feed into the next decode step.
    pub(super) last_token: LlamaToken,
    pub(super) output: Vec<u8>,
    pub(super) stop_filter: GgufStopFilter,
    pub(super) response: GgufResponse,
    /// Why the sequence retired. `Stop` until it runs into `max_tokens`.
    pub(super) finish_reason: GenerationFinishReason,
    pub(super) error: Option<EngineError>,
    /// Session key for the SSM resume-state snapshot taken at retirement.
    pub(super) session_id: Option<String>,
    /// Every token the model has decoded for this sequence (prompt + fed-back
    /// generation) — the recurrent state at any instant covers exactly these.
    /// Only tracked while the SSM state cache is on; empty otherwise.
    pub(super) absorbed: Vec<LlamaToken>,
    /// Held until `release_sequence_slot` has synchronously cleared this
    /// sequence's KV ownership.
    pub(super) _memory_guard: Option<RequestGuard>,
}

#[cfg(feature = "gguf")]
pub(super) struct GgufBackendSamplers {
    // One [logit_bias(eos), greedy] chain per slot, installed once and kept for the context
    // lifetime. EOS suppression toggles the bias between -inf and 0 in place, so steady-state
    // mode changes never call set_sampler and never re-trigger a backend scheduler reserve.
    chains: Vec<LlamaSampler>,
    installed_by_seq_id: Vec<bool>,
    mode_by_seq_id: Vec<bool>,
    end_tokens: GgufEndTokens,
    sample: LlamaSampler,
}

#[cfg(feature = "gguf")]
impl GgufBackendSamplers {
    pub(super) fn new(
        model: &LlamaModel,
        max_concurrent: usize,
        end_tokens: GgufEndTokens,
    ) -> Self {
        let n_vocab = model.n_vocab();
        let eos_bias = end_tokens.logit_bias(0.0);
        let chains = (0..max_concurrent)
            .map(|_| {
                LlamaSampler::chain_simple([
                    LlamaSampler::logit_bias(n_vocab, &eos_bias),
                    LlamaSampler::greedy(),
                ])
            })
            .collect();

        Self {
            chains,
            installed_by_seq_id: vec![false; max_concurrent],
            mode_by_seq_id: vec![false; max_concurrent],
            end_tokens,
            sample: LlamaSampler::greedy(),
        }
    }

    pub(super) fn set_for_sequence(
        &mut self,
        ctx: &mut llama_cpp_2::context::LlamaContext,
        seq_id: i32,
        suppress_eos: bool,
    ) -> bool {
        let Some(slot) = usize::try_from(seq_id).ok() else {
            return false;
        };
        let Some(chain) = self.chains.get_mut(slot) else {
            return false;
        };
        if self.mode_by_seq_id[slot] != suppress_eos {
            let bias = if suppress_eos { f32::NEG_INFINITY } else { 0.0 };
            if !chain.chain_logit_bias_set(0, &self.end_tokens.logit_bias(bias)) {
                return false;
            }
            self.mode_by_seq_id[slot] = suppress_eos;
        }
        if !self.installed_by_seq_id[slot] {
            if !unsafe { ctx.set_sampler(seq_id, Some(chain)) } {
                return false;
            }
            self.installed_by_seq_id[slot] = true;
        }
        true
    }

    pub(super) fn sample_token(
        &mut self,
        ctx: &llama_cpp_2::context::LlamaContext,
        batch_pos: i32,
    ) -> LlamaToken {
        let _timing = GgufTimingGuard::new(&GGUF_TIMING_SAMPLE_CALLS, &GGUF_TIMING_SAMPLE_US);
        ctx.sampled_token_ith(batch_pos)
            .unwrap_or_else(|| self.sample.sample(ctx, batch_pos))
    }
}
