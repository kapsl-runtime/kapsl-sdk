//! Text at the edges of generation: prompt preparation on the way in; stop
//! sequences, end-of-generation tokens and token pieces on the way out.

use crate::gguf_backend::{
    GgufResponse, GgufTimingGuard, GGUF_TIMING_PIECE_CALLS, GGUF_TIMING_PIECE_US,
};
use crate::prompt_adapter::{chat_template_from_model_identifiers, prompt_is_explicitly_formatted};
use kapsl_engine_api::EngineError;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::token::logit_bias::LlamaLogitBias;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::TokenToStringError;

/// Wrap `prompt` in the chat template family guessed from the model's GGUF
/// identity (`general.name`, `general.architecture`), or return it unchanged
/// when no family is recognised.
#[cfg(feature = "gguf")]
fn gguf_family_prompt(model: &LlamaModel, prompt: String) -> String {
    let identifiers: Vec<String> = ["general.name", "general.architecture"]
        .iter()
        .filter_map(|key| model.meta_val_str(key).ok())
        .collect();
    match chat_template_from_model_identifiers(identifiers.iter().map(String::as_str)) {
        Some(template) => template.render(&prompt),
        None => prompt,
    }
}

#[cfg(feature = "gguf")]
pub(super) fn gguf_prepare_prompt(
    model: &LlamaModel,
    prompt: String,
) -> Result<String, EngineError> {
    if prompt.trim().is_empty() || prompt_is_explicitly_formatted(&prompt) {
        return Ok(prompt);
    }

    let Ok(template) = model.chat_template(None) else {
        return Ok(gguf_family_prompt(model, prompt));
    };
    let message = LlamaChatMessage::new("user".to_string(), prompt.clone())
        .map_err(|e| EngineError::backend(format!("chat message build failed: {e}")))?;

    // llama.cpp only renders the templates it recognises. A fine-tune that ships
    // its own Jinja makes `apply_chat_template` fail with `ffi error -1`; that
    // must not fail the request, so fall back to the family guess (or the raw
    // prompt) exactly as for a GGUF with no embedded template.
    match model.apply_chat_template(&template, &[message], true) {
        Ok(rendered) => Ok(rendered),
        Err(e) => {
            log::warn!(
                "[gguf] embedded chat template could not be applied ({e}); falling back to the model-family template"
            );
            Ok(gguf_family_prompt(model, prompt))
        }
    }
}

#[cfg(feature = "gguf")]
const GGUF_CHAT_STOP_SEQUENCES: &[&[u8]] = &[
    b"<end_of_turn>",
    b"<start_of_turn>user",
    b"<|im_end|>",
    b"<|im_start|>user",
    b"<|eot_id|>",
];

#[cfg(feature = "gguf")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GgufEmitResult {
    Continue,
    Disconnected,
    Stopped,
}

#[cfg(feature = "gguf")]
pub(super) struct GgufStopFilter {
    pending: Vec<u8>,
    stopped: bool,
}

#[cfg(feature = "gguf")]
impl GgufStopFilter {
    pub(super) fn new() -> Self {
        Self {
            pending: Vec::new(),
            stopped: false,
        }
    }

    fn max_stop_len() -> usize {
        GGUF_CHAT_STOP_SEQUENCES
            .iter()
            .map(|seq| seq.len())
            .max()
            .unwrap_or(0)
    }

    /// Locate the earliest chat stop-marker in `bytes`, returning its start
    /// offset and length.
    fn find_stop(bytes: &[u8]) -> Option<(usize, usize)> {
        GGUF_CHAT_STOP_SEQUENCES
            .iter()
            .filter_map(|stop| {
                bytes
                    .windows(stop.len())
                    .position(|window| window == *stop)
                    .map(|start| (start, stop.len()))
            })
            .min_by_key(|&(start, _)| start)
    }

    /// Feed a freshly decoded token `piece` into the filter.
    ///
    /// When `may_stop` is true a chat stop-marker latches the filter and
    /// retires the sequence (emitting only the text before the marker). When
    /// `may_stop` is false — i.e. the sequence is still below its `min_tokens`
    /// floor — stop-markers are *not* honored: the text before each marker is
    /// emitted, the marker bytes themselves are dropped (so they never leak
    /// into the output), and generation continues. This mirrors the EOS gate
    /// so `min_tokens` is enforced even when the model emits a turn-marker
    /// (e.g. Qwen's `<|im_end|>`) before the floor is reached.
    pub(super) fn push_piece(
        &mut self,
        response: &GgufResponse,
        output: &mut Vec<u8>,
        piece: Vec<u8>,
        may_stop: bool,
    ) -> GgufEmitResult {
        if self.stopped {
            return GgufEmitResult::Stopped;
        }

        self.pending.extend_from_slice(&piece);

        if may_stop {
            if let Some((stop_at, _stop_len)) = Self::find_stop(&self.pending) {
                let emit = self.pending[..stop_at].to_vec();
                self.pending.clear();
                self.stopped = true;
                return if response.emit_bytes(output, emit) {
                    GgufEmitResult::Stopped
                } else {
                    GgufEmitResult::Disconnected
                };
            }
        } else {
            // Below the min_tokens floor: emit the text preceding each marker,
            // discard the marker bytes, and keep decoding.
            while let Some((stop_at, stop_len)) = Self::find_stop(&self.pending) {
                let emit = self.pending[..stop_at].to_vec();
                self.pending.drain(..stop_at + stop_len);
                if !response.emit_bytes(output, emit) {
                    return GgufEmitResult::Disconnected;
                }
            }
        }

        let keep = Self::max_stop_len().saturating_sub(1);
        if self.pending.len() <= keep {
            return GgufEmitResult::Continue;
        }

        let emit_len = self.pending.len() - keep;
        let emit = self.pending.drain(..emit_len).collect::<Vec<_>>();
        if response.emit_bytes(output, emit) {
            GgufEmitResult::Continue
        } else {
            GgufEmitResult::Disconnected
        }
    }

    pub(super) fn flush(&mut self, response: &GgufResponse, output: &mut Vec<u8>) -> bool {
        if self.stopped || self.pending.is_empty() {
            self.pending.clear();
            return true;
        }
        let emit = std::mem::take(&mut self.pending);
        response.emit_bytes(output, emit)
    }
}

/// Every token that ends a generation, not just the vocabulary's single EOS id.
///
/// GGUF conversions routinely disagree with the model about which id closes a
/// turn: a chat-tuned model may emit `<|im_end|>` while `tokenizer.ggml.eos_token_id`
/// names `<|endoftext|>`, or the reverse. llama.cpp already classifies the
/// end-of-generation tokens (`llama_vocab_is_eog`: EOS, EOT, EOM and the known
/// turn markers), so the decode loop retires a sequence on any of them. Matching
/// only the EOS id let the other marker through as literal text, after which the
/// model carried on writing into a fresh turn.
#[cfg(feature = "gguf")]
#[derive(Debug, Clone)]
pub(super) struct GgufEndTokens {
    pub(super) ids: Vec<LlamaToken>,
}

#[cfg(feature = "gguf")]
impl GgufEndTokens {
    pub(super) fn from_model(model: &LlamaModel) -> Self {
        let eos = model.token_eos();
        let n_vocab = model.n_vocab();
        let mut ids = vec![eos];
        ids.extend(
            (0..n_vocab)
                .map(LlamaToken::new)
                .filter(|token| *token != eos && model.is_eog_token(*token)),
        );
        Self { ids }
    }

    pub(super) fn contains(&self, token: LlamaToken) -> bool {
        self.ids.contains(&token)
    }

    pub(super) fn logit_bias(&self, bias: f32) -> Vec<LlamaLogitBias> {
        self.ids
            .iter()
            .map(|token| LlamaLogitBias::new(*token, bias))
            .collect()
    }
}

#[cfg(feature = "gguf")]
pub(super) fn token_piece_bytes(
    model: &LlamaModel,
    token: LlamaToken,
) -> Result<Vec<u8>, EngineError> {
    let _timing = GgufTimingGuard::new(&GGUF_TIMING_PIECE_CALLS, &GGUF_TIMING_PIECE_US);
    match model.token_to_piece_bytes(token, 256, true, None) {
        Ok(piece) => Ok(piece),
        Err(TokenToStringError::InsufficientBufferSpace(size)) if size < 0 => model
            .token_to_piece_bytes(token, (-size) as usize, true, None)
            .map_err(|e| EngineError::backend(format!("token decode failed: {e}"))),
        Err(e) => Err(EngineError::backend(format!("token decode failed: {e}"))),
    }
}
