//! How a text generation ended: the reason and the token counts a backend
//! reports for one request.

use serde::{Deserialize, Serialize};

/// Why a backend stopped generating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum GenerationFinishReason {
    /// The model ended its reply: an end token or a stop marker.
    Stop,
    /// The reply reached its token limit and was cut off.
    Length,
}

/// The end of one successful generation.
///
/// The backend reports it with
/// [`CancellationToken::report_generation`](crate::CancellationToken::report_generation)
/// before it returns the result or ends the stream. Requests that fail or are
/// cancelled have no outcome, and neither does a backend that does not report
/// one, so a caller needs a fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GenerationOutcome {
    pub finish_reason: GenerationFinishReason,
    /// Tokens the model read before it generated the first one.
    pub prompt_tokens: u64,
    /// Tokens generated for the reply, without the end token.
    pub completion_tokens: u64,
}

impl GenerationOutcome {
    pub fn new(
        finish_reason: GenerationFinishReason,
        prompt_tokens: u64,
        completion_tokens: u64,
    ) -> Self {
        Self {
            finish_reason,
            prompt_tokens,
            completion_tokens,
        }
    }
}
