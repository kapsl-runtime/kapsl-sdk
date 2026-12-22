//! The OpenAI-compatible wire contract: requests, response heads and
//! streams an engine may serve without translation.

use crate::{CancellationToken, EngineError};
use futures::stream::Stream;
use serde::{Deserialize, Serialize};
use std::pin::Pin;

/// Version of the protocol-native OpenAI request/response contract.
///
/// This protocol is carried by dedicated transport operation codes. It is not
/// appended to [`InferenceRequest`], whose sequence-serialized bincode layout
/// must remain readable by older clients and servers.
pub const OPENAI_WIRE_PROTOCOL_VERSION: u16 = 1;

/// Private managed-backend endpoint selected by Kapsl.
///
/// An enum deliberately prevents a caller from smuggling an arbitrary host or
/// path through the protocol-native fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpenAiWireEndpoint {
    ChatCompletions,
    Completions,
}

impl OpenAiWireEndpoint {
    pub const fn path(self) -> &'static str {
        match self {
            Self::ChatCompletions => "/v1/chat/completions",
            Self::Completions => "/v1/completions",
        }
    }
}

/// Expected upstream representation. Streaming responses are relayed as raw
/// SSE bytes and are never assumed to align with network chunks or events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpenAiWireFormat {
    Json,
    ServerSentEvents,
}

/// Internal policy metadata for a protocol-native OpenAI operation.
///
/// This deliberately excludes authorization and sampling fields. Transport
/// credentials live in a transport-specific envelope and are consumed before
/// this engine-facing type crosses the scheduler boundary.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiWireMetadata {
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub priority: Option<u8>,
}

/// A validated OpenAI operation after public ingress policy has run.
///
/// The body is the one normalized serialization forwarded to the managed
/// backend. Client authorization is absent from this type and is never placed
/// in `body`; the engine chooses its own private endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiWireRequest {
    pub version: u16,
    pub endpoint: OpenAiWireEndpoint,
    pub format: OpenAiWireFormat,
    pub body: Vec<u8>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub metadata: Option<OpenAiWireMetadata>,
    #[serde(skip, default)]
    pub cancellation: Option<CancellationToken>,
}

impl OpenAiWireRequest {
    pub fn new(endpoint: OpenAiWireEndpoint, format: OpenAiWireFormat, body: Vec<u8>) -> Self {
        Self {
            version: OPENAI_WIRE_PROTOCOL_VERSION,
            endpoint,
            format,
            body,
            session_id: None,
            metadata: None,
            cancellation: None,
        }
    }

    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    pub fn with_metadata(mut self, metadata: OpenAiWireMetadata) -> Self {
        self.metadata = Some(metadata);
        self
    }

    pub fn validate(&self, maximum_body_bytes: usize) -> Result<(), EngineError> {
        if self.version != OPENAI_WIRE_PROTOCOL_VERSION {
            return Err(EngineError::invalid_input(format!(
                "unsupported OpenAI wire protocol version {}; expected {}",
                self.version, OPENAI_WIRE_PROTOCOL_VERSION
            )));
        }
        if self.body.is_empty() {
            return Err(EngineError::invalid_input(
                "OpenAI wire request body must not be empty",
            ));
        }
        if self.body.len() > maximum_body_bytes {
            return Err(EngineError::resource_exhausted(format!(
                "OpenAI wire request body is {} bytes; maximum is {} bytes",
                self.body.len(),
                maximum_body_bytes
            )));
        }
        if self
            .session_id
            .as_deref()
            .is_some_and(|session| session.trim().is_empty())
        {
            return Err(EngineError::invalid_input(
                "OpenAI wire session ID must not be empty when present",
            ));
        }
        Ok(())
    }
}

/// Response headers that may cross the private managed-backend boundary.
/// Hop-by-hop and security-sensitive headers have no representation here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpenAiWireHeaderName {
    ContentType,
    CacheControl,
    RequestId,
    RetryAfter,
    ProcessingMilliseconds,
}

impl OpenAiWireHeaderName {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContentType => "content-type",
            Self::CacheControl => "cache-control",
            Self::RequestId => "x-request-id",
            Self::RetryAfter => "retry-after",
            Self::ProcessingMilliseconds => "openai-processing-ms",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiWireHeader {
    pub name: OpenAiWireHeaderName,
    pub value: Vec<u8>,
}

impl OpenAiWireHeader {
    pub fn new(name: OpenAiWireHeaderName, value: impl Into<Vec<u8>>) -> Result<Self, EngineError> {
        let value = value.into();
        if value.iter().any(|byte| matches!(byte, b'\r' | b'\n')) {
            return Err(EngineError::invalid_input(format!(
                "OpenAI wire response header '{}' contains a line break",
                name.as_str()
            )));
        }
        Ok(Self { name, value })
    }
}

/// Status and allowlisted headers emitted before either a JSON body or an SSE
/// byte stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiWireResponseHead {
    pub version: u16,
    pub status: u16,
    pub headers: Vec<OpenAiWireHeader>,
}

impl OpenAiWireResponseHead {
    pub fn new(status: u16, headers: Vec<OpenAiWireHeader>) -> Result<Self, EngineError> {
        if !(100..=599).contains(&status) {
            return Err(EngineError::invalid_input(format!(
                "OpenAI wire response status {status} is outside the HTTP range"
            )));
        }
        Ok(Self {
            version: OPENAI_WIRE_PROTOCOL_VERSION,
            status,
            headers,
        })
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        if self.version != OPENAI_WIRE_PROTOCOL_VERSION {
            return Err(EngineError::invalid_input(format!(
                "unsupported OpenAI wire response version {}; expected {}",
                self.version, OPENAI_WIRE_PROTOCOL_VERSION
            )));
        }
        if !(100..=599).contains(&self.status) {
            return Err(EngineError::invalid_input(format!(
                "OpenAI wire response status {} is outside the HTTP range",
                self.status
            )));
        }
        for header in &self.headers {
            OpenAiWireHeader::new(header.name, header.value.clone())?;
        }
        Ok(())
    }
}

/// Complete protocol-native response used for non-streaming operations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiWireResponse {
    pub head: OpenAiWireResponseHead,
    pub body: Vec<u8>,
}

/// Raw response body chunks for a protocol-native streaming operation.
pub type OpenAiWireStream =
    Pin<Box<dyn Stream<Item = Result<Vec<u8>, EngineError>> + Send + 'static>>;

pub struct OpenAiWireStreamResponse {
    pub head: OpenAiWireResponseHead,
    pub body: OpenAiWireStream,
}
