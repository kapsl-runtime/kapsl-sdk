//! Canonical framing for Kapsl's stream transports.
//!
//! Unix sockets, named pipes, and TCP all use the deployed little-endian
//! framing defined here. Keeping byte I/O in this lower-level crate lets the
//! IPC server, Rust clients, and language bindings share one implementation.

use crate::transport::TransportError;
use bincode::Options;
use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, OpenAiWireRequest, OpenAiWireResponseHead,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::io;
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncWrite};

/// Default allocation ceiling for a single peer-supplied frame payload.
pub const DEFAULT_MAX_FRAME_PAYLOAD_BYTES: usize = 1024 * 1024 * 1024;
/// Exact ceiling for the complete versioned OpenAI wire request envelope.
///
/// This includes the preamble, serialized request metadata, body, and optional
/// transport credential so paired clients cannot accept a request that the
/// IPC server will reject before authentication.
pub const MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

pub const OP_INFER: u32 = 1;
pub const OP_INFER_STREAM: u32 = 2;
pub const OP_METRICS: u32 = 3;
pub const OP_HYBRID_INFER: u32 = 4;
pub const OP_OPENAI_WIRE: u32 = 5;
pub const OP_OPENAI_WIRE_STREAM: u32 = 6;

/// Version of the transport-only envelope carried by OpenAI wire request
/// operation payloads. This preamble is checked before bincode deserializes the
/// engine-facing request.
pub const OPENAI_WIRE_TRANSPORT_VERSION: u16 = 1;
/// Current tensor inference envelope. Unversioned payloads are not supported.
pub const NATIVE_INFERENCE_PROTOCOL_VERSION: u16 = 1;

pub const STATUS_OK: u32 = 0;
pub const STATUS_ERR: u32 = 1;
pub const STATUS_STREAM_CHUNK: u32 = 2;
pub const STATUS_STREAM_END: u32 = 3;
pub const STATUS_OPENAI_WIRE_HEAD: u32 = 4;
pub const STATUS_OPENAI_WIRE_CHUNK: u32 = 5;

const REQUEST_HEADER_BYTES: usize = 12;
const RESPONSE_HEADER_BYTES: usize = 8;
const NATIVE_INFERENCE_MAGIC: [u8; 4] = *b"KIRQ";
const NATIVE_INFERENCE_PREAMBLE_BYTES: usize = 6;
const OPENAI_WIRE_PREAMBLE_MAGIC: [u8; 4] = *b"KOWR";
const OPENAI_WIRE_PREAMBLE_BYTES: usize =
    OPENAI_WIRE_PREAMBLE_MAGIC.len() + std::mem::size_of::<u16>();

/// Fixed 12-byte request header. Headers are encoded explicitly, not with
/// bincode, so their wire representation cannot change with serde settings.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestHeader {
    pub model_id: u32,
    pub op_code: u32,
    pub payload_size: u32,
}

/// Fixed 8-byte response header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseHeader {
    pub status: u32,
    pub payload_size: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestFrame {
    pub header: RequestHeader,
    pub payload: Vec<u8>,
}

impl RequestFrame {
    pub fn deserialize<T: DeserializeOwned>(&self) -> Result<T, CodecError> {
        deserialize_value(&self.payload)
    }

    pub fn decode_inference_request(&self) -> Result<InferenceRequest, CodecError> {
        decode_inference_request(&self.payload)
    }

    pub fn decode_openai_wire_envelope(&self) -> Result<OpenAiWireTransportEnvelope, CodecError> {
        if !matches!(self.header.op_code, OP_OPENAI_WIRE | OP_OPENAI_WIRE_STREAM) {
            return Err(CodecError::Deserialize(format!(
                "unexpected OpenAI wire request operation {}",
                self.header.op_code
            )));
        }
        let envelope = decode_openai_wire_transport_envelope(&self.payload)?;
        envelope
            .request
            .validate(self.payload.len())
            .map_err(|error| CodecError::Deserialize(error.to_string()))?;
        Ok(envelope)
    }

    pub fn decode_openai_wire_request(&self) -> Result<OpenAiWireRequest, CodecError> {
        Ok(self.decode_openai_wire_envelope()?.request)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponseFrame {
    pub header: ResponseHeader,
    pub payload: Vec<u8>,
}

impl ResponseFrame {
    pub fn deserialize<T: DeserializeOwned>(&self) -> Result<T, CodecError> {
        deserialize_value(&self.payload)
    }

    pub fn remote_error(&self) -> CodecError {
        CodecError::Remote(String::from_utf8_lossy(&self.payload).into_owned())
    }

    pub fn ensure_status(&self, expected: u32) -> Result<(), CodecError> {
        if self.header.status == expected {
            Ok(())
        } else if self.header.status == STATUS_ERR {
            Err(self.remote_error())
        } else {
            Err(CodecError::UnexpectedStatus(self.header.status))
        }
    }
}

#[derive(Debug, Clone)]
pub enum StreamResponse {
    Chunk(BinaryTensorPacket),
    End,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenAiWireStreamFrame {
    Head(OpenAiWireResponseHead),
    Chunk(Vec<u8>),
    End,
}

/// Transport-only wrapper for authenticating a wire operation. Its bincode
/// representation follows the fixed OpenAI wire transport preamble; it is
/// never written directly as a frame payload. The server consumes `auth_token`
/// before dispatching `request`, whose engine-facing type cannot represent
/// credentials.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiWireTransportEnvelope {
    pub request: OpenAiWireRequest,
    #[serde(default)]
    pub auth_token: Option<String>,
}

impl OpenAiWireTransportEnvelope {
    pub fn unauthenticated(request: OpenAiWireRequest) -> Self {
        Self {
            request,
            auth_token: None,
        }
    }

    pub fn authenticated(request: OpenAiWireRequest, auth_token: impl Into<String>) -> Self {
        Self {
            request,
            auth_token: Some(auth_token.into()),
        }
    }
}

fn encode_openai_wire_transport_envelope(
    envelope: &OpenAiWireTransportEnvelope,
) -> Result<Vec<u8>, CodecError> {
    let encoded = serialize_value(envelope)?;
    let capacity = OPENAI_WIRE_PREAMBLE_BYTES
        .checked_add(encoded.len())
        .ok_or(CodecError::LengthOverflow {
            size: encoded.len(),
        })?;
    checked_payload_len(capacity, MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES)?;
    let mut payload = Vec::with_capacity(capacity);
    payload.extend_from_slice(&OPENAI_WIRE_PREAMBLE_MAGIC);
    payload.extend_from_slice(&OPENAI_WIRE_TRANSPORT_VERSION.to_le_bytes());
    payload.extend_from_slice(&encoded);
    Ok(payload)
}

fn decode_openai_wire_transport_envelope(
    payload: &[u8],
) -> Result<OpenAiWireTransportEnvelope, CodecError> {
    if payload.len() < OPENAI_WIRE_PREAMBLE_BYTES {
        return Err(CodecError::Deserialize(format!(
            "OpenAI wire transport payload is {} bytes; preamble requires {} bytes",
            payload.len(),
            OPENAI_WIRE_PREAMBLE_BYTES,
        )));
    }
    if payload[..OPENAI_WIRE_PREAMBLE_MAGIC.len()] != OPENAI_WIRE_PREAMBLE_MAGIC {
        return Err(CodecError::Deserialize(
            "OpenAI wire transport payload has an invalid preamble".to_string(),
        ));
    }
    let version_offset = OPENAI_WIRE_PREAMBLE_MAGIC.len();
    let version = u16::from_le_bytes(
        payload[version_offset..OPENAI_WIRE_PREAMBLE_BYTES]
            .try_into()
            .expect("fixed OpenAI wire version slice"),
    );
    if version != OPENAI_WIRE_TRANSPORT_VERSION {
        return Err(CodecError::Deserialize(format!(
            "unsupported OpenAI wire transport version {version}; expected {OPENAI_WIRE_TRANSPORT_VERSION}",
        )));
    }
    deserialize_value(&payload[OPENAI_WIRE_PREAMBLE_BYTES..])
}

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("serialization error: {0}")]
    Serialize(String),
    #[error("deserialization error: {0}")]
    Deserialize(String),
    #[error("frame payload is {size} bytes; maximum is {max} bytes")]
    PayloadTooLarge { size: usize, max: usize },
    #[error("frame payload length {size} does not fit in a u32")]
    LengthOverflow { size: usize },
    #[error("unexpected response status {0}")]
    UnexpectedStatus(u32),
    #[error("remote error: {0}")]
    Remote(String),
}

impl CodecError {
    pub fn is_io(&self) -> bool {
        matches!(self, Self::Io(_))
    }

    pub fn into_io_error(self) -> io::Error {
        match self {
            Self::Io(error) => error,
            other => io::Error::new(io::ErrorKind::InvalidData, other),
        }
    }

    pub fn into_transport_error(self) -> TransportError {
        match self {
            Self::Io(error) => TransportError::Io(error),
            Self::Serialize(message) | Self::Deserialize(message) => {
                TransportError::Serialization(message)
            }
            Self::Remote(message) => TransportError::ServerError(message),
            Self::PayloadTooLarge { .. }
            | Self::LengthOverflow { .. }
            | Self::UnexpectedStatus(_) => TransportError::InvalidRequest(self.to_string()),
        }
    }
}

impl From<CodecError> for TransportError {
    fn from(error: CodecError) -> Self {
        error.into_transport_error()
    }
}

pub fn serialize_value<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, CodecError> {
    bincode::serialize(value).map_err(|error| CodecError::Serialize(error.to_string()))
}

pub fn deserialize_value<T: DeserializeOwned>(payload: &[u8]) -> Result<T, CodecError> {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(DEFAULT_MAX_FRAME_PAYLOAD_BYTES as u64)
        .reject_trailing_bytes()
        .deserialize(payload)
        .map_err(|error| CodecError::Deserialize(error.to_string()))
}

pub fn encode_inference_request(request: &InferenceRequest) -> Result<Vec<u8>, CodecError> {
    serialize_request_value(OP_INFER, request)
}

/// Decode exactly the current request layout. Truncated metadata, older
/// layouts, and trailing data are rejected without dropping policy fields.
pub fn decode_inference_request(payload: &[u8]) -> Result<InferenceRequest, CodecError> {
    if payload.len() < NATIVE_INFERENCE_PREAMBLE_BYTES || payload[..4] != NATIVE_INFERENCE_MAGIC {
        return Err(CodecError::Deserialize(
            "native inference requires the versioned KIRQ envelope; upgrade client and server together".into(),
        ));
    }
    let version = u16::from_le_bytes([payload[4], payload[5]]);
    if version != NATIVE_INFERENCE_PROTOCOL_VERSION {
        return Err(CodecError::Deserialize(format!(
            "unsupported native inference version {version}; expected {NATIVE_INFERENCE_PROTOCOL_VERSION}",
        )));
    }
    deserialize_value(&payload[NATIVE_INFERENCE_PREAMBLE_BYTES..])
}

fn serialize_request_value<T: Serialize + ?Sized>(
    op_code: u32,
    value: &T,
) -> Result<Vec<u8>, CodecError> {
    let body = serialize_value(value)?;
    if !matches!(op_code, OP_INFER | OP_INFER_STREAM) {
        return Ok(body);
    }
    let mut payload = Vec::with_capacity(NATIVE_INFERENCE_PREAMBLE_BYTES + body.len());
    payload.extend_from_slice(&NATIVE_INFERENCE_MAGIC);
    payload.extend_from_slice(&NATIVE_INFERENCE_PROTOCOL_VERSION.to_le_bytes());
    payload.extend_from_slice(&body);
    Ok(payload)
}

fn checked_payload_len(size: usize, max: usize) -> Result<u32, CodecError> {
    if size > max {
        return Err(CodecError::PayloadTooLarge { size, max });
    }
    u32::try_from(size).map_err(|_| CodecError::LengthOverflow { size })
}

fn validate_incoming_len(size: u32, max: usize) -> Result<usize, CodecError> {
    let size = size as usize;
    if size > max {
        Err(CodecError::PayloadTooLarge { size, max })
    } else {
        Ok(size)
    }
}

fn encode_request_header(header: RequestHeader) -> [u8; REQUEST_HEADER_BYTES] {
    let mut bytes = [0; REQUEST_HEADER_BYTES];
    bytes[0..4].copy_from_slice(&header.model_id.to_le_bytes());
    bytes[4..8].copy_from_slice(&header.op_code.to_le_bytes());
    bytes[8..12].copy_from_slice(&header.payload_size.to_le_bytes());
    bytes
}

fn decode_request_header(bytes: [u8; REQUEST_HEADER_BYTES]) -> RequestHeader {
    RequestHeader {
        model_id: u32::from_le_bytes(bytes[0..4].try_into().expect("fixed slice")),
        op_code: u32::from_le_bytes(bytes[4..8].try_into().expect("fixed slice")),
        payload_size: u32::from_le_bytes(bytes[8..12].try_into().expect("fixed slice")),
    }
}

fn encode_response_header(header: ResponseHeader) -> [u8; RESPONSE_HEADER_BYTES] {
    let mut bytes = [0; RESPONSE_HEADER_BYTES];
    bytes[0..4].copy_from_slice(&header.status.to_le_bytes());
    bytes[4..8].copy_from_slice(&header.payload_size.to_le_bytes());
    bytes
}

fn decode_response_header(bytes: [u8; RESPONSE_HEADER_BYTES]) -> ResponseHeader {
    ResponseHeader {
        status: u32::from_le_bytes(bytes[0..4].try_into().expect("fixed slice")),
        payload_size: u32::from_le_bytes(bytes[4..8].try_into().expect("fixed slice")),
    }
}

pub mod blocking;

pub mod asynchronous;

/// Send a tensor-only request using the current native request protocol.
pub async fn infer_over_stream<S>(
    conn: &mut S,
    model_id: u32,
    input: BinaryTensorPacket,
) -> Result<BinaryTensorPacket, TransportError>
where
    S: AsyncRead + AsyncWrite + Unpin + ?Sized,
{
    let request = InferenceRequest::new(input);
    asynchronous::infer_request_over_stream(conn, model_id, &request)
        .await
        .map_err(TransportError::from)
}

#[cfg(test)]
mod tests;
