use crate::transport::protocol::{
    checked_payload_len, decode_request_header, decode_response_header,
    encode_openai_wire_transport_envelope, encode_request_header, encode_response_header,
    serialize_request_value, serialize_value, validate_incoming_len, CodecError,
    OpenAiWireStreamFrame, OpenAiWireTransportEnvelope, RequestFrame, RequestHeader, ResponseFrame,
    ResponseHeader, StreamResponse, DEFAULT_MAX_FRAME_PAYLOAD_BYTES,
    MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES, OP_INFER, OP_OPENAI_WIRE, OP_OPENAI_WIRE_STREAM,
    REQUEST_HEADER_BYTES, RESPONSE_HEADER_BYTES, STATUS_ERR, STATUS_OK, STATUS_OPENAI_WIRE_CHUNK,
    STATUS_OPENAI_WIRE_HEAD, STATUS_STREAM_CHUNK, STATUS_STREAM_END,
};
use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, OpenAiWireFormat, OpenAiWireRequest, OpenAiWireResponse,
    OpenAiWireResponseHead,
};
use serde::de::DeserializeOwned;
use serde::Serialize;

// @explicit-imports@
use std::io::{Read, Write};

pub fn write_request_value<W, T>(
    writer: &mut W,
    model_id: u32,
    op_code: u32,
    value: &T,
) -> Result<(), CodecError>
where
    W: Write + ?Sized,
    T: Serialize + ?Sized,
{
    write_request_bytes(
        writer,
        model_id,
        op_code,
        &serialize_request_value(op_code, value)?,
    )
}

pub fn write_request_bytes<W: Write + ?Sized>(
    writer: &mut W,
    model_id: u32,
    op_code: u32,
    payload: &[u8],
) -> Result<(), CodecError> {
    let payload_size = checked_payload_len(payload.len(), DEFAULT_MAX_FRAME_PAYLOAD_BYTES)?;
    writer.write_all(&encode_request_header(RequestHeader {
        model_id,
        op_code,
        payload_size,
    }))?;
    writer.write_all(payload)?;
    writer.flush()?;
    Ok(())
}

fn write_openai_wire_envelope<W: Write + ?Sized>(
    writer: &mut W,
    model_id: u32,
    op_code: u32,
    envelope: &OpenAiWireTransportEnvelope,
) -> Result<(), CodecError> {
    let payload = encode_openai_wire_transport_envelope(envelope)?;
    write_request_bytes(writer, model_id, op_code, &payload)
}

pub fn read_request_frame<R: Read + ?Sized>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<RequestFrame, CodecError> {
    let mut header_bytes = [0; REQUEST_HEADER_BYTES];
    reader.read_exact(&mut header_bytes)?;
    let header = decode_request_header(header_bytes);
    let payload_size = validate_incoming_len(header.payload_size, max_payload_bytes)?;
    let mut payload = vec![0; payload_size];
    reader.read_exact(&mut payload)?;
    Ok(RequestFrame { header, payload })
}

pub fn write_response_value<W, T>(writer: &mut W, status: u32, value: &T) -> Result<(), CodecError>
where
    W: Write + ?Sized,
    T: Serialize + ?Sized,
{
    write_response_bytes(writer, status, &serialize_value(value)?)
}

pub fn write_response_bytes<W: Write + ?Sized>(
    writer: &mut W,
    status: u32,
    payload: &[u8],
) -> Result<(), CodecError> {
    let payload_size = checked_payload_len(payload.len(), DEFAULT_MAX_FRAME_PAYLOAD_BYTES)?;
    writer.write_all(&encode_response_header(ResponseHeader {
        status,
        payload_size,
    }))?;
    writer.write_all(payload)?;
    writer.flush()?;
    Ok(())
}

pub fn read_response_frame<R: Read + ?Sized>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<ResponseFrame, CodecError> {
    let mut header_bytes = [0; RESPONSE_HEADER_BYTES];
    reader.read_exact(&mut header_bytes)?;
    let header = decode_response_header(header_bytes);
    let payload_size = validate_incoming_len(header.payload_size, max_payload_bytes)?;
    let mut payload = vec![0; payload_size];
    reader.read_exact(&mut payload)?;
    Ok(ResponseFrame { header, payload })
}

pub fn read_response_value<R, T>(reader: &mut R, max_payload_bytes: usize) -> Result<T, CodecError>
where
    R: Read + ?Sized,
    T: DeserializeOwned,
{
    let frame = read_response_frame(reader, max_payload_bytes)?;
    frame.ensure_status(STATUS_OK)?;
    frame.deserialize()
}

pub fn infer_request_over_stream<S: Read + Write + ?Sized>(
    conn: &mut S,
    model_id: u32,
    request: &InferenceRequest,
) -> Result<BinaryTensorPacket, CodecError> {
    infer_request_over_stream_with_limit(conn, model_id, request, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
}

pub fn infer_request_over_stream_with_limit<S: Read + Write + ?Sized>(
    conn: &mut S,
    model_id: u32,
    request: &InferenceRequest,
    max_payload_bytes: usize,
) -> Result<BinaryTensorPacket, CodecError> {
    write_request_value(conn, model_id, OP_INFER, request)?;
    read_response_value(conn, max_payload_bytes)
}

pub fn openai_wire_over_stream<S: Read + Write + ?Sized>(
    conn: &mut S,
    model_id: u32,
    request: &OpenAiWireRequest,
) -> Result<OpenAiWireResponse, CodecError> {
    openai_wire_over_stream_with_auth(conn, model_id, request, None)
}

pub fn openai_wire_over_stream_authenticated<S: Read + Write + ?Sized>(
    conn: &mut S,
    model_id: u32,
    request: &OpenAiWireRequest,
    auth_token: &str,
) -> Result<OpenAiWireResponse, CodecError> {
    openai_wire_over_stream_with_auth(conn, model_id, request, Some(auth_token))
}

fn openai_wire_over_stream_with_auth<S: Read + Write + ?Sized>(
    conn: &mut S,
    model_id: u32,
    request: &OpenAiWireRequest,
    auth_token: Option<&str>,
) -> Result<OpenAiWireResponse, CodecError> {
    if request.format != OpenAiWireFormat::Json {
        return Err(CodecError::Serialize(
            "non-streaming OpenAI wire operation requires JSON format".to_string(),
        ));
    }
    request
        .validate(MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES)
        .map_err(|error| CodecError::Serialize(error.to_string()))?;
    let envelope = OpenAiWireTransportEnvelope {
        request: request.clone(),
        auth_token: auth_token.map(str::to_string),
    };
    write_openai_wire_envelope(conn, model_id, OP_OPENAI_WIRE, &envelope)?;
    let response: OpenAiWireResponse = read_response_value(conn, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)?;
    response
        .head
        .validate()
        .map_err(|error| CodecError::Deserialize(error.to_string()))?;
    Ok(response)
}

pub fn write_openai_wire_stream_request<W: Write + ?Sized>(
    writer: &mut W,
    model_id: u32,
    request: &OpenAiWireRequest,
) -> Result<(), CodecError> {
    write_openai_wire_stream_request_with_auth(writer, model_id, request, None)
}

pub fn write_openai_wire_stream_request_authenticated<W: Write + ?Sized>(
    writer: &mut W,
    model_id: u32,
    request: &OpenAiWireRequest,
    auth_token: &str,
) -> Result<(), CodecError> {
    write_openai_wire_stream_request_with_auth(writer, model_id, request, Some(auth_token))
}

fn write_openai_wire_stream_request_with_auth<W: Write + ?Sized>(
    writer: &mut W,
    model_id: u32,
    request: &OpenAiWireRequest,
    auth_token: Option<&str>,
) -> Result<(), CodecError> {
    if request.format != OpenAiWireFormat::ServerSentEvents {
        return Err(CodecError::Serialize(
            "streaming OpenAI wire operation requires SSE format".to_string(),
        ));
    }
    request
        .validate(MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES)
        .map_err(|error| CodecError::Serialize(error.to_string()))?;
    let envelope = OpenAiWireTransportEnvelope {
        request: request.clone(),
        auth_token: auth_token.map(str::to_string),
    };
    write_openai_wire_envelope(writer, model_id, OP_OPENAI_WIRE_STREAM, &envelope)
}

pub fn read_openai_wire_stream_frame<R: Read + ?Sized>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<OpenAiWireStreamFrame, CodecError> {
    let frame = read_response_frame(reader, max_payload_bytes)?;
    match frame.header.status {
        STATUS_OPENAI_WIRE_HEAD => {
            let head: OpenAiWireResponseHead = frame.deserialize()?;
            head.validate()
                .map_err(|error| CodecError::Deserialize(error.to_string()))?;
            Ok(OpenAiWireStreamFrame::Head(head))
        }
        STATUS_OPENAI_WIRE_CHUNK => Ok(OpenAiWireStreamFrame::Chunk(frame.payload)),
        STATUS_STREAM_END => Ok(OpenAiWireStreamFrame::End),
        STATUS_ERR => Err(frame.remote_error()),
        status => Err(CodecError::UnexpectedStatus(status)),
    }
}

pub fn read_stream_packet<R: Read + ?Sized>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<StreamResponse, CodecError> {
    let frame = read_response_frame(reader, max_payload_bytes)?;
    match frame.header.status {
        STATUS_STREAM_CHUNK => Ok(StreamResponse::Chunk(frame.deserialize()?)),
        STATUS_STREAM_END => Ok(StreamResponse::End),
        STATUS_ERR => Err(frame.remote_error()),
        status => Err(CodecError::UnexpectedStatus(status)),
    }
}
