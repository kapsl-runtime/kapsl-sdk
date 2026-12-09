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
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

// @explicit-imports@

pub async fn write_request_value<W, T>(
    writer: &mut W,
    model_id: u32,
    op_code: u32,
    value: &T,
) -> Result<(), CodecError>
where
    W: AsyncWrite + Unpin + ?Sized,
    T: Serialize + ?Sized,
{
    write_request_bytes(
        writer,
        model_id,
        op_code,
        &serialize_request_value(op_code, value)?,
    )
    .await
}

pub async fn write_request_bytes<W: AsyncWrite + Unpin + ?Sized>(
    writer: &mut W,
    model_id: u32,
    op_code: u32,
    payload: &[u8],
) -> Result<(), CodecError> {
    let payload_size = checked_payload_len(payload.len(), DEFAULT_MAX_FRAME_PAYLOAD_BYTES)?;
    writer
        .write_all(&encode_request_header(RequestHeader {
            model_id,
            op_code,
            payload_size,
        }))
        .await?;
    writer.write_all(payload).await?;
    writer.flush().await?;
    Ok(())
}

async fn write_openai_wire_envelope<W: AsyncWrite + Unpin + ?Sized>(
    writer: &mut W,
    model_id: u32,
    op_code: u32,
    envelope: &OpenAiWireTransportEnvelope,
) -> Result<(), CodecError> {
    let payload = encode_openai_wire_transport_envelope(envelope)?;
    write_request_bytes(writer, model_id, op_code, &payload).await
}

pub async fn read_request_frame<R: AsyncRead + Unpin + ?Sized>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<RequestFrame, CodecError> {
    let mut header_bytes = [0; REQUEST_HEADER_BYTES];
    reader.read_exact(&mut header_bytes).await?;
    let header = decode_request_header(header_bytes);
    let payload_size = validate_incoming_len(header.payload_size, max_payload_bytes)?;
    let mut payload = vec![0; payload_size];
    reader.read_exact(&mut payload).await?;
    Ok(RequestFrame { header, payload })
}

/// Like `read_request_frame`, but distinguishes a clean close before the
/// next frame from a truncated header.
pub async fn read_request_frame_or_eof<R: AsyncRead + Unpin + ?Sized>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<Option<RequestFrame>, CodecError> {
    read_request_frame_or_eof_with_operation_limits(reader, max_payload_bytes, &[]).await
}

/// Read a request while applying tighter pre-allocation ceilings to
/// selected operation codes. The fixed header is decoded first, so a
/// restricted operation is rejected before reserving or reading its
/// peer-controlled payload.
pub async fn read_request_frame_or_eof_with_operation_limits<R: AsyncRead + Unpin + ?Sized>(
    reader: &mut R,
    default_max_payload_bytes: usize,
    operation_limits: &[(u32, usize)],
) -> Result<Option<RequestFrame>, CodecError> {
    let mut header_bytes = [0; REQUEST_HEADER_BYTES];
    match reader.read(&mut header_bytes[..1]).await? {
        0 => return Ok(None),
        1 => {}
        _ => unreachable!("one-byte read"),
    }
    reader.read_exact(&mut header_bytes[1..]).await?;
    let header = decode_request_header(header_bytes);
    let max_payload_bytes = operation_limits
        .iter()
        .find_map(|(operation, limit)| (*operation == header.op_code).then_some(*limit))
        .unwrap_or(default_max_payload_bytes)
        .min(default_max_payload_bytes);
    let payload_size = validate_incoming_len(header.payload_size, max_payload_bytes)?;
    let mut payload = vec![0; payload_size];
    reader.read_exact(&mut payload).await?;
    Ok(Some(RequestFrame { header, payload }))
}

pub async fn write_response_value<W, T>(
    writer: &mut W,
    status: u32,
    value: &T,
) -> Result<(), CodecError>
where
    W: AsyncWrite + Unpin + ?Sized,
    T: Serialize + ?Sized,
{
    write_response_bytes(writer, status, &serialize_value(value)?).await
}

pub async fn write_response_bytes<W: AsyncWrite + Unpin + ?Sized>(
    writer: &mut W,
    status: u32,
    payload: &[u8],
) -> Result<(), CodecError> {
    let payload_size = checked_payload_len(payload.len(), DEFAULT_MAX_FRAME_PAYLOAD_BYTES)?;
    writer
        .write_all(&encode_response_header(ResponseHeader {
            status,
            payload_size,
        }))
        .await?;
    writer.write_all(payload).await?;
    writer.flush().await?;
    Ok(())
}

pub async fn read_response_frame<R: AsyncRead + Unpin + ?Sized>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<ResponseFrame, CodecError> {
    let mut header_bytes = [0; RESPONSE_HEADER_BYTES];
    reader.read_exact(&mut header_bytes).await?;
    let header = decode_response_header(header_bytes);
    let payload_size = validate_incoming_len(header.payload_size, max_payload_bytes)?;
    let mut payload = vec![0; payload_size];
    reader.read_exact(&mut payload).await?;
    Ok(ResponseFrame { header, payload })
}

pub async fn read_response_value<R, T>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<T, CodecError>
where
    R: AsyncRead + Unpin + ?Sized,
    T: DeserializeOwned,
{
    let frame = read_response_frame(reader, max_payload_bytes).await?;
    frame.ensure_status(STATUS_OK)?;
    frame.deserialize()
}

pub async fn infer_request_over_stream<S: AsyncRead + AsyncWrite + Unpin + ?Sized>(
    conn: &mut S,
    model_id: u32,
    request: &InferenceRequest,
) -> Result<BinaryTensorPacket, CodecError> {
    infer_request_over_stream_with_limit(conn, model_id, request, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
        .await
}

pub async fn infer_request_over_stream_with_limit<S: AsyncRead + AsyncWrite + Unpin + ?Sized>(
    conn: &mut S,
    model_id: u32,
    request: &InferenceRequest,
    max_payload_bytes: usize,
) -> Result<BinaryTensorPacket, CodecError> {
    write_request_value(conn, model_id, OP_INFER, request).await?;
    read_response_value(conn, max_payload_bytes).await
}

pub async fn openai_wire_over_stream<S: AsyncRead + AsyncWrite + Unpin + ?Sized>(
    conn: &mut S,
    model_id: u32,
    request: &OpenAiWireRequest,
) -> Result<OpenAiWireResponse, CodecError> {
    openai_wire_over_stream_with_auth(conn, model_id, request, None).await
}

pub async fn openai_wire_over_stream_authenticated<S: AsyncRead + AsyncWrite + Unpin + ?Sized>(
    conn: &mut S,
    model_id: u32,
    request: &OpenAiWireRequest,
    auth_token: &str,
) -> Result<OpenAiWireResponse, CodecError> {
    openai_wire_over_stream_with_auth(conn, model_id, request, Some(auth_token)).await
}

async fn openai_wire_over_stream_with_auth<S: AsyncRead + AsyncWrite + Unpin + ?Sized>(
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
    write_openai_wire_envelope(conn, model_id, OP_OPENAI_WIRE, &envelope).await?;
    let response: OpenAiWireResponse =
        read_response_value(conn, DEFAULT_MAX_FRAME_PAYLOAD_BYTES).await?;
    response
        .head
        .validate()
        .map_err(|error| CodecError::Deserialize(error.to_string()))?;
    Ok(response)
}

pub async fn write_openai_wire_stream_request<W: AsyncWrite + Unpin + ?Sized>(
    writer: &mut W,
    model_id: u32,
    request: &OpenAiWireRequest,
) -> Result<(), CodecError> {
    write_openai_wire_stream_request_with_auth(writer, model_id, request, None).await
}

pub async fn write_openai_wire_stream_request_authenticated<W: AsyncWrite + Unpin + ?Sized>(
    writer: &mut W,
    model_id: u32,
    request: &OpenAiWireRequest,
    auth_token: &str,
) -> Result<(), CodecError> {
    write_openai_wire_stream_request_with_auth(writer, model_id, request, Some(auth_token)).await
}

async fn write_openai_wire_stream_request_with_auth<W: AsyncWrite + Unpin + ?Sized>(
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
    write_openai_wire_envelope(writer, model_id, OP_OPENAI_WIRE_STREAM, &envelope).await
}

pub async fn read_openai_wire_stream_frame<R: AsyncRead + Unpin + ?Sized>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<OpenAiWireStreamFrame, CodecError> {
    let frame = read_response_frame(reader, max_payload_bytes).await?;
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

pub async fn read_stream_packet<R: AsyncRead + Unpin + ?Sized>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<StreamResponse, CodecError> {
    let frame = read_response_frame(reader, max_payload_bytes).await?;
    match frame.header.status {
        STATUS_STREAM_CHUNK => Ok(StreamResponse::Chunk(frame.deserialize()?)),
        STATUS_STREAM_END => Ok(StreamResponse::End),
        STATUS_ERR => Err(frame.remote_error()),
        status => Err(CodecError::UnexpectedStatus(status)),
    }
}
