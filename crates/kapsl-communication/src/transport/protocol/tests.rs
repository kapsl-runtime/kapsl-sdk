use crate::transport::protocol::{
    asynchronous, blocking, decode_inference_request, encode_inference_request,
    encode_request_header, infer_over_stream, serialize_value, CodecError, OpenAiWireStreamFrame,
    RequestFrame, RequestHeader, StreamResponse, DEFAULT_MAX_FRAME_PAYLOAD_BYTES,
    MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES, NATIVE_INFERENCE_PROTOCOL_VERSION,
    OPENAI_WIRE_PREAMBLE_MAGIC, OPENAI_WIRE_TRANSPORT_VERSION, OP_INFER, OP_OPENAI_WIRE,
    OP_OPENAI_WIRE_STREAM, STATUS_ERR, STATUS_OK, STATUS_OPENAI_WIRE_CHUNK,
    STATUS_OPENAI_WIRE_HEAD, STATUS_STREAM_CHUNK, STATUS_STREAM_END,
};
use crate::transport::TransportError;
use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, OpenAiWireFormat, OpenAiWireRequest,
    OpenAiWireResponseHead,
};
use tokio::io::AsyncWriteExt;

// @explicit-imports@
use kapsl_engine_api::{OpenAiWireEndpoint, OpenAiWireHeader, OpenAiWireHeaderName, TensorDtype};
use std::io::Cursor;
use tokio::io::{duplex, AsyncReadExt};

// Full request frame for an unauthenticated v1 chat/SSE request with body
// `{}` and model ID 0x01020304. This freezes both the explicit transport
// preamble and the v1 bincode envelope that follows it.
const OPENAI_WIRE_V1_STREAM_FRAME: &[u8] = &[
    0x04, 0x03, 0x02, 0x01, // model ID, little endian
    0x06, 0x00, 0x00, 0x00, // OP_OPENAI_WIRE_STREAM
    0x1d, 0x00, 0x00, 0x00, // 29-byte payload
    b'K', b'O', b'W', b'R', // transport payload magic
    0x01, 0x00, // outer transport version, little endian
    0x01, 0x00, // engine-facing request version
    0x00, 0x00, 0x00, 0x00, // ChatCompletions
    0x01, 0x00, 0x00, 0x00, // ServerSentEvents
    0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // body length
    b'{', b'}', 0x00, // body, no session ID
    0x00, // no policy metadata
    0x00, // no transport auth token
];

fn packet() -> BinaryTensorPacket {
    BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Float32,
        data: 1.5f32.to_le_bytes().to_vec(),
    }
}

#[test]
fn request_header_is_exact_little_endian_wire_format() {
    let mut wire = Vec::new();
    blocking::write_request_bytes(&mut wire, 0x0102_0304, OP_INFER, &[7, 8]).unwrap();
    assert_eq!(&wire[..12], &[4, 3, 2, 1, 1, 0, 0, 0, 2, 0, 0, 0]);

    let frame =
        blocking::read_request_frame(&mut Cursor::new(wire), DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .unwrap();
    assert_eq!(frame.header.model_id, 0x0102_0304);
    assert_eq!(frame.payload, vec![7, 8]);
}

#[test]
fn response_header_is_exact_little_endian_wire_format() {
    let mut wire = Vec::new();
    blocking::write_response_bytes(&mut wire, STATUS_STREAM_CHUNK, &[7, 8]).unwrap();
    assert_eq!(&wire[..8], &[2, 0, 0, 0, 2, 0, 0, 0]);

    let frame =
        blocking::read_response_frame(&mut Cursor::new(wire), DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .unwrap();
    assert_eq!(frame.header.status, STATUS_STREAM_CHUNK);
    assert_eq!(frame.payload, vec![7, 8]);
}

#[test]
fn blocking_openai_wire_v1_request_matches_frozen_frame() {
    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        b"{}".to_vec(),
    );
    let mut encoded = Vec::new();

    blocking::write_openai_wire_stream_request(&mut encoded, 0x0102_0304, &request).unwrap();

    assert_eq!(encoded, OPENAI_WIRE_V1_STREAM_FRAME);
    let frame = blocking::read_request_frame(
        &mut Cursor::new(OPENAI_WIRE_V1_STREAM_FRAME),
        DEFAULT_MAX_FRAME_PAYLOAD_BYTES,
    )
    .unwrap();
    assert_eq!(frame.decode_openai_wire_request().unwrap().body, b"{}");
}

#[tokio::test]
async fn asynchronous_openai_wire_v1_request_matches_frozen_frame() {
    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        b"{}".to_vec(),
    );
    let (mut writer, mut reader) = duplex(128);

    asynchronous::write_openai_wire_stream_request(&mut writer, 0x0102_0304, &request)
        .await
        .unwrap();
    let mut encoded = vec![0; OPENAI_WIRE_V1_STREAM_FRAME.len()];
    reader.read_exact(&mut encoded).await.unwrap();

    assert_eq!(encoded, OPENAI_WIRE_V1_STREAM_FRAME);
}

#[test]
fn openai_wire_client_limits_the_complete_encoded_envelope() {
    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        vec![b'x'; MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES],
    );
    let mut encoded = Vec::new();

    let error = blocking::write_openai_wire_stream_request(&mut encoded, 7, &request)
        .expect_err("the request body leaves no room for its versioned envelope");

    assert!(matches!(
        error,
        CodecError::PayloadTooLarge { size, max }
            if size > max && max == MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES
    ));
    assert!(encoded.is_empty());
}

#[test]
fn unknown_openai_wire_outer_version_is_rejected_before_bincode() {
    let mut payload = OPENAI_WIRE_PREAMBLE_MAGIC.to_vec();
    payload.extend_from_slice(&(OPENAI_WIRE_TRANSPORT_VERSION + 1).to_le_bytes());
    // Deliberately omit a bincode envelope. The stable version error proves
    // the outer preamble is inspected before deserialization is attempted.
    let frame = RequestFrame {
        header: RequestHeader {
            model_id: 7,
            op_code: OP_OPENAI_WIRE,
            payload_size: payload.len() as u32,
        },
        payload,
    };

    let error = frame.decode_openai_wire_envelope().unwrap_err();
    assert!(matches!(
        error,
        CodecError::Deserialize(message)
            if message == "unsupported OpenAI wire transport version 2; expected 1"
    ));
}

#[test]
fn old_request_prefix_is_rejected_instead_of_losing_metadata() {
    let payload = serialize_value(&(
        packet(),
        Vec::<kapsl_engine_api::NamedTensor>::new(),
        Some("old-session"),
    ))
    .unwrap();
    assert!(decode_inference_request(&payload).is_err());
}

#[test]
fn current_request_requires_complete_metadata_and_no_trailing_data() {
    let request =
        InferenceRequest::new(packet()).with_metadata(kapsl_engine_api::RequestMetadata {
            auth_token: Some("test-token".into()),
            priority: Some(1),
            min_new_tokens: Some(3),
            ..Default::default()
        });
    let mut payload = encode_inference_request(&request).unwrap();
    let metadata = decode_inference_request(&payload)
        .unwrap()
        .metadata
        .unwrap();
    assert_eq!(metadata.auth_token.as_deref(), Some("test-token"));
    assert_eq!(metadata.priority, Some(1));
    assert_eq!(metadata.min_new_tokens, Some(3));
    assert!(decode_inference_request(&payload[..payload.len() - 1]).is_err());
    payload.push(0);
    assert!(decode_inference_request(&payload).is_err());
}

#[test]
fn native_envelope_rejects_unversioned_current_layout_and_unknown_versions() {
    let request = InferenceRequest::new(packet());
    assert!(decode_inference_request(&serialize_value(&request).unwrap()).is_err());
    let mut payload = encode_inference_request(&request).unwrap();
    assert_eq!(&payload[..6], b"KIRQ\x01\x00");
    assert_eq!(
        decode_inference_request(&payload).unwrap().input.data,
        request.input.data
    );
    payload[4..6].copy_from_slice(&(NATIVE_INFERENCE_PROTOCOL_VERSION + 1).to_le_bytes());
    assert!(
        matches!(decode_inference_request(&payload), Err(CodecError::Deserialize(message))
            if message.contains("unsupported native inference version"))
    );
}

#[test]
fn oversized_incoming_payload_is_rejected_before_allocation() {
    let mut wire = Vec::new();
    wire.extend_from_slice(&7u32.to_le_bytes());
    wire.extend_from_slice(&OP_INFER.to_le_bytes());
    wire.extend_from_slice(&11u32.to_le_bytes());

    let error = blocking::read_request_frame(&mut Cursor::new(wire), 10).unwrap_err();
    assert!(matches!(
        error,
        CodecError::PayloadTooLarge { size: 11, max: 10 }
    ));
}

#[tokio::test]
async fn operation_limit_rejects_wire_payload_before_reading_or_allocating_it() {
    let (mut peer, mut server) = duplex(64);
    peer.write_all(&encode_request_header(RequestHeader {
        model_id: 1,
        op_code: OP_OPENAI_WIRE,
        payload_size: 17,
    }))
    .await
    .unwrap();

    let error = tokio::time::timeout(
        std::time::Duration::from_millis(100),
        asynchronous::read_request_frame_or_eof_with_operation_limits(
            &mut server,
            DEFAULT_MAX_FRAME_PAYLOAD_BYTES,
            &[(OP_OPENAI_WIRE, 16)],
        ),
    )
    .await
    .expect("restricted frame must fail from its header without waiting for payload bytes")
    .unwrap_err();
    assert!(matches!(
        error,
        CodecError::PayloadTooLarge { size: 17, max: 16 }
    ));
}

#[tokio::test]
async fn unary_helper_matches_deployed_frame_and_drains_remote_errors() {
    let (mut client, mut server) = duplex(4096);
    let server_task = tokio::spawn(async move {
        let first = asynchronous::read_request_frame(&mut server, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap();
        assert_eq!(first.header.model_id, 9);
        assert_eq!(first.header.op_code, OP_INFER);
        assert_eq!(
            first.decode_inference_request().unwrap().input.data,
            packet().data
        );
        asynchronous::write_response_bytes(&mut server, STATUS_ERR, b"try again")
            .await
            .unwrap();

        let second = asynchronous::read_request_frame(&mut server, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap();
        assert_eq!(second.header.model_id, 9);
        asynchronous::write_response_value(&mut server, STATUS_OK, &packet())
            .await
            .unwrap();
    });

    let error = infer_over_stream(&mut client, 9, packet())
        .await
        .unwrap_err();
    assert!(matches!(error, TransportError::ServerError(message) if message == "try again"));
    let output = infer_over_stream(&mut client, 9, packet()).await.unwrap();
    assert_eq!(output.data, packet().data);
    server_task.await.unwrap();
}

#[tokio::test]
async fn stream_reader_handles_chunk_and_end() {
    let (mut client, mut server) = duplex(4096);
    let server_task = tokio::spawn(async move {
        asynchronous::write_response_value(&mut server, STATUS_STREAM_CHUNK, &packet())
            .await
            .unwrap();
        asynchronous::write_response_bytes(&mut server, STATUS_STREAM_END, &[])
            .await
            .unwrap();
    });

    match asynchronous::read_stream_packet(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
        .await
        .unwrap()
    {
        StreamResponse::Chunk(value) => assert_eq!(value.data, packet().data),
        StreamResponse::End => panic!("expected chunk"),
    }
    assert!(matches!(
        asynchronous::read_stream_packet(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap(),
        StreamResponse::End
    ));
    server_task.await.unwrap();
}

#[tokio::test]
async fn openai_wire_stream_uses_distinct_operation_and_raw_byte_frames() {
    let (mut client, mut server) = duplex(4096);
    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        br#"{"model":"served","stream":true}"#.to_vec(),
    );
    let server_task = tokio::spawn(async move {
        let frame = asynchronous::read_request_frame(&mut server, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap();
        assert_eq!(frame.header.model_id, 17);
        assert_eq!(frame.header.op_code, OP_OPENAI_WIRE_STREAM);
        let decoded = frame.decode_openai_wire_request().unwrap();
        assert_eq!(decoded.body, br#"{"model":"served","stream":true}"#);

        let head = OpenAiWireResponseHead::new(
            200,
            vec![OpenAiWireHeader::new(
                OpenAiWireHeaderName::ContentType,
                b"text/event-stream".to_vec(),
            )
            .unwrap()],
        )
        .unwrap();
        asynchronous::write_response_value(&mut server, STATUS_OPENAI_WIRE_HEAD, &head)
            .await
            .unwrap();
        asynchronous::write_response_bytes(
            &mut server,
            STATUS_OPENAI_WIRE_CHUNK,
            b"data: {\"delta\":\"a\"}\n\n\0raw",
        )
        .await
        .unwrap();
        asynchronous::write_response_bytes(&mut server, STATUS_STREAM_END, &[])
            .await
            .unwrap();
    });

    asynchronous::write_openai_wire_stream_request(&mut client, 17, &request)
        .await
        .unwrap();
    assert!(matches!(
        asynchronous::read_openai_wire_stream_frame(
            &mut client,
            DEFAULT_MAX_FRAME_PAYLOAD_BYTES
        )
        .await
        .unwrap(),
        OpenAiWireStreamFrame::Head(head) if head.status == 200
    ));
    assert!(matches!(
        asynchronous::read_openai_wire_stream_frame(
            &mut client,
            DEFAULT_MAX_FRAME_PAYLOAD_BYTES
        )
        .await
        .unwrap(),
        OpenAiWireStreamFrame::Chunk(bytes)
            if bytes == b"data: {\"delta\":\"a\"}\n\n\0raw"
    ));
    assert!(matches!(
        asynchronous::read_openai_wire_stream_frame(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap(),
        OpenAiWireStreamFrame::End
    ));
    server_task.await.unwrap();
}

#[tokio::test]
async fn clean_close_before_a_request_is_not_a_truncated_frame() {
    let (client, mut server) = duplex(64);
    drop(client);

    let frame =
        asynchronous::read_request_frame_or_eof(&mut server, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap();
    assert!(frame.is_none());
}
