//! OpenAI wire requests: the plaintext-remote policy that refuses them
//! before the payload is read, authentication of the envelope, and
//! cancellation when the client goes away.

// @explicit-imports@
use crate::ipc::access::Access;
use crate::ipc::protocol::{OP_OPENAI_WIRE, OP_OPENAI_WIRE_STREAM};
use crate::ipc::server::tests::{
    access_with_token, lookup_for, remote_peer, request_header, request_with_priority,
    IdleWireStreamScheduler, PriorityRecordingScheduler, WireRecordingScheduler,
};
use crate::ipc::server::{
    handle_connection, handle_connection_with_wire_policy, OpenAiWireTransportPolicy,
    SchedulerLookup,
};
use crate::transport::protocol::{
    asynchronous as wire, CodecError, DEFAULT_MAX_FRAME_PAYLOAD_BYTES,
};
use kapsl_engine_api::{
    OpenAiWireEndpoint, OpenAiWireFormat, OpenAiWireMetadata, OpenAiWireRequest, Priority,
    ReplicaScheduler,
};
use std::sync::{Arc, Mutex};
use tokio::io::{duplex, AsyncWriteExt};

#[tokio::test]
async fn plaintext_remote_policy_rejects_wire_before_payload_read_or_dispatch() {
    for (operation, payload_size, expected_kind) in [
        (OP_OPENAI_WIRE, 1024, std::io::ErrorKind::InvalidData),
        (
            OP_OPENAI_WIRE_STREAM,
            0,
            std::io::ErrorKind::PermissionDenied,
        ),
    ] {
        let lookup: SchedulerLookup =
            Arc::new(|_| panic!("remote plaintext wire request reached scheduler lookup"));
        let (mut client, server) = duplex(64);
        let task = tokio::spawn(handle_connection_with_wire_policy(
            server,
            access_with_token(lookup, "secret"),
            remote_peer(),
            None,
            OpenAiWireTransportPolicy::PlaintextRemote,
        ));

        client
            .write_all(&request_header(7, operation, payload_size))
            .await
            .expect("write fixed request header only");
        let error = tokio::time::timeout(std::time::Duration::from_millis(200), task)
            .await
            .expect("remote wire request must be rejected from its header")
            .expect("connection task")
            .expect_err("remote plaintext wire request must fail");
        assert_eq!(error.kind(), expected_kind);
    }
}

#[tokio::test]
async fn plaintext_remote_policy_preserves_authenticated_native_inference() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> =
        Arc::new(PriorityRecordingScheduler { seen: seen.clone() });
    let (mut client, server) = duplex(4096);
    let task = tokio::spawn(handle_connection_with_wire_policy(
        server,
        access_with_token(lookup_for(scheduler), "secret"),
        remote_peer(),
        None,
        OpenAiWireTransportPolicy::PlaintextRemote,
    ));
    let mut request = request_with_priority(1);
    request
        .metadata
        .as_mut()
        .expect("request metadata")
        .auth_token = Some("secret".to_string());

    let output = wire::infer_request_over_stream(&mut client, 7, &request)
        .await
        .expect("authenticated native inference remains available");
    assert_eq!(output.data, request.input.data);

    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
    assert_eq!(*seen.lock().unwrap(), vec![Priority::Throughput]);
}

#[tokio::test]
async fn openai_wire_envelope_authenticates_before_dispatching_clean_policy_request() {
    use crate::transport::protocol::OpenAiWireStreamFrame;

    let seen = Arc::new(Mutex::new(Vec::new()));
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> =
        Arc::new(WireRecordingScheduler { seen: seen.clone() });
    let (mut client, server) = duplex(16 * 1024);
    let task = tokio::spawn(handle_connection(
        server,
        access_with_token(lookup_for(scheduler), "secret"),
        None,
    ));

    let metadata = OpenAiWireMetadata {
        request_id: Some("request-42".to_string()),
        timeout_ms: Some(5000),
        priority: Some(0),
    };
    let unary = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        br#"{"model":"served","messages":[]}"#.to_vec(),
    )
    .with_session_id("session-42")
    .with_metadata(metadata.clone());
    let unauthenticated = wire::openai_wire_over_stream(&mut client, 7, &unary).await;
    assert!(matches!(
        unauthenticated,
        Err(CodecError::Remote(message)) if message == "Unauthorized"
    ));
    let response = wire::openai_wire_over_stream_authenticated(&mut client, 7, &unary, "secret")
        .await
        .expect("authenticated unary wire dispatch");
    assert_eq!(response.head.status, 201);
    assert_eq!(response.body, br#"{"ok":true}"#);

    let streaming = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        br#"{"model":"served","messages":[],"stream":true}"#.to_vec(),
    )
    .with_session_id("session-42")
    .with_metadata(OpenAiWireMetadata {
        priority: Some(1),
        ..metadata
    });
    wire::write_openai_wire_stream_request_authenticated(&mut client, 7, &streaming, "secret")
        .await
        .expect("write authenticated wire stream");
    assert!(matches!(
        wire::read_openai_wire_stream_frame(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap(),
        OpenAiWireStreamFrame::Head(head) if head.status == 200
    ));
    assert_eq!(
        wire::read_openai_wire_stream_frame(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap(),
        OpenAiWireStreamFrame::Chunk(b"data: {\"part\":".to_vec())
    );
    assert_eq!(
        wire::read_openai_wire_stream_frame(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap(),
        OpenAiWireStreamFrame::Chunk(b"1}\n\ndata: [DONE]\n\n".to_vec())
    );
    assert!(matches!(
        wire::read_openai_wire_stream_frame(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .unwrap(),
        OpenAiWireStreamFrame::End
    ));

    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].priority, Priority::LatencyCritical);
    assert_eq!(seen[0].metadata_priority, Some(0));
    assert_eq!(seen[0].session_id.as_deref(), Some("session-42"));
    assert_eq!(seen[0].body, unary.body);
    assert_eq!(seen[1].priority, Priority::Throughput);
    assert_eq!(seen[1].metadata_priority, Some(1));
    assert_eq!(seen[1].session_id.as_deref(), Some("session-42"));
    assert_eq!(seen[1].body, streaming.body);

    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
}

#[tokio::test]
async fn dropping_wire_stream_client_cancels_idle_server_request_and_exits_handler() {
    use crate::transport::protocol::OpenAiWireStreamFrame;

    let cancellation = Arc::new(Mutex::new(None));
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> = Arc::new(IdleWireStreamScheduler {
        cancellation: cancellation.clone(),
    });
    let (mut client, server) = duplex(4096);
    let task = tokio::spawn(handle_connection(
        server,
        Access::fixed(lookup_for(scheduler)),
        None,
    ));
    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        br#"{"model":"served","messages":[],"stream":true}"#.to_vec(),
    );

    wire::write_openai_wire_stream_request(&mut client, 7, &request)
        .await
        .expect("write wire stream request");
    assert!(matches!(
        wire::read_openai_wire_stream_frame(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
            .await
            .expect("read wire response head"),
        OpenAiWireStreamFrame::Head(head) if head.status == 200
    ));
    let server_cancellation = cancellation
        .lock()
        .unwrap()
        .clone()
        .expect("server installs a local cancellation token");
    assert!(!server_cancellation.is_cancelled());

    drop(client);
    tokio::time::timeout(std::time::Duration::from_millis(500), task)
        .await
        .expect("disconnect should wake an idle stream handler")
        .expect("server task")
        .expect("connection handler exits cleanly");
    assert!(server_cancellation.is_cancelled());
}
