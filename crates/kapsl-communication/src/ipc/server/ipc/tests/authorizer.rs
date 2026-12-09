//! The request authorizer: the caller each request is served as,
//! refusals before dispatch, hybrid requests without a credential, and
//! the peer address the TCP server asks with.

// @explicit-imports@
use crate::ipc::access::Peer;
use crate::ipc::protocol::{
    HybridRequest, HYBRID_SHM_PROTOCOL_VERSION, OP_HYBRID_INFER, OP_INFER_STREAM, STATUS_OK,
    STATUS_STREAM_CHUNK, STATUS_STREAM_END,
};
use crate::ipc::server::tests::{
    asked, caller_lookup, delegated_access, loopback_peer, read_response, refusal, remote_peer,
    request_with_credential, write_request, KeyAuthorizer, RecordingHybridMemory,
};
use crate::ipc::server::{
    handle_connection_with_wire_policy, HybridMemory, OpenAiWireTransportPolicy,
};
use crate::transport::connection_pool::PoolConfig;
use crate::transport::protocol::{
    asynchronous as wire, CodecError, DEFAULT_MAX_FRAME_PAYLOAD_BYTES,
};
use crate::transport::tcp::TcpClient;
use crate::transport::TransportError;
use kapsl_engine_api::{
    BinaryTensorPacket, OpenAiWireEndpoint, OpenAiWireFormat, OpenAiWireRequest, TensorDtype,
};
use std::sync::{Arc, Mutex};
use tokio::io::duplex;

#[tokio::test]
async fn authorizer_names_the_caller_each_request_is_served_as() {
    use crate::transport::protocol::OpenAiWireStreamFrame;

    let (authorizer, access, served) = delegated_access();
    let peer = loopback_peer();
    let (mut client, server) = duplex(16 * 1024);
    let task = tokio::spawn(handle_connection_with_wire_policy(
        server,
        access,
        peer,
        None,
        OpenAiWireTransportPolicy::Local,
    ));

    // Two callers share one connection and use the same session id.
    for key in ["key-a", "key-b"] {
        let request = request_with_credential(Some(key));
        let output = wire::infer_request_over_stream(&mut client, 7, &request)
            .await
            .expect("authorized tensor inference");
        assert_eq!(output.data, request.input.data);
    }

    write_request(
        &mut client,
        7,
        OP_INFER_STREAM,
        &request_with_credential(Some("key-a")),
    )
    .await;
    assert_eq!(
        read_response(&mut client).await.header.status,
        STATUS_STREAM_CHUNK
    );
    assert_eq!(
        read_response(&mut client).await.header.status,
        STATUS_STREAM_END
    );

    let unary = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        br#"{"model":"served","messages":[]}"#.to_vec(),
    )
    .with_session_id("chat");
    let response = wire::openai_wire_over_stream_authenticated(&mut client, 7, &unary, "key-b")
        .await
        .expect("authorized unary wire request");
    assert_eq!(response.head.status, 200);

    let streaming = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        br#"{"model":"served","messages":[],"stream":true}"#.to_vec(),
    )
    .with_session_id("chat");
    wire::write_openai_wire_stream_request_authenticated(&mut client, 7, &streaming, "key-a")
        .await
        .expect("write authorized wire stream");
    let mut frames = Vec::new();
    loop {
        let frame =
            wire::read_openai_wire_stream_frame(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
                .await
                .expect("wire stream frame");
        let end = frame == OpenAiWireStreamFrame::End;
        frames.push(frame);
        if end {
            break;
        }
    }
    assert_eq!(frames.len(), 3, "head, one chunk, end: {frames:?}");

    assert_eq!(
        *served.lock().unwrap(),
        vec![
            "a:infer:chat",
            "b:infer:chat",
            "a:stream:chat",
            "b:wire:chat",
            "a:wire-stream:chat",
        ]
    );
    // One decision per request, each with that request's own credential.
    assert_eq!(
        *authorizer.asked.lock().unwrap(),
        vec![
            asked(Some("key-a"), peer),
            asked(Some("key-b"), peer),
            asked(Some("key-a"), peer),
            asked(Some("key-b"), peer),
            asked(Some("key-a"), peer),
        ]
    );

    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
}

#[tokio::test]
async fn authorizer_refusals_stop_every_operation_before_dispatch() {
    let (authorizer, access, served) = delegated_access();
    let peer = remote_peer();
    let (mut client, server) = duplex(16 * 1024);
    let task = tokio::spawn(handle_connection_with_wire_policy(
        server,
        access,
        peer,
        None,
        OpenAiWireTransportPolicy::Local,
    ));

    for (credential, expected) in [
        (None, "Unauthorized"),
        (Some("key-unknown"), "Unauthorized"),
        (Some("key-suspended"), "Forbidden"),
    ] {
        let refused =
            wire::infer_request_over_stream(&mut client, 7, &request_with_credential(credential))
                .await;
        assert!(
            matches!(&refused, Err(CodecError::Remote(message)) if message == expected),
            "{credential:?}: {refused:?}"
        );
    }

    write_request(
        &mut client,
        7,
        OP_INFER_STREAM,
        &request_with_credential(None),
    )
    .await;
    assert_eq!(refusal(&read_response(&mut client).await), "Unauthorized");

    let unary = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::Json,
        br#"{"model":"served","messages":[]}"#.to_vec(),
    );
    let refused = wire::openai_wire_over_stream(&mut client, 7, &unary).await;
    assert!(
        matches!(&refused, Err(CodecError::Remote(message)) if message == "Unauthorized"),
        "{refused:?}"
    );
    let refused =
        wire::openai_wire_over_stream_authenticated(&mut client, 7, &unary, "key-suspended").await;
    assert!(
        matches!(&refused, Err(CodecError::Remote(message)) if message == "Forbidden"),
        "{refused:?}"
    );

    let streaming = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        br#"{"model":"served","messages":[],"stream":true}"#.to_vec(),
    );
    wire::write_openai_wire_stream_request(&mut client, 7, &streaming)
        .await
        .expect("write wire stream without a credential");
    let refused =
        wire::read_openai_wire_stream_frame(&mut client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES).await;
    assert!(
        matches!(&refused, Err(CodecError::Remote(message)) if message == "Unauthorized"),
        "{refused:?}"
    );

    // A hybrid frame has no credential field; from a remote peer this
    // authorizer refuses it, before the missing hybrid memory is reported.
    let hybrid = HybridRequest {
        metadata: crate::transport::RequestMetadata::new(46, 7, 1, false),
        shm_offset: 100,
        shm_size: 80,
        shm_lease: 55,
        protocol_version: HYBRID_SHM_PROTOCOL_VERSION,
    };
    wire::write_request_value(&mut client, 7, OP_HYBRID_INFER, &hybrid)
        .await
        .expect("write hybrid request");
    assert_eq!(refusal(&read_response(&mut client).await), "Unauthorized");

    assert!(
        served.lock().unwrap().is_empty(),
        "a refused request reached a scheduler"
    );

    // A refusal answers one request; the connection stays usable.
    let request = request_with_credential(Some("key-a"));
    wire::infer_request_over_stream(&mut client, 7, &request)
        .await
        .expect("authorized request after refusals");
    assert_eq!(*served.lock().unwrap(), vec!["a:infer:chat"]);
    assert_eq!(authorizer.asked.lock().unwrap().len(), 9);

    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
}

#[tokio::test]
async fn authorizer_sees_hybrid_requests_without_a_credential_before_memory_is_read() {
    let input = BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Float32,
        data: 2.0f32.to_ne_bytes().to_vec(),
    };
    let request = HybridRequest {
        metadata: crate::transport::RequestMetadata::new(47, 7, 1, false),
        shm_offset: 100,
        shm_size: 80,
        shm_lease: 55,
        protocol_version: HYBRID_SHM_PROTOCOL_VERSION,
    };

    for (peer, admitted) in [(Peer::Local, true), (remote_peer(), false)] {
        let (authorizer, access, served) = delegated_access();
        let memory = Arc::new(RecordingHybridMemory {
            input: input.clone(),
            reads: Mutex::new(Vec::new()),
            writes: Mutex::new(Vec::new()),
        });
        let hybrid_memory: Arc<dyn HybridMemory> = memory.clone();
        let (mut client, server) = duplex(4096);
        let task = tokio::spawn(handle_connection_with_wire_policy(
            server,
            access,
            peer,
            Some(hybrid_memory),
            OpenAiWireTransportPolicy::Local,
        ));

        wire::write_request_value(&mut client, 7, OP_HYBRID_INFER, &request)
            .await
            .expect("write hybrid request");
        let response = read_response(&mut client).await;
        if admitted {
            assert_eq!(response.header.status, STATUS_OK);
            assert_eq!(*memory.reads.lock().unwrap(), vec![(100, 80)]);
            assert_eq!(*served.lock().unwrap(), vec!["local:infer:-"]);
        } else {
            assert_eq!(refusal(&response), "Unauthorized");
            assert!(memory.reads.lock().unwrap().is_empty());
            assert!(served.lock().unwrap().is_empty());
        }
        assert_eq!(*authorizer.asked.lock().unwrap(), vec![asked(None, peer)]);

        drop(client);
        task.await
            .expect("server task")
            .expect("connection handler");
    }
}

#[tokio::test]
async fn tcp_server_asks_its_authorizer_with_the_peer_address_and_ignores_a_fixed_token() {
    let authorizer = Arc::new(KeyAuthorizer::default());
    let served = Arc::new(Mutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test TCP listener");
    let address = listener.local_addr().expect("listener address");
    let server = crate::ipc::TcpServer::new_with_authorizer(
        "127.0.0.1",
        address.port(),
        authorizer.clone(),
        caller_lookup(served.clone()),
    )
    .with_auth_token("fixed-token");
    let task = tokio::spawn(async move { server.serve(listener).await });

    let client = TcpClient::new(
        "127.0.0.1".to_string(),
        address.port(),
        PoolConfig::default(),
    );
    let request = request_with_credential(Some("key-b"));
    let output = client
        .infer_request(7, &request)
        .await
        .expect("inference with a key the authorizer knows");
    assert_eq!(output.data, request.input.data);
    let refused = client
        .infer_request(7, &request_with_credential(Some("fixed-token")))
        .await;
    assert!(
        matches!(&refused, Err(TransportError::ServerError(message)) if message == "Unauthorized"),
        "the fixed token is not a credential the authorizer knows"
    );

    drop(client);
    task.abort();
    let _ = task.await;
    assert_eq!(*served.lock().unwrap(), vec!["b:infer:chat"]);
    assert_eq!(
        *authorizer.asked.lock().unwrap(),
        vec![
            asked(Some("key-b"), loopback_peer()),
            asked(Some("fixed-token"), loopback_peer()),
        ]
    );
}
