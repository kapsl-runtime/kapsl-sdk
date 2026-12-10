//! Native tensor requests on one connection: codec round trips on a
//! reused connection, request priorities, error frames, and the
//! exported TCP client.

// @explicit-imports@
use crate::ipc::access::Access;
use crate::ipc::protocol::{
    OP_INFER, OP_INFER_STREAM, STATUS_ERR, STATUS_OK, STATUS_STREAM_CHUNK, STATUS_STREAM_END,
};
use crate::ipc::server::handle_connection;
use crate::ipc::server::tests::{
    access_with_token, lookup_for, read_response, request_with_priority, write_request,
    PriorityRecordingScheduler,
};
use crate::transport::connection_pool::PoolConfig;
use crate::transport::tcp::TcpClient;
use kapsl_engine_api::{BinaryTensorPacket, Priority, ReplicaScheduler};
use std::sync::{Arc, Mutex};
use tokio::io::duplex;

#[tokio::test]
async fn transport_client_codec_round_trips_on_reused_connection() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> =
        Arc::new(PriorityRecordingScheduler { seen: seen.clone() });
    let (mut client, server) = duplex(4096);
    let task = tokio::spawn(handle_connection(
        server,
        Access::fixed(lookup_for(scheduler)),
        None,
    ));
    let input = request_with_priority(1).input;

    for _ in 0..2 {
        let output = crate::transport::protocol::infer_over_stream(&mut client, 7, input.clone())
            .await
            .expect("inference round trip");
        assert_eq!(output.shape, input.shape);
        assert_eq!(output.dtype, input.dtype);
        assert_eq!(output.data, input.data);
    }

    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
    assert_eq!(
        *seen.lock().unwrap(),
        vec![Priority::Throughput, Priority::Throughput]
    );
}

#[tokio::test]
async fn unary_codec_interop_reuses_connection_and_preserves_priority() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> =
        Arc::new(PriorityRecordingScheduler { seen: seen.clone() });
    let (mut client, server) = duplex(4096);
    let task = tokio::spawn(handle_connection(
        server,
        Access::fixed(lookup_for(scheduler)),
        None,
    ));

    write_request(&mut client, 7, OP_INFER, &request_with_priority(0)).await;
    let response = read_response(&mut client).await;
    assert_eq!(response.header.status, STATUS_OK);
    response
        .deserialize::<BinaryTensorPacket>()
        .expect("response packet");

    write_request(&mut client, 7, OP_INFER, &request_with_priority(1)).await;
    let response = read_response(&mut client).await;
    assert_eq!(response.header.status, STATUS_OK);
    response
        .deserialize::<BinaryTensorPacket>()
        .expect("second response packet");

    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
    assert_eq!(
        *seen.lock().unwrap(),
        vec![Priority::LatencyCritical, Priority::Throughput]
    );
}

#[tokio::test]
async fn stream_uses_priority_stamped_by_delegating_scheduler() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> =
        Arc::new(PriorityRecordingScheduler { seen: seen.clone() });
    let (mut client, server) = duplex(4096);
    let task = tokio::spawn(handle_connection(
        server,
        Access::fixed(lookup_for(scheduler)),
        None,
    ));

    write_request(&mut client, 7, OP_INFER_STREAM, &request_with_priority(1)).await;
    let response = read_response(&mut client).await;
    assert_eq!(response.header.status, STATUS_STREAM_CHUNK);
    response
        .deserialize::<BinaryTensorPacket>()
        .expect("stream packet");
    let response = read_response(&mut client).await;
    assert_eq!(response.header.status, STATUS_STREAM_END);
    assert!(response.payload.is_empty());

    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
    assert_eq!(*seen.lock().unwrap(), vec![Priority::Throughput]);
}

#[tokio::test]
async fn error_frame_does_not_poison_reused_connection() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> =
        Arc::new(PriorityRecordingScheduler { seen: seen.clone() });
    let (mut client, server) = duplex(4096);
    let task = tokio::spawn(handle_connection(
        server,
        Access::fixed(lookup_for(scheduler)),
        None,
    ));

    write_request(&mut client, 999, OP_INFER, &request_with_priority(0)).await;
    let response = read_response(&mut client).await;
    assert_eq!(response.header.status, STATUS_ERR);
    assert_eq!(
        std::str::from_utf8(&response.payload).expect("UTF-8 error"),
        "Model 999 not found"
    );

    write_request(&mut client, 7, OP_INFER, &request_with_priority(1)).await;
    let response = read_response(&mut client).await;
    assert_eq!(response.header.status, STATUS_OK);
    response
        .deserialize::<BinaryTensorPacket>()
        .expect("response after error");

    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
    assert_eq!(*seen.lock().unwrap(), vec![Priority::Throughput]);
}

#[tokio::test]
async fn exported_tcp_client_interoperates_and_preserves_auth_metadata() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> =
        Arc::new(PriorityRecordingScheduler { seen: seen.clone() });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test TCP listener");
    let port = listener.local_addr().expect("listener address").port();
    let lookup = lookup_for(scheduler);
    let task = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept test client");
        handle_connection(stream, access_with_token(lookup, "secret"), None).await
    });

    let client = TcpClient::new("127.0.0.1".to_string(), port, PoolConfig::default());
    let mut request = request_with_priority(1);
    request
        .metadata
        .as_mut()
        .expect("request metadata")
        .auth_token = Some("secret".to_string());
    let output = client
        .infer_request(7, &request)
        .await
        .expect("authenticated TCP inference");
    assert_eq!(output.data, request.input.data);

    drop(client);
    task.abort();
    let _ = task.await;
    assert_eq!(*seen.lock().unwrap(), vec![Priority::Throughput]);
}
