use crate::ipc::access::{Access, Peer, PrincipalSchedulerLookup, RequestAuthorizer};
use crate::ipc::protocol::STATUS_ERR;
use crate::ipc::server::{HybridMemory, HybridTensorLocation, SchedulerLookup};
use crate::transport::protocol::{asynchronous as wire, DEFAULT_MAX_FRAME_PAYLOAD_BYTES};
use kapsl_engine_api::{
    BinaryTensorPacket, CancellationToken, InferenceRequest, OpenAiWireRequest, Priority,
    ReplicaScheduler,
};
use std::sync::Arc;

// @explicit-imports@
use crate::ipc::access::{AuthorizationError, Principal};
use crate::transport::protocol::ResponseFrame;
use futures::Stream;
use kapsl_engine_api::{
    EngineError, EngineMetrics, OpenAiWireResponse, OpenAiWireResponseHead,
    OpenAiWireStreamResponse, RequestMetadata, TensorDtype,
};
use std::pin::Pin;
use std::sync::Mutex;
use tokio::io::DuplexStream;

#[path = "tests/authorizer.rs"]
mod authorizer;
#[path = "tests/connection.rs"]
mod connection;
#[path = "tests/hybrid.rs"]
mod hybrid;
#[path = "tests/openai_wire.rs"]
mod openai_wire;

struct PriorityRecordingScheduler {
    seen: Arc<Mutex<Vec<Priority>>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SeenWireRequest {
    priority: Priority,
    metadata_priority: Option<u8>,
    session_id: Option<String>,
    body: Vec<u8>,
}

struct WireRecordingScheduler {
    seen: Arc<Mutex<Vec<SeenWireRequest>>>,
}

struct IdleWireStreamScheduler {
    cancellation: Arc<Mutex<Option<CancellationToken>>>,
}

struct RecordingHybridMemory {
    input: BinaryTensorPacket,
    reads: Mutex<Vec<(u64, u64)>>,
    writes: Mutex<Vec<BinaryTensorPacket>>,
}

impl HybridMemory for RecordingHybridMemory {
    fn read_leased_tensor(
        &self,
        location: HybridTensorLocation,
    ) -> Result<BinaryTensorPacket, String> {
        self.reads
            .lock()
            .unwrap()
            .push((location.offset, location.size));
        Ok(self.input.clone())
    }

    fn write_tensor(&self, tensor: &BinaryTensorPacket) -> Result<HybridTensorLocation, String> {
        self.writes.lock().unwrap().push(tensor.clone());
        Ok(HybridTensorLocation {
            offset: 900,
            size: 120,
            lease: 91,
        })
    }

    fn release_tensor(&self, _location: HybridTensorLocation) -> bool {
        true
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for PriorityRecordingScheduler {
    fn get_queue_depth(&self) -> (usize, usize) {
        (0, 0)
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn get_metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    async fn infer(
        &self,
        request: &InferenceRequest,
        priority: Priority,
        _force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.seen.lock().unwrap().push(priority);
        Ok(request.input.clone())
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
        priority: Priority,
        _force_cpu: bool,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>>,
        EngineError,
    > {
        self.seen.lock().unwrap().push(priority);
        Ok(Box::pin(futures::stream::once(
            async move { Ok(request.input) },
        )))
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for WireRecordingScheduler {
    fn get_queue_depth(&self) -> (usize, usize) {
        (0, 0)
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn get_metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    async fn infer(
        &self,
        _request: &InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        Err(EngineError::backend("tensor inference not used"))
    }

    async fn infer_openai_wire(
        &self,
        request: OpenAiWireRequest,
        priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.record(&request, priority);
        Ok(OpenAiWireResponse {
            head: OpenAiWireResponseHead::new(201, Vec::new())?,
            body: b"{\"ok\":true}".to_vec(),
        })
    }

    async fn infer_openai_wire_stream(
        &self,
        request: OpenAiWireRequest,
        priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        self.record(&request, priority);
        Ok(OpenAiWireStreamResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: Box::pin(futures::stream::iter(vec![
                Ok(b"data: {\"part\":".to_vec()),
                Ok(b"1}\n\ndata: [DONE]\n\n".to_vec()),
            ])),
        })
    }

    async fn infer_stream(
        &self,
        _request: InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>>,
        EngineError,
    > {
        Err(EngineError::backend("tensor streaming not used"))
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for IdleWireStreamScheduler {
    fn get_queue_depth(&self) -> (usize, usize) {
        (0, 0)
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn get_metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    async fn infer(
        &self,
        _request: &InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        Err(EngineError::backend("tensor inference not used"))
    }

    async fn infer_openai_wire_stream(
        &self,
        request: OpenAiWireRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        *self.cancellation.lock().unwrap() = request.cancellation;
        Ok(OpenAiWireStreamResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: Box::pin(futures::stream::pending()),
        })
    }

    async fn infer_stream(
        &self,
        _request: InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>>,
        EngineError,
    > {
        Err(EngineError::backend("tensor streaming not used"))
    }
}

impl WireRecordingScheduler {
    fn record(&self, request: &OpenAiWireRequest, priority: Priority) {
        self.seen.lock().unwrap().push(SeenWireRequest {
            priority,
            metadata_priority: request
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.priority),
            session_id: request.session_id.clone(),
            body: request.body.clone(),
        });
    }
}

fn request_with_priority(priority: u8) -> InferenceRequest {
    let metadata = RequestMetadata {
        priority: Some(priority),
        ..RequestMetadata::default()
    };
    InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Float32,
        data: 1.0f32.to_ne_bytes().to_vec(),
    })
    .with_metadata(metadata)
}

async fn write_request(
    client: &mut DuplexStream,
    model_id: u32,
    op_code: u32,
    request: &InferenceRequest,
) {
    wire::write_request_value(client, model_id, op_code, request)
        .await
        .expect("write request frame");
}

async fn read_response(client: &mut DuplexStream) -> ResponseFrame {
    wire::read_response_frame(client, DEFAULT_MAX_FRAME_PAYLOAD_BYTES)
        .await
        .expect("read response frame")
}

fn request_header(model_id: u32, operation: u32, payload_size: u32) -> [u8; 12] {
    let mut header = [0u8; 12];
    header[0..4].copy_from_slice(&model_id.to_le_bytes());
    header[4..8].copy_from_slice(&operation.to_le_bytes());
    header[8..12].copy_from_slice(&payload_size.to_le_bytes());
    header
}

fn lookup_for(scheduler: Arc<dyn ReplicaScheduler + Send + Sync>) -> SchedulerLookup {
    Arc::new(move |model_id| (model_id == 7).then(|| scheduler.clone()))
}

fn access_with_token(lookup: SchedulerLookup, token: &str) -> Access {
    let mut access = Access::fixed(lookup);
    assert!(access.set_fixed_token(Arc::from(token)));
    access
}

fn remote_peer() -> Peer {
    Peer::Tcp("192.0.2.10".parse().expect("documentation address"))
}

/// The identity [`KeyAuthorizer`] issues.
struct TestCaller(&'static str);

/// Knows two keys, refuses a third as forbidden, and admits a request
/// without a credential only from a local peer.
#[derive(Default)]
struct KeyAuthorizer {
    asked: Mutex<Vec<(Option<String>, Peer)>>,
}

impl RequestAuthorizer for KeyAuthorizer {
    fn authorize(
        &self,
        credential: Option<&str>,
        peer: Peer,
    ) -> Result<Principal, AuthorizationError> {
        self.asked
            .lock()
            .unwrap()
            .push((credential.map(str::to_string), peer));
        match (credential, peer) {
            (Some("key-a"), _) => Ok(Principal::new(TestCaller("a"))),
            (Some("key-b"), _) => Ok(Principal::new(TestCaller("b"))),
            (Some("key-suspended"), _) => Err(AuthorizationError::Forbidden),
            (None, Peer::Local) => Ok(Principal::new(TestCaller("local"))),
            _ => Err(AuthorizationError::Unauthorized),
        }
    }
}

/// What a runtime's principal-bound lookup returns: a scheduler that
/// serves requests as one caller. It records `caller:operation:session`.
struct CallerScheduler {
    caller: &'static str,
    served: Arc<Mutex<Vec<String>>>,
}

impl CallerScheduler {
    fn record(&self, operation: &str, session_id: Option<&str>) {
        self.served.lock().unwrap().push(format!(
            "{}:{operation}:{}",
            self.caller,
            session_id.unwrap_or("-")
        ));
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for CallerScheduler {
    fn get_queue_depth(&self) -> (usize, usize) {
        (0, 0)
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn get_metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    async fn infer(
        &self,
        request: &InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.record("infer", request.session_id.as_deref());
        Ok(request.input.clone())
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<
        Pin<Box<dyn Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>>,
        EngineError,
    > {
        self.record("stream", request.session_id.as_deref());
        Ok(Box::pin(futures::stream::once(
            async move { Ok(request.input) },
        )))
    }

    async fn infer_openai_wire(
        &self,
        request: OpenAiWireRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.record("wire", request.session_id.as_deref());
        Ok(OpenAiWireResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: b"{}".to_vec(),
        })
    }

    async fn infer_openai_wire_stream(
        &self,
        request: OpenAiWireRequest,
        _priority: Priority,
        _force_cpu: bool,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        self.record("wire-stream", request.session_id.as_deref());
        Ok(OpenAiWireStreamResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: Box::pin(futures::stream::iter(vec![
                Ok(b"data: [DONE]\n\n".to_vec()),
            ])),
        })
    }
}

/// A lookup that binds model 7's scheduler to the caller it is asked for.
fn caller_lookup(served: Arc<Mutex<Vec<String>>>) -> PrincipalSchedulerLookup {
    Arc::new(move |principal, model_id| {
        let caller = principal
            .downcast_ref::<TestCaller>()
            .expect("the principal the test authorizer issued")
            .0;
        (model_id == 7).then(|| {
            Arc::new(CallerScheduler {
                caller,
                served: served.clone(),
            }) as Arc<dyn ReplicaScheduler + Send + Sync>
        })
    })
}

/// An authorizer, the access built from it, and what the schedulers its
/// lookup handed out have served.
fn delegated_access() -> (Arc<KeyAuthorizer>, Access, Arc<Mutex<Vec<String>>>) {
    let authorizer = Arc::new(KeyAuthorizer::default());
    let served = Arc::new(Mutex::new(Vec::new()));
    let access = Access::delegated(authorizer.clone(), caller_lookup(served.clone()));
    (authorizer, access, served)
}

/// The message of an error frame.
fn refusal(response: &ResponseFrame) -> String {
    assert_eq!(response.header.status, STATUS_ERR);
    String::from_utf8_lossy(&response.payload).into_owned()
}

fn request_with_credential(credential: Option<&str>) -> InferenceRequest {
    let metadata = RequestMetadata {
        auth_token: credential.map(str::to_string),
        ..RequestMetadata::default()
    };
    InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Float32,
        data: 1.0f32.to_ne_bytes().to_vec(),
    })
    .with_session_id("chat")
    .with_metadata(metadata)
}

fn asked(credential: Option<&str>, peer: Peer) -> (Option<String>, Peer) {
    (credential.map(str::to_string), peer)
}

fn loopback_peer() -> Peer {
    Peer::Tcp(std::net::Ipv4Addr::LOCALHOST.into())
}
