//! Test fixture for installed Python wheels. All listeners are local and
//! inference uses an in-process echo scheduler, without model backends.
use kapsl_communication::ipc as native;
use kapsl_communication::{
    CommunicationServer, SchedulerLookup, SchedulerSnapshot, TransportServer,
};
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, EngineMetrics, EngineModelInfo, EngineStream,
    InferenceRequest, Priority, ReplicaScheduler, TensorDtype,
};
use kapsl_grpc::{
    tonic::Status, EngineFacade, GrpcServerConfig, Model, Principal, RequestAuthorizer,
};
use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::Write,
    net::IpAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};

const TOKEN: &str = "sdk-test-token";
/// A second caller, and a credential the native authorizer knows but does
/// not let read.
const OTHER_TOKEN: &str = "sdk-other-token";
const NO_READ_TOKEN: &str = "sdk-no-read-token";
type Events = Arc<Mutex<File>>;

struct Lease {
    events: Events,
    id: String,
}

impl Lease {
    fn new(events: Events, request: &InferenceRequest) -> Self {
        let id = request
            .metadata
            .as_ref()
            .and_then(|m| m.request_id.clone())
            .unwrap_or_else(|| "anonymous".into());
        writeln!(events.lock().unwrap(), "started:{id}").unwrap();
        Self { events, id }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        writeln!(self.events.lock().unwrap(), "released:{}", self.id).unwrap();
    }
}

struct Echo {
    id: u32,
    events: Events,
}

impl Echo {
    fn output(
        &self,
        request: &InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> BinaryTensorPacket {
        if self.id != 11 {
            return request.input.clone();
        }
        let data = serde_json::to_vec(&serde_json::json!({
            "metadata": request.metadata,
            "session_id": request.session_id,
            "additional_inputs": request.additional_inputs.iter().map(|x| &x.name).collect::<Vec<_>>(),
            "priority": format!("{priority:?}"),
            "force_cpu": force_cpu,
        })).unwrap();
        BinaryTensorPacket {
            shape: vec![1, data.len() as i64],
            dtype: TensorDtype::Utf8,
            data,
        }
    }
}

#[async_trait::async_trait]
impl ReplicaScheduler for Echo {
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
        force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let _lease = Lease::new(self.events.clone(), request);
        if self.id == 9 {
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
        Ok(self.output(request, priority, force_cpu))
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<EngineStream, EngineError> {
        let lease = Lease::new(self.events.clone(), &request);
        if self.id == 9 {
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
        let id = self.id;
        let packet = self.output(&request, priority, force_cpu);
        Ok(Box::pin(futures::stream::unfold(
            (0, packet, lease),
            move |(index, packet, lease)| async move {
                if index == 2 {
                    return None;
                }
                if index == 1 && id == 12 {
                    std::future::pending::<()>().await;
                }
                let result = if index == 1 && id == 10 {
                    Err(EngineError::backend("fixture stream failure"))
                } else {
                    Ok(packet.clone())
                };
                Some((result, (index + 1, packet, lease)))
            },
        )))
    }
}

struct Facade(HashMap<u32, Arc<dyn ReplicaScheduler + Send + Sync>>);

/// The identity the authorizers issue: the namespace its sessions live in.
struct Caller(&'static str);

/// Scope the client's session id to the caller, as a runtime does.
fn scoped_to(caller: &str, mut request: InferenceRequest) -> InferenceRequest {
    request.session_id = request.session_id.map(|s| format!("{caller}:{s}"));
    request
}

fn scoped(principal: &Principal, request: InferenceRequest) -> InferenceRequest {
    let caller = principal
        .downcast_ref::<Caller>()
        .expect("principal issued by this server's authorizer");
    scoped_to(caller.0, request)
}

#[async_trait::async_trait]
impl EngineFacade for Facade {
    fn models(&self) -> Vec<Model> {
        [
            (7, "echo"),
            (8, "text"),
            (9, "slow"),
            (10, "error"),
            (11, "options"),
            (12, "idle"),
        ]
        .into_iter()
        .map(|(id, name)| {
            let input_dtype = if id == 8 { "string" } else { "float32" };
            let output_dtype = if id == 8 || id == 11 {
                "string"
            } else {
                "float32"
            };
            let inputs = if id == 11 {
                vec!["input".into(), "mask".into()]
            } else {
                vec!["input".into()]
            };
            Model {
                id,
                name: name.into(),
                version: "1".into(),
                ready: true,
                info: Some(EngineModelInfo {
                    input_dtypes: vec![input_dtype.into(); inputs.len()],
                    input_shapes: vec![vec![-1]; inputs.len()],
                    input_names: inputs,
                    output_names: vec!["output".into()],
                    output_shapes: vec![vec![-1]],
                    output_dtypes: vec![output_dtype.into()],
                    framework: Some("test".into()),
                    model_version: Some("1".into()),
                    peak_concurrency: None,
                }),
            }
        })
        .collect()
    }

    async fn infer(
        &self,
        principal: &Principal,
        id: u32,
        request: InferenceRequest,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let request = scoped(principal, request);
        let priority = match request.metadata.as_ref().and_then(|m| m.priority) {
            Some(0) => Priority::LatencyCritical,
            _ => Priority::Throughput,
        };
        let force_cpu = request
            .metadata
            .as_ref()
            .and_then(|m| m.force_cpu)
            .unwrap_or(false);
        self.0[&id].infer(&request, priority, force_cpu).await
    }

    async fn infer_stream(
        &self,
        principal: &Principal,
        id: u32,
        request: InferenceRequest,
    ) -> Result<kapsl_grpc::EngineStream, EngineError> {
        let request = scoped(principal, request);
        let priority = match request.metadata.as_ref().and_then(|m| m.priority) {
            Some(0) => Priority::LatencyCritical,
            _ => Priority::Throughput,
        };
        let force_cpu = request
            .metadata
            .as_ref()
            .and_then(|m| m.force_cpu)
            .unwrap_or(false);
        self.0[&id].infer_stream(request, priority, force_cpu).await
    }
}

struct Authorizer;
impl RequestAuthorizer for Authorizer {
    fn authorize_reader(
        &self,
        token: Option<&str>,
        peer: Option<IpAddr>,
    ) -> Result<Principal, Status> {
        if peer.is_some_and(|p| p.is_loopback()) && token == Some("Bearer sdk-test-token") {
            Ok(Principal::new(Caller("test")))
        } else {
            Err(Status::unauthenticated("Invalid token"))
        }
    }
}

/// What a runtime's authorizer does for the native transports: it names the
/// caller of every request from the request's credential and peer.
struct NativeAuthorizer;

impl native::RequestAuthorizer for NativeAuthorizer {
    fn authorize(
        &self,
        credential: Option<&str>,
        peer: native::Peer,
    ) -> Result<native::Principal, native::AuthorizationError> {
        let caller = match (credential, peer) {
            (Some(TOKEN), _) => "test",
            (Some(OTHER_TOKEN), _) => "other",
            (Some(NO_READ_TOKEN), _) => return Err(native::AuthorizationError::Forbidden),
            // A local socket or pipe needs no credential. TCP does.
            (None, native::Peer::Local) => "local",
            _ => return Err(native::AuthorizationError::Unauthorized),
        };
        Ok(native::Principal::new(Caller(caller)))
    }
}

/// The scheduler one caller's native requests are served by.
struct CallerScheduler {
    caller: &'static str,
    inner: Arc<dyn ReplicaScheduler + Send + Sync>,
}

#[async_trait::async_trait]
impl ReplicaScheduler for CallerScheduler {
    fn get_queue_depth(&self) -> (usize, usize) {
        self.inner.get_queue_depth()
    }
    fn is_healthy(&self) -> bool {
        self.inner.is_healthy()
    }
    fn get_metrics(&self) -> EngineMetrics {
        self.inner.get_metrics()
    }
    async fn infer(
        &self,
        request: &InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        let request = scoped_to(self.caller, request.clone());
        self.inner.infer(&request, priority, force_cpu).await
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<EngineStream, EngineError> {
        self.inner
            .infer_stream(scoped_to(self.caller, request), priority, force_cpu)
            .await
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(
        std::env::args()
            .nth(1)
            .expect("Pass a temporary state directory"),
    );
    std::fs::create_dir_all(&root)?;
    let events_path = root.join("events");
    let events = Arc::new(Mutex::new(
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&events_path)?,
    ));
    let schedulers: HashMap<u32, Arc<dyn ReplicaScheduler + Send + Sync>> = (7..=12)
        .map(|id| {
            (
                id,
                Arc::new(Echo {
                    id,
                    events: events.clone(),
                }) as Arc<dyn ReplicaScheduler + Send + Sync>,
            )
        })
        .collect();
    let shared = Arc::new(schedulers.clone());
    let lookup: SchedulerLookup = Arc::new(move |id| shared.get(&id).cloned());
    let snapshot_map = schedulers.clone();
    let snapshot: SchedulerSnapshot = Arc::new(move || snapshot_map.clone());
    let free_port = || -> std::io::Result<u16> {
        Ok(std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port())
    };
    let port = free_port()?;
    let auth_port = free_port()?;
    let pid = std::process::id();
    #[cfg(unix)]
    let socket = format!("/tmp/kapsl-py-{pid}.sock");
    #[cfg(windows)]
    let socket = format!(r"\\.\pipe\kapsl-py-{pid}");
    #[cfg(unix)]
    let auth_socket = format!("/tmp/kapsl-py-auth-{pid}.sock");
    #[cfg(windows)]
    let auth_socket = format!(r"\\.\pipe\kapsl-py-auth-{pid}");
    let shm = format!("/kpy-s-{pid}");
    let hybrid_shm = format!("/kpy-h-{pid}");
    // The same schedulers behind an authorizer: a request is served by a
    // scheduler bound to the caller the authorizer named for it.
    let caller_schedulers = Arc::new(schedulers.clone());
    let caller_lookup = || -> native::PrincipalSchedulerLookup {
        let schedulers = caller_schedulers.clone();
        Arc::new(move |principal: &native::Principal, id: u32| {
            let caller = principal.downcast_ref::<Caller>()?.0;
            let inner = schedulers.get(&id)?.clone();
            Some(Arc::new(CallerScheduler { caller, inner })
                as Arc<dyn ReplicaScheduler + Send + Sync>)
        })
    };
    let servers = [
        CommunicationServer::tcp("127.0.0.1", port, lookup.clone(), Some(TOKEN)),
        CommunicationServer::hybrid(&socket, &hybrid_shm, 8 * 1024 * 1024, lookup.clone())?,
        CommunicationServer::shared_memory(&shm, 8 * 1024 * 1024, lookup, snapshot, None),
        CommunicationServer::tcp_with_authorizer(
            "127.0.0.1",
            auth_port,
            Arc::new(NativeAuthorizer),
            caller_lookup(),
        ),
        CommunicationServer::ipc_with_authorizer(
            &auth_socket,
            Arc::new(NativeAuthorizer),
            caller_lookup(),
        ),
    ];
    let mut tasks = Vec::new();
    for server in servers {
        tasks.push(tokio::spawn(async move { server.run().await }));
    }
    let mut grpc = kapsl_grpc::start_server(
        GrpcServerConfig {
            bind_addr: "127.0.0.1:0".parse()?,
            max_message_bytes: 16 * 1024 * 1024,
            server_version: "python-test".into(),
        },
        Arc::new(Facade(schedulers)),
        Arc::new(Authorizer),
    )
    .await?;
    for _ in 0..100 {
        if tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .is_ok()
            && tokio::net::TcpStream::connect(("127.0.0.1", auth_port))
                .await
                .is_ok()
            && kapsl_communication::shm::ShmManager::connect(&shm).is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    println!(
        "{}",
        serde_json::json!({
            "tcp": format!("127.0.0.1:{port}"), "socket": socket, "shm": shm,
            "hybrid_shm": hybrid_shm, "grpc": grpc.bound_addr().to_string(),
            "auth_tcp": format!("127.0.0.1:{auth_port}"), "auth_socket": auth_socket,
            "events": events_path,
        })
    );
    std::io::stdout().flush()?;
    tokio::signal::ctrl_c().await?;
    grpc.shutdown().await;
    for task in tasks {
        task.abort();
        let _ = task.await;
    }
    #[cfg(unix)]
    for path in [socket, auth_socket] {
        let _ = std::fs::remove_file(path);
    }
    Ok(())
}
