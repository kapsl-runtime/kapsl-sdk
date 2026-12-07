//! gRPC transport and protocol conversion, independent of any model backend.
//! Runtime authorization, model discovery, scheduling, and memory admission are
//! supplied by the engine through the two facade traits. Caller identity
//! follows the same rule: the authorizer issues a [`Principal`] for each RPC,
//! and this crate only carries it from the RPC boundary to the engine facade.

mod codec;
mod lifecycle;
mod service;

use std::{any::Any, fmt, net::IpAddr, pin::Pin, sync::Arc};

use async_trait::async_trait;
use futures::Stream;
use kapsl_engine_api::{BinaryTensorPacket, EngineError, EngineModelInfo, InferenceRequest};
pub use service::{start_server, GrpcServerConfig, GrpcServerHandle};
pub use tonic;
use tonic::Status;

pub mod inference {
    tonic::include_proto!("inference");
}

pub mod kapsl {
    pub mod v1 {
        tonic::include_proto!("kapsl.v1");
    }
}

pub type EngineStream = Pin<Box<dyn Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>>;

#[derive(Clone, Debug)]
pub struct Model {
    pub id: u32,
    pub name: String,
    pub version: String,
    pub ready: bool,
    pub info: Option<EngineModelInfo>,
}

/// Runtime-issued identity of the credential that authorized an RPC.
///
/// [`RequestAuthorizer`] creates it and [`EngineFacade`] consumes it. This
/// crate never inspects or derives it, so caller identity stays owned by the
/// embedding runtime's authentication code.
#[derive(Clone)]
pub struct Principal(Arc<dyn Any + Send + Sync>);

impl Principal {
    /// Wrap the runtime's own identity type.
    pub fn new<T: Any + Send + Sync>(identity: T) -> Self {
        Self(Arc::new(identity))
    }

    /// Recover the runtime's identity type.
    pub fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.0.downcast_ref()
    }
}

impl fmt::Debug for Principal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The identity can be derived from a credential; never print it.
        formatter.write_str("Principal(..)")
    }
}

#[async_trait]
pub trait EngineFacade: Send + Sync + 'static {
    /// Return logical models, excluding internal replicas.
    fn models(&self) -> Vec<Model>;

    /// Run one inference on behalf of the principal that the
    /// [`RequestAuthorizer`] issued for this RPC.
    ///
    /// `request.session_id` is the value the client sent. Scoping it to the
    /// principal, so that two credentials cannot share a session, is the
    /// implementation's job.
    async fn infer(
        &self,
        principal: &Principal,
        model_id: u32,
        request: InferenceRequest,
    ) -> Result<BinaryTensorPacket, EngineError>;

    /// Streaming form of [`EngineFacade::infer`], with the same contract.
    async fn infer_stream(
        &self,
        principal: &Principal,
        model_id: u32,
        request: InferenceRequest,
    ) -> Result<EngineStream, EngineError>;
}

pub trait RequestAuthorizer: Send + Sync + 'static {
    /// Authorize reader access for one RPC and return the identity of the
    /// credential that was evaluated.
    ///
    /// Called exactly once for every RPC, including discovery and health. The
    /// peer address comes from the accepted TCP connection, never forwarded
    /// metadata.
    fn authorize_reader(
        &self,
        authorization: Option<&str>,
        remote_ip: Option<IpAddr>,
    ) -> Result<Principal, Status>;
}

#[derive(Clone)]
struct Dependencies {
    engine: Arc<dyn EngineFacade>,
    authorizer: Arc<dyn RequestAuthorizer>,
}

fn engine_status(error: EngineError) -> Status {
    match error {
        EngineError::InvalidInput { .. } => Status::invalid_argument(error.to_string()),
        EngineError::ModelNotLoaded => Status::not_found("Model not loaded"),
        EngineError::Overloaded { .. } | EngineError::ResourceExhausted { .. } => {
            Status::resource_exhausted(error.to_string())
        }
        EngineError::TimeoutError { .. } => Status::deadline_exceeded(error.to_string()),
        EngineError::Cancelled { .. } => Status::cancelled(error.to_string()),
        // Backend messages can contain paths, prompts, or credentials.
        _ => Status::internal("Inference backend failed"),
    }
}
