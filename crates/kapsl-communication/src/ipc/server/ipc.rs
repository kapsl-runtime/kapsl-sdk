//! Platform-native IPC server and inference request dispatch.

use crate::ipc::access::{Access, PrincipalSchedulerLookup, RequestAuthorizer};
use crate::transport::{TransportError, TransportServer};
use async_trait::async_trait;
use kapsl_engine_api::ReplicaScheduler;
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(windows)]
use tokio::net::windows::named_pipe::ServerOptions;
#[cfg(unix)]
use tokio::net::{UnixListener, UnixStream};

#[cfg(feature = "hybrid")]
use crate::shm::memory::ShmManager;

#[path = "ipc/connection.rs"]
mod connection;
#[path = "ipc/hybrid.rs"]
mod hybrid;
#[path = "ipc/requests.rs"]
mod requests;
pub(crate) use connection::*;
pub use hybrid::*;
pub(crate) use requests::*;

pub type SchedulerLookup =
    Arc<dyn Fn(u32) -> Option<Arc<dyn ReplicaScheduler + Send + Sync>> + Send + Sync>;

pub struct IpcServer {
    socket_path: String,
    access: Access,
    hybrid_memory: Option<Arc<dyn HybridMemory>>,
}

impl IpcServer {
    /// Construct a socket/named-pipe server without hybrid shared memory.
    pub fn new_socket(
        socket_path: &str,
        schedulers: HashMap<u32, Arc<dyn ReplicaScheduler + Send + Sync>>,
    ) -> Self {
        let schedulers = Arc::new(schedulers);
        let scheduler_lookup: SchedulerLookup =
            Arc::new(move |model_id| schedulers.get(&model_id).cloned());
        Self::new_socket_with_lookup(socket_path, scheduler_lookup)
    }

    /// Construct a socket/named-pipe server from a dynamic scheduler lookup.
    pub fn new_socket_with_lookup(socket_path: &str, scheduler_lookup: SchedulerLookup) -> Self {
        Self::new_with_lookup_and_hybrid_memory(socket_path, scheduler_lookup, None)
    }

    /// Construct an IPC server with an optional transport-neutral hybrid-memory adapter.
    pub fn new_with_lookup_and_hybrid_memory(
        socket_path: &str,
        scheduler_lookup: SchedulerLookup,
        hybrid_memory: Option<Arc<dyn HybridMemory>>,
    ) -> Self {
        Self {
            socket_path: socket_path.to_string(),
            access: Access::fixed(scheduler_lookup),
            hybrid_memory,
        }
    }

    /// Construct a socket/named-pipe server whose requests are admitted by the
    /// embedding runtime's authorizer.
    ///
    /// Every request reaches `authorizer` with [`Peer::Local`] and the
    /// credential it carried, before it is dispatched. `scheduler_lookup`
    /// receives the principal the authorizer issued for that request.
    pub fn new_socket_with_authorizer(
        socket_path: &str,
        authorizer: Arc<dyn RequestAuthorizer>,
        scheduler_lookup: PrincipalSchedulerLookup,
    ) -> Self {
        Self::new_with_authorizer_and_hybrid_memory(socket_path, authorizer, scheduler_lookup, None)
    }

    /// As [`Self::new_socket_with_authorizer`], with an optional
    /// transport-neutral hybrid-memory adapter. A hybrid request has no
    /// credential field, so the authorizer sees it without one.
    pub fn new_with_authorizer_and_hybrid_memory(
        socket_path: &str,
        authorizer: Arc<dyn RequestAuthorizer>,
        scheduler_lookup: PrincipalSchedulerLookup,
        hybrid_memory: Option<Arc<dyn HybridMemory>>,
    ) -> Self {
        Self {
            socket_path: socket_path.to_string(),
            access: Access::delegated(authorizer, scheduler_lookup),
            hybrid_memory,
        }
    }

    /// Construct an IPC server with optional shared-memory tensor transfer.
    #[cfg(feature = "hybrid")]
    pub fn new(
        socket_path: &str,
        schedulers: HashMap<u32, Arc<dyn ReplicaScheduler + Send + Sync>>,
        shm_manager: Option<Arc<ShmManager>>,
    ) -> Self {
        let schedulers = Arc::new(schedulers);
        let scheduler_lookup: SchedulerLookup =
            Arc::new(move |model_id| schedulers.get(&model_id).cloned());
        Self::new_with_lookup(socket_path, scheduler_lookup, shm_manager)
    }

    /// Construct an IPC server with live scheduler lookup and optional SHM.
    #[cfg(feature = "hybrid")]
    pub fn new_with_lookup(
        socket_path: &str,
        scheduler_lookup: SchedulerLookup,
        shm_manager: Option<Arc<ShmManager>>,
    ) -> Self {
        let hybrid_memory = shm_manager
            .map(|manager| Arc::new(ShmHybridMemory::new(manager)) as Arc<dyn HybridMemory>);
        Self::new_with_lookup_and_hybrid_memory(socket_path, scheduler_lookup, hybrid_memory)
    }

    /// As [`Self::new_socket_with_authorizer`], with optional shared-memory
    /// tensor transfer.
    #[cfg(feature = "hybrid")]
    pub fn new_with_authorizer(
        socket_path: &str,
        authorizer: Arc<dyn RequestAuthorizer>,
        scheduler_lookup: PrincipalSchedulerLookup,
        shm_manager: Option<Arc<ShmManager>>,
    ) -> Self {
        let hybrid_memory = shm_manager
            .map(|manager| Arc::new(ShmHybridMemory::new(manager)) as Arc<dyn HybridMemory>);
        Self::new_with_authorizer_and_hybrid_memory(
            socket_path,
            authorizer,
            scheduler_lookup,
            hybrid_memory,
        )
    }

    async fn run_internal(&self) -> std::io::Result<()> {
        let access = self.access.clone();

        #[cfg(unix)]
        {
            if std::path::Path::new(&self.socket_path).exists() {
                // Avoid clobbering a live socket from another runtime: if we can connect,
                // it is in-use and we should refuse to start.
                if UnixStream::connect(&self.socket_path).await.is_ok() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AddrInUse,
                        format!(
                            "IPC socket path {} is already in use. Is another kapsl runtime running? Use --socket to choose a different path.",
                            self.socket_path
                        ),
                    ));
                }

                // Stale socket (or leftover file) from a previous crash.
                std::fs::remove_file(&self.socket_path)?;
            }

            let listener = UnixListener::bind(&self.socket_path)?;
            std::fs::set_permissions(&self.socket_path, std::fs::Permissions::from_mode(0o600))?;
            log::info!("IPC Server listening on {}", self.socket_path);

            loop {
                let (stream, _) = listener.accept().await?;
                let access = access.clone();
                let hybrid_memory = self.hybrid_memory.clone();

                tokio::spawn(async move {
                    if let Err(e) = handle_connection(stream, access, hybrid_memory).await {
                        log::error!("Connection error: {}", e);
                    }
                });
            }
        }

        #[cfg(windows)]
        {
            loop {
                let server = ServerOptions::new().create(&self.socket_path)?;

                server.connect().await?;
                let access = access.clone();
                let hybrid_memory = self.hybrid_memory.clone();

                tokio::spawn(async move {
                    if let Err(e) = handle_connection(server, access, hybrid_memory).await {
                        log::error!("Connection error: {}", e);
                    }
                });
            }
        }
    }
}

#[async_trait]
impl TransportServer for IpcServer {
    async fn run(&self) -> Result<(), TransportError> {
        self.run_internal().await.map_err(TransportError::Io)
    }

    async fn shutdown(&self) -> Result<(), TransportError> {
        // Clean up socket file on shutdown
        #[cfg(unix)]
        {
            if std::path::Path::new(&self.socket_path).exists() {
                std::fs::remove_file(&self.socket_path).map_err(TransportError::Io)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "ipc/tests.rs"]
mod tests;
