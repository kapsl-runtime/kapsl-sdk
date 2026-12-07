//! Authenticated TCP server for remote inference clients.

use crate::ipc::access::{Access, Peer, PrincipalSchedulerLookup, RequestAuthorizer};
use crate::transport::{TransportError, TransportServer};
use async_trait::async_trait;
use kapsl_engine_api::ReplicaScheduler;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Arc;
use tokio::net::TcpListener;

/// TCP-based server for network communication across different computers
pub struct TcpServer {
    bind_addr: String,
    port: u16,
    access: Access,
}

impl TcpServer {
    pub fn new(
        bind_addr: &str,
        port: u16,
        schedulers: HashMap<u32, Arc<dyn ReplicaScheduler + Send + Sync>>,
    ) -> Self {
        let schedulers = Arc::new(schedulers);
        let scheduler_lookup: crate::ipc::server::SchedulerLookup =
            Arc::new(move |model_id| schedulers.get(&model_id).cloned());
        Self::new_with_lookup(bind_addr, port, scheduler_lookup)
    }

    pub fn new_with_lookup(
        bind_addr: &str,
        port: u16,
        scheduler_lookup: crate::ipc::server::SchedulerLookup,
    ) -> Self {
        Self {
            bind_addr: bind_addr.to_string(),
            port,
            access: Access::fixed(scheduler_lookup),
        }
    }

    /// Construct a TCP server whose requests are admitted by the embedding
    /// runtime's authorizer.
    ///
    /// Every request reaches `authorizer` with the credential it carried and
    /// [`Peer::Tcp`] of the connection, before it is dispatched.
    /// `scheduler_lookup` receives the principal the authorizer issued for
    /// that request.
    ///
    /// The listener may bind a non-loopback address: who is admitted from
    /// where is the authorizer's decision, so it must refuse remote peers that
    /// present no credential it accepts. Protocol-native OpenAI operations
    /// stay disabled on non-loopback plaintext TCP.
    pub fn new_with_authorizer(
        bind_addr: &str,
        port: u16,
        authorizer: Arc<dyn RequestAuthorizer>,
        scheduler_lookup: PrincipalSchedulerLookup,
    ) -> Self {
        Self {
            bind_addr: bind_addr.to_string(),
            port,
            access: Access::delegated(authorizer, scheduler_lookup),
        }
    }

    /// Require an inference metadata token for every request handled by this
    /// server. A non-loopback listener is rejected unless this is configured.
    /// Protocol-native OpenAI operations remain disabled on non-loopback
    /// plaintext TCP even when native tensor inference is authenticated.
    ///
    /// A server built with [`Self::new_with_authorizer`] ignores this: its
    /// authorizer decides, and a fixed token is never combined with it.
    pub fn with_auth_token(mut self, auth_token: impl Into<String>) -> Self {
        let auth_token = auth_token.into();
        if !auth_token.is_empty() && !self.access.set_fixed_token(Arc::from(auth_token)) {
            log::warn!(
                "Ignoring the fixed native TCP token: this server's request authorizer decides"
            );
        }
        self
    }

    async fn run_internal(&self) -> std::io::Result<()> {
        let addr = format!("{}:{}", self.bind_addr, self.port);
        let listener = TcpListener::bind(&addr).await?;
        self.serve(listener).await
    }

    /// Accept and serve connections on a bound listener.
    pub(crate) async fn serve(&self, listener: TcpListener) -> std::io::Result<()> {
        let addr = listener.local_addr()?;
        let bind_ip = addr.ip();
        validate_tcp_exposure(bind_ip, self.access.checks_requests())?;
        let wire_policy = openai_wire_policy(bind_ip);
        let access = self.access.clone();

        log::info!("TCP Server listening on {}", addr);
        log::info!("TCP Server bound to {}", addr);
        if wire_policy == crate::ipc::server::OpenAiWireTransportPolicy::PlaintextRemote {
            log::warn!(
                "Protocol-native OpenAI operations are disabled on non-loopback plaintext TCP listener {}",
                addr
            );
        }

        loop {
            let (stream, peer_addr) = listener.accept().await?;
            let access = access.clone();
            let peer = Peer::Tcp(peer_addr.ip().to_canonical());

            log::info!("New TCP connection from {}", peer_addr);

            tokio::spawn(async move {
                if let Err(e) = crate::ipc::server::handle_connection_with_wire_policy(
                    stream,
                    access,
                    peer,
                    None,
                    wire_policy,
                )
                .await
                {
                    log::error!("Connection error: {}", e);
                }
                log::info!("TCP connection closed from {}", peer_addr);
            });
        }
    }
}

fn openai_wire_policy(bind_ip: IpAddr) -> crate::ipc::server::OpenAiWireTransportPolicy {
    if bind_ip.is_loopback() {
        crate::ipc::server::OpenAiWireTransportPolicy::Local
    } else {
        crate::ipc::server::OpenAiWireTransportPolicy::PlaintextRemote
    }
}

fn validate_tcp_exposure(bind_ip: IpAddr, authenticated: bool) -> std::io::Result<()> {
    if bind_ip.is_loopback() || authenticated {
        return Ok(());
    }

    Err(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        format!(
            "refusing unauthenticated TCP inference listener on non-loopback address {bind_ip}; configure a native-transport authentication token or bind to loopback"
        ),
    ))
}

#[async_trait]
impl TransportServer for TcpServer {
    async fn run(&self) -> Result<(), TransportError> {
        self.run_internal().await.map_err(TransportError::Io)
    }

    async fn shutdown(&self) -> Result<(), TransportError> {
        // TCP listeners don't need explicit cleanup
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{openai_wire_policy, validate_tcp_exposure};
    use crate::ipc::server::OpenAiWireTransportPolicy;

    #[test]
    fn unauthenticated_tcp_is_limited_to_loopback() {
        assert!(validate_tcp_exposure("127.0.0.1".parse().unwrap(), false).is_ok());
        assert!(validate_tcp_exposure("::1".parse().unwrap(), false).is_ok());
        assert!(validate_tcp_exposure("0.0.0.0".parse().unwrap(), false).is_err());
        assert!(validate_tcp_exposure("192.0.2.10".parse().unwrap(), false).is_err());
    }

    #[test]
    fn authenticated_tcp_may_bind_non_loopback() {
        assert!(validate_tcp_exposure("0.0.0.0".parse().unwrap(), true).is_ok());
    }

    #[test]
    fn openai_wire_is_limited_to_loopback_tcp() {
        assert_eq!(
            openai_wire_policy("127.0.0.1".parse().unwrap()),
            OpenAiWireTransportPolicy::Local
        );
        assert_eq!(
            openai_wire_policy("::1".parse().unwrap()),
            OpenAiWireTransportPolicy::Local
        );
        assert_eq!(
            openai_wire_policy("0.0.0.0".parse().unwrap()),
            OpenAiWireTransportPolicy::PlaintextRemote
        );
        assert_eq!(
            openai_wire_policy("192.0.2.10".parse().unwrap()),
            OpenAiWireTransportPolicy::PlaintextRemote
        );
    }
}
