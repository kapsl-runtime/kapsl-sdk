//! Who may use a native server, and as whom.
//!
//! A socket, named-pipe or TCP server is built in one of two ways:
//!
//! - with a scheduler lookup, and for TCP an optional fixed token
//!   ([`IpcServer::new_socket_with_lookup`](super::IpcServer::new_socket_with_lookup),
//!   [`TcpServer::with_auth_token`](super::TcpServer::with_auth_token)). The
//!   server compares the token itself and every caller is the same caller;
//! - with a [`RequestAuthorizer`] the embedding runtime implements
//!   ([`IpcServer::new_socket_with_authorizer`](super::IpcServer::new_socket_with_authorizer),
//!   [`TcpServer::new_with_authorizer`](super::TcpServer::new_with_authorizer)).
//!   It sees the credential and the peer of every request before the request
//!   is dispatched, and the [`Principal`] it issues goes to the scheduler
//!   lookup, so the runtime serves the request as that caller.

use kapsl_engine_api::ReplicaScheduler;
use std::any::Any;
use std::fmt;
use std::net::IpAddr;
use std::sync::Arc;

use super::server::SchedulerLookup;

/// The caller a [`RequestAuthorizer`] issued for one request.
///
/// An opaque wrapper around the embedding runtime's own identity type. This
/// crate never creates one and never looks inside it: it carries the value
/// from the authorizer to the [`PrincipalSchedulerLookup`] of the same
/// request.
#[derive(Clone)]
pub struct Principal(Arc<dyn Any + Send + Sync>);

impl Principal {
    /// Wrap the runtime's identity for one authorized request.
    pub fn new<T: Any + Send + Sync>(identity: T) -> Self {
        Self(Arc::new(identity))
    }

    /// The runtime's identity, when it has type `T`.
    pub fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.0.downcast_ref()
    }
}

impl fmt::Debug for Principal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The identity may be derived from a credential; never print it.
        formatter.write_str("Principal(..)")
    }
}

/// Where a request came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Peer {
    /// A Unix socket or Windows named pipe on this host. The operating
    /// system's permissions on the socket or pipe decide who can connect.
    Local,
    /// A TCP connection from this address. An IPv4 client of a dual-stack
    /// listener is reported with its IPv4 address.
    Tcp(IpAddr),
}

/// Why a request was refused.
///
/// The server answers the request with an error frame whose message is the
/// variant's name, and keeps the connection open for the next request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthorizationError {
    /// The request carried no credential, or one the runtime does not accept.
    Unauthorized,
    /// The caller is known and may not run inference from this peer.
    Forbidden,
}

impl AuthorizationError {
    fn message(self) -> &'static str {
        match self {
            Self::Unauthorized => "Unauthorized",
            Self::Forbidden => "Forbidden",
        }
    }
}

impl fmt::Display for AuthorizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message())
    }
}

impl std::error::Error for AuthorizationError {}

/// Decides, for every request a native server receives, whether the caller
/// may run inference and as whom.
///
/// The server calls it once per request, after the frame is decoded and
/// before a scheduler is looked up, shared memory is read, or anything is
/// dispatched. It runs on the connection's task and must not block.
pub trait RequestAuthorizer: Send + Sync + 'static {
    /// Authorize one request.
    ///
    /// `credential` is the token the request carried: the `auth_token` of an
    /// inference request's metadata or of an OpenAI wire envelope, verbatim.
    /// It is `None` when the request carried none. A hybrid shared-memory
    /// request has no credential field and always arrives with `None`.
    fn authorize(
        &self,
        credential: Option<&str>,
        peer: Peer,
    ) -> Result<Principal, AuthorizationError>;
}

/// Resolves the scheduler that serves a model for an authorized caller.
///
/// The server calls it with the [`Principal`] its [`RequestAuthorizer`] issued
/// for the request. A runtime that keeps per-caller state, such as session
/// caches, returns a scheduler bound to that principal.
pub type PrincipalSchedulerLookup =
    Arc<dyn Fn(&Principal, u32) -> Option<Arc<dyn ReplicaScheduler + Send + Sync>> + Send + Sync>;

/// How a server admits requests and finds their scheduler.
#[derive(Clone)]
pub(crate) enum Access {
    /// The server compares `token`, when one is configured, with the request's
    /// credential. Every caller gets the same scheduler.
    Fixed {
        lookup: SchedulerLookup,
        token: Option<Arc<str>>,
    },
    /// The runtime's authorizer decides and names the caller.
    Delegated {
        authorizer: Arc<dyn RequestAuthorizer>,
        lookup: PrincipalSchedulerLookup,
    },
}

impl Access {
    pub(crate) fn fixed(lookup: SchedulerLookup) -> Self {
        Self::Fixed {
            lookup,
            token: None,
        }
    }

    pub(crate) fn delegated(
        authorizer: Arc<dyn RequestAuthorizer>,
        lookup: PrincipalSchedulerLookup,
    ) -> Self {
        Self::Delegated { authorizer, lookup }
    }

    /// Set the fixed token. Returns `false`, and changes nothing, when an
    /// authorizer decides instead.
    pub(crate) fn set_fixed_token(&mut self, token: Arc<str>) -> bool {
        match self {
            Self::Fixed { token: slot, .. } => {
                *slot = Some(token);
                true
            }
            Self::Delegated { .. } => false,
        }
    }

    /// Whether requests are checked at all. A fixed-token server without a
    /// token admits everyone who can connect.
    pub(crate) fn checks_requests(&self) -> bool {
        match self {
            Self::Fixed { token, .. } => token.is_some(),
            Self::Delegated { .. } => true,
        }
    }

    /// Admit or refuse a request that carried `credential`. The error is the
    /// message for the request's error frame.
    pub(crate) fn authorize(
        &self,
        credential: Option<&str>,
        peer: Peer,
    ) -> Result<Caller, &'static str> {
        match self {
            Self::Fixed { lookup, token } => {
                let admitted = match token.as_deref() {
                    None => true,
                    Some(expected) => {
                        credential.is_some_and(|presented| token_matches(presented, expected))
                    }
                };
                if admitted {
                    Ok(Caller::Unnamed(lookup.clone()))
                } else {
                    Err(AuthorizationError::Unauthorized.message())
                }
            }
            Self::Delegated { authorizer, lookup } => authorizer
                .authorize(credential, peer)
                .map(|principal| Caller::Named {
                    principal,
                    lookup: lookup.clone(),
                })
                .map_err(AuthorizationError::message),
        }
    }

    /// Admit or refuse a hybrid shared-memory request, whose frame has no
    /// credential field. A fixed token is not asked for: only a local socket
    /// or pipe server has hybrid memory, and those have no fixed token.
    pub(crate) fn authorize_without_credential(&self, peer: Peer) -> Result<Caller, &'static str> {
        match self {
            Self::Fixed { lookup, .. } => Ok(Caller::Unnamed(lookup.clone())),
            Self::Delegated { .. } => self.authorize(None, peer),
        }
    }
}

/// An admitted request's caller.
pub(crate) enum Caller {
    Unnamed(SchedulerLookup),
    Named {
        principal: Principal,
        lookup: PrincipalSchedulerLookup,
    },
}

impl Caller {
    pub(crate) fn scheduler(
        &self,
        model_id: u32,
    ) -> Option<Arc<dyn ReplicaScheduler + Send + Sync>> {
        match self {
            Self::Unnamed(lookup) => lookup(model_id),
            Self::Named { principal, lookup } => lookup(principal, model_id),
        }
    }
}

/// Compare every byte, so the time taken does not tell a caller how much of a
/// guessed token was right. Only the length shows.
fn token_matches(presented: &str, expected: &str) -> bool {
    let (presented, expected) = (presented.as_bytes(), expected.as_bytes());
    presented.len() == expected.len()
        && presented
            .iter()
            .zip(expected)
            .fold(0u8, |difference, (a, b)| difference | (a ^ b))
            == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;
    use std::sync::Mutex;

    #[derive(Debug, PartialEq, Eq)]
    struct Caller(&'static str);

    #[derive(Default)]
    struct Recorder {
        seen: Mutex<Vec<(Option<String>, Peer)>>,
    }

    impl RequestAuthorizer for Recorder {
        fn authorize(
            &self,
            credential: Option<&str>,
            peer: Peer,
        ) -> Result<Principal, AuthorizationError> {
            self.seen
                .lock()
                .unwrap()
                .push((credential.map(str::to_string), peer));
            match credential {
                Some("reader") => Ok(Principal::new(Caller("reader"))),
                Some("suspended") => Err(AuthorizationError::Forbidden),
                None if peer == Peer::Local => Ok(Principal::new(Caller("local"))),
                _ => Err(AuthorizationError::Unauthorized),
            }
        }
    }

    fn no_model() -> SchedulerLookup {
        Arc::new(|_| None)
    }

    fn admitted(result: Result<super::Caller, &'static str>) -> Option<&'static str> {
        result.err()
    }

    #[test]
    fn principal_keeps_the_runtime_identity_and_hides_it_from_debug() {
        let principal = Principal::new(Caller("reader"));
        assert_eq!(principal.downcast_ref::<Caller>(), Some(&Caller("reader")));
        assert!(principal.downcast_ref::<String>().is_none());
        assert_eq!(format!("{principal:?}"), "Principal(..)");
        assert_eq!(
            principal.clone().downcast_ref::<Caller>(),
            Some(&Caller("reader"))
        );
    }

    #[test]
    fn fixed_access_without_a_token_admits_every_request() {
        let access = Access::fixed(no_model());
        assert!(!access.checks_requests());
        assert_eq!(admitted(access.authorize(None, Peer::Local)), None);
        assert_eq!(admitted(access.authorize(Some("any"), Peer::Local)), None);
        assert_eq!(
            admitted(access.authorize_without_credential(Peer::Local)),
            None
        );
    }

    #[test]
    fn fixed_access_with_a_token_admits_only_that_token() {
        let mut access = Access::fixed(no_model());
        assert!(access.set_fixed_token(Arc::from("secret")));
        assert!(access.checks_requests());
        let remote = Peer::Tcp(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 10)));

        assert_eq!(admitted(access.authorize(Some("secret"), remote)), None);
        for wrong in [
            None,
            Some(""),
            Some("secre"),
            Some("secret "),
            Some("Secret"),
        ] {
            assert_eq!(
                admitted(access.authorize(wrong, remote)),
                Some("Unauthorized"),
                "{wrong:?}"
            );
        }
    }

    #[test]
    fn token_comparison_is_exact() {
        assert!(token_matches("", ""));
        assert!(token_matches("secret", "secret"));
        assert!(!token_matches("secret", "secreT"));
        assert!(!token_matches("secret", "secret1"));
        assert!(!token_matches("xecret", "secret"));
        assert!(!token_matches("", "secret"));
    }

    #[test]
    fn delegated_access_asks_the_authorizer_and_binds_its_principal() {
        let recorder = Arc::new(Recorder::default());
        let asked = Arc::new(Mutex::new(Vec::new()));
        let lookup: PrincipalSchedulerLookup = {
            let asked = asked.clone();
            Arc::new(move |principal, model_id| {
                let caller = principal.downcast_ref::<Caller>().expect("issued caller").0;
                asked.lock().unwrap().push((caller, model_id));
                None
            })
        };
        let mut access = Access::delegated(recorder.clone(), lookup);
        assert!(access.checks_requests());
        assert!(
            !access.set_fixed_token(Arc::from("secret")),
            "an authorizer is never combined with a fixed token"
        );
        let remote = Peer::Tcp(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 10)));

        let reader = access
            .authorize(Some("reader"), remote)
            .unwrap_or_else(|message| panic!("reader refused: {message}"));
        assert!(reader.scheduler(7).is_none());
        let local = access
            .authorize_without_credential(Peer::Local)
            .unwrap_or_else(|message| panic!("local caller refused: {message}"));
        assert!(local.scheduler(9).is_none());

        assert_eq!(
            admitted(access.authorize(Some("secret"), remote)),
            Some("Unauthorized")
        );
        assert_eq!(
            admitted(access.authorize(Some("suspended"), remote)),
            Some("Forbidden")
        );
        assert_eq!(
            admitted(access.authorize_without_credential(remote)),
            Some("Unauthorized")
        );

        assert_eq!(*asked.lock().unwrap(), vec![("reader", 7), ("local", 9)]);
        assert_eq!(
            *recorder.seen.lock().unwrap(),
            vec![
                (Some("reader".to_string()), remote),
                (None, Peer::Local),
                (Some("secret".to_string()), remote),
                (Some("suspended".to_string()), remote),
                (None, remote),
            ]
        );
    }
}
