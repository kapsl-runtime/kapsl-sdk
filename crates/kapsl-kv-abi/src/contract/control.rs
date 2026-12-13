//! Transport-neutral KV coordinator request and response protocol.

use super::*;

/// One newline-delimited JSON request sent from a backend adapter to Kapsl's
/// KV coordinator. The envelope keeps version negotiation and correlation
/// independent of the transport (Unix socket, TCP, or an in-process codec).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvControlRequestEnvelope {
    pub abi_version: KvAbiVersion,
    pub request_id: String,
    #[serde(flatten)]
    pub request: KvControlRequest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "operation")]
pub enum KvControlRequest {
    Register {
        registration: KvParticipantRegistration,
    },
    Attach {
        participant_id: String,
        attachment: KvSharedPoolAttachment,
    },
    Activate {
        participant_id: String,
        participant_epoch: u64,
    },
    Reserve {
        participant_id: String,
        request: KvReserveRequest,
    },
    Commit {
        participant_id: String,
        request: KvCommitRequest,
    },
    Touch {
        participant_id: String,
        lease_id: String,
    },
    Heartbeat {
        participant_id: String,
    },
    Release {
        participant_id: String,
        lease_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        completion: Option<KvReleaseCompletion>,
    },
    Detach {
        participant_id: String,
        request: KvSharedPoolDetachRequest,
    },
    ResizePoll {
        participant_id: String,
        request: KvResizePollRequest,
    },
    ResizeAck {
        participant_id: String,
        request: KvResizeAckRequest,
    },
    /// Ask the host to set memory aside for a KV backing before the
    /// participant that will own it registers (ABI 1.7).
    ReserveProvisional {
        request: KvProvisionalGrantRequest,
    },
    /// Give back the provisional grants of one participant base that no
    /// registration has consumed (ABI 1.7).
    CancelProvisional {
        participant_base: String,
    },
    /// Ask how many blocks of `bytes_per_block` the sizes of a pool that
    /// resizes live in `memory_domains` must be a multiple of (ABI 1.7). A
    /// launcher asks before it sizes the candidates of an elastic
    /// provisional grant.
    LiveResizeAlignment {
        memory_domains: BTreeSet<KvMemoryDomain>,
        bytes_per_block: u64,
    },
}

impl KvControlRequest {
    /// The oldest version a participant must speak to send this request.
    pub fn minimum_abi_version(&self) -> KvAbiVersion {
        match self {
            Self::ReserveProvisional { .. }
            | Self::CancelProvisional { .. }
            | Self::LiveResizeAlignment { .. } => KV_PROVISIONAL_GRANT_ABI_VERSION,
            _ => KvAbiVersion::new(KAPSL_KV_ABI_VERSION.major, 0),
        }
    }

    pub fn validate(&self) -> Result<(), KvContractError> {
        match self {
            Self::Register { registration } => registration.validate(),
            Self::Attach {
                participant_id,
                attachment,
            } => {
                validate_participant_id(participant_id)?;
                attachment.validate()
            }
            Self::Activate {
                participant_id,
                participant_epoch,
            } => {
                validate_participant_id(participant_id)?;
                if *participant_epoch == 0 {
                    return Err(KvContractError::invalid_request(
                        "participant_epoch must be non-zero",
                    ));
                }
                Ok(())
            }
            Self::Reserve {
                participant_id,
                request,
            } => {
                validate_participant_id(participant_id)?;
                request.validate()
            }
            Self::Commit {
                participant_id,
                request,
            } => {
                validate_participant_id(participant_id)?;
                request.validate()
            }
            Self::Touch {
                participant_id,
                lease_id,
            } => {
                validate_participant_id(participant_id)?;
                if lease_id.trim().is_empty() {
                    return Err(KvContractError::invalid_request(
                        "lease_id must not be empty",
                    ));
                }
                Ok(())
            }
            Self::Release {
                participant_id,
                lease_id,
                completion,
            } => {
                validate_participant_id(participant_id)?;
                if lease_id.trim().is_empty() {
                    return Err(KvContractError::invalid_request(
                        "lease_id must not be empty",
                    ));
                }
                if let Some(completion) = completion {
                    completion.validate()?;
                }
                Ok(())
            }
            Self::Heartbeat { participant_id } => validate_participant_id(participant_id),
            Self::Detach {
                participant_id,
                request,
            } => {
                validate_participant_id(participant_id)?;
                request.validate()
            }
            Self::ResizePoll {
                participant_id,
                request,
            } => {
                validate_participant_id(participant_id)?;
                request.validate()
            }
            Self::ResizeAck {
                participant_id,
                request,
            } => {
                validate_participant_id(participant_id)?;
                request.validate()
            }
            Self::ReserveProvisional { request } => request.validate(),
            Self::CancelProvisional { participant_base } => {
                if participant_base.trim().is_empty() || participant_base.contains(':') {
                    return Err(KvContractError::invalid_request(
                        "participant_base must be non-empty without ':'",
                    ));
                }
                Ok(())
            }
            Self::LiveResizeAlignment {
                memory_domains,
                bytes_per_block,
            } => {
                if memory_domains.is_empty() || *bytes_per_block == 0 {
                    return Err(KvContractError::invalid_request(
                        "live resize alignment needs memory domains and a block size",
                    ));
                }
                memory_domains.iter().try_for_each(KvMemoryDomain::validate)
            }
        }
    }
}

fn validate_participant_id(participant_id: &str) -> Result<(), KvContractError> {
    if participant_id.trim().is_empty() {
        Err(KvContractError::invalid_request(
            "participant_id must not be empty",
        ))
    } else {
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvControlResponseEnvelope {
    pub abi_version: KvAbiVersion,
    pub request_id: String,
    #[serde(flatten)]
    pub response: KvControlResponse,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "result")]
pub enum KvControlResponse {
    Registered {
        receipt: KvRegistrationReceipt,
    },
    Lease {
        lease: KvLease,
    },
    Resize {
        pending: bool,
        #[serde(default)]
        operations: Vec<KvPoolResizeOperation>,
    },
    Ack,
    /// The answer to `reserve_provisional`.
    ProvisionalGrant {
        grant: KvProvisionalGrant,
    },
    /// The answer to `live_resize_alignment`.
    LiveResizeAlignment {
        block_count: u64,
    },
    Error {
        error: KvContractError,
    },
}

/// Validate and dispatch one transport-decoded control request. Transport
/// servers should always serialize the returned envelope, including contract
/// errors, so clients retain request correlation and machine-readable causes.
///
/// The response carries the version negotiated with the request (see
/// [`KvAbiVersion::negotiate`]), so a participant built for an older minor
/// keeps receiving its own version. A rejected version is answered with this
/// host's version.
pub fn dispatch_control_request(
    coordinator: &(impl KvCoordinator + ?Sized),
    envelope: KvControlRequestEnvelope,
) -> KvControlResponseEnvelope {
    let response_version = KAPSL_KV_ABI_VERSION
        .negotiate(envelope.abi_version)
        .unwrap_or(KAPSL_KV_ABI_VERSION);
    let request_id = envelope.request_id;
    let response = if request_id.trim().is_empty() {
        Err(KvContractError::invalid_request(
            "control request_id must not be empty",
        ))
    } else if !KAPSL_KV_ABI_VERSION.accepts(envelope.abi_version) {
        Err(KvContractError::VersionMismatch {
            host: KAPSL_KV_ABI_VERSION,
            participant: envelope.abi_version,
        })
    } else if !envelope
        .abi_version
        .accepts(envelope.request.minimum_abi_version())
    {
        Err(KvContractError::invalid_request(format!(
            "this operation requires KV ABI {}.{} or later",
            envelope.request.minimum_abi_version().major,
            envelope.request.minimum_abi_version().minor
        )))
    } else if let Err(error) = envelope.request.validate() {
        Err(error)
    } else {
        match envelope.request {
            KvControlRequest::Register { registration } => coordinator
                .register(&registration)
                .map(|receipt| KvControlResponse::Registered { receipt }),
            KvControlRequest::Attach {
                participant_id,
                attachment,
            } => coordinator
                .attach(&participant_id, &attachment)
                .map(|()| KvControlResponse::Ack),
            KvControlRequest::Activate {
                participant_id,
                participant_epoch,
            } => coordinator
                .activate(&participant_id, participant_epoch)
                .map(|()| KvControlResponse::Ack),
            KvControlRequest::Reserve {
                participant_id,
                request,
            } => coordinator
                .reserve(&participant_id, &request)
                .map(|lease| KvControlResponse::Lease { lease }),
            KvControlRequest::Commit {
                participant_id,
                request,
            } => coordinator
                .commit(&participant_id, &request)
                .map(|()| KvControlResponse::Ack),
            KvControlRequest::Touch {
                participant_id,
                lease_id,
            } => coordinator
                .touch(&participant_id, &lease_id)
                .map(|()| KvControlResponse::Ack),
            KvControlRequest::Heartbeat { participant_id } => coordinator
                .heartbeat(&participant_id)
                .map(|()| KvControlResponse::Ack),
            KvControlRequest::Release {
                participant_id,
                lease_id,
                completion,
            } => coordinator
                .release(&participant_id, &lease_id, completion.as_ref())
                .map(|()| KvControlResponse::Ack),
            KvControlRequest::Detach {
                participant_id,
                request,
            } => coordinator
                .detach(&participant_id, &request)
                .map(|()| KvControlResponse::Ack),
            KvControlRequest::ResizePoll {
                participant_id,
                request,
            } => coordinator
                .poll_resize(&participant_id, &request)
                .and_then(|result| {
                    result.validate()?;
                    Ok(KvControlResponse::Resize {
                        pending: result.pending,
                        operations: result.operations,
                    })
                }),
            KvControlRequest::ResizeAck {
                participant_id,
                request,
            } => coordinator
                .ack_resize(&participant_id, &request)
                .map(|()| KvControlResponse::Ack),
            KvControlRequest::ReserveProvisional { request } => {
                coordinator.reserve_provisional(&request).and_then(|grant| {
                    grant.validate()?;
                    if grant.selected_candidate_index as usize >= request.candidates.len() {
                        return Err(KvContractError::Internal {
                            message: "the host selected a candidate the request does not have"
                                .to_string(),
                        });
                    }
                    Ok(KvControlResponse::ProvisionalGrant { grant })
                })
            }
            KvControlRequest::CancelProvisional { participant_base } => coordinator
                .cancel_provisional(&participant_base)
                .map(|()| KvControlResponse::Ack),
            KvControlRequest::LiveResizeAlignment {
                memory_domains,
                bytes_per_block,
            } => coordinator
                .live_resize_alignment(&memory_domains, bytes_per_block)
                .and_then(|block_count| {
                    if block_count == 0 {
                        return Err(KvContractError::Internal {
                            message: "the host answered a live resize alignment of zero blocks"
                                .to_string(),
                        });
                    }
                    Ok(KvControlResponse::LiveResizeAlignment { block_count })
                }),
        }
    }
    .unwrap_or_else(|error| KvControlResponse::Error { error });

    KvControlResponseEnvelope {
        abi_version: response_version,
        request_id,
        response,
    }
}
