//! Provisional KV grants (ABI 1.7): what a backend sends before its
//! participant registers, and how a host answers.

use super::*;
use std::sync::Mutex;

fn candidate(block_count: u64, effective_target_concurrency: u64) -> KvProvisionalCandidate {
    KvProvisionalCandidate {
        block_count,
        bytes_per_block: 4096,
        effective_target_concurrency,
    }
}

fn request() -> KvProvisionalGrantRequest {
    KvProvisionalGrantRequest {
        participant_base: "kapsl-echo-7-0".to_string(),
        backend: "vllm".to_string(),
        model_fingerprint: "sha256:model".to_string(),
        geometry_digest: format!("sha256:{}", "a".repeat(64)),
        adapter_profile: KvAdapterProfile {
            adapter_id: "kapsl-vllm".to_string(),
            adapter_version: "1.0.0".to_string(),
            backend_version: "0.9.2".to_string(),
            profile_id: "paged-attention".to_string(),
        },
        capacity_pool_id: "pool-0".to_string(),
        group_ids: BTreeSet::from(["attention".to_string()]),
        memory_domains: cuda_domains().into_iter().collect(),
        candidates: vec![candidate(64, 4), candidate(32, 2)],
        maximum_block_count: None,
        stripe_count: None,
        ttl_ms: 60_000,
    }
}

fn proof() -> KvProvisioningGrant {
    KvProvisioningGrant {
        token: "kvg1_token".to_string(),
        geometry_digest: request().geometry_digest,
        authority_generation: 3,
        expires_at_unix_ms: 1_800_000_000_000,
    }
}

/// A host that grants the candidate it is told to, and records what it was
/// asked to cancel. `None` leaves both operations at the trait's default.
struct GrantCoordinator {
    selected: Option<u32>,
    cancelled: Mutex<Vec<String>>,
}

impl GrantCoordinator {
    fn selecting(selected: Option<u32>) -> Self {
        Self {
            selected,
            cancelled: Mutex::default(),
        }
    }
}

impl KvCoordinator for GrantCoordinator {
    fn register(
        &self,
        registration: &KvParticipantRegistration,
    ) -> Result<KvRegistrationReceipt, KvContractError> {
        Ok(KvRegistrationReceipt::opaque(
            registration.participant_id.clone(),
            1,
        ))
    }

    fn reserve(&self, _: &str, _: &KvReserveRequest) -> Result<KvLease, KvContractError> {
        Err(KvContractError::unsupported("reserve"))
    }

    fn commit(&self, _: &str, _: &KvCommitRequest) -> Result<(), KvContractError> {
        Err(KvContractError::unsupported("commit"))
    }

    fn touch(&self, _: &str, _: &str) -> Result<(), KvContractError> {
        Err(KvContractError::unsupported("touch"))
    }

    fn heartbeat(&self, _: &str) -> Result<(), KvContractError> {
        Ok(())
    }

    fn release(
        &self,
        _: &str,
        _: &str,
        _: Option<&KvReleaseCompletion>,
    ) -> Result<(), KvContractError> {
        Err(KvContractError::unsupported("release"))
    }

    fn reserve_provisional(
        &self,
        _request: &KvProvisionalGrantRequest,
    ) -> Result<KvProvisionalGrant, KvContractError> {
        match self.selected {
            Some(selected_candidate_index) => Ok(KvProvisionalGrant {
                proof: proof(),
                selected_candidate_index,
            }),
            None => Err(KvContractError::unsupported("reserve_provisional")),
        }
    }

    fn live_resize_alignment(
        &self,
        _memory_domains: &BTreeSet<KvMemoryDomain>,
        bytes_per_block: u64,
    ) -> Result<u64, KvContractError> {
        match self.selected {
            // A 2 MiB granule, as CUDA VMM maps.
            Some(_) => Ok((2 << 20) / bytes_per_block),
            None => Err(KvContractError::unsupported("live_resize_alignment")),
        }
    }

    fn cancel_provisional(&self, participant_base: &str) -> Result<(), KvContractError> {
        if self.selected.is_none() {
            return Err(KvContractError::unsupported("cancel_provisional"));
        }
        self.cancelled
            .lock()
            .unwrap()
            .push(participant_base.to_string());
        Ok(())
    }
}

fn dispatch(
    coordinator: &GrantCoordinator,
    abi_version: KvAbiVersion,
    request: KvControlRequest,
) -> KvControlResponseEnvelope {
    dispatch_control_request(
        coordinator,
        KvControlRequestEnvelope {
            abi_version,
            request_id: "rpc-1".to_string(),
            request,
        },
    )
}

fn invalid_request(response: KvControlResponse) -> String {
    match response {
        KvControlResponse::Error {
            error: KvContractError::InvalidRequest { message },
        } => message,
        other => panic!("expected an invalid request, got {other:?}"),
    }
}

#[test]
fn provisional_grants_are_the_newest_part_of_the_abi() {
    assert_eq!(KV_PROVISIONAL_GRANT_ABI_VERSION, KvAbiVersion::new(1, 7));
    assert!(KAPSL_KV_ABI_VERSION.accepts(KV_PROVISIONAL_GRANT_ABI_VERSION));
}

#[test]
fn a_provisional_request_travels_in_the_flat_control_envelope() {
    let envelope = KvControlRequestEnvelope {
        abi_version: KAPSL_KV_ABI_VERSION,
        request_id: "rpc-7".to_string(),
        request: KvControlRequest::ReserveProvisional { request: request() },
    };
    let value = serde_json::to_value(&envelope).expect("serialize");
    assert_eq!(value["operation"], "reserve_provisional");
    assert_eq!(value["request"]["participant_base"], "kapsl-echo-7-0");
    assert_eq!(value["request"]["candidates"][1]["block_count"], 32);
    assert_eq!(value["request"]["ttl_ms"], 60_000);
    // A contiguous, fixed-size backing names neither of the elastic fields.
    let fields = value["request"].as_object().unwrap();
    assert!(!fields.contains_key("maximum_block_count"));
    assert!(!fields.contains_key("stripe_count"));
    let decoded: KvControlRequestEnvelope = serde_json::from_value(value).expect("deserialize");
    assert_eq!(decoded, envelope);

    let cancel = serde_json::to_value(KvControlRequestEnvelope {
        abi_version: KAPSL_KV_ABI_VERSION,
        request_id: "rpc-8".to_string(),
        request: KvControlRequest::CancelProvisional {
            participant_base: "kapsl-echo-7-0".to_string(),
        },
    })
    .expect("serialize");
    assert_eq!(cancel["operation"], "cancel_provisional");
    assert_eq!(cancel["participant_base"], "kapsl-echo-7-0");

    let answer = serde_json::to_value(KvControlResponse::ProvisionalGrant {
        grant: KvProvisionalGrant {
            proof: proof(),
            selected_candidate_index: 1,
        },
    })
    .expect("serialize");
    assert_eq!(answer["result"], "provisional_grant");
    assert_eq!(answer["grant"]["selected_candidate_index"], 1);
    assert_eq!(answer["grant"]["proof"]["token"], "kvg1_token");
}

#[test]
fn a_provisional_request_must_describe_one_exact_backing() {
    request().validate().expect("the base request is valid");
    let mut elastic = request();
    elastic.maximum_block_count = Some(128);
    elastic.stripe_count = Some(4);
    elastic
        .validate()
        .expect("a striped elastic request is valid");

    let refused = |edit: fn(&mut KvProvisionalGrantRequest), needle: &str| {
        let mut request = request();
        edit(&mut request);
        match request.validate() {
            Err(KvContractError::InvalidRequest { message }) => {
                assert!(message.contains(needle), "{message}")
            }
            other => panic!("expected `{needle}`, got {other:?}"),
        }
    };
    refused(
        |r| r.participant_base = "base:0".to_string(),
        "participant_base",
    );
    refused(|r| r.participant_base = " ".to_string(), "participant_base");
    refused(|r| r.backend.clear(), "identity");
    refused(|r| r.group_ids.clear(), "identity");
    refused(|r| r.memory_domains.clear(), "identity");
    refused(|r| r.geometry_digest = "sha256:abc".to_string(), "digest");
    refused(
        |r| r.geometry_digest = format!("sha256:{}", "A".repeat(64)),
        "digest",
    );
    refused(|r| r.ttl_ms = 999, "ttl_ms");
    refused(|r| r.ttl_ms = 3_600_001, "ttl_ms");
    refused(|r| r.candidates.clear(), "at least one");
    refused(|r| r.candidates[1].block_count = 64, "strictly decrease");
    refused(|r| r.candidates[1].bytes_per_block = 8192, "one block size");
    refused(
        |r| r.candidates[1].effective_target_concurrency = 8,
        "strictly decrease",
    );
    refused(|r| r.candidates[0].block_count = 0, "positive");
    refused(|r| r.candidates[0].block_count = u64::MAX, "overflow-safe");
    refused(|r| r.maximum_block_count = Some(63), "maximum_block_count");
    refused(|r| r.stripe_count = Some(4), "striped");
    refused(
        |r| {
            r.maximum_block_count = Some(128);
            r.stripe_count = Some(1);
        },
        "striped",
    );
    refused(
        |r| {
            r.maximum_block_count = Some(128);
            r.stripe_count = Some(3);
        },
        "striped",
    );

    let mut profile = request();
    profile.adapter_profile.adapter_id.clear();
    assert!(profile.validate().is_err());
}

#[test]
fn a_host_answers_with_the_candidate_it_charged() {
    let host = GrantCoordinator::selecting(Some(1));
    let granted = dispatch(
        &host,
        KAPSL_KV_ABI_VERSION,
        KvControlRequest::ReserveProvisional { request: request() },
    );
    assert_eq!(granted.abi_version, KAPSL_KV_ABI_VERSION);
    assert_eq!(
        granted.response,
        KvControlResponse::ProvisionalGrant {
            grant: KvProvisionalGrant {
                proof: proof(),
                selected_candidate_index: 1,
            },
        }
    );

    let cancelled = dispatch(
        &host,
        KAPSL_KV_ABI_VERSION,
        KvControlRequest::CancelProvisional {
            participant_base: "kapsl-echo-7-0".to_string(),
        },
    );
    assert_eq!(cancelled.response, KvControlResponse::Ack);
    assert_eq!(*host.cancelled.lock().unwrap(), ["kapsl-echo-7-0"]);

    // A candidate the request does not have is the host's mistake.
    let confused = dispatch(
        &GrantCoordinator::selecting(Some(2)),
        KAPSL_KV_ABI_VERSION,
        KvControlRequest::ReserveProvisional { request: request() },
    );
    assert!(matches!(
        confused.response,
        KvControlResponse::Error {
            error: KvContractError::Internal { .. }
        }
    ));
}

#[test]
fn a_launcher_learns_the_alignment_of_an_elastic_pool() {
    let host = GrantCoordinator::selecting(Some(0));
    let alignment = |memory_domains: BTreeSet<KvMemoryDomain>, bytes_per_block: u64| {
        dispatch(
            &host,
            KAPSL_KV_ABI_VERSION,
            KvControlRequest::LiveResizeAlignment {
                memory_domains,
                bytes_per_block,
            },
        )
        .response
    };
    let cuda: BTreeSet<KvMemoryDomain> = cuda_domains().into_iter().collect();

    assert_eq!(
        alignment(cuda.clone(), 4096),
        KvControlResponse::LiveResizeAlignment { block_count: 512 }
    );
    let answer = serde_json::to_value(alignment(cuda.clone(), 4096)).expect("serialize");
    assert_eq!(answer["result"], "live_resize_alignment");
    assert_eq!(answer["block_count"], 512);

    let request = serde_json::to_value(KvControlRequest::LiveResizeAlignment {
        memory_domains: cuda.clone(),
        bytes_per_block: 4096,
    })
    .expect("serialize");
    assert_eq!(request["operation"], "live_resize_alignment");
    assert_eq!(request["bytes_per_block"], 4096);

    for response in [alignment(BTreeSet::new(), 4096), alignment(cuda.clone(), 0)] {
        let message = invalid_request(response);
        assert!(message.contains("live resize alignment"), "{message}");
    }
    // A block larger than the granule would round to no blocks at all.
    assert!(matches!(
        alignment(cuda, 4 << 20),
        KvControlResponse::Error {
            error: KvContractError::Internal { .. }
        }
    ));
}

#[test]
fn requests_are_checked_before_they_reach_the_host() {
    let host = GrantCoordinator::selecting(Some(0));
    let mut empty = request();
    empty.candidates.clear();
    let message = invalid_request(
        dispatch(
            &host,
            KAPSL_KV_ABI_VERSION,
            KvControlRequest::ReserveProvisional { request: empty },
        )
        .response,
    );
    assert!(message.contains("at least one"), "{message}");

    let message = invalid_request(
        dispatch(
            &host,
            KAPSL_KV_ABI_VERSION,
            KvControlRequest::CancelProvisional {
                participant_base: "base:0".to_string(),
            },
        )
        .response,
    );
    assert!(message.contains("participant_base"), "{message}");
    assert!(host.cancelled.lock().unwrap().is_empty());
}

#[test]
fn a_host_without_provisional_grants_says_so() {
    let host = GrantCoordinator::selecting(None);
    for (request, operation) in [
        (
            KvControlRequest::ReserveProvisional { request: request() },
            "reserve_provisional",
        ),
        (
            KvControlRequest::CancelProvisional {
                participant_base: "kapsl-echo-7-0".to_string(),
            },
            "cancel_provisional",
        ),
        (
            KvControlRequest::LiveResizeAlignment {
                memory_domains: cuda_domains().into_iter().collect(),
                bytes_per_block: 4096,
            },
            "live_resize_alignment",
        ),
    ] {
        assert_eq!(
            dispatch(&host, KAPSL_KV_ABI_VERSION, request).response,
            KvControlResponse::Error {
                error: KvContractError::unsupported(operation),
            }
        );
    }
}

#[test]
fn a_1_6_participant_cannot_ask_for_a_provisional_grant() {
    let v1_6 = KvAbiVersion::new(1, 6);
    let host = GrantCoordinator::selecting(Some(0));
    let refused = dispatch(
        &host,
        v1_6,
        KvControlRequest::ReserveProvisional { request: request() },
    );
    // The answer still carries the participant's own version.
    assert_eq!(refused.abi_version, v1_6);
    let message = invalid_request(refused.response);
    assert!(message.contains("requires KV ABI 1.7"), "{message}");

    // Everything a 1.6 participant could already send is served as before.
    let heartbeat = dispatch(
        &host,
        v1_6,
        KvControlRequest::Heartbeat {
            participant_id: "vllm-0".to_string(),
        },
    );
    assert_eq!(
        (heartbeat.abi_version, heartbeat.response),
        (v1_6, KvControlResponse::Ack)
    );
}
