use crate::{
    BatchingMode, BatchingPolicy, BinaryTensorPacket, CancellationToken, Engine, EngineError,
    EngineMetrics, EngineStream, ExternalDeviceMemoryReport, GenerationFinishReason,
    GenerationOutcome, InferenceRequest, MemoryAllocation, MemoryAllocationClass,
    MemoryAllocationSource, MemoryDomain, MemoryReport, OpenAiWireEndpoint, OpenAiWireFormat,
    OpenAiWireHeader, OpenAiWireHeaderName, OpenAiWireMetadata, OpenAiWireRequest,
    OpenAiWireResponseHead, OpenAiWireStreamResponse, RequestMemoryAdmission, RequestMetadata,
    TensorDtype,
};
use async_trait::async_trait;
use futures::StreamExt;
use kapsl_kv_abi::{KvBackendCapabilities, KvIntegrationTier};
use std::sync::atomic::Ordering;
use std::sync::Arc;

struct WireAdmissionTestEngine;

#[async_trait]
impl Engine for WireAdmissionTestEngine {
    async fn load(&mut self, _model_path: &std::path::Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn infer(&self, _request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Err(EngineError::backend("tensor path is not used"))
    }

    fn supports_openai_wire(&self) -> bool {
        true
    }

    async fn infer_openai_wire_stream(
        &self,
        _request: &OpenAiWireRequest,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        Ok(OpenAiWireStreamResponse {
            head: OpenAiWireResponseHead::new(200, Vec::new())?,
            body: Box::pin(futures::stream::iter(vec![
                Ok(b"first".to_vec()),
                Ok(b"second".to_vec()),
            ])),
        })
    }

    fn infer_stream(&self, _request: &InferenceRequest) -> EngineStream {
        Box::pin(futures::stream::empty())
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

#[test]
fn binary_tensor_packet_deserializes_from_data_array() {
    let payload = serde_json::json!({
        "shape": [1, 2],
        "dtype": "uint8",
        "data": [1, 2]
    });
    let packet: BinaryTensorPacket =
        serde_json::from_value(payload).expect("packet should deserialize");
    assert_eq!(packet.shape, vec![1, 2]);
    assert_eq!(packet.dtype, TensorDtype::Uint8);
    assert_eq!(packet.data, vec![1, 2]);
}

#[test]
fn binary_tensor_packet_deserializes_from_data_base64() {
    let payload = serde_json::json!({
        "shape": [1, 4],
        "dtype": "uint8",
        "data_base64": "AQIDBA=="
    });
    let packet: BinaryTensorPacket =
        serde_json::from_value(payload).expect("packet should deserialize");
    assert_eq!(packet.shape, vec![1, 4]);
    assert_eq!(packet.dtype, TensorDtype::Uint8);
    assert_eq!(packet.data, vec![1, 2, 3, 4]);
}

#[test]
fn binary_tensor_packet_serializes_json_as_data_base64() {
    let packet = BinaryTensorPacket {
        shape: vec![1, 4],
        dtype: TensorDtype::Uint8,
        data: vec![1, 2, 3, 4],
    };

    let payload = serde_json::to_value(packet).expect("packet should serialize");

    assert_eq!(payload["shape"], serde_json::json!([1, 4]));
    assert_eq!(payload["dtype"], serde_json::json!("uint8"));
    assert!(payload["data"].is_null());
    assert_eq!(payload["data_base64"], serde_json::json!("AQIDBA=="));
}

#[test]
fn binary_tensor_packet_bincode_roundtrips_raw_data_layout() {
    let packet = BinaryTensorPacket {
        shape: vec![1, 4],
        dtype: TensorDtype::Uint8,
        data: vec![1, 2, 3, 4],
    };

    let encoded = bincode::serialize(&packet).expect("packet should serialize");
    let decoded: BinaryTensorPacket =
        bincode::deserialize(&encoded).expect("packet should deserialize");

    assert_eq!(decoded.shape, packet.shape);
    assert_eq!(decoded.dtype, packet.dtype);
    assert_eq!(decoded.data, packet.data);
}

#[test]
fn binary_tensor_packet_deserializes_from_base64_alias() {
    let payload = serde_json::json!({
        "shape": [1, 3],
        "dtype": "uint8",
        "base64": "AQID"
    });
    let packet: BinaryTensorPacket =
        serde_json::from_value(payload).expect("packet should deserialize");
    assert_eq!(packet.shape, vec![1, 3]);
    assert_eq!(packet.dtype, TensorDtype::Uint8);
    assert_eq!(packet.data, vec![1, 2, 3]);
}

#[test]
fn binary_tensor_packet_rejects_both_data_and_data_base64() {
    let payload = serde_json::json!({
        "shape": [1],
        "dtype": "uint8",
        "data": [1],
        "data_base64": "AQ=="
    });
    let err = serde_json::from_value::<BinaryTensorPacket>(payload)
        .expect_err("packet should fail deserialization");
    assert!(err
        .to_string()
        .contains("only one of `data` or `data_base64`"));
}

#[test]
fn batching_policy_derives_from_legacy_capabilities() {
    assert_eq!(
        BatchingPolicy::from_legacy(1, false),
        BatchingPolicy::none()
    );

    let coalescing = BatchingPolicy::from_legacy(8, false);
    assert_eq!(coalescing.mode, BatchingMode::RequestCoalescing);
    assert_eq!(coalescing.max_requests, 8);

    let continuous = BatchingPolicy::from_legacy(1, true);
    assert_eq!(continuous.mode, BatchingMode::Continuous);
    assert_eq!(continuous.max_requests, 1);
    assert!(continuous.supports_priority);
}

#[test]
fn default_kv_capabilities_are_explicitly_unmanaged() {
    let capabilities = KvBackendCapabilities::default();
    assert_eq!(capabilities.tier, KvIntegrationTier::UnmanagedEndpoint);
    assert!(capabilities.validate().is_ok());
}

#[test]
fn inference_request_bincode_preserves_metadata_without_auth_token() {
    let metadata = RequestMetadata {
        priority: Some(0),
        max_new_tokens: Some(32),
        ..RequestMetadata::default()
    };
    let request = InferenceRequest::new(BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Float32,
        data: 1.0f32.to_ne_bytes().to_vec(),
    })
    .with_metadata(metadata);

    let encoded = bincode::serialize(&request).expect("request should serialize");
    let decoded: InferenceRequest =
        bincode::deserialize(&encoded).expect("request should deserialize");
    let decoded_metadata = decoded.metadata.expect("metadata should round-trip");

    assert_eq!(decoded_metadata.priority, Some(0));
    assert_eq!(decoded_metadata.max_new_tokens, Some(32));
    assert_eq!(decoded_metadata.auth_token, None);
}

#[test]
fn openai_wire_request_has_an_independent_bincode_layout() {
    let cancellation = CancellationToken::new();
    let mut request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        br#"{"model":"served","messages":[{"role":"user","content":"hello"}]}"#.to_vec(),
    )
    .with_session_id("principal:session")
    .with_metadata(OpenAiWireMetadata {
        request_id: Some("req-internal".to_string()),
        timeout_ms: Some(5000),
        priority: Some(1),
    });
    request.cancellation = Some(cancellation);
    request.validate(4096).unwrap();

    let encoded = bincode::serialize(&request).expect("wire request should serialize");
    let decoded: OpenAiWireRequest =
        bincode::deserialize(&encoded).expect("wire request should deserialize");
    assert_eq!(decoded.endpoint.path(), "/v1/chat/completions");
    assert_eq!(decoded.format, OpenAiWireFormat::ServerSentEvents);
    assert_eq!(decoded.body, request.body);
    assert_eq!(decoded.session_id.as_deref(), Some("principal:session"));
    assert_eq!(
        decoded.metadata.as_ref().and_then(|value| value.priority),
        Some(1)
    );
    let metadata_json = serde_json::to_value(decoded.metadata.as_ref().unwrap()).unwrap();
    assert_eq!(
        metadata_json
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<std::collections::BTreeSet<_>>(),
        ["priority", "request_id", "timeout_ms"]
            .into_iter()
            .collect()
    );
    assert!(metadata_json.get("auth_token").is_none());
    assert!(metadata_json.get("temperature").is_none());
    assert!(decoded.cancellation.is_none());
}

#[test]
fn openai_wire_headers_are_allowlisted_and_reject_response_splitting() {
    let content_type = OpenAiWireHeader::new(
        OpenAiWireHeaderName::ContentType,
        b"text/event-stream".to_vec(),
    )
    .unwrap();
    let head = OpenAiWireResponseHead::new(429, vec![content_type]).unwrap();
    head.validate().unwrap();

    assert!(OpenAiWireHeader::new(
        OpenAiWireHeaderName::RequestId,
        b"safe\r\nx-injected: true".to_vec(),
    )
    .is_err());
    assert!(OpenAiWireResponseHead::new(42, Vec::new()).is_err());
}

#[test]
fn request_memory_admission_is_one_shot_and_guard_owns_lease() {
    struct DropMarker(Arc<std::sync::atomic::AtomicUsize>);

    impl Drop for DropMarker {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let acquisitions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let releases = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let admission = RequestMemoryAdmission::new({
        let acquisitions = Arc::clone(&acquisitions);
        let releases = Arc::clone(&releases);
        move || {
            acquisitions.fetch_add(1, Ordering::SeqCst);
            Ok(DropMarker(Arc::clone(&releases)))
        }
    });

    let guard = admission
        .acquire()
        .expect("first acquisition should succeed");
    assert_eq!(acquisitions.load(Ordering::SeqCst), 1);
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    assert!(admission.acquire().is_err());
    assert_eq!(acquisitions.load(Ordering::SeqCst), 1);

    drop(guard);
    assert_eq!(releases.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn openai_wire_stream_admission_guard_lives_until_stream_drop() {
    struct DropMarker(Arc<std::sync::atomic::AtomicUsize>);

    impl Drop for DropMarker {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let releases = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let admission = RequestMemoryAdmission::new({
        let releases = Arc::clone(&releases);
        move || Ok(DropMarker(Arc::clone(&releases)))
    });
    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::ChatCompletions,
        OpenAiWireFormat::ServerSentEvents,
        b"{}".to_vec(),
    );
    let mut response = WireAdmissionTestEngine
        .infer_openai_wire_stream_with_memory_admission(&request, admission)
        .await
        .unwrap();

    assert_eq!(releases.load(Ordering::SeqCst), 0);
    assert_eq!(response.body.next().await.unwrap().unwrap(), b"first");
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    drop(response);
    assert_eq!(releases.load(Ordering::SeqCst), 1);
}

#[test]
fn memory_report_preserves_host_and_device_domains() {
    let report = MemoryReport {
        allocations: vec![
            MemoryAllocation {
                allocation_id: "session".to_string(),
                domain: MemoryDomain::Host,
                class: MemoryAllocationClass::ModelSession,
                source: MemoryAllocationSource::BackendManaged,
                bytes: 10,
            },
            MemoryAllocation {
                allocation_id: "staging".to_string(),
                domain: MemoryDomain::HostPinned {
                    provider: "cuda".to_string(),
                    device_id: Some(2),
                },
                class: MemoryAllocationClass::TransientWorkspace,
                source: MemoryAllocationSource::BackendManaged,
                bytes: 20,
            },
            MemoryAllocation {
                allocation_id: "weights".to_string(),
                domain: MemoryDomain::Cuda { device_id: 2 },
                class: MemoryAllocationClass::PersistentWeights,
                source: MemoryAllocationSource::RuntimeManaged,
                bytes: 30,
            },
        ],
    };
    assert_eq!(report.bytes_for_domain(&MemoryDomain::Host), 10);
    assert_eq!(
        report.bytes_for_domain(&MemoryDomain::Cuda { device_id: 2 }),
        30
    );
    let encoded = serde_json::to_value(&report).unwrap();
    let decoded: MemoryReport = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded, report);
}

#[test]
fn legacy_device_report_maps_without_losing_identity() {
    let report = MemoryReport::from(ExternalDeviceMemoryReport::single("weights", 4, 99));
    assert_eq!(
        report,
        MemoryReport::single(
            "weights",
            MemoryDomain::Cuda { device_id: 4 },
            MemoryAllocationClass::ExternallyOwned,
            99,
        )
    );
}

#[test]
fn legacy_serialized_allocation_defaults_to_backend_managed() {
    let allocation: MemoryAllocation = serde_json::from_value(serde_json::json!({
        "allocation_id": "legacy",
        "domain": { "kind": "host" },
        "class": "block-table",
        "bytes": 17
    }))
    .unwrap();
    assert_eq!(allocation.source, MemoryAllocationSource::BackendManaged);
    assert_eq!(allocation.class, MemoryAllocationClass::BlockTable);
}

#[test]
fn the_session_pool_figures_read_and_write_the_wire_fields() {
    use crate::SessionPoolMetrics;

    let mut metrics = EngineMetrics::default();
    assert_eq!(metrics.session_pool(), SessionPoolMetrics::default());

    let pool = SessionPoolMetrics {
        total: 4,
        idle: 1,
        waits_total: 7,
        wait_seconds_total: 0.25,
    };
    metrics.set_session_pool(pool);
    assert_eq!(metrics.session_pool(), pool);

    // The JSON keys are the ones backend packs already report.
    let wire = serde_json::to_value(&metrics).unwrap();
    assert_eq!(wire["onnx_session_pool_total"], 4);
    assert_eq!(wire["onnx_session_pool_idle"], 1);
    assert_eq!(wire["onnx_session_pool_waits_total"], 7);
    assert_eq!(wire["onnx_session_pool_wait_seconds_total"], 0.25);
    assert!(wire.get("session_pool").is_none());
    let read: EngineMetrics = serde_json::from_value(wire).unwrap();
    assert_eq!(read.session_pool(), pool);
}

#[test]
fn a_generation_outcome_reaches_every_clone_of_the_request_handle() {
    let caller = CancellationToken::new();
    let backend = caller.clone();
    assert_eq!(caller.generation(), None);

    backend.report_generation(GenerationOutcome::new(
        GenerationFinishReason::Length,
        12,
        8,
    ));
    let outcome = caller.generation().expect("reported outcome");
    assert_eq!(outcome.finish_reason, GenerationFinishReason::Length);
    assert_eq!((outcome.prompt_tokens, outcome.completion_tokens), (12, 8));
    assert!(
        !caller.is_cancelled(),
        "a report does not cancel the request"
    );

    // A second run of the same request replaces the report.
    backend.report_generation(GenerationOutcome::new(GenerationFinishReason::Stop, 12, 3));
    assert_eq!(
        caller.generation().map(|outcome| outcome.completion_tokens),
        Some(3)
    );
    assert_eq!(CancellationToken::new().generation(), None);
}

#[test]
fn a_generation_outcome_has_a_stable_json_form() {
    let outcome = GenerationOutcome::new(GenerationFinishReason::Length, 12, 8);
    let json = serde_json::json!({
        "finish_reason": "length",
        "prompt_tokens": 12,
        "completion_tokens": 8
    });
    assert_eq!(serde_json::to_value(outcome).unwrap(), json);
    assert_eq!(
        serde_json::from_value::<GenerationOutcome>(json).unwrap(),
        outcome
    );
}
