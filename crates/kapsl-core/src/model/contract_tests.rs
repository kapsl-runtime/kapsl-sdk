//! Tests for the model contract.

use super::*;

fn manifest(
    framework: &str,
    format: Option<&str>,
    model_type: Option<&str>,
    task: Option<&str>,
) -> Manifest {
    Manifest {
        project_name: "m".into(),
        framework: framework.into(),
        version: "1.0.0".into(),
        created_at: "0".into(),
        model_file: "model.bin".into(),
        format: format.map(str::to_string),
        model_type: model_type.map(str::to_string),
        task: task.map(str::to_string),
        metadata: None,
        hardware_requirements: Default::default(),
        cron_jobs: Vec::new(),
    }
}

fn contract(format: &str, model_type: &str, task: &str) -> ModelContract {
    ModelContract {
        format: format.into(),
        model_type: model_type.into(),
        task: task.into(),
    }
}

#[test]
fn legacy_frameworks_fill_every_axis() {
    for (framework, expected) in [
        ("gguf", contract("gguf", "causal-lm", "generate")),
        ("llm", contract("onnx", "causal-lm", "generate")),
        ("onnx", contract("onnx", "opaque", "forward")),
        ("native", contract("safetensors", "opaque", "forward")),
        ("safetensors", contract("safetensors", "opaque", "forward")),
    ] {
        assert_eq!(
            ModelContract::from_manifest(&manifest(framework, None, None, None)),
            expected,
            "{framework}"
        );
    }
}

#[test]
fn explicit_axes_win_and_are_normalised() {
    let declared = manifest("gguf", Some(" GGUF "), Some("Embedding"), None);
    assert_eq!(
        ModelContract::from_manifest(&declared),
        contract("gguf", "embedding", "embed")
    );
}

#[test]
fn a_contract_no_built_in_backend_knows_is_kept_as_declared() {
    let declared = manifest("", Some("kapsl-fake"), Some("fake-echo"), Some("generate"));
    let contract = ModelContract::from_manifest(&declared);
    assert_eq!(
        contract,
        self::contract("kapsl-fake", "fake-echo", "generate")
    );
    assert_eq!(contract.validate(), Ok(()));
}

#[test]
fn validate_refuses_values_a_pack_manifest_cannot_list() {
    assert!(contract("gguf", "causal-lm", "generate").validate().is_ok());
    let error = contract("py torch", "opaque", "forward")
        .validate()
        .unwrap_err();
    assert!(error.starts_with("format `py torch`"), "{error}");
    assert!(contract("onnx", "", "forward").validate().is_err());
    assert!(contract("onnx", "opaque", "-forward").validate().is_err());
}

#[test]
fn display_names_every_axis() {
    assert_eq!(
        contract("gguf", "causal-lm", "generate").to_string(),
        "format=gguf model_type=causal-lm task=generate"
    );
}
