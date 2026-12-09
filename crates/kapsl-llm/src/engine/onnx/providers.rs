//! Which ONNX Runtime execution providers this build and host can use,
//! and the provider the `fastest` policy picks from them.

use kapsl_core::{accelerator_provider_pack_installed, AcceleratorProviderPack};
use kapsl_engine_api::EngineError;
use ort::ep::ExecutionProvider;
#[cfg(target_os = "windows")]
use ort::execution_providers::DirectMLExecutionProvider;
use ort::execution_providers::{
    CUDAExecutionProvider, CoreMLExecutionProvider, OpenVINOExecutionProvider,
    ROCmExecutionProvider, TensorRTExecutionProvider,
};

pub(super) fn llm_provider_available(provider: &str) -> bool {
    match provider.trim().to_ascii_lowercase().as_str() {
        "tensorrt" => {
            accelerator_provider_pack_installed(AcceleratorProviderPack::TensorRt)
                && TensorRTExecutionProvider::default()
                    .is_available()
                    .unwrap_or(false)
        }
        "cuda" => {
            accelerator_provider_pack_installed(AcceleratorProviderPack::Cuda)
                && CUDAExecutionProvider::default()
                    .is_available()
                    .unwrap_or(false)
        }
        "coreml" | "metal" => CoreMLExecutionProvider::default()
            .is_available()
            .unwrap_or(false),
        "rocm" => {
            accelerator_provider_pack_installed(AcceleratorProviderPack::Rocm)
                && ROCmExecutionProvider::default()
                    .is_available()
                    .unwrap_or(false)
        }
        "directml" => directml_provider_available(),
        "openvino" => OpenVINOExecutionProvider::default()
            .is_available()
            .unwrap_or(false),
        "cpu" => true,
        _ => false,
    }
}

fn ort_execution_provider_available(provider: &str) -> bool {
    match provider {
        "cuda" => CUDAExecutionProvider::default()
            .is_available()
            .unwrap_or(false),
        "tensorrt" => TensorRTExecutionProvider::default()
            .is_available()
            .unwrap_or(false),
        _ => false,
    }
}

pub(super) fn validate_scoped_device_provider_with(
    provider: Option<&str>,
    provider_available: impl Fn(&str) -> bool,
) -> Result<(), String> {
    let provider = provider
        .map(str::trim)
        .filter(|provider| !provider.is_empty())
        .ok_or_else(|| {
            "scoped device allocation requires an explicit CUDA or TensorRT provider".to_string()
        })?;
    let normalized = provider.to_ascii_lowercase();
    let required = match normalized.as_str() {
        "cuda" => &["cuda"][..],
        "tensorrt" => &["tensorrt", "cuda"][..],
        _ => {
            return Err(format!(
                "scoped device allocation does not support provider `{provider}`; expected CUDA or TensorRT"
            ))
        }
    };
    if let Some(unavailable) = required
        .iter()
        .copied()
        .find(|required| !provider_available(required))
    {
        return Err(format!(
            "scoped device provider `{provider}` requires available ORT provider `{unavailable}`; CPU fallback is disabled"
        ));
    }
    Ok(())
}

pub(super) fn validate_scoped_device_provider(provider: Option<&str>) -> Result<(), EngineError> {
    validate_scoped_device_provider_with(provider, ort_execution_provider_available)
        .map_err(EngineError::backend)
}

#[cfg(target_os = "windows")]
fn directml_provider_available() -> bool {
    DirectMLExecutionProvider::default()
        .is_available()
        .unwrap_or(false)
}

#[cfg(not(target_os = "windows"))]
fn directml_provider_available() -> bool {
    false
}

pub(super) fn fastest_llm_auto_provider() -> &'static str {
    fastest_llm_auto_provider_from_available(
        llm_provider_available("cuda"),
        llm_provider_available("coreml"),
        llm_provider_available("rocm"),
        llm_provider_available("directml"),
        llm_provider_available("openvino"),
    )
}

fn fastest_llm_auto_provider_from_available(
    cuda: bool,
    coreml: bool,
    rocm: bool,
    directml: bool,
    openvino: bool,
) -> &'static str {
    if cuda {
        "cuda"
    } else if coreml {
        "coreml"
    } else if rocm {
        "rocm"
    } else if directml {
        "directml"
    } else if openvino {
        "openvino"
    } else {
        "cpu"
    }
}

#[cfg(test)]
mod provider_selection_tests {
    use super::fastest_llm_auto_provider_from_available;

    #[test]
    fn auto_provider_prefers_cuda_without_considering_tensorrt() {
        assert_eq!(
            fastest_llm_auto_provider_from_available(true, true, true, true, true),
            "cuda"
        );
    }

    #[test]
    fn auto_provider_falls_back_to_cpu_when_no_accelerator_is_available() {
        assert_eq!(
            fastest_llm_auto_provider_from_available(false, false, false, false, false),
            "cpu"
        );
    }
}
