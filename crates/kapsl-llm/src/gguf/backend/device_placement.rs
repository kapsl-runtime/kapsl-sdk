//! Which devices a GGUF model occupies: llama.cpp's device list and the
//! planned and measured memory rows per device.

use crate::gguf_backend::{global_gguf_backend, ContextMemory, GGUF_N_GPU_LAYERS_ENV};
use crate::gguf_placement::{
    allocation_id_for, engine_devices, host_weights_counted_once, place_bytes, plan_rows,
    DeviceBytes, EngineDeviceInfo, LlamaDeviceInfo, LlamaDeviceKind, PlacementReport, PlanInput,
};
use kapsl_engine_api::{
    EngineError, MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource,
};
use llama_cpp_2::model::LlamaModel;
use std::path::Path;

/// llama.cpp's devices as placement sees them.
#[cfg(feature = "gguf")]
pub(super) fn llama_device_list() -> Vec<LlamaDeviceInfo> {
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .map(|device| LlamaDeviceInfo {
            name: device.name,
            backend: device.backend,
            kind: match device.device_type {
                llama_cpp_2::LlamaBackendDeviceType::Cpu => LlamaDeviceKind::Cpu,
                llama_cpp_2::LlamaBackendDeviceType::Accelerator => LlamaDeviceKind::Accelerator,
                llama_cpp_2::LlamaBackendDeviceType::Gpu => LlamaDeviceKind::Gpu,
                llama_cpp_2::LlamaBackendDeviceType::IntegratedGpu => {
                    LlamaDeviceKind::IntegratedGpu
                }
                _ => LlamaDeviceKind::Other,
            },
            pci_bus_id: device.pci_bus_id,
            unified_memory: device.unified_memory,
        })
        .collect()
}

/// `KAPSL_GGUF_N_GPU_LAYERS` as a number, when set and valid.
#[cfg(feature = "gguf")]
fn configured_n_gpu_layers() -> Option<u32> {
    std::env::var(GGUF_N_GPU_LAYERS_ENV)
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
}

/// The llama device expected to hold the offloaded layers of a model created for
/// engine device `engine_device_id`; `None` when the model stays on the CPU.
#[cfg(feature = "gguf")]
fn primary_llama_device(
    all: &[LlamaDeviceInfo],
    engine: &[EngineDeviceInfo],
    engine_device_id: usize,
) -> Option<usize> {
    if configured_n_gpu_layers() == Some(0) {
        return None;
    }
    #[cfg(feature = "gguf-cuda")]
    {
        crate::gguf_placement::select_cuda_llama_device(all, engine, engine_device_id).ok()
    }
    #[cfg(not(feature = "gguf-cuda"))]
    {
        let _ = (engine, engine_device_id);
        all.iter().position(|device| {
            matches!(
                device.kind,
                LlamaDeviceKind::Gpu | LlamaDeviceKind::IntegratedGpu
            )
        })
    }
}

/// Memory rows (`class`, `domain`, `bytes`, allocation id) for a placement
/// report, one row per domain and class; ids follow `allocation_id_for`.
#[cfg(feature = "gguf")]
pub(super) fn allocations_from_placement(
    report: &PlacementReport,
    weights_id: &str,
    kv_id: &str,
    scratch_id: &str,
) -> Vec<MemoryAllocation> {
    report
        .rows
        .iter()
        .map(|row| {
            let base = match row.class {
                MemoryAllocationClass::PersistentWeights => weights_id,
                MemoryAllocationClass::KvCache => kv_id,
                _ => scratch_id,
            };
            MemoryAllocation {
                allocation_id: allocation_id_for(base, &report.rows, row),
                domain: row.domain.clone(),
                class: row.class,
                source: MemoryAllocationSource::BackendManaged,
                bytes: row.bytes,
            }
        })
        .collect()
}

/// Planned rows for a model that has not been loaded, classified with the
/// same rules as the reported rows: the offloaded fraction of weights and KV
/// goes to the primary device's domain, the rest to the host.
#[cfg(feature = "gguf")]
pub(super) fn planned_gguf_placement(
    device_id: usize,
    model_path: &Path,
    weights: usize,
    kv: usize,
    scratch: usize,
) -> Result<PlacementReport, EngineError> {
    // llama.cpp enumerates its devices only once the backend is initialized.
    let _backend = global_gguf_backend()?;
    let devices = llama_device_list();
    let engine = engine_devices();
    let n_layers = kapsl_loader::gguf_loader::GgufFile::open(model_path)
        .ok()
        .and_then(|file| file.extract_config().ok())
        .map(|config| config.num_hidden_layers)
        .unwrap_or(1)
        .max(1);
    let primary = primary_llama_device(&devices, &engine, device_id);
    let report = plan_rows(
        primary,
        &devices,
        &engine,
        Some(device_id),
        PlanInput {
            weights,
            kv,
            scratch,
            n_layers,
            n_gpu_layers: configured_n_gpu_layers(),
        },
    );
    for warning in &report.warnings {
        log::warn!("[gguf] {warning}");
    }
    Ok(report)
}

/// Where a loaded model's memory physically lives right now: weights, KV
/// cache and compute buffers per llama device (plus the host-resident
/// remainder), mapped to memory domains by `gguf_placement`.
#[cfg(feature = "gguf")]
pub(super) fn actual_gguf_placement(
    device_id: usize,
    model: &LlamaModel,
    context: &ContextMemory,
) -> PlacementReport {
    let devices = llama_device_list();
    let named = |rows: &[(String, u64)], name: &str| {
        rows.iter()
            .find(|(n, _)| n == name)
            .map(|(_, bytes)| *bytes)
            .unwrap_or(0)
    };
    let weights = model.device_memory();
    let per_device: Vec<(usize, DeviceBytes)> = weights
        .iter()
        .filter_map(|(name, weight_bytes)| {
            let index = devices.iter().position(|d| &d.name == name)?;
            Some((
                index,
                DeviceBytes {
                    weights: *weight_bytes,
                    kv: named(&context.kv, name),
                    compute: named(&context.compute, name),
                },
            ))
        })
        .collect();
    let device_weights = weights
        .iter()
        .map(|(_, bytes)| *bytes)
        .fold(0u64, u64::saturating_add);
    let model_tensor_bytes = model.size();
    let host_weights =
        host_weights_counted_once(context.host.0, model_tensor_bytes, device_weights);
    if host_weights < context.host.0 {
        log::info!(
            "[gguf] host weights counted once: {} -> {} bytes (model tensors {}, on devices {})",
            context.host.0,
            host_weights,
            model_tensor_bytes,
            device_weights
        );
    }
    let report = place_bytes(
        &devices,
        &engine_devices(),
        Some(device_id),
        &per_device,
        (host_weights, context.host.1, context.host.2),
    );
    for warning in &report.warnings {
        log::warn!("[gguf] {warning}");
    }
    report
}
