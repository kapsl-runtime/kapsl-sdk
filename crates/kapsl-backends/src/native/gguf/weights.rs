//! Model weights on the device: fp16 or still-quantized tensors per
//! layer, and their upload from a loaded GGUF file.

use cudarc::driver::CudaStream;
use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_hal::gpu_arena::{GpuBuffer, GpuDevicePool, PoolOwner};
use kapsl_loader::weights::DType;
use kapsl_loader::TensorData;
use std::sync::Arc;

// ── GPU weights ──────────────────────────────────────────────────────────

/// A weight matrix on the GPU — either fp16 or in a native quantized format.
pub(super) enum GpuWeight {
    F16(GpuBuffer<f16>),
    Q8_0(GpuBuffer<u8>),
    Q4_K(GpuBuffer<u8>),
}

impl GpuWeight {
    fn byte_len(&self) -> usize {
        match self {
            Self::F16(value) => value.len() * std::mem::size_of::<f16>(),
            Self::Q8_0(value) | Self::Q4_K(value) => value.len(),
        }
    }
}

pub(super) struct GpuLayerWeights {
    // Norm weights are element-wise scalars — always f16.
    pub(super) input_layernorm: GpuBuffer<f16>,
    pub(super) post_attention_layernorm: GpuBuffer<f16>,
    // Projection weights may be quantized.
    pub(super) q_proj: GpuWeight,
    pub(super) k_proj: GpuWeight,
    pub(super) v_proj: GpuWeight,
    pub(super) o_proj: GpuWeight,
    pub(super) gate_proj: GpuWeight,
    pub(super) up_proj: GpuWeight,
    pub(super) down_proj: GpuWeight,
}

pub(super) struct GpuModelWeights {
    pub(super) embed_tokens: GpuBuffer<f16>,
    pub(super) layers: Vec<GpuLayerWeights>,
    pub(super) norm: GpuBuffer<f16>,
    pub(super) lm_head: GpuBuffer<f16>,
}

impl GpuLayerWeights {
    fn byte_len(&self) -> usize {
        (self.input_layernorm.len() + self.post_attention_layernorm.len())
            * std::mem::size_of::<f16>()
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.o_proj.byte_len()
            + self.gate_proj.byte_len()
            + self.up_proj.byte_len()
            + self.down_proj.byte_len()
    }
}

impl GpuModelWeights {
    pub(super) fn byte_len(&self) -> usize {
        (self.embed_tokens.len() + self.norm.len() + self.lm_head.len())
            * std::mem::size_of::<f16>()
            + self
                .layers
                .iter()
                .map(GpuLayerWeights::byte_len)
                .sum::<usize>()
    }
}

fn upload_f16(
    device: &Arc<CudaStream>,
    pool: Option<&Arc<GpuDevicePool>>,
    owner: PoolOwner,
    t: &TensorData,
) -> Result<GpuBuffer<f16>, EngineError> {
    GpuBuffer::from_host(device, pool, owner, &t.to_f16_vec())
        .map_err(|e| EngineError::backend(format!("GPU upload f16: {e}")))
}

fn upload_weight(
    device: &Arc<CudaStream>,
    pool: Option<&Arc<GpuDevicePool>>,
    owner: PoolOwner,
    t: &TensorData,
) -> Result<GpuWeight, EngineError> {
    match t.dtype {
        DType::Q8_0 => GpuBuffer::from_host(device, pool, owner, &t.bytes)
            .map(GpuWeight::Q8_0)
            .map_err(|e| EngineError::backend(format!("GPU upload Q8_0: {e}"))),
        DType::Q4_K => GpuBuffer::from_host(device, pool, owner, &t.bytes)
            .map(GpuWeight::Q4_K)
            .map_err(|e| EngineError::backend(format!("GPU upload Q4_K: {e}"))),
        _ => upload_f16(device, pool, owner, t).map(GpuWeight::F16),
    }
}

pub(super) fn upload_weights(
    device: &Arc<CudaStream>,
    pool: Option<&Arc<GpuDevicePool>>,
    owner: PoolOwner,
    w: &kapsl_loader::ModelWeights,
) -> Result<GpuModelWeights, EngineError> {
    let embed_tokens = upload_f16(device, pool, owner, &w.embed_tokens)?;
    let norm = upload_f16(device, pool, owner, &w.norm)?;
    let lm_head = upload_f16(device, pool, owner, &w.lm_head)?;
    let mut layers = Vec::with_capacity(w.layers.len());
    for (i, l) in w.layers.iter().enumerate() {
        log::info!("[gguf-native] Uploading layer {}/{}", i + 1, w.layers.len());
        layers.push(GpuLayerWeights {
            input_layernorm: upload_f16(device, pool, owner, &l.input_layernorm)?,
            post_attention_layernorm: upload_f16(device, pool, owner, &l.post_attention_layernorm)?,
            q_proj: upload_weight(device, pool, owner, &l.q_proj)?,
            k_proj: upload_weight(device, pool, owner, &l.k_proj)?,
            v_proj: upload_weight(device, pool, owner, &l.v_proj)?,
            o_proj: upload_weight(device, pool, owner, &l.o_proj)?,
            gate_proj: upload_weight(device, pool, owner, &l.gate_proj)?,
            up_proj: upload_weight(device, pool, owner, &l.up_proj)?,
            down_proj: upload_weight(device, pool, owner, &l.down_proj)?,
        });
    }
    Ok(GpuModelWeights {
        embed_tokens,
        layers,
        norm,
        lm_head,
    })
}
