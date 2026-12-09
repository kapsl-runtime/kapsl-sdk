//! Model weights on the device: the per-layer tensors, the bytes a
//! model is planned to hold, and upload from safetensors or from
//! staged fp16 data.

use crate::native::inner::{StagedF16Weights, MAX_BATCH};
use cudarc::driver::CudaStream;
use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_hal::gpu_arena::{GpuBuffer, GpuDevicePool, PoolOwner};
use kapsl_loader::{ModelConfig, ModelWeights, TensorData};
use std::path::Path;
use std::sync::Arc;

// ── GPU weights ──────────────────────────────────────────────────────

pub(super) struct GpuLayerWeights {
    pub(super) input_layernorm: GpuBuffer<f16>,
    pub(super) q_proj: GpuBuffer<f16>,
    pub(super) k_proj: GpuBuffer<f16>,
    pub(super) v_proj: GpuBuffer<f16>,
    pub(super) o_proj: GpuBuffer<f16>,
    pub(super) post_attention_layernorm: GpuBuffer<f16>,
    pub(super) gate_proj: GpuBuffer<f16>,
    pub(super) up_proj: GpuBuffer<f16>,
    pub(super) down_proj: GpuBuffer<f16>,
}

pub(super) struct GpuModelWeights {
    pub(super) embed_tokens: GpuBuffer<f16>,
    pub(super) layers: Vec<GpuLayerWeights>,
    pub(super) norm: GpuBuffer<f16>,
    pub(super) lm_head: GpuBuffer<f16>,
}

impl GpuLayerWeights {
    fn byte_len(&self) -> usize {
        [
            self.input_layernorm.len(),
            self.q_proj.len(),
            self.k_proj.len(),
            self.v_proj.len(),
            self.o_proj.len(),
            self.post_attention_layernorm.len(),
            self.gate_proj.len(),
            self.up_proj.len(),
            self.down_proj.len(),
        ]
        .into_iter()
        .sum::<usize>()
            * std::mem::size_of::<f16>()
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

pub(super) fn planned_weight_bytes(model_path: &Path) -> Result<usize, EngineError> {
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or(model_path)
    };
    let mut bytes = 0usize;
    for entry in std::fs::read_dir(dir)
        .map_err(|e| EngineError::backend(format!("read model directory: {e}")))?
    {
        let entry = entry.map_err(|e| EngineError::backend(format!("read model entry: {e}")))?;
        if entry.path().extension().and_then(|value| value.to_str()) == Some("safetensors") {
            bytes = bytes.saturating_add(
                entry
                    .metadata()
                    .map_err(|e| EngineError::backend(format!("stat safetensors shard: {e}")))?
                    .len() as usize,
            );
        }
    }
    Ok(bytes)
}

pub(super) fn planned_kv_bytes(model_path: &Path) -> Result<usize, EngineError> {
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or(model_path)
    };
    let config = ModelConfig::from_model_dir(dir)
        .map_err(|error| EngineError::backend(format!("read model config: {error}")))?;
    let block_size = 16usize;
    let blocks_per_sequence = config.max_position_embeddings.div_ceil(block_size);
    let blocks = config
        .num_hidden_layers
        .saturating_mul(MAX_BATCH)
        .saturating_mul(blocks_per_sequence);
    Ok(blocks
        .saturating_mul(2)
        .saturating_mul(config.num_kv_heads())
        .saturating_mul(block_size)
        .saturating_mul(config.head_dim())
        .saturating_mul(std::mem::size_of::<f16>()))
}

fn upload_tensor(
    device: &Arc<CudaStream>,
    pool: Option<&Arc<GpuDevicePool>>,
    owner: PoolOwner,
    t: &TensorData,
) -> Result<GpuBuffer<f16>, EngineError> {
    GpuBuffer::from_host(device, pool, owner, &t.to_f16_vec())
        .map_err(|e| EngineError::backend(format!("GPU upload: {e}")))
}

fn upload_f16(
    device: &Arc<CudaStream>,
    pool: Option<&Arc<GpuDevicePool>>,
    owner: PoolOwner,
    v: &[f16],
) -> Result<GpuBuffer<f16>, EngineError> {
    GpuBuffer::from_host(device, pool, owner, v)
        .map_err(|e| EngineError::backend(format!("GPU upload: {e}")))
}

pub(super) fn upload_staged(
    device: &Arc<CudaStream>,
    pool: Option<&Arc<GpuDevicePool>>,
    owner: PoolOwner,
    s: &StagedF16Weights,
) -> Result<GpuModelWeights, EngineError> {
    let embed_tokens = upload_f16(device, pool, owner, &s.embed_tokens)?;
    let norm = upload_f16(device, pool, owner, &s.norm)?;
    let lm_head = upload_f16(device, pool, owner, &s.lm_head)?;
    let mut layers = Vec::with_capacity(s.layers.len());
    for (i, l) in s.layers.iter().enumerate() {
        log::info!("Uploading staged layer {}/{}", i + 1, s.layers.len());
        layers.push(GpuLayerWeights {
            input_layernorm: upload_f16(device, pool, owner, &l.input_layernorm)?,
            q_proj: upload_f16(device, pool, owner, &l.q_proj)?,
            k_proj: upload_f16(device, pool, owner, &l.k_proj)?,
            v_proj: upload_f16(device, pool, owner, &l.v_proj)?,
            o_proj: upload_f16(device, pool, owner, &l.o_proj)?,
            post_attention_layernorm: upload_f16(device, pool, owner, &l.post_attention_layernorm)?,
            gate_proj: upload_f16(device, pool, owner, &l.gate_proj)?,
            up_proj: upload_f16(device, pool, owner, &l.up_proj)?,
            down_proj: upload_f16(device, pool, owner, &l.down_proj)?,
        });
    }
    Ok(GpuModelWeights {
        embed_tokens,
        layers,
        norm,
        lm_head,
    })
}

pub(super) fn upload_weights(
    device: &Arc<CudaStream>,
    pool: Option<&Arc<GpuDevicePool>>,
    owner: PoolOwner,
    w: &ModelWeights,
) -> Result<GpuModelWeights, EngineError> {
    let embed_tokens = upload_tensor(device, pool, owner, &w.embed_tokens)?;
    let norm = upload_tensor(device, pool, owner, &w.norm)?;
    let lm_head = upload_tensor(device, pool, owner, &w.lm_head)?;
    let mut layers = Vec::with_capacity(w.layers.len());
    for (i, l) in w.layers.iter().enumerate() {
        log::info!("Uploading layer {}/{}", i + 1, w.layers.len());
        layers.push(GpuLayerWeights {
            input_layernorm: upload_tensor(device, pool, owner, &l.input_layernorm)?,
            q_proj: upload_tensor(device, pool, owner, &l.q_proj)?,
            k_proj: upload_tensor(device, pool, owner, &l.k_proj)?,
            v_proj: upload_tensor(device, pool, owner, &l.v_proj)?,
            o_proj: upload_tensor(device, pool, owner, &l.o_proj)?,
            post_attention_layernorm: upload_tensor(
                device,
                pool,
                owner,
                &l.post_attention_layernorm,
            )?,
            gate_proj: upload_tensor(device, pool, owner, &l.gate_proj)?,
            up_proj: upload_tensor(device, pool, owner, &l.up_proj)?,
            down_proj: upload_tensor(device, pool, owner, &l.down_proj)?,
        });
    }
    Ok(GpuModelWeights {
        embed_tokens,
        layers,
        norm,
        lm_head,
    })
}
