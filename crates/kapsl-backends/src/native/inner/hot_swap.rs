//! Hot swap: weights converted to fp16 ahead of time on the host, and
//! their activation in place of the loaded model.

use crate::native::inner::{upload_staged, BackendInner};
use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_hal::gpu_arena::PoolAllocationClass;
use kapsl_loader::{ModelConfig, ModelWeights};
use std::sync::atomic::Ordering;

// ── Pre-converted f16 weights (staging) ───────────────────────────────

pub(super) struct StagedF16Weights {
    config: ModelConfig,
    pub(super) embed_tokens: Vec<f16>,
    pub(super) norm: Vec<f16>,
    pub(super) lm_head: Vec<f16>,
    pub(super) layers: Vec<StagedF16Layer>,
}

pub(super) struct StagedF16Layer {
    pub(super) input_layernorm: Vec<f16>,
    pub(super) q_proj: Vec<f16>,
    pub(super) k_proj: Vec<f16>,
    pub(super) v_proj: Vec<f16>,
    pub(super) o_proj: Vec<f16>,
    pub(super) post_attention_layernorm: Vec<f16>,
    pub(super) gate_proj: Vec<f16>,
    pub(super) up_proj: Vec<f16>,
    pub(super) down_proj: Vec<f16>,
}

impl BackendInner {
    // ── Hot-swap ──────────────────────────────────────────────────────

    pub(super) fn to_staged(w: ModelWeights) -> StagedF16Weights {
        StagedF16Weights {
            config: w.config,
            embed_tokens: w.embed_tokens.to_f16_vec(),
            norm: w.norm.to_f16_vec(),
            lm_head: w.lm_head.to_f16_vec(),
            layers: w
                .layers
                .into_iter()
                .map(|l| StagedF16Layer {
                    input_layernorm: l.input_layernorm.to_f16_vec(),
                    q_proj: l.q_proj.to_f16_vec(),
                    k_proj: l.k_proj.to_f16_vec(),
                    v_proj: l.v_proj.to_f16_vec(),
                    o_proj: l.o_proj.to_f16_vec(),
                    post_attention_layernorm: l.post_attention_layernorm.to_f16_vec(),
                    gate_proj: l.gate_proj.to_f16_vec(),
                    up_proj: l.up_proj.to_f16_vec(),
                    down_proj: l.down_proj.to_f16_vec(),
                })
                .collect(),
        }
    }

    pub(super) fn activate_staged(&mut self) -> Result<(), EngineError> {
        let staged = self
            .staged
            .take()
            .ok_or_else(|| EngineError::backend("no model staged; call stage() first"))?;

        let sc = &staged.config;
        let cc = &self.config;
        if sc.num_hidden_layers != cc.num_hidden_layers
            || sc.hidden_size != cc.hidden_size
            || sc.num_attention_heads != cc.num_attention_heads
        {
            return Err(EngineError::backend(format!(
                "staged model architecture mismatch: \
                 layers {}/{}, hidden {}/{}, heads {}/{}",
                sc.num_hidden_layers,
                cc.num_hidden_layers,
                sc.hidden_size,
                cc.hidden_size,
                sc.num_attention_heads,
                cc.num_attention_heads,
            )));
        }

        log::info!("NativeBackend: activating staged weights (PCIe transfer only)…");
        let new_weights = upload_staged(
            &self.device,
            self.device_pool.as_ref(),
            self.pool_owner
                .with_class(PoolAllocationClass::PersistentWeights),
            &staged,
        )?;
        self.external_weight_bytes
            .store(new_weights.byte_len(), Ordering::Release);
        self.weights = new_weights;
        self.config = staged.config;

        let all_bts: Vec<_> = self
            .sessions
            .values()
            .map(|s| s.block_tables.clone())
            .collect();
        for bt in all_bts {
            self.free_block_tables(&bt);
        }
        self.sessions.clear();
        log::info!("NativeBackend: swap complete");
        Ok(())
    }
}
