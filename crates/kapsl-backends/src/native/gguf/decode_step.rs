//! One decode step for one sequence.

use crate::gguf_native::inner::{dtoh_sync_copy, htod_sync_copy_into, BackendInner};
use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_kernels::cuda_kernels::{
    launch_argmax, launch_fused_swiglu, launch_paged_attention, launch_residual_add,
    launch_rms_norm, ArgmaxParams, PagedAttentionParams, RmsNormParams,
};
use std::sync::Arc;

impl BackendInner {
    // ── Single-token decode ───────────────────────────────────────────────

    fn one_token_compute(
        &mut self,
        token_id: u32,
        block_tables: &[Vec<i32>],
        context_len: usize,
        position: u32,
    ) -> Result<(), EngineError> {
        let h = self.config.hidden_size;
        let num_q = self.config.num_attention_heads;
        let num_kv = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let inter = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps as f32;
        let rope_theta = self.config.rope_theta as f32;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let block_size = self.block_pool.block_size();
        let vocab = self.config.vocab_size;
        let e = |s: String| EngineError::backend(s);

        let embed_off = token_id as usize * h;
        self.device
            .memcpy_dtod(
                &self.weights.embed_tokens.slice(embed_off..embed_off + h),
                &mut self.hidden_buf,
            )
            .map_err(|err| e(format!("embed: {err}")))?;

        htod_sync_copy_into(
            &self.device,
            &[context_len as i32],
            &mut self.ctx_scalar_buf,
        )
        .map_err(|err| e(format!("ctx_dev: {err}")))?;

        let pos_in_seq = context_len - 1;
        let pos_in_block = pos_in_seq % block_size;
        self.sync_gpu_block_tables(block_tables)?;

        let q_dim = num_q * head_dim;
        let kv_dim = num_kv * head_dim;
        let blas = Arc::clone(&self.blas);

        for layer_idx in 0..self.weights.layers.len() {
            let layer = &self.weights.layers[layer_idx];

            launch_rms_norm(
                &self.device,
                &mut RmsNormParams {
                    out: &mut self.norm_buf,
                    input: self.hidden_buf.slice(..),
                    weight: &layer.input_layernorm,
                    rows: 1,
                    dim: h as u32,
                    eps,
                },
            )
            .map_err(e)?;

            Self::gemm_w(
                &self.device,
                &blas,
                q_dim as i32,
                1,
                h as i32,
                &layer.q_proj,
                &self.norm_buf,
                &mut self.q_buf,
                "Q",
            )?;
            Self::gemm_w(
                &self.device,
                &blas,
                kv_dim as i32,
                1,
                h as i32,
                &layer.k_proj,
                &self.norm_buf,
                &mut self.k_buf,
                "K",
            )?;
            Self::gemm_w(
                &self.device,
                &blas,
                kv_dim as i32,
                1,
                h as i32,
                &layer.v_proj,
                &self.norm_buf,
                &mut self.v_buf,
                "V",
            )?;

            use kapsl_kernels::cuda_kernels::{launch_rope, RopeParams};
            launch_rope(
                &self.device,
                &mut RopeParams {
                    q: &mut self.q_buf,
                    k: &mut self.k_buf,
                    num_q_heads: num_q as u32,
                    num_kv_heads: num_kv as u32,
                    head_dim: head_dim as u32,
                    position,
                    theta: rope_theta,
                },
            )
            .map_err(e)?;

            use kapsl_kernels::cuda_kernels::{launch_kv_write, KvWriteParams};
            let physical_block = block_tables[layer_idx][pos_in_seq / block_size];
            launch_kv_write(
                &self.device,
                &mut KvWriteParams {
                    kv_cache: unsafe { self.block_pool.storage_mut() },
                    k_vec: &self.k_buf,
                    v_vec: &self.v_buf,
                    physical_block: physical_block as u32,
                    pos_in_block: pos_in_block as u32,
                    num_kv_heads: num_kv as u32,
                    block_size: block_size as u32,
                    head_dim: head_dim as u32,
                },
            )
            .map_err(e)?;

            let max_blocks = self.gpu_block_tables[layer_idx].len() as u32;
            launch_paged_attention(
                &self.device,
                &mut PagedAttentionParams {
                    out: &mut self.attn_buf,
                    q: &self.q_buf,
                    kv_cache: unsafe { self.block_pool.storage() },
                    block_tables: &self.gpu_block_tables[layer_idx],
                    context_lens: &self.ctx_scalar_buf,
                    scale,
                    batch_size: 1,
                    num_q_heads: num_q as u32,
                    num_kv_heads: num_kv as u32,
                    head_dim: head_dim as u32,
                    block_size: block_size as u32,
                    max_blocks_per_seq: max_blocks,
                },
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            Self::gemm_w(
                &self.device,
                &blas,
                h as i32,
                1,
                q_dim as i32,
                &layer.o_proj,
                &self.attn_buf,
                &mut self.o_proj_buf,
                "O",
            )?;

            launch_residual_add(
                &self.device,
                &mut self.residual_buf,
                &self.hidden_buf,
                &self.o_proj_buf,
                h as u32,
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            launch_rms_norm(
                &self.device,
                &mut RmsNormParams {
                    out: &mut self.ffn_input_buf,
                    input: self.residual_buf.slice(..),
                    weight: &layer.post_attention_layernorm,
                    rows: 1,
                    dim: h as u32,
                    eps,
                },
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            Self::gemm_w(
                &self.device,
                &blas,
                inter as i32,
                1,
                h as i32,
                &layer.gate_proj,
                &self.ffn_input_buf,
                &mut self.gate_buf,
                "gate",
            )?;
            Self::gemm_w(
                &self.device,
                &blas,
                inter as i32,
                1,
                h as i32,
                &layer.up_proj,
                &self.ffn_input_buf,
                &mut self.up_buf,
                "up",
            )?;

            launch_fused_swiglu(
                &self.device,
                &mut self.swiglu_buf,
                &self.gate_buf,
                &self.up_buf,
                inter as u32,
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            Self::gemm_w(
                &self.device,
                &blas,
                h as i32,
                1,
                inter as i32,
                &layer.down_proj,
                &self.swiglu_buf,
                &mut self.ffn_out_buf,
                "down",
            )?;

            launch_residual_add(
                &self.device,
                &mut self.hidden_buf,
                &self.residual_buf,
                &self.ffn_out_buf,
                h as u32,
            )
            .map_err(e)?;
        }

        launch_rms_norm(
            &self.device,
            &mut RmsNormParams {
                out: &mut self.norm_buf,
                input: self.hidden_buf.slice(..),
                weight: &self.weights.norm,
                rows: 1,
                dim: h as u32,
                eps,
            },
        )
        .map_err(e)?;

        Self::gemm(
            &blas,
            vocab as i32,
            1,
            h as i32,
            &self.weights.lm_head,
            h as i32,
            &self.norm_buf,
            h as i32,
            &mut self.logits_buf,
            vocab as i32,
            "lm_head",
        )?;

        Ok(())
    }

    pub(super) fn forward_one_token(
        &mut self,
        token_id: u32,
        block_tables: &[Vec<i32>],
        context_len: usize,
        position: u32,
    ) -> Result<Vec<f32>, EngineError> {
        self.one_token_compute(token_id, block_tables, context_len, position)?;
        let f16v: Vec<f16> = dtoh_sync_copy(&self.device, &self.logits_buf)
            .map_err(|err| EngineError::backend(format!("logits dl: {err}")))?;
        Ok(f16v.iter().map(|v| v.to_f32()).collect())
    }

    pub(super) fn forward_one_token_greedy(
        &mut self,
        token_id: u32,
        block_tables: &[Vec<i32>],
        context_len: usize,
        position: u32,
    ) -> Result<u32, EngineError> {
        let vocab = self.config.vocab_size;
        self.one_token_compute(token_id, block_tables, context_len, position)?;
        launch_argmax(
            &self.device,
            &mut ArgmaxParams {
                input: &self.logits_buf,
                output: &mut self.argmax_buf,
                vocab_size: vocab as u32,
            },
        )
        .map_err(|s| EngineError::backend(s))?;
        let ids: Vec<u32> = dtoh_sync_copy(&self.device, &self.argmax_buf)
            .map_err(|err| EngineError::backend(format!("argmax dl: {err}")))?;
        Ok(ids[0])
    }
}
