//! Prefill: the forward pass over a whole prompt, writing its KV
//! blocks.

use crate::native::inner::{dtoh_sync_copy, BackendInner};
use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_hal::gpu_arena::{GpuBuffer, PoolAllocationClass};
use kapsl_kernels::cuda_kernels::{
    launch_argmax, launch_batch_kv_write, launch_batch_rope, launch_fused_swiglu,
    launch_prefill_attention, launch_residual_add, launch_rms_norm, ArgmaxParams,
    BatchKvWriteParams, BatchRopeParams, PrefillAttnParams, RmsNormParams,
};
use std::sync::Arc;

impl BackendInner {
    // ── Batch prefill ─────────────────────────────────────────────────

    fn prefill_compute(
        &mut self,
        token_ids: &[u32],
        start_position: u32,
        block_tables: &[Vec<i32>],
    ) -> Result<(), EngineError> {
        let n = token_ids.len();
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

        self.ensure_prefill_scratch(n)?;

        for (i, &tok) in token_ids.iter().enumerate() {
            let off = tok as usize * h;
            self.device
                .memcpy_dtod(
                    &self.weights.embed_tokens.slice(off..off + h),
                    &mut self.prefill.hidden.slice_mut(i * h..(i + 1) * h),
                )
                .map_err(|err| e(format!("embed: {err}")))?;
        }

        let pos_in_blk_host: Vec<i32> = (0..n).map(|p| (p % block_size) as i32).collect();
        // Upload once — pos_in_block is the same for every layer.
        let pos_dev = GpuBuffer::from_host(
            &self.device,
            self.device_pool.as_ref(),
            self.pool_owner
                .with_class(PoolAllocationClass::RequestTransient),
            &pos_in_blk_host,
        )
        .map_err(|err| e(format!("pos_dev: {err}")))?;

        let blas = Arc::clone(&self.blas);
        for layer_idx in 0..self.weights.layers.len() {
            let layer = &self.weights.layers[layer_idx];

            launch_rms_norm(
                &self.device,
                &mut RmsNormParams {
                    out: &mut self.prefill.norm,
                    input: self.prefill.hidden.slice(..),
                    weight: &layer.input_layernorm,
                    rows: n as u32,
                    dim: h as u32,
                    eps,
                },
            )
            .map_err(e)?;

            Self::gemm(
                &blas,
                (num_q * head_dim) as i32,
                n as i32,
                h as i32,
                &layer.q_proj,
                h as i32,
                &self.prefill.norm,
                h as i32,
                &mut self.prefill.q_all,
                (num_q * head_dim) as i32,
                "Q",
            )?;
            Self::gemm(
                &blas,
                (num_kv * head_dim) as i32,
                n as i32,
                h as i32,
                &layer.k_proj,
                h as i32,
                &self.prefill.norm,
                h as i32,
                &mut self.prefill.k_all,
                (num_kv * head_dim) as i32,
                "K",
            )?;
            Self::gemm(
                &blas,
                (num_kv * head_dim) as i32,
                n as i32,
                h as i32,
                &layer.v_proj,
                h as i32,
                &self.prefill.norm,
                h as i32,
                &mut self.prefill.v_all,
                (num_kv * head_dim) as i32,
                "V",
            )?;

            launch_batch_rope(
                &self.device,
                &mut BatchRopeParams {
                    q: &mut self.prefill.q_all,
                    k: &mut self.prefill.k_all,
                    seq_len: n as u32,
                    num_q_heads: num_q as u32,
                    num_kv_heads: num_kv as u32,
                    head_dim: head_dim as u32,
                    position_offset: start_position,
                    theta: rope_theta,
                },
            )
            .map_err(e)?;

            let phys_host = (0..n)
                .map(|pos| block_tables[layer_idx][pos / block_size])
                .collect::<Vec<i32>>();
            let phys_dev = GpuBuffer::from_host(
                &self.device,
                self.device_pool.as_ref(),
                self.pool_owner.with_class(PoolAllocationClass::BlockTable),
                &phys_host,
            )
            .map_err(|err| EngineError::backend(format!("phys_dev: {err}")))?;

            launch_batch_kv_write(
                &self.device,
                &mut BatchKvWriteParams {
                    kv_cache: unsafe { self.block_pool.storage_mut() },
                    k: &self.prefill.k_all,
                    v: &self.prefill.v_all,
                    physical_blocks: &phys_dev,
                    pos_in_blocks: &pos_dev,
                    seq_len: n as u32,
                    num_kv_heads: num_kv as u32,
                    block_size: block_size as u32,
                    head_dim: head_dim as u32,
                },
            )
            .map_err(e)?;

            launch_prefill_attention(
                &self.device,
                &mut PrefillAttnParams {
                    out: &mut self.prefill.attn_out,
                    q: &self.prefill.q_all,
                    k: &self.prefill.k_all,
                    v: &self.prefill.v_all,
                    scale,
                    seq_len: n as u32,
                    num_q_heads: num_q as u32,
                    num_kv_heads: num_kv as u32,
                    head_dim: head_dim as u32,
                },
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            Self::gemm(
                &blas,
                h as i32,
                n as i32,
                (num_q * head_dim) as i32,
                &layer.o_proj,
                (num_q * head_dim) as i32,
                &self.prefill.attn_out,
                (num_q * head_dim) as i32,
                &mut self.prefill.o_out,
                h as i32,
                "O",
            )?;

            launch_residual_add(
                &self.device,
                &mut self.prefill.residual,
                &self.prefill.hidden,
                &self.prefill.o_out,
                (n * h) as u32,
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            launch_rms_norm(
                &self.device,
                &mut RmsNormParams {
                    out: &mut self.prefill.ffn_input,
                    input: self.prefill.residual.slice(..),
                    weight: &layer.post_attention_layernorm,
                    rows: n as u32,
                    dim: h as u32,
                    eps,
                },
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            Self::gemm(
                &blas,
                inter as i32,
                n as i32,
                h as i32,
                &layer.gate_proj,
                h as i32,
                &self.prefill.ffn_input,
                h as i32,
                &mut self.prefill.gate_out,
                inter as i32,
                "gate",
            )?;
            Self::gemm(
                &blas,
                inter as i32,
                n as i32,
                h as i32,
                &layer.up_proj,
                h as i32,
                &self.prefill.ffn_input,
                h as i32,
                &mut self.prefill.up_out,
                inter as i32,
                "up",
            )?;

            launch_fused_swiglu(
                &self.device,
                &mut self.prefill.swiglu_out,
                &self.prefill.gate_out,
                &self.prefill.up_out,
                (n * inter) as u32,
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            Self::gemm(
                &blas,
                h as i32,
                n as i32,
                inter as i32,
                &layer.down_proj,
                inter as i32,
                &self.prefill.swiglu_out,
                inter as i32,
                &mut self.prefill.ffn_out,
                h as i32,
                "down",
            )?;

            launch_residual_add(
                &self.device,
                &mut self.prefill.hidden,
                &self.prefill.residual,
                &self.prefill.ffn_out,
                (n * h) as u32,
            )
            .map_err(e)?;
        }

        let last_off = (n - 1) * h;
        launch_rms_norm(
            &self.device,
            &mut RmsNormParams {
                out: &mut self.norm_buf,
                input: self.prefill.hidden.slice(last_off..last_off + h),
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

    pub(super) fn forward_prefill_greedy(
        &mut self,
        token_ids: &[u32],
        start_position: u32,
        block_tables: &[Vec<i32>],
    ) -> Result<u32, EngineError> {
        let vocab = self.config.vocab_size;
        let e = |s: String| EngineError::backend(s);
        self.prefill_compute(token_ids, start_position, block_tables)?;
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
            .map_err(|err| e(format!("argmax dl: {err}")))?;
        Ok(ids[0])
    }

    pub(super) fn forward_prefill(
        &mut self,
        token_ids: &[u32],
        start_position: u32,
        block_tables: &[Vec<i32>],
    ) -> Result<Vec<f32>, EngineError> {
        let e = |s: String| EngineError::backend(s);
        self.prefill_compute(token_ids, start_position, block_tables)?;
        let f16v: Vec<f16> = dtoh_sync_copy(&self.device, &self.logits_buf)
            .map_err(|err| e(format!("logits dl: {err}")))?;
        Ok(f16v.iter().map(|v| v.to_f32()).collect())
    }
}
