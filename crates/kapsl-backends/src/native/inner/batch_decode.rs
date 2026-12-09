//! One decode step for every active sequence in a single batched
//! forward pass.

use crate::native::inner::{
    dtoh_sync_copy, htod_sync_copy_into, ActiveDecodeSeq, BackendInner, MAX_BATCH,
};
use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_hal::gpu_arena::{GpuBuffer, PoolAllocationClass};
use kapsl_kernels::cuda_kernels::{
    launch_batch_argmax, launch_batch_decode_rope, launch_batch_kv_write, launch_fused_swiglu,
    launch_paged_attention, launch_residual_add, launch_rms_norm, BatchArgmaxParams,
    BatchDecodeRopeParams, BatchKvWriteParams, PagedAttentionParams, RmsNormParams,
};
use std::sync::Arc;

impl BackendInner {
    // ── Batched decode step ───────────────────────────────────────────
    //
    // Processes ALL active sequences in one forward pass.
    //
    // Each seq contributes exactly one decode token.  Block tables and
    // context_len in `seqs` must already be updated for this step before
    // calling (context_len = old + 1, block for position context_len-1
    // already allocated).
    //
    // Returns one output token per sequence (in the same order).

    pub(super) fn batch_decode_compute(
        &mut self,
        seqs: &[ActiveDecodeSeq],
    ) -> Result<Vec<u32>, EngineError> {
        let b = seqs.len();
        debug_assert!(b > 0 && b <= MAX_BATCH);

        let h = self.config.hidden_size;
        let num_q = self.config.num_attention_heads;
        let num_kv = self.config.num_kv_heads();
        let hd = self.config.head_dim();
        let inter = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps as f32;
        let theta = self.config.rope_theta as f32;
        let scale = 1.0 / (hd as f32).sqrt();
        let bs = self.block_pool.block_size();
        let vocab = self.config.vocab_size;
        let e = |s: String| EngineError::backend(s);
        let blas = Arc::clone(&self.blas);

        // Upload positions (= context_len - 1) and context_lens.
        let positions_host: Vec<i32> = seqs.iter().map(|s| (s.context_len - 1) as i32).collect();
        let ctx_lens_host: Vec<i32> = seqs.iter().map(|s| s.context_len as i32).collect();
        let mut positions_device = self.batch.positions.slice_mut(..b);
        htod_sync_copy_into(&self.device, &positions_host, &mut positions_device)
            .map_err(|err| e(format!("positions upload: {err}")))?;
        let mut ctx_lens_device = self.batch.ctx_lens.slice_mut(..b);
        htod_sync_copy_into(&self.device, &ctx_lens_host, &mut ctx_lens_device)
            .map_err(|err| e(format!("ctx_lens upload: {err}")))?;

        // Embed lookup: copy one embed row per sequence into batch.hidden.
        for (i, seq) in seqs.iter().enumerate() {
            let off = seq.next_token as usize * h;
            self.device
                .memcpy_dtod(
                    &self.weights.embed_tokens.slice(off..off + h),
                    &mut self.batch.hidden.slice_mut(i * h..(i + 1) * h),
                )
                .map_err(|err| e(format!("embed: {err}")))?;
        }

        let q_dim = num_q * hd;
        let kv_dim = num_kv * hd;

        for layer_idx in 0..self.weights.layers.len() {
            let layer = &self.weights.layers[layer_idx];

            // RMS norm over B rows.
            launch_rms_norm(
                &self.device,
                &mut RmsNormParams {
                    out: &mut self.batch.norm,
                    input: self.batch.hidden.slice(..),
                    weight: &layer.input_layernorm,
                    rows: b as u32,
                    dim: h as u32,
                    eps,
                },
            )
            .map_err(e)?;

            // Q / K / V projections: [B, h] → [B, q_dim / kv_dim].
            Self::gemm(
                &blas,
                q_dim as i32,
                b as i32,
                h as i32,
                &layer.q_proj,
                h as i32,
                &self.batch.norm,
                h as i32,
                &mut self.batch.q_buf,
                q_dim as i32,
                "bQ",
            )?;
            Self::gemm(
                &blas,
                kv_dim as i32,
                b as i32,
                h as i32,
                &layer.k_proj,
                h as i32,
                &self.batch.norm,
                h as i32,
                &mut self.batch.k_buf,
                kv_dim as i32,
                "bK",
            )?;
            Self::gemm(
                &blas,
                kv_dim as i32,
                b as i32,
                h as i32,
                &layer.v_proj,
                h as i32,
                &self.batch.norm,
                h as i32,
                &mut self.batch.v_buf,
                kv_dim as i32,
                "bV",
            )?;

            // Per-sequence RoPE (each seq at its own absolute position).
            launch_batch_decode_rope(
                &self.device,
                &mut BatchDecodeRopeParams {
                    q: &mut self.batch.q_buf,
                    k: &mut self.batch.k_buf,
                    positions: &self.batch.positions,
                    batch_size: b as u32,
                    num_q_heads: num_q as u32,
                    num_kv_heads: num_kv as u32,
                    head_dim: hd as u32,
                    theta,
                },
            )
            .map_err(e)?;

            // Write K/V for each seq's current token to the paged pool.
            let mut phys_host = Vec::with_capacity(b);
            let mut pos_blk_host = Vec::with_capacity(b);
            for seq in seqs.iter() {
                let pos = seq.context_len - 1;
                phys_host.push(seq.block_tables[layer_idx][pos / bs]);
                pos_blk_host.push((pos % bs) as i32);
            }
            let phys_dev = GpuBuffer::from_host(
                &self.device,
                self.device_pool.as_ref(),
                self.pool_owner.with_class(PoolAllocationClass::BlockTable),
                &phys_host,
            )
            .map_err(|err| e(format!("phys_dev: {err}")))?;
            let pos_dev = GpuBuffer::from_host(
                &self.device,
                self.device_pool.as_ref(),
                self.pool_owner
                    .with_class(PoolAllocationClass::RequestTransient),
                &pos_blk_host,
            )
            .map_err(|err| e(format!("pos_dev: {err}")))?;

            launch_batch_kv_write(
                &self.device,
                &mut BatchKvWriteParams {
                    kv_cache: unsafe { self.block_pool.storage_mut() },
                    k: &self.batch.k_buf,
                    v: &self.batch.v_buf,
                    physical_blocks: &phys_dev,
                    pos_in_blocks: &pos_dev,
                    seq_len: b as u32,
                    num_kv_heads: num_kv as u32,
                    block_size: bs as u32,
                    head_dim: hd as u32,
                },
            )
            .map_err(e)?;

            // Build flattened batch block table [B, max_blocks_per_seq] for this layer.
            let max_blks = seqs
                .iter()
                .map(|s| s.block_tables[layer_idx].len())
                .max()
                .unwrap_or(1);
            let mut bt_host = vec![0i32; b * max_blks];
            for (i, seq) in seqs.iter().enumerate() {
                let src = &seq.block_tables[layer_idx];
                bt_host[i * max_blks..i * max_blks + src.len()].copy_from_slice(src);
            }
            let bt_dev = GpuBuffer::from_host(
                &self.device,
                self.device_pool.as_ref(),
                self.pool_owner.with_class(PoolAllocationClass::BlockTable),
                &bt_host,
            )
            .map_err(|err| e(format!("bt upload: {err}")))?;

            launch_paged_attention(
                &self.device,
                &mut PagedAttentionParams {
                    out: &mut self.batch.attn_buf,
                    q: &self.batch.q_buf,
                    kv_cache: unsafe { self.block_pool.storage() },
                    block_tables: &bt_dev,
                    context_lens: &self.batch.ctx_lens,
                    scale,
                    batch_size: b as u32,
                    num_q_heads: num_q as u32,
                    num_kv_heads: num_kv as u32,
                    head_dim: hd as u32,
                    block_size: bs as u32,
                    max_blocks_per_seq: max_blks as u32,
                },
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            Self::gemm(
                &blas,
                h as i32,
                b as i32,
                q_dim as i32,
                &layer.o_proj,
                q_dim as i32,
                &self.batch.attn_buf,
                q_dim as i32,
                &mut self.batch.o_proj,
                h as i32,
                "bO",
            )?;

            launch_residual_add(
                &self.device,
                &mut self.batch.residual,
                &self.batch.hidden,
                &self.batch.o_proj,
                (b * h) as u32,
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            launch_rms_norm(
                &self.device,
                &mut RmsNormParams {
                    out: &mut self.batch.ffn_input,
                    input: self.batch.residual.slice(..),
                    weight: &layer.post_attention_layernorm,
                    rows: b as u32,
                    dim: h as u32,
                    eps,
                },
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            Self::gemm(
                &blas,
                inter as i32,
                b as i32,
                h as i32,
                &layer.gate_proj,
                h as i32,
                &self.batch.ffn_input,
                h as i32,
                &mut self.batch.gate_buf,
                inter as i32,
                "bgate",
            )?;
            Self::gemm(
                &blas,
                inter as i32,
                b as i32,
                h as i32,
                &layer.up_proj,
                h as i32,
                &self.batch.ffn_input,
                h as i32,
                &mut self.batch.up_buf,
                inter as i32,
                "bup",
            )?;

            launch_fused_swiglu(
                &self.device,
                &mut self.batch.swiglu_buf,
                &self.batch.gate_buf,
                &self.batch.up_buf,
                (b * inter) as u32,
            )
            .map_err(e)?;

            let layer = &self.weights.layers[layer_idx];
            Self::gemm(
                &blas,
                h as i32,
                b as i32,
                inter as i32,
                &layer.down_proj,
                inter as i32,
                &self.batch.swiglu_buf,
                inter as i32,
                &mut self.batch.ffn_out,
                h as i32,
                "bdown",
            )?;

            launch_residual_add(
                &self.device,
                &mut self.batch.hidden,
                &self.batch.residual,
                &self.batch.ffn_out,
                (b * h) as u32,
            )
            .map_err(e)?;
        }

        // Final norm + LM head.
        launch_rms_norm(
            &self.device,
            &mut RmsNormParams {
                out: &mut self.batch.norm,
                input: self.batch.hidden.slice(..),
                weight: &self.weights.norm,
                rows: b as u32,
                dim: h as u32,
                eps,
            },
        )
        .map_err(e)?;

        Self::gemm(
            &blas,
            vocab as i32,
            b as i32,
            h as i32,
            &self.weights.lm_head,
            h as i32,
            &self.batch.norm,
            h as i32,
            &mut self.batch.logits,
            vocab as i32,
            "blm_head",
        )?;

        // Sampling: GPU argmax when all are greedy, CPU otherwise.
        let any_sampled = seqs.iter().any(|s| !s.sp.is_greedy());
        if !any_sampled {
            launch_batch_argmax(
                &self.device,
                &mut BatchArgmaxParams {
                    input: &self.batch.logits,
                    output: &mut self.batch.argmax,
                    batch_size: b as u32,
                    vocab_size: vocab as u32,
                },
            )
            .map_err(|s| EngineError::backend(s))?;
            let winners: Vec<u32> = dtoh_sync_copy(&self.device, &self.batch.argmax)
                .map_err(|err| e(format!("argmax dl: {err}")))?;
            Ok(winners[..b].to_vec())
        } else {
            let all_f16: Vec<f16> = dtoh_sync_copy(&self.device, &self.batch.logits)
                .map_err(|err| e(format!("logits dl: {err}")))?;
            // Collect into f32 rows, then sample each.  We can't call self.sample()
            // inside the iterator because it borrows self mutably; collect first.
            let rows: Vec<Vec<f32>> = (0..b)
                .map(|i| {
                    all_f16[i * vocab..(i + 1) * vocab]
                        .iter()
                        .map(|v| v.to_f32())
                        .collect()
                })
                .collect();
            let mut tokens = Vec::with_capacity(b);
            for (row, seq) in rows.iter().zip(seqs.iter()) {
                tokens.push(self.sample(row, &seq.sp));
            }
            Ok(tokens)
        }
    }
}
