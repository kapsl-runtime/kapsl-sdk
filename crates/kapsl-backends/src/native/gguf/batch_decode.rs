//! One decode step for every active sequence in a single batched
//! forward pass.

use crate::gguf_native::inner::{dtoh_sync_copy, BackendInner};
use kapsl_engine_api::EngineError;
use kapsl_hal::gpu_arena::{GpuBuffer, PoolAllocationClass};
use kapsl_kernels::cuda_kernels::{
    launch_batch_argmax, launch_batch_decode_rope, launch_batch_kv_write, launch_fused_swiglu,
    launch_paged_attention, launch_residual_add, launch_rms_norm, BatchArgmaxParams,
    BatchDecodeRopeParams, BatchKvWriteParams, PagedAttentionParams, RmsNormParams,
};
use std::sync::Arc;

impl BackendInner {
    // ── Batched single-step decode ────────────────────────────────────────

    /// Run one decode step for B sequences simultaneously.
    /// `block_tables[b][layer][block_idx]` — per-sequence per-layer blocks.
    /// `context_lens[b]` — length AFTER this token (already incremented by caller).
    /// Returns next-token ids in the same order.
    pub(super) fn forward_batch_decode_greedy(
        &mut self,
        tokens: &[u32],
        block_tables: &[&Vec<Vec<i32>>],
        context_lens: &[usize],
    ) -> Result<Vec<u32>, EngineError> {
        let b = tokens.len();
        let h = self.config.hidden_size;
        let num_q = self.config.num_attention_heads;
        let num_kv = self.config.num_kv_heads();
        let head_dim = self.config.head_dim();
        let inter = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps as f32;
        let theta = self.config.rope_theta as f32;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let bs = self.block_pool.block_size();
        let vocab = self.config.vocab_size;
        let nl = self.config.num_hidden_layers;
        let e = |s: String| EngineError::backend(s);

        let max_blks = block_tables
            .iter()
            .map(|bt| bt.first().map_or(0, |l| l.len()))
            .max()
            .unwrap_or(1)
            .max(1);

        self.ensure_prefill_scratch(b)?;
        self.ensure_dec_scratch(b)?;

        // Embed
        for (i, &tok) in tokens.iter().enumerate() {
            let off = tok as usize * h;
            self.device
                .memcpy_dtod(
                    &self.weights.embed_tokens.slice(off..off + h),
                    &mut self.prefill.hidden.slice_mut(i * h..(i + 1) * h),
                )
                .map_err(|err| e(format!("embed: {err}")))?;
        }

        // Upload per-step small CPU→GPU arrays (fresh alloc avoids size-mismatch panics)
        let pos_cpu: Vec<i32> = context_lens.iter().map(|&c| (c - 1) as i32).collect();
        let ctx_cpu: Vec<i32> = context_lens.iter().map(|&c| c as i32).collect();
        let pib_cpu: Vec<i32> = context_lens
            .iter()
            .map(|&c| ((c - 1) % bs) as i32)
            .collect();
        let request_owner = self
            .pool_owner
            .with_class(PoolAllocationClass::RequestTransient);
        let pos_dev = GpuBuffer::from_host(
            &self.device,
            self.device_pool.as_ref(),
            request_owner,
            &pos_cpu,
        )
        .map_err(|err| e(format!("pos up: {err}")))?;
        let ctx_dev = GpuBuffer::from_host(
            &self.device,
            self.device_pool.as_ref(),
            request_owner,
            &ctx_cpu,
        )
        .map_err(|err| e(format!("ctx up: {err}")))?;
        let pib_dev = GpuBuffer::from_host(
            &self.device,
            self.device_pool.as_ref(),
            request_owner,
            &pib_cpu,
        )
        .map_err(|err| e(format!("pib up: {err}")))?;

        let blas = Arc::clone(&self.blas);
        for li in 0..nl {
            let layer = &self.weights.layers[li];

            launch_rms_norm(
                &self.device,
                &mut RmsNormParams {
                    out: &mut self.prefill.norm,
                    input: self.prefill.hidden.slice(..),
                    weight: &layer.input_layernorm,
                    rows: b as u32,
                    dim: h as u32,
                    eps,
                },
            )
            .map_err(e)?;

            Self::gemm_w(
                &self.device,
                &blas,
                (num_q * head_dim) as i32,
                b as i32,
                h as i32,
                &layer.q_proj,
                &self.prefill.norm,
                &mut self.prefill.q_all,
                "Q",
            )?;
            Self::gemm_w(
                &self.device,
                &blas,
                (num_kv * head_dim) as i32,
                b as i32,
                h as i32,
                &layer.k_proj,
                &self.prefill.norm,
                &mut self.prefill.k_all,
                "K",
            )?;
            Self::gemm_w(
                &self.device,
                &blas,
                (num_kv * head_dim) as i32,
                b as i32,
                h as i32,
                &layer.v_proj,
                &self.prefill.norm,
                &mut self.prefill.v_all,
                "V",
            )?;

            launch_batch_decode_rope(
                &self.device,
                &mut BatchDecodeRopeParams {
                    q: &mut self.prefill.q_all,
                    k: &mut self.prefill.k_all,
                    positions: &pos_dev,
                    batch_size: b as u32,
                    num_q_heads: num_q as u32,
                    num_kv_heads: num_kv as u32,
                    head_dim: head_dim as u32,
                    theta,
                },
            )
            .map_err(e)?;

            // Per-layer physical block for each sequence's current KV write position
            let phys_cpu: Vec<i32> = (0..b)
                .map(|s| block_tables[s][li][(context_lens[s] - 1) / bs])
                .collect();
            let phys_dev = GpuBuffer::from_host(
                &self.device,
                self.device_pool.as_ref(),
                self.pool_owner.with_class(PoolAllocationClass::BlockTable),
                &phys_cpu,
            )
            .map_err(|err| e(format!("phys up: {err}")))?;

            launch_batch_kv_write(
                &self.device,
                &mut BatchKvWriteParams {
                    kv_cache: unsafe { self.block_pool.storage_mut() },
                    k: &self.prefill.k_all,
                    v: &self.prefill.v_all,
                    physical_blocks: &phys_dev,
                    pos_in_blocks: &pib_dev,
                    seq_len: b as u32,
                    num_kv_heads: num_kv as u32,
                    block_size: bs as u32,
                    head_dim: head_dim as u32,
                },
            )
            .map_err(e)?;

            // Flat block table [B * max_blks] for this layer's paged attention
            let mut flat_bt = vec![0i32; b * max_blks];
            for (s, bt) in block_tables.iter().enumerate() {
                for (bi, &blk) in bt[li].iter().enumerate() {
                    flat_bt[s * max_blks + bi] = blk;
                }
            }
            let bt_dev = GpuBuffer::from_host(
                &self.device,
                self.device_pool.as_ref(),
                self.pool_owner.with_class(PoolAllocationClass::BlockTable),
                &flat_bt,
            )
            .map_err(|err| e(format!("bt up: {err}")))?;

            launch_paged_attention(
                &self.device,
                &mut PagedAttentionParams {
                    out: &mut self.prefill.attn_out,
                    q: &self.prefill.q_all,
                    kv_cache: unsafe { self.block_pool.storage() },
                    block_tables: &bt_dev,
                    context_lens: &ctx_dev,
                    scale,
                    batch_size: b as u32,
                    num_q_heads: num_q as u32,
                    num_kv_heads: num_kv as u32,
                    head_dim: head_dim as u32,
                    block_size: bs as u32,
                    max_blocks_per_seq: max_blks as u32,
                },
            )
            .map_err(e)?;

            let layer = &self.weights.layers[li];
            Self::gemm_w(
                &self.device,
                &blas,
                h as i32,
                b as i32,
                (num_q * head_dim) as i32,
                &layer.o_proj,
                &self.prefill.attn_out,
                &mut self.prefill.o_out,
                "O",
            )?;

            launch_residual_add(
                &self.device,
                &mut self.prefill.residual,
                &self.prefill.hidden,
                &self.prefill.o_out,
                (b * h) as u32,
            )
            .map_err(e)?;

            let layer = &self.weights.layers[li];
            launch_rms_norm(
                &self.device,
                &mut RmsNormParams {
                    out: &mut self.prefill.ffn_input,
                    input: self.prefill.residual.slice(..),
                    weight: &layer.post_attention_layernorm,
                    rows: b as u32,
                    dim: h as u32,
                    eps,
                },
            )
            .map_err(e)?;

            let layer = &self.weights.layers[li];
            Self::gemm_w(
                &self.device,
                &blas,
                inter as i32,
                b as i32,
                h as i32,
                &layer.gate_proj,
                &self.prefill.ffn_input,
                &mut self.prefill.gate_out,
                "gate",
            )?;
            Self::gemm_w(
                &self.device,
                &blas,
                inter as i32,
                b as i32,
                h as i32,
                &layer.up_proj,
                &self.prefill.ffn_input,
                &mut self.prefill.up_out,
                "up",
            )?;

            launch_fused_swiglu(
                &self.device,
                &mut self.prefill.swiglu_out,
                &self.prefill.gate_out,
                &self.prefill.up_out,
                (b * inter) as u32,
            )
            .map_err(e)?;

            let layer = &self.weights.layers[li];
            Self::gemm_w(
                &self.device,
                &blas,
                h as i32,
                b as i32,
                inter as i32,
                &layer.down_proj,
                &self.prefill.swiglu_out,
                &mut self.prefill.ffn_out,
                "down",
            )?;

            launch_residual_add(
                &self.device,
                &mut self.prefill.hidden,
                &self.prefill.residual,
                &self.prefill.ffn_out,
                (b * h) as u32,
            )
            .map_err(e)?;
        }

        // Final norm: all B rows
        launch_rms_norm(
            &self.device,
            &mut RmsNormParams {
                out: &mut self.dec_batch_norm,
                input: self.prefill.hidden.slice(..),
                weight: &self.weights.norm,
                rows: b as u32,
                dim: h as u32,
                eps,
            },
        )
        .map_err(e)?;

        // lm_head: [vocab, B]
        Self::gemm(
            &blas,
            vocab as i32,
            b as i32,
            h as i32,
            &self.weights.lm_head,
            h as i32,
            &self.dec_batch_norm,
            h as i32,
            &mut self.dec_batch_logits,
            vocab as i32,
            "lm_head",
        )?;

        // Batch argmax — allocate exactly-B output so dtoh_sync_copy returns B elements
        let mut argmax_dev =
            GpuBuffer::zeros(&self.device, self.device_pool.as_ref(), request_owner, b)
                .map_err(|err| e(format!("argmax alloc: {err}")))?;
        launch_batch_argmax(
            &self.device,
            &mut BatchArgmaxParams {
                input: &self.dec_batch_logits,
                output: &mut argmax_dev,
                batch_size: b as u32,
                vocab_size: vocab as u32,
            },
        )
        .map_err(|s| EngineError::backend(s))?;

        dtoh_sync_copy(&self.device, &argmax_dev).map_err(|err| e(format!("dec argmax dl: {err}")))
    }
}
