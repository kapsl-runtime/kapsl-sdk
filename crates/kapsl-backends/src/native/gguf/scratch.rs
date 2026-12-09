//! Device scratch buffers for prefill and batched decode, grown on
//! demand and reused between requests.

use crate::gguf_native::inner::BackendInner;
use cudarc::driver::CudaStream;
use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_hal::gpu_arena::{GpuBuffer, GpuDevicePool, PoolAllocationClass, PoolOwner};
use std::sync::Arc;

// ── Prefill scratch ───────────────────────────────────────────────────────

pub(super) struct PrefillScratch {
    cap: usize,
    pub(super) hidden: GpuBuffer<f16>,
    pub(super) norm: GpuBuffer<f16>,
    pub(super) residual: GpuBuffer<f16>,
    pub(super) q_all: GpuBuffer<f16>,
    pub(super) k_all: GpuBuffer<f16>,
    pub(super) v_all: GpuBuffer<f16>,
    pub(super) attn_out: GpuBuffer<f16>,
    pub(super) gate_out: GpuBuffer<f16>,
    pub(super) up_out: GpuBuffer<f16>,
    pub(super) swiglu_out: GpuBuffer<f16>,
    pub(super) ffn_input: GpuBuffer<f16>,
    pub(super) ffn_out: GpuBuffer<f16>,
    pub(super) o_out: GpuBuffer<f16>,
}

impl PrefillScratch {
    pub(super) fn new(
        device: &Arc<CudaStream>,
        pool: Option<&Arc<GpuDevicePool>>,
        owner: PoolOwner,
        h: usize,
        q_dim: usize,
        kv_dim: usize,
        inter: usize,
    ) -> Result<Self, EngineError> {
        let a = |n: usize| {
            GpuBuffer::zeros(device, pool, owner, n)
                .map_err(|e| EngineError::backend(format!("prefill scratch: {e}")))
        };
        Ok(Self {
            cap: 1,
            hidden: a(h)?,
            norm: a(h)?,
            residual: a(h)?,
            q_all: a(q_dim)?,
            k_all: a(kv_dim)?,
            v_all: a(kv_dim)?,
            attn_out: a(q_dim)?,
            gate_out: a(inter)?,
            up_out: a(inter)?,
            swiglu_out: a(inter)?,
            ffn_input: a(h)?,
            ffn_out: a(h)?,
            o_out: a(h)?,
        })
    }
}

impl BackendInner {
    // ── Prefill scratch management ───────────────────────────────────────

    pub(super) fn ensure_prefill_scratch(&mut self, n: usize) -> Result<(), EngineError> {
        if n <= self.prefill.cap {
            return Ok(());
        }
        let device = self.device.clone();
        let h = self.config.hidden_size;
        let q_dim = self.config.num_attention_heads * self.config.head_dim();
        let kv_dim = self.config.num_kv_heads() * self.config.head_dim();
        let inter = self.config.intermediate_size;
        let owner = self
            .pool_owner
            .with_class(PoolAllocationClass::TransientWorkspace);
        let a = |sz: usize| {
            GpuBuffer::zeros(&device, self.device_pool.as_ref(), owner, sz)
                .map_err(|e| EngineError::backend(format!("prefill grow: {e}")))
        };
        self.prefill.hidden = a(n * h)?;
        self.prefill.norm = a(n * h)?;
        self.prefill.residual = a(n * h)?;
        self.prefill.q_all = a(n * q_dim)?;
        self.prefill.k_all = a(n * kv_dim)?;
        self.prefill.v_all = a(n * kv_dim)?;
        self.prefill.attn_out = a(n * q_dim)?;
        self.prefill.gate_out = a(n * inter)?;
        self.prefill.up_out = a(n * inter)?;
        self.prefill.swiglu_out = a(n * inter)?;
        self.prefill.ffn_input = a(n * h)?;
        self.prefill.ffn_out = a(n * h)?;
        self.prefill.o_out = a(n * h)?;
        self.prefill.cap = n;
        Ok(())
    }

    // ── Batch decode scratch management ──────────────────────────────────

    pub(super) fn ensure_dec_scratch(&mut self, batch: usize) -> Result<(), EngineError> {
        if batch <= self.dec_batch_cap {
            return Ok(());
        }
        let dev = self.device.clone();
        let vocab = self.config.vocab_size;
        let h = self.config.hidden_size;
        let ae = |tag: &'static str| move |e| EngineError::backend(format!("{tag}: {e}"));
        let owner = self
            .pool_owner
            .with_class(PoolAllocationClass::TransientWorkspace);
        self.dec_batch_logits =
            GpuBuffer::zeros(&dev, self.device_pool.as_ref(), owner, batch * vocab)
                .map_err(ae("dec_logits"))?;
        self.dec_batch_norm = GpuBuffer::zeros(&dev, self.device_pool.as_ref(), owner, batch * h)
            .map_err(ae("dec_norm"))?;
        self.dec_batch_cap = batch;
        Ok(())
    }
}
