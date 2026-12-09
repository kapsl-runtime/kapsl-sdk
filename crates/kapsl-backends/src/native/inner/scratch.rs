//! Device scratch buffers for prefill and batched decode, grown on
//! demand and reused between requests.

use crate::native::inner::BackendInner;
use cudarc::driver::CudaStream;
use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_hal::gpu_arena::{GpuBuffer, GpuDevicePool, PoolAllocationClass, PoolOwner};
use std::sync::Arc;

// ── Prefill scratch buffers ───────────────────────────────────────────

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

// ── Batch decode scratch ──────────────────────────────────────────────

pub(super) struct BatchDecodeScratch {
    pub(super) hidden: GpuBuffer<f16>,     // [cap * h]
    pub(super) norm: GpuBuffer<f16>,       // [cap * h]
    pub(super) residual: GpuBuffer<f16>,   // [cap * h]
    pub(super) q_buf: GpuBuffer<f16>,      // [cap * q_dim]
    pub(super) k_buf: GpuBuffer<f16>,      // [cap * kv_dim]
    pub(super) v_buf: GpuBuffer<f16>,      // [cap * kv_dim]
    pub(super) attn_buf: GpuBuffer<f16>,   // [cap * q_dim]
    pub(super) gate_buf: GpuBuffer<f16>,   // [cap * inter]
    pub(super) up_buf: GpuBuffer<f16>,     // [cap * inter]
    pub(super) swiglu_buf: GpuBuffer<f16>, // [cap * inter]
    pub(super) ffn_input: GpuBuffer<f16>,  // [cap * h]
    pub(super) ffn_out: GpuBuffer<f16>,    // [cap * h]
    pub(super) o_proj: GpuBuffer<f16>,     // [cap * h]
    pub(super) logits: GpuBuffer<f16>,     // [cap * vocab]
    pub(super) argmax: GpuBuffer<u32>,     // [cap]
    pub(super) positions: GpuBuffer<i32>,  // [cap]
    pub(super) ctx_lens: GpuBuffer<i32>,   // [cap]
}

impl BatchDecodeScratch {
    pub(super) fn new(
        device: &Arc<CudaStream>,
        pool: Option<&Arc<GpuDevicePool>>,
        owner: PoolOwner,
        cap: usize,
        h: usize,
        q_dim: usize,
        kv_dim: usize,
        inter: usize,
        vocab: usize,
    ) -> Result<Self, EngineError> {
        let a = |n: usize| {
            GpuBuffer::zeros(device, pool, owner, n)
                .map_err(|e| EngineError::backend(format!("batch scratch: {e}")))
        };
        Ok(Self {
            hidden: a(cap * h)?,
            norm: a(cap * h)?,
            residual: a(cap * h)?,
            q_buf: a(cap * q_dim)?,
            k_buf: a(cap * kv_dim)?,
            v_buf: a(cap * kv_dim)?,
            attn_buf: a(cap * q_dim)?,
            gate_buf: a(cap * inter)?,
            up_buf: a(cap * inter)?,
            swiglu_buf: a(cap * inter)?,
            ffn_input: a(cap * h)?,
            ffn_out: a(cap * h)?,
            o_proj: a(cap * h)?,
            logits: a(cap * vocab)?,
            argmax: GpuBuffer::zeros(device, pool, owner, cap)
                .map_err(|e| EngineError::backend(format!("batch argmax: {e}")))?,
            positions: GpuBuffer::zeros(device, pool, owner, cap)
                .map_err(|e| EngineError::backend(format!("batch positions: {e}")))?,
            ctx_lens: GpuBuffer::zeros(device, pool, owner, cap)
                .map_err(|e| EngineError::backend(format!("batch ctx_lens: {e}")))?,
        })
    }
}

impl BackendInner {
    // ── Prefill scratch management ────────────────────────────────────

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
}
