use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaContext, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, DriverError};
use half::f16;
use kapsl_engine_api::{BinaryTensorPacket, EngineError, InferenceRequest, TensorDtype};
use kapsl_hal::gpu_arena::{
    GpuBlockPool, GpuBuffer, GpuDevicePool, GpuPoolHandle, PoolAllocationClass, PoolOwner,
};
use kapsl_loader::ModelConfig;
use llama_cpp_2::{llama_backend::LlamaBackend, model::LlamaModel};
use std::sync::atomic::{AtomicUsize, Ordering};

mod batch_decode;
mod blocks;
mod decode_loop;
mod decode_step;
mod engine_impl;
mod gemm;
mod prefill;
mod sampling;
mod scratch;
mod sizing;
mod weights;

use decode_loop::*;
use sampling::*;
use scratch::*;
use sizing::*;
use weights::*;

// cudarc 0.19 dropped the synchronous copy helpers; these keep 0.12's
// copy-then-wait behaviour on the device stream.
fn htod_sync_copy_into<T: DeviceRepr, Dst: DevicePtrMut<T>>(
    device: &Arc<CudaStream>,
    src: &[T],
    dst: &mut Dst,
) -> Result<(), DriverError> {
    device.memcpy_htod(src, dst)?;
    device.synchronize()
}

fn dtoh_sync_copy<T: DeviceRepr, Src: DevicePtr<T>>(
    device: &Arc<CudaStream>,
    src: &Src,
) -> Result<Vec<T>, DriverError> {
    let host = device.clone_dtoh(src)?;
    device.synchronize()?;
    Ok(host)
}

// ── Session state ─────────────────────────────────────────────────────────

struct SessionState {
    block_tables: Vec<Vec<i32>>,
    context_len: usize,
}

// ── BackendInner ──────────────────────────────────────────────────────────

struct BackendInner {
    device: Arc<CudaStream>,
    device_pool: Option<Arc<GpuDevicePool>>,
    pool_owner: PoolOwner,
    blas: Arc<CudaBlas>,
    config: ModelConfig,
    weights: GpuModelWeights,
    block_pool: Arc<GpuBlockPool>,
    /// Shared cap; other backends on the same device may lower this via an atomic store.
    pool_cap: Arc<AtomicUsize>,
    /// Physical blocks currently held across all active sessions of this backend.
    allocated_blocks: usize,
    // Tokenizer (llama.cpp — model loaded for token↔text conversion only)
    llm_backend: Arc<LlamaBackend>,
    llm_model: Arc<LlamaModel>,
    eos_token: i32,
    // Pre-allocated single-token activation buffers
    hidden_buf: GpuBuffer<f16>,
    norm_buf: GpuBuffer<f16>,
    residual_buf: GpuBuffer<f16>,
    q_buf: GpuBuffer<f16>,
    k_buf: GpuBuffer<f16>,
    v_buf: GpuBuffer<f16>,
    attn_buf: GpuBuffer<f16>,
    gate_buf: GpuBuffer<f16>,
    up_buf: GpuBuffer<f16>,
    swiglu_buf: GpuBuffer<f16>,
    ffn_input_buf: GpuBuffer<f16>,
    ffn_out_buf: GpuBuffer<f16>,
    o_proj_buf: GpuBuffer<f16>,
    logits_buf: GpuBuffer<f16>,
    ctx_scalar_buf: GpuBuffer<i32>,
    gpu_block_tables: Vec<GpuBuffer<i32>>,
    gpu_block_table_len: usize,
    sessions: HashMap<String, SessionState>,
    rng: rand::rngs::SmallRng,
    prefill: PrefillScratch,
    argmax_buf: GpuBuffer<u32>,
    // Batch decode GPU buffers — grow-only (written by GPU kernels, sized to dec_batch_cap)
    // Small per-step i32 uploads (positions, phys blocks, block tables) are
    // allocated fresh each call via htod_sync_copy to avoid size-mismatch panics.
    dec_batch_cap: usize,
    dec_batch_logits: GpuBuffer<f16>, // [dec_batch_cap * vocab]
    dec_batch_norm: GpuBuffer<f16>,   // [dec_batch_cap * h]
}

// llama.cpp backend is a global singleton — can only be initialized once per process.
static LLAMA_BACKEND: OnceLock<Result<Arc<LlamaBackend>, String>> = OnceLock::new();

fn get_llama_backend() -> Result<Arc<LlamaBackend>, EngineError> {
    LLAMA_BACKEND
        .get_or_init(|| {
            LlamaBackend::init()
                .map(Arc::new)
                .map_err(|e| format!("llama backend: {e}"))
        })
        .as_ref()
        .map(Arc::clone)
        .map_err(|e| EngineError::backend(e.clone()))
}

// ── GgufNativeBackend ─────────────────────────────────────────────────────

pub struct GgufNativeBackend {
    device_id: i32,
    external_allocation_id: String,
    inner: Arc<Mutex<Option<BackendInner>>>,
    /// Pool handle to inject before load(); also populated after load() for sharing.
    pool_slot: Arc<Mutex<Option<GpuPoolHandle>>>,
    /// Runtime-owned storage used to create the geometry view during load.
    device_pool: Option<(Arc<GpuDevicePool>, PoolOwner)>,
    batch_dec: Arc<BatchDecodeCoordinator>,
}

impl GgufNativeBackend {
    pub fn new(device_id: i32) -> Result<Self, EngineError> {
        static NEXT_ALLOCATION_ID: AtomicUsize = AtomicUsize::new(1);
        CudaContext::new(
            kapsl_llm::cuda_ordinal::to_cuda_ordinal(device_id as usize)
                .map_err(|e| EngineError::backend(e.to_string()))?,
        )
        .map_err(|e| EngineError::backend(format!("CUDA device {device_id}: {e}")))?;
        let inner = Arc::new(Mutex::new(None));
        let batch_dec = Arc::new(BatchDecodeCoordinator::spawn(Arc::clone(&inner)));
        Ok(Self {
            device_id,
            external_allocation_id: format!(
                "gguf-native:{device_id}:{}",
                NEXT_ALLOCATION_ID.fetch_add(1, Ordering::Relaxed)
            ),
            inner,
            pool_slot: Arc::new(Mutex::new(None)),
            device_pool: None,
            batch_dec,
        })
    }

    /// Inject a shared pool handle before calling load(). If the pool geometry
    /// is incompatible with the model, load() will create a private pool instead.
    pub fn with_pool_handle(self, handle: GpuPoolHandle) -> Self {
        *self.pool_slot.lock().unwrap() = Some(handle);
        self
    }

    /// Attach this backend to runtime-owned device storage. Model geometry
    /// is applied after GGUF metadata has been loaded.
    pub fn with_device_pool(mut self, pool: Arc<GpuDevicePool>, model_id: u32) -> Self {
        self.device_pool = Some((
            pool,
            PoolOwner::gguf(model_id, 0, PoolAllocationClass::KvCache),
        ));
        self
    }

    /// Attach runtime-owned storage with stable model/replica attribution.
    pub fn with_device_pool_for_replica(
        mut self,
        pool: Arc<GpuDevicePool>,
        model_id: u32,
        replica_id: u32,
    ) -> Self {
        self.device_pool = Some((
            pool,
            PoolOwner::gguf(model_id, replica_id, PoolAllocationClass::KvCache),
        ));
        self
    }

    /// Return the active pool handle after load(), for registration and sharing.
    pub fn pool_handle(&self) -> Option<GpuPoolHandle> {
        self.pool_slot.lock().unwrap().clone()
    }

    fn extract_prompt(request: &InferenceRequest) -> Result<String, EngineError> {
        String::from_utf8(request.input.data.clone())
            .map_err(|e| EngineError::invalid_input(format!("Input is not valid UTF-8: {e}")))
    }

    fn decode_params(request: &InferenceRequest) -> (u32, SampleParams) {
        let meta = request.metadata.as_ref();
        let max_new = meta.and_then(|m| m.max_new_tokens).unwrap_or(512);
        (max_new, SampleParams::from_meta(meta))
    }

    fn text_to_packet(text: String) -> Result<BinaryTensorPacket, EngineError> {
        let data = text.into_bytes();
        let len = data.len() as i64;
        BinaryTensorPacket::new(vec![1, len], TensorDtype::Uint8, data)
            .map_err(|e| EngineError::backend(format!("output packet: {e}")))
    }
}
