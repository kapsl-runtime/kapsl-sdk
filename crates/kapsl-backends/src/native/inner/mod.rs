use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaContext, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, DriverError};
use half::f16;
use kapsl_engine_api::{BatchingPolicy, EngineError, InferenceRequest, TensorDtype};
use kapsl_hal::gpu_arena::{
    GpuBlockPool, GpuBuffer, GpuDevicePool, GpuPoolHandle, PoolAllocationClass, PoolOwner,
};
use kapsl_loader::ModelConfig;

mod batch_decode;
mod blocks;
mod engine_impl;
mod gemm;
mod hot_swap;
mod prefill;
mod sampling;
mod scheduler;
mod scratch;
mod weights;

use engine_impl::*;
use hot_swap::*;
use sampling::*;
use scheduler::*;
use scratch::*;
use weights::*;

/// Maximum sequences decoded simultaneously in one batched forward pass.
const MAX_BATCH: usize = 32;

pub(super) fn native_batching_policy() -> BatchingPolicy {
    BatchingPolicy::continuous(MAX_BATCH)
}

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

// ── Session state ─────────────────────────────────────────────────────

struct SessionState {
    block_tables: Vec<Vec<i32>>,
    context_len: usize,
}

// ── BackendInner ──────────────────────────────────────────────────────

struct BackendInner {
    device: Arc<CudaStream>,
    device_pool: Option<Arc<GpuDevicePool>>,
    pool_owner: PoolOwner,
    blas: Arc<CudaBlas>,
    config: ModelConfig,
    weights: GpuModelWeights,
    external_weight_bytes: Arc<AtomicUsize>,
    block_pool: Arc<GpuBlockPool>,
    /// Shared cap; other backends on the same device may lower this via an atomic store.
    pool_cap: Arc<AtomicUsize>,
    /// Physical blocks currently held across all active sessions of this backend.
    allocated_blocks: usize,
    // Prefill path reuses these small single-row buffers.
    norm_buf: GpuBuffer<f16>,   // [h]
    logits_buf: GpuBuffer<f16>, // [vocab]
    argmax_buf: GpuBuffer<u32>, // [1]
    // Batch decode scratch (MAX_BATCH capacity).
    batch: BatchDecodeScratch,
    // Multi-turn session KV state (owned by scheduler thread).
    sessions: HashMap<String, SessionState>,
    rng: rand::rngs::SmallRng,
    prefill: PrefillScratch,
    staged: Option<StagedF16Weights>,
}

// ── NativeBackend ─────────────────────────────────────────────────────

struct BackendState {
    tx: std::sync::mpsc::SyncSender<SchedulerCmd>,
    thread: Option<std::thread::JoinHandle<()>>,
    is_staged: Arc<AtomicBool>,
}

pub struct NativeBackend {
    device_id: i32,
    external_allocation_id: String,
    external_weight_bytes: Arc<AtomicUsize>,
    kv_layers: Arc<AtomicUsize>,
    state: Arc<Mutex<Option<BackendState>>>,
    /// Pool handle to inject before load(); also populated after load() for sharing.
    pool_slot: Arc<Mutex<Option<GpuPoolHandle>>>,
    /// Runtime-owned storage used to create the geometry view during load.
    device_pool: Option<(Arc<GpuDevicePool>, PoolOwner)>,
}

impl NativeBackend {
    pub fn new(device_id: i32) -> Result<Self, EngineError> {
        static NEXT_ALLOCATION_ID: AtomicU64 = AtomicU64::new(1);
        CudaContext::new(
            kapsl_llm::cuda_ordinal::to_cuda_ordinal(device_id as usize)
                .map_err(|e| EngineError::backend(e.to_string()))?,
        )
        .map_err(|e| EngineError::backend(format!("CUDA device {device_id}: {e}")))?;
        Ok(Self {
            device_id,
            external_allocation_id: format!(
                "native:{device_id}:{}",
                NEXT_ALLOCATION_ID.fetch_add(1, Ordering::Relaxed)
            ),
            external_weight_bytes: Arc::new(AtomicUsize::new(0)),
            kv_layers: Arc::new(AtomicUsize::new(0)),
            state: Arc::new(Mutex::new(None)),
            pool_slot: Arc::new(Mutex::new(None)),
            device_pool: None,
        })
    }

    /// Inject a shared pool handle before calling load(). If the pool geometry
    /// is incompatible with the model, load() will create a private pool instead.
    pub fn with_pool_handle(self, handle: GpuPoolHandle) -> Self {
        *self.pool_slot.lock().unwrap() = Some(handle);
        self
    }

    /// Attach this backend to runtime-owned device storage. Model geometry
    /// is applied later, after safetensors metadata has been loaded.
    pub fn with_device_pool(mut self, pool: Arc<GpuDevicePool>, model_id: u32) -> Self {
        self.device_pool = Some((
            pool,
            PoolOwner::native(model_id, 0, PoolAllocationClass::KvCache),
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
            PoolOwner::native(model_id, replica_id, PoolAllocationClass::KvCache),
        ));
        self
    }

    /// Return the active pool handle after load(), for registration and sharing.
    pub fn pool_handle(&self) -> Option<GpuPoolHandle> {
        self.pool_slot.lock().unwrap().clone()
    }

    fn get_tx(&self) -> Result<std::sync::mpsc::SyncSender<SchedulerCmd>, EngineError> {
        self.state
            .lock()
            .unwrap()
            .as_ref()
            .map(|bs| bs.tx.clone())
            .ok_or(EngineError::ModelNotLoaded)
    }

    fn extract_token_ids(req: &InferenceRequest) -> Result<Vec<u32>, EngineError> {
        let p = &req.input;
        if p.dtype != TensorDtype::Int32 {
            return Err(EngineError::InvalidInput {
                message: format!("NativeBackend needs Int32, got {:?}", p.dtype),
                source: None,
            });
        }
        Ok(p.data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b) as u32)
            .collect())
    }

    fn decode_params(req: &InferenceRequest) -> (u32, Option<u32>, SampleParams) {
        let meta = req.metadata.as_ref();
        let max_new = meta.and_then(|m| m.max_new_tokens).unwrap_or(128);
        let eos = meta
            .and_then(|m| m.stop_token_ids.as_ref())
            .and_then(|v| v.first().copied());
        (max_new, eos, SampleParams::from_meta(meta))
    }
}
