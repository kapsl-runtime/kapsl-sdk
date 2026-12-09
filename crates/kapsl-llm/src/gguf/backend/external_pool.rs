//! A paged KV pool whose storage is owned outside this crate, and the enum
//! over that pool and the runtime's own shared pool.

use crate::gguf_backend::gguf_shared_kv_topology;
#[cfg(feature = "gguf-cuda-shared-kv")]
use crate::gguf_backend::{gguf_global_kv_scheduler, GgufSharedKvPool};
use kapsl_kv_abi::KvTopology;
use llama_cpp_sys_2::{llama_kapsl_kv_pool_desc, LLAMA_KAPSL_KV_DTYPE_F16};
use std::sync::Arc;

/// Uniform GGUF KV geometry requested from an allocator outside this crate.
///
/// This Rust value is used only inside one native backend-pack dylib. The
/// process boundary remains the versioned C callback table owned by Kapsl core.
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
#[derive(Clone, Copy, Debug)]
pub struct GgufExternalKvPoolGeometry {
    pub device_id: usize,
    pub requested_blocks: usize,
    pub block_size_tokens: usize,
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub max_sequences: usize,
    pub max_blocks_per_sequence: usize,
    pub model_fingerprint: u64,
}

/// A raw llama.cpp pool descriptor whose storage and allocation authority live
/// outside `kapsl-llm`. The opaque guard owns any adapter state and is dropped
/// only after the llama context has stopped using the descriptor.
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
pub struct GgufExternalKvPool {
    pub(super) desc: Box<llama_kapsl_kv_pool_desc>,
    pub(super) topology: KvTopology,
    pub(super) usage_bytes: Arc<dyn Fn() -> usize + Send + Sync>,
    _guard: Box<dyn Send>,
}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
unsafe impl Send for GgufExternalKvPool {}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
impl GgufExternalKvPool {
    /// Adopt an externally-owned raw descriptor.
    ///
    /// # Safety
    ///
    /// `desc` and every callback/context it references must remain valid until
    /// `guard` is dropped. Device storage must match `geometry`, and callbacks
    /// must enforce exclusive ownership for every physical block they publish.
    pub unsafe fn from_raw(
        geometry: GgufExternalKvPoolGeometry,
        desc: llama_kapsl_kv_pool_desc,
        guard: Box<dyn Send>,
        usage_bytes: Arc<dyn Fn() -> usize + Send + Sync>,
    ) -> Result<Self, String> {
        // The descriptor names the engine device; llama.cpp needs the CUDA ordinal.
        let ordinal = crate::cuda_ordinal::to_cuda_ordinal(geometry.device_id)
            .map_err(|error| error.to_string())?;
        // SAFETY: forwarded unchanged from this function's contract.
        unsafe { Self::from_raw_on_ordinal(geometry, desc, guard, usage_bytes, ordinal) }
    }

    /// [`Self::from_raw`] with the CUDA ordinal of `geometry.device_id` already
    /// resolved. `desc.device_id` is checked against the engine id in
    /// `geometry`, then rewritten to `cuda_ordinal` for llama.cpp.
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::from_raw`].
    pub(super) unsafe fn from_raw_on_ordinal(
        geometry: GgufExternalKvPoolGeometry,
        mut desc: llama_kapsl_kv_pool_desc,
        guard: Box<dyn Send>,
        usage_bytes: Arc<dyn Fn() -> usize + Send + Sync>,
        cuda_ordinal: usize,
    ) -> Result<Self, String> {
        if desc.device_id as usize != geometry.device_id
            || desc.block_size as usize != geometry.block_size_tokens
            || desc.num_kv_heads as usize != geometry.num_kv_heads
            || desc.head_dim as usize != geometry.key_head_dim
            || geometry.key_head_dim != geometry.value_head_dim
            || desc.n_layers as usize != geometry.num_layers
            || desc.max_blocks_per_seq as usize != geometry.max_blocks_per_sequence
            || desc.n_seq_slots as usize != geometry.max_sequences
            || desc.model_fingerprint != geometry.model_fingerprint
        {
            return Err(
                "external GGUF KV descriptor does not match requested geometry".to_string(),
            );
        }
        if desc.dtype != LLAMA_KAPSL_KV_DTYPE_F16
            || desc.device_base.is_null()
            || desc.block_table_device.is_null()
            || desc.num_blocks == 0
            || (desc.num_blocks as usize) < geometry.num_layers
            || desc.block_table_layer_stride != desc.max_blocks_per_seq
            || desc.block_table_seq_stride != desc.n_layers.saturating_mul(desc.max_blocks_per_seq)
            || desc.reserve.is_none()
            || desc.release.is_none()
        {
            return Err("external GGUF KV descriptor is incomplete or incompatible".to_string());
        }
        if geometry.max_sequences > 1 && (desc.reserve_seq.is_none() || desc.commit_seq.is_none()) {
            return Err("external GGUF KV descriptor lacks multi-sequence callbacks".to_string());
        }
        let topology = gguf_shared_kv_topology(
            geometry.model_fingerprint,
            geometry.num_layers,
            geometry.block_size_tokens,
            geometry.num_kv_heads,
            geometry.key_head_dim,
            None,
        );
        topology
            .validate()
            .map_err(|error| format!("external GGUF KV topology: {error}"))?;
        desc.device_id = u32::try_from(cuda_ordinal)
            .map_err(|_| format!("CUDA ordinal {cuda_ordinal} does not fit the descriptor"))?;
        Ok(Self {
            desc: Box::new(desc),
            topology,
            usage_bytes,
            _guard: guard,
        })
    }

    fn desc_ptr(&mut self) -> *mut llama_kapsl_kv_pool_desc {
        (&mut *self.desc) as *mut llama_kapsl_kv_pool_desc
    }
}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
pub type GgufExternalKvPoolFactory =
    Arc<dyn Fn(GgufExternalKvPoolGeometry) -> Result<GgufExternalKvPool, String> + Send + Sync>;

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
pub(super) enum GgufActiveKvPool {
    #[cfg(feature = "gguf-cuda-shared-kv")]
    Runtime(GgufSharedKvPool),
    External(GgufExternalKvPool),
}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
impl GgufActiveKvPool {
    pub(super) fn desc_ptr(&mut self) -> *mut llama_kapsl_kv_pool_desc {
        match self {
            #[cfg(feature = "gguf-cuda-shared-kv")]
            Self::Runtime(pool) => pool.desc_ptr(),
            Self::External(pool) => pool.desc_ptr(),
        }
    }

    pub(super) fn log_attachment(&self) {
        match self {
            #[cfg(feature = "gguf-cuda-shared-kv")]
            Self::Runtime(pool) => log::info!(
                "[gguf] Kapsl shared KV pool attached (blocks={}, block_size={}, max_blocks_per_seq={})",
                pool.state.handle.pool.total_blocks(),
                pool.state.handle.pool.block_size(),
                pool.state.max_blocks_per_seq
            ),
            Self::External(pool) => log::info!(
                "[gguf] Kapsl external runtime-owned shared KV pool attached (blocks={}, block_size={}, max_blocks_per_seq={})",
                pool.desc.num_blocks,
                pool.desc.block_size,
                pool.desc.max_blocks_per_seq
            ),
        }
    }

    pub(super) fn promote_if_pending(&mut self) {
        #[cfg(feature = "gguf-cuda-shared-kv")]
        if let Self::Runtime(pool) = self {
            pool.promote_if_pending();
        }
    }

    pub(super) fn on_idle(&mut self) {
        #[cfg(not(feature = "gguf-cuda-shared-kv"))]
        let _ = self;
        #[cfg(feature = "gguf-cuda-shared-kv")]
        {
            let Self::Runtime(pool) = self else {
                return;
            };
            if pool.state.evict_when_idle {
                pool.evict_to_cpu();
            }
            let kv_heads = pool.state.handle.pool.num_kv_heads();
            let head_dim = pool.state.handle.pool.head_dim();
            let device_id = pool.state.device_id;
            let sched = gguf_global_kv_scheduler().lock().unwrap();
            log::debug!(
            "[gguf] idle: device {} pressure={:.2} free_blocks={} ({}h×{}d), cross-device registered=[{}]",
            device_id,
            sched.device_pressure(device_id),
            sched.device_free_blocks(device_id, kv_heads, head_dim),
            kv_heads,
            head_dim,
            sched
                .registered_devices()
                .iter()
                .map(|device| device.to_string())
                .collect::<Vec<_>>()
                .join(", "),
        );
        }
    }
}
