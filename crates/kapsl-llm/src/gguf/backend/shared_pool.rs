//! The runtime-owned shared KV pool on a CUDA device: the cross-device
//! scheduler singleton, the pool and its state, and the reservation types.

use crate::gguf_backend::{
    gguf_kapsl_kv_commit_seq, gguf_kapsl_kv_needs_restore, gguf_kapsl_kv_release,
    gguf_kapsl_kv_reserve, gguf_kapsl_kv_reserve_prefix, gguf_kapsl_kv_reserve_seq,
    gguf_kapsl_kv_touch, gguf_release_reservation_inner, gguf_shared_kv_topology,
    GgufWindowedKvConfig,
};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr, DriverError};
use kapsl_engine_api::EngineMetrics;
use kapsl_hal::cpu_block_store::CpuBlockStore;
use kapsl_hal::cross_device_scheduler::CrossDevicePoolScheduler;
use kapsl_hal::gpu_arena::GpuPoolHandle;
use kapsl_hal::prefix_cache::PrefixBlockCache;
use kapsl_kv_abi::KvTopology;
use llama_cpp_sys_2::{llama_kapsl_kv_pool_desc, LLAMA_KAPSL_KV_DTYPE_F16};
use std::sync::{Arc, Mutex};

#[cfg(feature = "gguf-cuda-shared-kv")]
static GGUF_KV_SCHEDULER: std::sync::OnceLock<std::sync::Mutex<CrossDevicePoolScheduler>> =
    std::sync::OnceLock::new();

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn gguf_global_kv_scheduler() -> &'static std::sync::Mutex<CrossDevicePoolScheduler> {
    GGUF_KV_SCHEDULER.get_or_init(|| {
        let evict_threshold = std::env::var("KAPSL_GGUF_EVICT_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|&v| v > 0.0 && v < 1.0)
            .unwrap_or(0.85);
        let cpu_slots = std::env::var("KAPSL_GGUF_CROSS_DEVICE_CPU_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(512);
        std::sync::Mutex::new(CrossDevicePoolScheduler::new(evict_threshold, cpu_slots))
    })
}

/// Pick the registered device with the most free KV blocks for the given geometry.
/// Falls back to `fallback_device_id` when `KAPSL_GGUF_AUTO_DEVICE` is off or when
/// no device is registered yet (e.g. the very first pool construction).
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn gguf_select_device(
    fallback_device_id: usize,
    kv_heads: usize,
    head_dim: usize,
) -> usize {
    if !std::env::var("KAPSL_GGUF_AUTO_DEVICE")
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(false)
    {
        return fallback_device_id;
    }
    let sched = gguf_global_kv_scheduler().lock().unwrap();
    let devices = sched.registered_devices();
    if devices.is_empty() {
        return fallback_device_id;
    }
    devices
        .into_iter()
        .max_by_key(|&d| sched.device_free_blocks(d, kv_heads, head_dim))
        .unwrap_or(fallback_device_id)
}

/// KV block data downloaded to CPU when the scheduler went idle.
///
/// Stored in `GgufSharedKvPoolState::evicted` until the next `reserve` call
/// restores the data back to freshly allocated GPU blocks.
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) struct CpuEvictedState {
    pub(super) store: CpuBlockStore,
    /// Slot indices: `slots[layer * n_logical + pos]`
    /// where `pos` is 0-indexed within the evicted (non-promoted) positions.
    pub(super) slots: Vec<u32>,
    /// Number of owned logical positions that were saved.
    pub(super) n_logical: usize,
    /// Original `n_logical_blocks` at eviction time, used by `needs_restore`
    /// to tell C++ which token count to force-re-reserve.
    pub(super) n_logical_at_eviction: usize,
}

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) struct GgufSharedKvPool {
    pub(super) state: Box<GgufSharedKvPoolState>,
    desc: Box<llama_kapsl_kv_pool_desc>,
    pub(super) topology: KvTopology,
}

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) struct GgufSharedKvPoolState {
    pub(super) handle: GpuPoolHandle,
    pub(super) metrics: Arc<Mutex<EngineMetrics>>,
    pub(super) device_id: usize,
    pub(super) n_layers: usize,
    pub(super) max_blocks_per_seq: usize,
    /// Optional prefix block cache. When present, `reserve_prefix` and
    /// `promote_prefix` callbacks are active.
    pub(super) prefix_cache: Option<Arc<Mutex<PrefixBlockCache>>>,
    /// Stable model identity hash (set at pool construction time).
    pub(super) model_fingerprint: u64,
    pub(super) inner: Mutex<GgufSharedKvReservation>,
    /// Number of concurrent sequence slots the combined block table holds
    /// (= scheduler max_concurrent). 0 disables multi-sequence batching.
    pub(super) n_seq_slots: usize,
    /// Multi-sequence reservation state: per-seq persistent block ownership plus
    /// the combined block table shared by all slots. Only used by the
    /// `reserve_seq` path; the single-sequence `inner` path is untouched.
    pub(super) multi: Mutex<GgufMultiSeqState>,
    /// CPU-side KV block backup, populated by `evict_to_cpu()`.
    /// Cleared by the next `reserve` call which uploads data back to GPU.
    pub(super) evicted: Mutex<Option<CpuEvictedState>>,
    /// When true, `run_scheduler` calls `evict_to_cpu()` before blocking on
    /// the idle receive.  Controlled by `KAPSL_GGUF_EVICT_ON_IDLE`.
    pub(super) evict_when_idle: bool,
    /// Windowed KV allocation for SWA layers (Phase 2). `None` = uniform full
    /// allocation on every layer (the only mode before Phase 2, and still the
    /// default). When set, `reserve`/`reserve_prefix` route to the windowed
    /// reservation below and the prefix cache and CPU eviction are bypassed
    /// (ring blocks are overwritten in place, so their KV cannot be reused
    /// across sessions or snapshotted).
    pub(super) windowed: Option<GgufWindowedKvConfig>,
    /// Single-sequence windowed reservation, used instead of `inner` when
    /// `windowed` is set. Per-layer block ownership: full layers hold one
    /// block per logical position, SWA layers hold at most the ring.
    pub(super) windowed_inner: Mutex<GgufWindowedReservation>,
}

#[cfg(feature = "gguf-cuda-shared-kv")]
impl Drop for GgufSharedKvPool {
    fn drop(&mut self) {
        gguf_global_kv_scheduler()
            .lock()
            .unwrap()
            .unregister_pool(self.state.device_id, &self.state.handle.pool);
    }
}

/// cudarc 0.12's `htod_sync_copy`: the upload must have landed before the
/// table's address is handed to llama.cpp, which reads it on its own stream.
#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn htod_sync_copy<T: DeviceRepr>(
    device: &Arc<CudaStream>,
    src: &[T],
) -> Result<CudaSlice<T>, DriverError> {
    let dst = device.clone_htod(src)?;
    device.synchronize()?;
    Ok(dst)
}

#[cfg(feature = "gguf-cuda-shared-kv")]
pub(super) fn block_table_ptr(table: &CudaSlice<u32>) -> *mut u32 {
    table.device_ptr(table.stream()).0 as *mut u32
}

/// Single-sequence reservation state for windowed (Phase 2) allocation.
///
/// Unlike [`GgufSharedKvReservation`]'s flat `[layer * n_new + pos]` layout,
/// ownership is per-layer because SWA layers cap out at the ring size while
/// full layers keep growing with the context.
#[cfg(feature = "gguf-cuda-shared-kv")]
#[derive(Default)]
pub(super) struct GgufWindowedReservation {
    /// Per-layer physical blocks, in logical order; SWA layers wrap around
    /// (`len == min(n_logical_blocks, window_blocks)`).
    pub(super) layers: Vec<Vec<u32>>,
    pub(super) block_table: Option<CudaSlice<u32>>,
    pub(super) n_logical_blocks: usize,
    pub(super) n_tokens_reserved: usize,
}

/// Per-session reservation state.
///
/// Block layout (per-layer pools, as in llama.cpp's paged KV):
///
/// ```text
/// owned_blocks[layer * n_new_logical + pos]
/// ```
///
/// where `pos` is 0-indexed within the freshly allocated positions (i.e. the
/// positions that did NOT come from the prefix cache).
#[cfg(feature = "gguf-cuda-shared-kv")]
#[derive(Default)]
pub(super) struct GgufSharedKvReservation {
    /// Freshly allocated blocks (prefix-cache hits NOT included).
    /// Layout: `owned_blocks[layer * n_new_logical + pos]`.
    pub(super) owned_blocks: Vec<u32>,
    /// Logical positions covered by `owned_blocks` per layer.
    pub(super) n_new_logical: usize,
    /// Chained hashes for ALL logical positions:
    ///   `all_hashes[0..n_prefix_hits]`       — prefix-cache borrows
    ///   `all_hashes[n_prefix_hits..]`         — newly allocated positions
    pub(super) all_hashes: Vec<u64>,
    /// Number of leading logical positions that came from the prefix cache.
    pub(super) n_prefix_hits: usize,
    /// How many of the new logical positions (from `n_prefix_hits` onward)
    /// have been promoted to the prefix cache and are now cache-owned.
    pub(super) n_promoted_logical: usize,
    pub(super) model_fingerprint: u64,
    pub(super) block_table: Option<CudaSlice<u32>>,
    pub(super) block_table_host: Vec<u32>,
    pub(super) n_logical_blocks: usize,
    pub(super) n_tokens_reserved: usize,
}

/// Multi-sequence reservation state for concurrent paged decode.
///
/// Each active sequence (keyed by its scheduler seq_id, which doubles as its
/// block-table slot) persistently owns physical blocks — grow-only, never freed
/// mid-decode — so its KV data survives across steps. The combined block table
/// is `[n_seq_slots, n_layers, max_blocks_per_seq]` flattened; the kernels select
/// a token's slice via `seq_slot * (n_layers * max_blocks_per_seq)`.
#[cfg(feature = "gguf-cuda-shared-kv")]
#[derive(Default)]
pub(super) struct GgufMultiSeqState {
    /// seq_id -> owned[layer] = logical-ordered physical block ids.
    pub(super) sessions: std::collections::HashMap<u64, Vec<Vec<u32>>>,
    /// Host mirror of the combined block table, len `n_seq_slots * seq_stride`.
    pub(super) combined_host: Vec<u32>,
    /// Device copy of `combined_host`; its pointer is handed to llama.cpp.
    pub(super) combined_device: Option<CudaSlice<u32>>,
    /// True when `combined_host` has changed since `combined_device` was uploaded.
    pub(super) combined_dirty: bool,
    /// seq_id -> logical blocks committed to its block-table region. Needed in
    /// windowed mode, where per-layer ownership lengths cap at the ring size
    /// and can no longer be used to infer the logical coverage.
    pub(super) seq_logical: std::collections::HashMap<u64, usize>,
}

#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe impl Send for GgufSharedKvPool {}
#[cfg(feature = "gguf-cuda-shared-kv")]
unsafe impl Sync for GgufSharedKvPool {}

#[cfg(feature = "gguf-cuda-shared-kv")]
impl GgufSharedKvPool {
    pub(super) fn new(
        handle: GpuPoolHandle,
        metrics: Arc<Mutex<EngineMetrics>>,
        device_id: usize,
        cuda_ordinal: usize,
        n_layers: usize,
        ctx_per_seq: usize,
        max_concurrent: usize,
        prefix_cache: Option<Arc<Mutex<PrefixBlockCache>>>,
        model_fingerprint: u64,
        windowed: Option<GgufWindowedKvConfig>,
    ) -> Self {
        let pool_arc = handle.pool.clone();
        let block_size = handle.pool.block_size().max(1);
        let max_blocks_per_seq = ctx_per_seq.div_ceil(block_size).max(1);
        let has_prefix = prefix_cache.is_some();
        let topology = gguf_shared_kv_topology(
            model_fingerprint,
            n_layers,
            block_size,
            handle.pool.num_kv_heads(),
            handle.pool.head_dim(),
            windowed
                .as_ref()
                .map(|config| (config.swa_layers.as_slice(), config.window_tokens)),
        );
        debug_assert!(topology.validate().is_ok());
        // Combined block table geometry for multi-sequence batching.
        let n_seq_slots = max_concurrent.max(1);
        let block_table_seq_stride = n_layers * max_blocks_per_seq;
        let combined_host = vec![0u32; n_seq_slots * block_table_seq_stride];
        let evict_when_idle = std::env::var("KAPSL_GGUF_EVICT_ON_IDLE")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(false);

        let mut state = Box::new(GgufSharedKvPoolState {
            handle,
            metrics,
            device_id,
            n_layers,
            max_blocks_per_seq,
            prefix_cache,
            model_fingerprint,
            inner: Mutex::new(GgufSharedKvReservation::default()),
            n_seq_slots,
            multi: Mutex::new(GgufMultiSeqState {
                combined_host,
                ..Default::default()
            }),
            evicted: Mutex::new(None),
            evict_when_idle,
            windowed,
            windowed_inner: Mutex::new(GgufWindowedReservation::default()),
        });
        let state_ptr = (&mut *state) as *mut GgufSharedKvPoolState;
        let pool = &state.handle.pool;
        let desc = Box::new(llama_kapsl_kv_pool_desc {
            user_data: state_ptr.cast(),
            // llama.cpp wraps the pool with ggml's CUDA backend, which numbers
            // devices by CUDA ordinal; the engine id stays in `state.device_id`.
            device_id: cuda_ordinal as u32,
            block_size: pool.block_size() as u32,
            // Physical block ids are relative to the whole device backing, so
            // GGML's buffer must cover the whole addressable span. Allocation
            // remains limited independently by the view/engine quota.
            num_blocks: pool.addressable_blocks() as u32,
            num_kv_heads: pool.num_kv_heads() as u32,
            head_dim: pool.head_dim() as u32,
            dtype: LLAMA_KAPSL_KV_DTYPE_F16,
            // SAFETY: llama.cpp receives the whole backing plus a block table;
            // the shared-KV allocator supplies only live blocks owned by this view.
            device_base: unsafe { pool.device_base_ptr() },
            block_table_device: std::ptr::null_mut(),
            block_table_layer_stride: max_blocks_per_seq as u32,
            n_layers: n_layers as u32,
            max_blocks_per_seq: max_blocks_per_seq as u32,
            // Multi-sequence combined block table geometry.
            block_table_seq_stride: block_table_seq_stride as u32,
            n_seq_slots: n_seq_slots as u32,
            model_fingerprint,
            reserve: Some(gguf_kapsl_kv_reserve),
            reserve_seq: Some(gguf_kapsl_kv_reserve_seq),
            commit_seq: Some(gguf_kapsl_kv_commit_seq),
            release: Some(gguf_kapsl_kv_release),
            touch: Some(gguf_kapsl_kv_touch),
            reserve_prefix: if has_prefix {
                Some(gguf_kapsl_kv_reserve_prefix)
            } else {
                None
            },
            promote_prefix: None, // handled via promote_if_pending() from Rust
            needs_restore: Some(gguf_kapsl_kv_needs_restore),
        });
        let kv_pool = Self {
            state,
            desc,
            topology,
        };
        gguf_global_kv_scheduler()
            .lock()
            .unwrap()
            .register_pool(device_id, pool_arc);
        log::debug!("[gguf] registered device {device_id} pool with cross-device KV scheduler");
        kv_pool
    }

    /// Promote newly computed KV blocks to the prefix cache.
    ///
    /// Must be called after a successful `ctx.decode()` when a prefill batch was
    /// processed.  No-op when the prefix cache is disabled or there is nothing
    /// to promote.
    pub(super) fn promote_if_pending(&mut self) {
        let state = &mut *self.state;
        let Some(cache) = &state.prefix_cache else {
            return;
        };
        let mut inner = state.inner.lock().unwrap();
        let n_new = inner.n_new_logical;
        if n_new == 0 || inner.n_promoted_logical >= n_new {
            return;
        }

        let start = inner.n_promoted_logical;
        let fp = inner.model_fingerprint;
        let pool = state.handle.pool.clone();
        let n_layers = state.n_layers;
        let device_id = state.device_id;
        let mut c = match cache.lock() {
            Ok(c) => c,
            Err(_) => return,
        };

        let mut promoted = start;
        for pos in start..n_new {
            let hash_idx = inner.n_prefix_hits + pos;
            let Some(&hash) = inner.all_hashes.get(hash_idx) else {
                break;
            };

            // Build the block_ids Vec for this logical position (one block per layer).
            let block_ids: Vec<u32> = (0..n_layers)
                .map(|layer| inner.owned_blocks[layer * n_new + pos])
                .collect();

            // Count a position as promoted ONLY when the cache actually took
            // ownership of its blocks. On AlreadyPresent/Rejected the blocks stay
            // session-owned (freed at release via the un-promoted range) and no
            // cache refcount was taken for them, so counting them would leak the
            // blocks and unbalance the release() accounting.
            match c.insert(fp, hash, device_id, pool.clone(), block_ids, 1) {
                kapsl_hal::prefix_cache::PrefixInsert::Inserted => promoted += 1,
                _ => break, // cache full or hash already cached — stop
            }
        }
        inner.n_promoted_logical = promoted;
    }

    /// Download un-promoted owned KV blocks to CPU and free their GPU slots.
    ///
    /// Intended to be called from `run_scheduler` when the model goes idle
    /// (no active or pending sequences).  The freed GPU blocks become available
    /// for other sessions/models in the shared pool.
    ///
    /// On the next `ctx.decode()` call, the C++ `init_batch` will detect the
    /// eviction via `needs_restore`, force a re-reserve, and our reserve
    /// callback will re-upload the saved data to freshly allocated GPU blocks.
    ///
    /// Returns `true` if blocks were actually evicted.
    pub(super) fn evict_to_cpu(&mut self) -> bool {
        let state = &*self.state;

        // Skip if already evicted.
        if state.evicted.lock().unwrap().is_some() {
            return false;
        }

        let mut inner = state.inner.lock().unwrap();
        let n_new = inner.n_new_logical;
        let n_promoted = inner.n_promoted_logical;
        let n_owned = n_new.saturating_sub(n_promoted);
        let n_logical_orig = inner.n_logical_blocks;

        if n_owned == 0 {
            return false;
        }

        let n_layers = state.n_layers;
        let pool = &state.handle.pool;

        // Download each un-promoted owned block to CPU.
        let n_slots = n_owned * n_layers;
        let mut store = CpuBlockStore::new(
            n_slots,
            pool.num_kv_heads(),
            pool.block_size(),
            pool.head_dim(),
        );
        let mut slots: Vec<u32> = Vec::with_capacity(n_slots);

        for layer in 0..n_layers {
            for pos in n_promoted..n_new {
                let block_id = match inner.owned_blocks.get(layer * n_new + pos) {
                    Some(&id) => id,
                    None => return false,
                };
                match pool.download_block(block_id) {
                    Ok(data) => match store.store_block(&data) {
                        Ok(slot) => slots.push(slot),
                        Err(_) => return false,
                    },
                    Err(_) => return false,
                }
            }
        }

        // Release prefix borrows + free all un-promoted GPU blocks.
        gguf_release_reservation_inner(&mut inner, &state.prefix_cache, pool, n_layers);
        drop(inner);

        *state.evicted.lock().unwrap() = Some(CpuEvictedState {
            store,
            slots,
            n_logical: n_owned,
            n_logical_at_eviction: n_logical_orig,
        });

        log::info!(
            "[gguf] evicted {} owned positions ({} GPU blocks freed) to CPU",
            n_owned,
            n_owned * n_layers
        );
        true
    }

    pub(super) fn desc_ptr(&mut self) -> *mut llama_kapsl_kv_pool_desc {
        (&mut *self.desc) as *mut llama_kapsl_kv_pool_desc
    }
}

#[cfg(feature = "gguf-cuda-shared-kv")]
impl Drop for GgufSharedKvPoolState {
    fn drop(&mut self) {
        let inner = self.inner.lock().unwrap();
        // Release prefix cache borrows (prefix hits + promoted blocks).
        if let Some(cache) = &self.prefix_cache {
            if let Ok(mut c) = cache.lock() {
                let n_borrow = inner.n_prefix_hits + inner.n_promoted_logical;
                let fp = inner.model_fingerprint;
                for &hash in inner.all_hashes.get(..n_borrow).unwrap_or(&[]) {
                    c.release(fp, hash);
                }
            }
        }
        // Free un-promoted owned blocks.  Promoted blocks are now cache-owned.
        let n_new = inner.n_new_logical;
        let n_layers = self.n_layers;
        for layer in 0..n_layers {
            for pos in inner.n_promoted_logical..n_new {
                let block = inner.owned_blocks[layer * n_new + pos];
                self.handle.pool.free_block(block);
            }
        }
        drop(inner);
        // Free the windowed (Phase 2) reservation's per-layer blocks.
        let mut w = self.windowed_inner.lock().unwrap();
        for layer in std::mem::take(&mut w.layers) {
            for b in layer {
                self.handle.pool.free_block(b);
            }
        }
    }
}
