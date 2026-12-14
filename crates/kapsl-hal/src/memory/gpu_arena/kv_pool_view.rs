//! `GpuKvPoolView`: the paged KV cache of one model geometry over the
//! runtime-owned device pool.

use crate::gpu_arena::{
    ArenaError, GpuAllocation, GpuDevicePool, PoolAllocationClass, PoolBackend, PoolOwner,
};
use cudarc::driver::{CudaStream, CudaView, CudaViewMut};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The backend label of the pool that [`GpuKvPoolView::new`] creates for one
/// view alone.
pub const STANDALONE_POOL_BACKEND: &str = "standalone";

// ─── GPU KV pool view ────────────────────────────────────────────────────────
//
// Paged KV cache on GPU, designed for sharing across multiple backend instances.
//
// Layout: [num_blocks, 2, num_kv_heads, block_size, head_dim] in f16.
//
// Dim 0: physical block index
// Dim 1: 0 = key, 1 = value
// Dim 2: KV head index
// Dim 3: token position within block
// Dim 4: head dimension element
//
// The view owns no CUDA allocation. Each block is a byte extent obtained from
// the runtime-owned `GpuDevicePool`; different model geometries therefore
// coexist safely in one backing allocation.

#[cfg(feature = "cuda")]
pub struct GpuKvPoolView {
    device_pool: Arc<GpuDevicePool>,
    owner: PoolOwner,
    block_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    cap_blocks: AtomicUsize,
    /// Physical block id → allocation. Retaining the allocation is required so
    /// the central allocator can validate owner, offset, and length on free.
    live_blocks: Mutex<HashMap<u32, GpuAllocation>>,
    /// Compatibility path for callers that request a contiguous run.
    live_runs: Mutex<HashMap<u32, (usize, GpuAllocation)>>,
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for GpuKvPoolView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuKvPoolView")
            .field("owner", &self.owner)
            .field("cap_blocks", &self.total_blocks())
            .field("block_size", &self.block_size)
            .field("num_kv_heads", &self.num_kv_heads)
            .field("head_dim", &self.head_dim)
            .field("free", &self.free_count())
            .finish()
    }
}

#[cfg(feature = "cuda")]
impl GpuKvPoolView {
    /// Compatibility constructor for a private KV pool. Runtime integrations
    /// should create one [`GpuDevicePool`] per device and call
    /// [`from_device_pool`](Self::from_device_pool) instead.
    pub fn new(
        device: Arc<CudaStream>,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, ArenaError> {
        let bytes_per_block = 2usize
            .checked_mul(num_kv_heads)
            .and_then(|n| n.checked_mul(block_size))
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(|n| n.checked_mul(std::mem::size_of::<half::f16>()))
            .ok_or(ArenaError::InvalidAllocationRequest)?;
        let bytes = num_blocks
            .checked_mul(bytes_per_block)
            .ok_or(ArenaError::InvalidAllocationRequest)?;
        let device_pool = Arc::new(GpuDevicePool::new(device, bytes)?);
        Self::from_device_pool(
            device_pool,
            // The pool is this view's alone, so no backend is named for it.
            PoolOwner::new(
                PoolBackend::from_static(STANDALONE_POOL_BACKEND),
                0,
                0,
                PoolAllocationClass::KvCache,
            ),
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
        )
    }

    /// Create a model-specific KV geometry view over a runtime-owned pool.
    pub fn from_device_pool(
        device_pool: Arc<GpuDevicePool>,
        owner: PoolOwner,
        cap_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, ArenaError> {
        if cap_blocks == 0
            || block_size == 0
            || num_kv_heads == 0
            || head_dim == 0
            || owner.class() != PoolAllocationClass::KvCache
        {
            return Err(ArenaError::InvalidAllocationRequest);
        }
        let bytes_per_block = 2usize
            .checked_mul(num_kv_heads)
            .and_then(|n| n.checked_mul(block_size))
            .and_then(|n| n.checked_mul(head_dim))
            .and_then(|n| n.checked_mul(std::mem::size_of::<half::f16>()))
            .ok_or(ArenaError::InvalidAllocationRequest)?;
        let quota_cap = device_pool.owner_quota(owner).max_bytes / bytes_per_block;
        let backing_cap = device_pool.capacity_bytes() / bytes_per_block;
        let cap_blocks = cap_blocks.min(quota_cap).min(backing_cap);
        if cap_blocks == 0 {
            return Err(ArenaError::Oom {
                requested: bytes_per_block,
                available: device_pool.free_bytes(),
            });
        }
        log::info!(
            "GPU KV view: owner={:?}, cap={} blocks × {} tokens ({}h × {}d), device pool={} MiB",
            owner,
            cap_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            device_pool.capacity_bytes() / (1024 * 1024),
        );

        Ok(Self {
            device_pool,
            owner,
            block_size,
            num_kv_heads,
            head_dim,
            cap_blocks: AtomicUsize::new(cap_blocks),
            live_blocks: Mutex::new(HashMap::new()),
            live_runs: Mutex::new(HashMap::new()),
        })
    }

    /// Allocate a free physical block. Returns the block index.
    pub fn alloc_block(&self) -> Result<u32, ArenaError> {
        let mut live = self.live_blocks.lock().unwrap();
        let run_count: usize = self
            .live_runs
            .lock()
            .unwrap()
            .values()
            .map(|(count, _)| *count)
            .sum();
        if live.len().saturating_add(run_count) >= self.total_blocks() {
            return Err(ArenaError::NoFreeBlocks);
        }
        let bytes = self.bytes_per_block();
        let allocation = self.device_pool.alloc(self.owner, bytes, bytes)?;
        let physical = allocation.offset() / bytes;
        let physical = u32::try_from(physical).map_err(|_| ArenaError::InvalidAllocationRequest)?;
        if live.contains_key(&physical) {
            let _ = self.device_pool.free(allocation);
            return Err(ArenaError::InvalidAllocationRequest);
        }
        live.insert(physical, allocation);
        Ok(physical)
    }

    /// Release a physical block back to the free pool.
    pub fn free_block(&self, block_id: u32) {
        if let Err(error) = self.try_free_block(block_id) {
            debug_assert!(false, "failed to free KV block {block_id}: {error}");
            log::error!("failed to free KV block {}: {}", block_id, error);
        }
    }

    pub fn try_free_block(&self, block_id: u32) -> Result<(), ArenaError> {
        let allocation = {
            self.live_blocks
                .lock()
                .unwrap()
                .remove(&block_id)
                .ok_or(ArenaError::InvalidFree { owner: self.owner })?
        };
        if let Err(error) = self.device_pool.free(allocation.clone()) {
            self.live_blocks
                .lock()
                .unwrap()
                .insert(block_id, allocation);
            return Err(error);
        }
        Ok(())
    }

    /// Allocate `n` *contiguous* physical blocks, returning the first index.
    ///
    /// Used by consumers that need flat device buffers carved out of the pool
    /// rather than paged single blocks. ORT now allocates directly from the
    /// geometry-neutral device pool and does not use this compatibility API.
    pub fn alloc_blocks_contiguous(&self, n: usize) -> Result<u32, ArenaError> {
        if n == 0 || self.used_count().saturating_add(n) > self.total_blocks() {
            return Err(ArenaError::NoContiguousRun {
                requested: n,
                free: self.free_count(),
            });
        }
        let block_bytes = self.bytes_per_block();
        let bytes = n
            .checked_mul(block_bytes)
            .ok_or(ArenaError::InvalidAllocationRequest)?;
        let allocation = self
            .device_pool
            .alloc(self.owner, bytes, block_bytes)
            .map_err(|_| ArenaError::NoContiguousRun {
                requested: n,
                free: self.free_count(),
            })?;
        let first = u32::try_from(allocation.offset() / block_bytes)
            .map_err(|_| ArenaError::InvalidAllocationRequest)?;
        self.live_runs
            .lock()
            .unwrap()
            .insert(first, (n, allocation));
        Ok(first)
    }

    /// Release a contiguous run previously returned by
    /// [`alloc_blocks_contiguous`](Self::alloc_blocks_contiguous).
    pub fn free_blocks_contiguous(&self, first: u32, n: usize) {
        let run = self.live_runs.lock().unwrap().remove(&first);
        match run {
            Some((actual, allocation)) if actual == n => {
                if let Err(error) = self.device_pool.free(allocation.clone()) {
                    self.live_runs
                        .lock()
                        .unwrap()
                        .insert(first, (actual, allocation));
                    log::error!("failed to free contiguous KV run: {error}");
                }
            }
            Some((actual, allocation)) => {
                self.live_runs
                    .lock()
                    .unwrap()
                    .insert(first, (actual, allocation));
                debug_assert_eq!(actual, n, "contiguous KV run length mismatch");
            }
            None => debug_assert!(false, "free of unknown contiguous KV run"),
        }
    }

    /// Number of free blocks remaining.
    pub fn free_count(&self) -> usize {
        self.max_allocatable_blocks()
    }

    /// Blocks this view can allocate now after applying its logical cap, the
    /// central quota policy, reservations, and current range fragmentation.
    pub fn max_allocatable_blocks(&self) -> usize {
        let cap_remaining = self.total_blocks().saturating_sub(self.used_count());
        cap_remaining.min(self.device_pool.max_allocatable(
            self.owner,
            self.bytes_per_block(),
            self.bytes_per_block(),
        ))
    }

    /// Total number of blocks in the pool.
    pub fn total_blocks(&self) -> usize {
        self.cap_blocks.load(Ordering::Relaxed)
    }

    pub fn set_cap_blocks(&self, cap: usize) {
        self.cap_blocks.store(cap, Ordering::Relaxed);
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Elements per physical block (key + value).
    pub fn elems_per_block(&self) -> usize {
        2 * self.num_kv_heads * self.block_size * self.head_dim
    }

    /// Bytes per physical block.
    pub fn bytes_per_block(&self) -> usize {
        self.elems_per_block() * std::mem::size_of::<half::f16>()
    }

    /// Logical byte cap visible through this geometry view.
    pub fn capacity_bytes(&self) -> usize {
        self.total_blocks().saturating_mul(self.bytes_per_block())
    }

    /// Number of blocks addressable from `device_base_ptr` in this view's
    /// geometry. This is the backing span, not the view's allocation quota.
    pub fn addressable_blocks(&self) -> usize {
        self.device_pool.capacity_bytes() / self.bytes_per_block()
    }

    /// Number of physical blocks currently allocated from the pool.
    pub fn used_count(&self) -> usize {
        let singles = self.live_blocks.lock().unwrap().len();
        let runs = self
            .live_runs
            .lock()
            .unwrap()
            .values()
            .map(|(count, _)| *count)
            .sum::<usize>();
        singles.saturating_add(runs)
    }

    /// Bytes currently allocated from the pool.
    pub fn used_bytes(&self) -> usize {
        self.used_count().saturating_mul(self.bytes_per_block())
    }

    /// Returns true if this pool has compatible geometry for the given model dimensions.
    pub fn is_compatible(&self, num_kv_heads: usize, head_dim: usize) -> bool {
        self.num_kv_heads == num_kv_heads && self.head_dim == head_dim
    }

    /// Download one block from GPU to a host Vec.
    /// Returned layout: `[K_data || V_data]` where each half is
    /// `[num_kv_heads * block_size * head_dim]` f16 elements.
    pub fn download_block(&self, block_id: u32) -> Result<Vec<half::f16>, ArenaError> {
        self.validate_live_block(block_id)?;
        let elems = self.elems_per_block();
        let base = block_id as usize * elems;
        // SAFETY: validate_live_block proves this view owns the requested
        // extent for the duration of this synchronous copy.
        let storage = unsafe { self.storage() };
        let block = self
            .device()
            .clone_dtoh(&storage.slice(base..base + elems))?;
        self.device().synchronize()?;
        Ok(block)
    }

    /// Copy one block from this pool to a block in another pool (same or different device).
    /// Routes through host memory — works over PCIe without peer access.
    pub fn copy_block_to_pool(
        &self,
        src_block: u32,
        dst_pool: &GpuKvPoolView,
        dst_block: u32,
    ) -> Result<(), ArenaError> {
        let data = self.download_block(src_block)?;
        let half_len = data.len() / 2;
        dst_pool.upload_block(dst_block, &data[..half_len], &data[half_len..])
    }

    /// Read-only view of the storage slice (for attention kernel reads).
    /// # Safety
    /// The returned view spans the entire shared backing. The caller must read
    /// only blocks that are live and owned by this view.
    pub unsafe fn storage(&self) -> CudaView<'_, half::f16> {
        self.device_pool.f16_storage()
    }

    /// Raw CUDA device pointer for FFI integrations that need to wrap the
    /// externally-owned KV storage without taking ownership.
    /// # Safety
    /// This pointer addresses the entire shared backing. FFI consumers must
    /// enforce this view's live-block ownership for every access.
    pub unsafe fn device_base_ptr(&self) -> *mut std::ffi::c_void {
        self.device_pool.base_ptr()
    }

    /// Raw CUDA device pointer to the start of a specific physical block.
    pub fn block_device_ptr(&self, block_id: u32) -> Result<*mut std::ffi::c_void, ArenaError> {
        self.validate_live_block(block_id)?;
        // SAFETY: pointer arithmetic is limited to the validated live block.
        Ok(
            (unsafe { self.device_base_ptr() } as usize
                + block_id as usize * self.bytes_per_block()) as *mut std::ffi::c_void,
        )
    }

    /// Mutable view of the storage slice (for KV-write kernels).
    ///
    /// # Safety
    /// Caller must ensure that the physical blocks it writes to are not
    /// concurrently written by another caller.  This invariant is upheld by
    /// the alloc_block/free_block protocol — only the block owner writes.
    pub unsafe fn storage_mut(&self) -> CudaViewMut<'_, half::f16> {
        unsafe { self.device_pool.f16_storage_mut() }
    }

    fn validate_live_block(&self, block_id: u32) -> Result<(), ArenaError> {
        if self.live_blocks.lock().unwrap().contains_key(&block_id) {
            return Ok(());
        }
        if self
            .live_runs
            .lock()
            .unwrap()
            .iter()
            .any(|(&first, &(count, _))| {
                let block = block_id as usize;
                let first = first as usize;
                block >= first && block < first.saturating_add(count)
            })
        {
            return Ok(());
        }
        Err(ArenaError::InvalidFree { owner: self.owner })
    }

    pub fn device(&self) -> &Arc<CudaStream> {
        self.device_pool.device()
    }

    pub fn device_pool(&self) -> &Arc<GpuDevicePool> {
        &self.device_pool
    }

    pub fn owner(&self) -> PoolOwner {
        self.owner
    }

    /// Upload a single KV block from host f16 data.
    ///
    /// `host_key` layout: `[num_kv_heads, block_size, head_dim]`
    /// `host_val` layout: `[num_kv_heads, block_size, head_dim]`
    pub fn upload_block(
        &self,
        block_id: u32,
        host_key: &[half::f16],
        host_val: &[half::f16],
    ) -> Result<(), ArenaError> {
        self.validate_live_block(block_id)?;
        let half_block = self.num_kv_heads * self.block_size * self.head_dim;
        assert_eq!(host_key.len(), half_block);
        assert_eq!(host_val.len(), half_block);

        let base = block_id as usize * self.elems_per_block();
        let key_offset = base;
        let val_offset = base + half_block;

        {
            // SAFETY: validate_live_block proves this view owns the extent.
            let mut storage = unsafe { self.storage_mut() };
            self.device().memcpy_htod(
                host_key,
                &mut storage.slice_mut(key_offset..key_offset + half_block),
            )?;
            self.device().synchronize()?;
        }
        {
            // SAFETY: validate_live_block proves this view owns the extent.
            let mut storage = unsafe { self.storage_mut() };
            self.device().memcpy_htod(
                host_val,
                &mut storage.slice_mut(val_offset..val_offset + half_block),
            )?;
            self.device().synchronize()?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for GpuKvPoolView {
    fn drop(&mut self) {
        let singles = self.live_blocks.get_mut().unwrap().drain().map(|(_, a)| a);
        let runs = self
            .live_runs
            .get_mut()
            .unwrap()
            .drain()
            .map(|(_, (_, a))| a);
        for allocation in singles.chain(runs) {
            if let Err(error) = self.device_pool.free(allocation) {
                log::error!("failed to release KV allocation while dropping view: {error}");
            }
        }
    }
}

/// Backward-compatible name for the KV geometry view.
#[cfg(feature = "cuda")]
pub type GpuBlockPool = GpuKvPoolView;
