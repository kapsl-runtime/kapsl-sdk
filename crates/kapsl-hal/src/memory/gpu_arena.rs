//! GPU arenas and the runtime-owned, geometry-neutral device pool.
//!
//! The arena owns one `cudaMalloc` and hands out typed sub-slices via a
//! bump-pointer allocator. This avoids the per-tensor fragmentation that
//! comes from thousands of individual allocations and gives the native
//! backend a contiguous, predictable memory layout.
//!
//! # Regions
//!
//! ```text
//! ┌─────────────────────────────────────────────────────┐
//! │                    GPU Arena                        │
//! ├──────────────────┬──────────────────┬───────────────┤
//! │  Weight region   │  KV block pool   │  Activation   │
//! │  (static, RO)    │  (paged, RW)     │  workspace    │
//! └──────────────────┴──────────────────┴───────────────┘
//! ```

#[cfg(feature = "cuda")]
use cudarc::driver::{result, sys, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr};
#[cfg(feature = "cuda")]
use std::sync::atomic::Ordering;
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "cuda")]
use thiserror::Error;

#[cfg(feature = "cuda")]
#[path = "gpu_arena/arena.rs"]
mod arena;
#[cfg(feature = "cuda")]
#[path = "gpu_arena/block_table.rs"]
mod block_table;
#[cfg(feature = "cuda")]
#[path = "gpu_arena/buffer.rs"]
mod buffer;
#[cfg(feature = "cuda")]
#[path = "gpu_arena/kv_pool_view.rs"]
mod kv_pool_view;
#[cfg(feature = "cuda")]
#[path = "gpu_arena/owner.rs"]
mod owner;
#[cfg(feature = "cuda")]
#[path = "gpu_arena/policy.rs"]
mod policy;
#[cfg(feature = "cuda")]
#[path = "gpu_arena/range_allocator.rs"]
mod range_allocator;
#[cfg(feature = "cuda")]
#[path = "gpu_arena/snapshot.rs"]
mod snapshot;
#[cfg(feature = "cuda")]
pub use arena::*;
pub use crate::pool_backend::PoolBackend;
#[cfg(feature = "cuda")]
pub use block_table::*;
#[cfg(feature = "cuda")]
pub use buffer::*;
#[cfg(feature = "cuda")]
pub use kv_pool_view::*;
#[cfg(feature = "cuda")]
pub use owner::*;
#[cfg(feature = "cuda")]
pub use policy::*;
#[cfg(feature = "cuda")]
use range_allocator::*;
#[cfg(feature = "cuda")]
pub use snapshot::*;

#[cfg(feature = "cuda")]
#[derive(Debug, Error)]
pub enum ArenaError {
    #[error("CUDA driver error: {0}")]
    Cuda(#[from] cudarc::driver::DriverError),
    #[error("Arena out of memory: requested {requested} bytes, {available} available")]
    Oom { requested: usize, available: usize },
    #[error("Block pool exhausted: no free blocks remaining")]
    NoFreeBlocks,
    #[error("Block pool has no contiguous run of {requested} blocks ({free} free total)")]
    NoContiguousRun { requested: usize, free: usize },
    #[error("invalid allocation request: bytes and alignment must both be non-zero")]
    InvalidAllocationRequest,
    #[error(
        "device-pool quota exceeded for {owner:?}: requested {requested} bytes, {available} available"
    )]
    QuotaExceeded {
        owner: PoolOwner,
        requested: usize,
        available: usize,
    },
    #[error("allocation is not live or does not belong to {owner:?}")]
    InvalidFree { owner: PoolOwner },
    #[error("cannot release reservation for {owner:?} while it still owns {usage} bytes")]
    OwnerInUse { owner: PoolOwner, usage: usize },
}

/// A byte extent allocated from [`GpuDevicePool`].
///
/// Fields are deliberately private: callers can inspect an allocation but
/// cannot forge one with a different owner before returning it to the pool.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuAllocation {
    offset: usize,
    bytes: usize,
    owner: PoolOwner,
    pool_id: u64,
}

#[cfg(feature = "cuda")]
impl GpuAllocation {
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn owner(&self) -> PoolOwner {
        self.owner
    }
}

#[cfg(feature = "cuda")]
#[path = "gpu_arena_region.rs"]
pub mod arena_region;
#[cfg(feature = "cuda")]
pub use arena_region::GpuArenaRegion;

/// Compatibility name for the single-arena allocator. The future common
/// device-pool facade will have a distinct API; existing base-pointer views
/// continue to refer to this exact arena type.
#[cfg(feature = "cuda")]
pub type GpuDevicePool = GpuArenaRegion;

#[cfg(all(test, feature = "cuda"))]
#[path = "gpu_arena_tests.rs"]
mod tests;

#[cfg(all(test, feature = "cuda"))]
#[path = "gpu_arena_initialization_tests.rs"]
mod initialization_tests;

#[cfg(all(test, feature = "cuda"))]
#[path = "gpu_arena_admission_tests.rs"]
mod admission_tests;
