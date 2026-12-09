//! A per-engine handle to a block pool with its own quota, and the
//! logical-to-physical block table of one sequence.

use crate::gpu_arena::GpuBlockPool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

// ─── GpuPoolHandle ───────────────────────────────────────────────────────────
//
// A handle to a (possibly shared) GpuBlockPool plus a dynamic per-engine quota.
//
// `blocks_per_engine` is intentionally stored per handle. Cloning a handle
// shares the same quota, while `for_engine()` creates a new handle for the same
// physical pool with an independent quota. Runtime policy can then rebalance
// per-model caps by updating each engine's own atomic.

#[cfg(feature = "cuda")]
#[derive(Clone)]
pub struct GpuPoolHandle {
    pub pool: Arc<GpuBlockPool>,
    /// Maximum blocks this engine may hold simultaneously.
    /// Shared across all engines on the same device; updated on attach/detach.
    pub blocks_per_engine: Arc<AtomicUsize>,
}

#[cfg(feature = "cuda")]
impl GpuPoolHandle {
    /// Wrap a freshly-created private pool (cap = all blocks).
    pub fn private(pool: Arc<GpuBlockPool>) -> Self {
        let cap = pool.total_blocks();
        Self::with_cap(pool, cap)
    }

    /// Wrap an existing pool with an explicit per-engine cap.
    pub fn with_cap(pool: Arc<GpuBlockPool>, cap: usize) -> Self {
        Self {
            pool,
            blocks_per_engine: Arc::new(AtomicUsize::new(cap.max(1))),
        }
    }

    /// Create a new per-engine handle for the same physical pool.
    pub fn for_engine(&self, cap: usize) -> Self {
        Self::with_cap(self.pool.clone(), cap)
    }

    pub fn cap(&self) -> usize {
        self.blocks_per_engine.load(Ordering::Relaxed)
    }

    pub fn set_cap(&self, cap: usize) {
        self.blocks_per_engine.store(cap.max(1), Ordering::Relaxed);
    }
}

// ─── BlockTable ──────────────────────────────────────────────────────────────
//
// Per-sequence mapping from logical block → physical block.

#[cfg(feature = "cuda")]
pub struct BlockTable {
    /// Logical-to-physical block mapping (host side for management).
    table: Vec<i32>,
    /// Length of the table (number of logical blocks allocated).
    len: usize,
}

#[cfg(feature = "cuda")]
impl BlockTable {
    pub fn new() -> Self {
        Self {
            table: Vec::new(),
            len: 0,
        }
    }

    pub fn push(&mut self, physical_block: u32) {
        if self.len < self.table.len() {
            self.table[self.len] = physical_block as i32;
        } else {
            self.table.push(physical_block as i32);
        }
        self.len += 1;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[i32] {
        &self.table[..self.len]
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}

#[cfg(feature = "cuda")]
impl Default for BlockTable {
    fn default() -> Self {
        Self::new()
    }
}
