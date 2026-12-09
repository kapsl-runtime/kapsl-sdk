//! `AlignedRangeAllocator`: aligned byte ranges within one backing
//! allocation, with coalescing on free.

use crate::gpu_arena::{ArenaError, GpuAllocation, PoolOwner};
use std::collections::BTreeMap;

/// First-fit allocator over aligned byte extents. Free extents are coalesced,
/// so metadata grows with fragmentation rather than pool capacity.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub(super) struct AlignedRangeAllocator {
    pub(super) capacity: usize,
    pub(super) free: BTreeMap<usize, usize>,
    pub(super) live: BTreeMap<usize, GpuAllocation>,
}

#[cfg(feature = "cuda")]
impl AlignedRangeAllocator {
    pub(super) fn new(capacity: usize) -> Self {
        let mut free = BTreeMap::new();
        if capacity > 0 {
            free.insert(0, capacity);
        }
        Self {
            capacity,
            free,
            live: BTreeMap::new(),
        }
    }

    fn align_up(value: usize, alignment: usize) -> Option<usize> {
        if alignment == 0 {
            return None;
        }
        let remainder = value % alignment;
        value.checked_add(if remainder == 0 {
            0
        } else {
            alignment - remainder
        })
    }

    pub(super) fn alloc(
        &mut self,
        pool_id: u64,
        owner: PoolOwner,
        bytes: usize,
        alignment: usize,
    ) -> Option<GpuAllocation> {
        if bytes == 0 || alignment == 0 {
            return None;
        }
        let selected = self.free.iter().find_map(|(&start, &len)| {
            let aligned = Self::align_up(start, alignment)?;
            let end = aligned.checked_add(bytes)?;
            (end <= start.checked_add(len)?).then_some((start, len, aligned, end))
        })?;
        let (start, len, aligned, end) = selected;
        self.free.remove(&start);
        if aligned > start {
            self.free.insert(start, aligned - start);
        }
        let extent_end = start + len;
        if end < extent_end {
            self.free.insert(end, extent_end - end);
        }
        let allocation = GpuAllocation {
            offset: aligned,
            bytes,
            owner,
            pool_id,
        };
        self.live.insert(aligned, allocation.clone());
        Some(allocation)
    }

    pub(super) fn free(&mut self, allocation: &GpuAllocation) -> Result<(), ArenaError> {
        match self.live.get(&allocation.offset) {
            Some(live) if live == allocation => {}
            _ => {
                return Err(ArenaError::InvalidFree {
                    owner: allocation.owner,
                })
            }
        }
        self.live.remove(&allocation.offset);

        let mut start = allocation.offset;
        let mut len = allocation.bytes;
        if let Some((&prev_start, &prev_len)) = self.free.range(..start).next_back() {
            if prev_start + prev_len == start {
                self.free.remove(&prev_start);
                start = prev_start;
                len += prev_len;
            }
        }
        if let Some((&next_start, &next_len)) = self.free.range(start..).next() {
            if start + len == next_start {
                self.free.remove(&next_start);
                len += next_len;
            }
        }
        self.free.insert(start, len);
        debug_assert!(start + len <= self.capacity);
        Ok(())
    }

    pub(super) fn free_bytes(&self) -> usize {
        self.free.values().copied().sum()
    }

    pub(super) fn largest_free_range_bytes(&self) -> usize {
        self.free.values().copied().max().unwrap_or(0)
    }

    pub(super) fn max_allocatable_units(&self, unit_bytes: usize, alignment: usize) -> usize {
        if unit_bytes == 0 || alignment == 0 {
            return 0;
        }
        let Some(stride) = Self::align_up(unit_bytes, alignment) else {
            return 0;
        };
        self.free
            .iter()
            .map(|(&start, &len)| {
                let Some(aligned) = Self::align_up(start, alignment) else {
                    return 0;
                };
                let prefix = aligned.saturating_sub(start);
                let usable = len.saturating_sub(prefix);
                if usable < unit_bytes {
                    0
                } else {
                    1 + (usable - unit_bytes) / stride
                }
            })
            .fold(0usize, usize::saturating_add)
    }
}
