//! Storage under the paged host KV cache: the block allocator, the block
//! table of a sequence, and the CPU store for offloaded sequences.

use crate::kv_cache::PackedLayerKv;
use half::f16;
use std::collections::{HashMap, VecDeque};

pub(super) struct PagedBlockAllocator {
    free_blocks: VecDeque<usize>,
    ref_counts: Vec<u32>,
    pub(super) total_blocks: usize,
}

impl PagedBlockAllocator {
    pub(super) fn new(total_blocks: usize) -> Self {
        let free_blocks: VecDeque<usize> = (0..total_blocks).collect();
        let ref_counts = vec![0; total_blocks];
        Self {
            free_blocks,
            ref_counts,
            total_blocks,
        }
    }

    pub(super) fn allocate(&mut self) -> Option<usize> {
        if let Some(block) = self.free_blocks.pop_front() {
            self.ref_counts[block] = 1;
            Some(block)
        } else {
            None
        }
    }

    pub(super) fn free(&mut self, block: usize) {
        if block >= self.total_blocks {
            return;
        }
        if self.ref_counts[block] == 0 {
            return;
        }
        self.ref_counts[block] -= 1;
        if self.ref_counts[block] == 0 {
            self.free_blocks.push_front(block);
        }
    }

    pub(super) fn add_ref(&mut self, block: usize) {
        assert!(block < self.total_blocks);
        assert!(self.ref_counts[block] > 0, "Cannot add ref to free block");
        self.ref_counts[block] += 1;
    }

    pub(super) fn get_ref_count(&self, block: usize) -> u32 {
        if block < self.total_blocks {
            self.ref_counts[block]
        } else {
            0
        }
    }

    pub(super) fn free_count(&self) -> usize {
        self.free_blocks.len()
    }
}

pub(super) struct PagedSequence {
    pub(super) blocks: VecDeque<usize>,
    pub(super) current_len: usize,
    pub(super) packed_layers: Vec<Option<PackedLayerKv>>,
    pub(super) last_access: u64,
    pub(super) tokens: Vec<u64>,
    /// Eviction priority mirror from the owning `SequenceGroup`.
    /// Lower value → evicted first when blocks are scarce.
    pub(super) priority: u8,
}

impl PagedSequence {
    pub(super) fn new(num_layers: usize) -> Self {
        let mut packed_layers = Vec::with_capacity(num_layers);
        packed_layers.resize_with(num_layers, || None);
        Self {
            blocks: VecDeque::new(),
            current_len: 0,
            packed_layers,
            last_access: 0,
            tokens: Vec::new(),
            priority: 0,
        }
    }
}

/// Snapshot of one offloaded sequence kept in CPU memory.
pub(super) struct OffloadedSequence {
    /// KV block data in block-index order.
    /// Each entry is `(key_data, value_data)` with `block_stride` f16 elements.
    pub(super) blocks: Vec<(Vec<f16>, Vec<f16>)>,
    /// Number of valid tokens when the sequence was offloaded.
    pub(super) current_len: usize,
    /// Priority inherited from the originating `SequenceGroup`.
    pub(super) priority: u8,
}

/// CPU-side store for sequences whose KV blocks have been offloaded from GPU.
///
/// When the GPU block pool is exhausted and inactive-sequence eviction cannot
/// free space, the lowest-priority inactive sequence's KV data is copied here
/// instead of being permanently discarded.  `restore_offloaded_sequence_inner`
/// allocates fresh GPU blocks and copies the data back, allowing the sequence
/// to continue without recomputing the prefix.
pub struct CpuKvBlockStore {
    /// Maps `sequence_id` → stored block data + metadata.
    sequences: HashMap<u64, OffloadedSequence>,
    /// Elements per block: `num_layers * num_heads * block_size * head_dim`.
    block_stride: usize,
    /// Running total of blocks across all stored sequences.
    total_blocks: usize,
}

impl CpuKvBlockStore {
    pub(super) fn new(block_stride: usize) -> Self {
        Self {
            sequences: HashMap::new(),
            block_stride,
            total_blocks: 0,
        }
    }

    /// Copy all blocks for a sequence from the GPU storage slices into CPU
    /// memory, preserving their order so they can be restored later.
    pub(super) fn offload_sequence(
        &mut self,
        sequence_id: u64,
        block_ids: &[usize],
        current_len: usize,
        priority: u8,
        key_storage: &[f16],
        value_storage: &[f16],
    ) {
        let mut block_data = Vec::with_capacity(block_ids.len());
        for &block_id in block_ids {
            let start = block_id * self.block_stride;
            let end = start + self.block_stride;
            if end <= key_storage.len() {
                block_data.push((
                    key_storage[start..end].to_vec(),
                    value_storage[start..end].to_vec(),
                ));
            }
        }
        self.total_blocks += block_data.len();
        self.sequences.insert(
            sequence_id,
            OffloadedSequence {
                blocks: block_data,
                current_len,
                priority,
            },
        );
    }

    pub(super) fn has_sequence(&self, sequence_id: u64) -> bool {
        self.sequences.contains_key(&sequence_id)
    }

    /// Remove and return the stored data for `sequence_id`, if present.
    pub(super) fn take_sequence(&mut self, sequence_id: u64) -> Option<OffloadedSequence> {
        if let Some(entry) = self.sequences.remove(&sequence_id) {
            self.total_blocks = self.total_blocks.saturating_sub(entry.blocks.len());
            Some(entry)
        } else {
            None
        }
    }

    /// Put back a sequence that could not be restored (not enough GPU blocks).
    pub(super) fn return_sequence(&mut self, sequence_id: u64, entry: OffloadedSequence) {
        self.total_blocks += entry.blocks.len();
        self.sequences.insert(sequence_id, entry);
    }

    /// Total number of GPU blocks whose data is currently held in CPU memory.
    pub fn offloaded_block_count(&self) -> usize {
        self.total_blocks
    }

    pub fn is_empty(&self) -> bool {
        self.sequences.is_empty()
    }
}
