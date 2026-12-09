//! Dense and paged host KV-cache implementations.

use half::f16;
use ndarray::Array4;
use std::sync::Arc;

#[path = "kv_cache/dense.rs"]
mod dense;
#[path = "kv_cache/paged.rs"]
mod paged;
#[path = "kv_cache/paged_store.rs"]
mod paged_store;

pub use dense::*;
pub use paged::*;
pub use paged_store::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvCacheMode {
    #[default]
    Dense,
    Paged,
}

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum KvEvictionPolicy {
    #[default]
    None,
    LruInactive,
    Fifo,
}

#[derive(Clone, Debug)]
pub struct KvCacheConfig {
    pub mode: KvCacheMode,
    pub block_size: usize,
    pub total_blocks: usize,
    pub eviction_policy: KvEvictionPolicy,
    /// Max number of completed SequenceKvCache objects to hold in the dense
    /// cache free-list for reuse. Capping this prevents unbounded RSS growth
    /// when many sequences finish without new ones arriving.
    pub dense_free_list_cap: usize,
    /// Initial per-sequence KvTensor allocation in tokens. Sequences grow
    /// dynamically up to max_seq_len. Tuned per-model via metadata.json
    /// `kv_cache.initial_seq_len`. Default: 256.
    pub initial_seq_len: usize,
    /// When set, compress KV entries using TurboQuant at this bit width (2, 3, or 4).
    /// Reduces peak memory for long contexts at the cost of decompression overhead
    /// per decode step. Only applies when `head_dim` is a power of two.
    pub tq_compression_bits: Option<u8>,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            mode: KvCacheMode::Dense,
            block_size: 16,
            total_blocks: 2048,
            eviction_policy: KvEvictionPolicy::LruInactive,
            // Retained sequences need a model-lifetime authority lease. Keep
            // the default cache fully elastic; operators may opt into a
            // bounded retained free list explicitly.
            dense_free_list_cap: 0,
            initial_seq_len: 256,
            tq_compression_bits: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct KvCacheStats {
    pub mode: KvCacheMode,
    pub bytes_used: usize,
    pub bytes_capacity: usize,
    pub blocks_total: usize,
    pub blocks_free: usize,
    pub sequences: usize,
    pub evicted_blocks: u64,
    pub evicted_sequences: u64,
    pub packed_layers: usize,
    /// Blocks currently held in the CPU offload store (paged mode only).
    pub cpu_offloaded_blocks: u64,
    /// Number of allocate_sequence calls that reused a cached prefix (paged mode).
    pub prefix_reuse_hits: u64,
    /// Cumulative prompt tokens skipped via prefix reuse (paged mode).
    pub prefix_reuse_tokens_saved: u64,
}

#[derive(Debug)]
pub enum KvCacheError {
    OutOfBlocks,
}

impl std::fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KvCacheError::OutOfBlocks => write!(f, "KV cache out of blocks"),
        }
    }
}

impl std::error::Error for KvCacheError {}

pub struct KvView {
    pub key: Arc<[f16]>,
    pub value: Arc<[f16]>,
    pub length: usize,
}

/// Repack a layer view's keys into the `[1, heads, seq, head_dim]` layout the
/// ONNX decode path expects, dropping the unused tail of each head's slot.
///
/// Storage-independent -- `DenseKvCache` and `PagedKvCache` carried
/// byte-identical copies of this, so it lives outside both.
fn pack_layer_view_as_onnx(
    view: &KvView,
    num_heads: usize,
    head_dim: usize,
) -> Option<Array4<f16>> {
    let seq_len = view.length;

    let stride = num_heads * head_dim;
    if stride == 0 || !view.key.len().is_multiple_of(stride) {
        return None;
    }
    let max_seq_len = view.key.len() / stride;
    if seq_len > max_seq_len {
        return None;
    }

    let total = num_heads * seq_len * head_dim;
    let mut packed = vec![f16::ZERO; total];
    for h in 0..num_heads {
        let head_offset = h * max_seq_len * head_dim;
        let packed_offset = h * seq_len * head_dim;
        for pos in 0..seq_len {
            let src = head_offset + pos * head_dim;
            let dst = packed_offset + pos * head_dim;
            let src_end = src + head_dim;
            let dst_end = dst + head_dim;
            if src_end <= view.key.len() {
                packed[dst..dst_end].copy_from_slice(&view.key[src..src_end]);
            }
        }
    }

    Array4::from_shape_vec((1, num_heads, seq_len, head_dim), packed).ok()
}

pub struct PackedKvView {
    pub key: Arc<[f16]>,
    pub value: Arc<[f16]>,
    pub length: usize,
}

#[derive(Debug)]
pub struct KvTensor {
    data: Vec<f16>,
    num_heads: usize,
    /// The currently allocated sequence length (may be less than max_seq_len).
    allocated_seq_len: usize,
    /// The absolute maximum sequence length for this tensor.
    max_seq_len: usize,
    head_dim: usize,
}

impl KvTensor {
    /// Create a new KvTensor.
    ///
    /// `initial_seq_len` controls how many positions are allocated up front.
    /// Pass `KvCacheConfig::initial_seq_len` (or 256 as a safe default).
    /// The tensor grows on demand up to `max_seq_len`.
    pub fn new(
        num_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        initial_seq_len: usize,
    ) -> Self {
        let initial_cap = initial_seq_len.clamp(1, max_seq_len.max(1));
        let size = num_heads * initial_cap * head_dim;
        Self {
            data: vec![f16::ZERO; size],
            num_heads,
            allocated_seq_len: initial_cap,
            max_seq_len,
            head_dim,
        }
    }

    /// Grow the backing buffer so that `allocated_seq_len` is at least `required`.
    /// Existing data is preserved via `Vec::resize`. The layout is
    /// `[num_heads, allocated_seq_len, head_dim]` so growing the seq dimension
    /// means we must re-layout the existing heads.
    fn grow_to(&mut self, required: usize) {
        if required <= self.allocated_seq_len {
            return;
        }
        let new_cap = required.next_power_of_two().min(self.max_seq_len);
        let old_seq = self.allocated_seq_len;
        let new_size = self.num_heads * new_cap * self.head_dim;
        let mut new_data = vec![f16::ZERO; new_size];
        // Copy each head's existing rows into the new (wider) layout.
        let hd = self.head_dim;
        for h in 0..self.num_heads {
            let old_base = h * old_seq * hd;
            let new_base = h * new_cap * hd;
            let copy_bytes = old_seq * hd;
            new_data[new_base..new_base + copy_bytes]
                .copy_from_slice(&self.data[old_base..old_base + copy_bytes]);
        }
        self.data = new_data;
        self.allocated_seq_len = new_cap;
    }

    #[inline(always)]
    fn index(&self, head: usize, pos: usize, dim: usize) -> usize {
        debug_assert!(head < self.num_heads);
        debug_assert!(pos < self.allocated_seq_len);
        debug_assert!(dim < self.head_dim);

        (head * self.allocated_seq_len * self.head_dim) + (pos * self.head_dim) + dim
    }

    #[inline(always)]
    pub fn write_head(&mut self, head: usize, pos: usize, values: &[f16]) {
        self.grow_to(pos + 1);
        let base = self.index(head, pos, 0);
        self.data[base..base + self.head_dim].copy_from_slice(values);
    }

    #[inline(always)]
    pub fn write_head_range(&mut self, head: usize, pos_start: usize, values: &[f16]) {
        debug_assert!(values.len().is_multiple_of(self.head_dim));
        let num_positions = values.len() / self.head_dim;
        self.grow_to(pos_start + num_positions);
        debug_assert!(pos_start + num_positions <= self.allocated_seq_len);
        let base = self.index(head, pos_start, 0);
        let end = base + values.len();
        self.data[base..end].copy_from_slice(values);
    }

    pub fn as_slice(&self) -> &[f16] {
        &self.data
    }

    /// Return the currently allocated sequence length.
    pub fn allocated_seq_len(&self) -> usize {
        self.allocated_seq_len
    }
}

pub struct LayerKv {
    pub key: KvTensor,
    pub value: KvTensor,
}

#[derive(Clone)]
struct PackedLayerKv {
    key: Arc<[f16]>,
    value: Arc<[f16]>,
    length: usize,
}

impl LayerKv {
    pub fn new(
        num_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        initial_seq_len: usize,
    ) -> Self {
        Self {
            key: KvTensor::new(num_heads, max_seq_len, head_dim, initial_seq_len),
            value: KvTensor::new(num_heads, max_seq_len, head_dim, initial_seq_len),
        }
    }
}

pub struct SequenceKvCache {
    pub layers: Vec<LayerKv>,
    pub current_len: usize,
    packed_layers: Vec<Option<PackedLayerKv>>,
}

impl SequenceKvCache {
    pub fn new(
        num_layers: usize,
        num_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        initial_seq_len: usize,
    ) -> Self {
        let layers = (0..num_layers)
            .map(|_| LayerKv::new(num_heads, max_seq_len, head_dim, initial_seq_len))
            .collect();

        let mut packed_layers = Vec::with_capacity(num_layers);
        packed_layers.resize_with(num_layers, || None);

        Self {
            layers,
            current_len: 0,
            packed_layers,
        }
    }

    /// The currently allocated sequence length across all layer tensors.
    /// All layer tensors share the same allocated length.
    pub fn allocated_seq_len(&self) -> usize {
        self.layers
            .first()
            .map(|l| l.key.allocated_seq_len())
            .unwrap_or(0)
    }

    /// Ensure every layer's key/value tensor can hold at least `required` positions.
    pub fn ensure_capacity(&mut self, required: usize) {
        for layer in &mut self.layers {
            layer.key.grow_to(required);
            layer.value.grow_to(required);
        }
    }
}

enum KvCacheInner {
    Dense(Box<DenseKvCache>),
    Paged(Box<PagedKvCache>),
}

pub struct KvCache {
    inner: KvCacheInner,
    mode: KvCacheMode,
}

impl KvCache {
    pub fn new(num_layers: usize, num_heads: usize, max_seq_len: usize, head_dim: usize) -> Self {
        Self {
            inner: KvCacheInner::Dense(Box::new(DenseKvCache::new(
                num_layers,
                num_heads,
                max_seq_len,
                head_dim,
            ))),
            mode: KvCacheMode::Dense,
        }
    }

    pub fn new_with_config(
        num_layers: usize,
        num_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        config: KvCacheConfig,
    ) -> Self {
        match config.mode {
            KvCacheMode::Dense => Self {
                inner: KvCacheInner::Dense(Box::new(DenseKvCache::new_with_config(
                    num_layers,
                    num_heads,
                    max_seq_len,
                    head_dim,
                    config.dense_free_list_cap,
                    config.initial_seq_len,
                ))),
                mode: KvCacheMode::Dense,
            },
            KvCacheMode::Paged => Self {
                inner: KvCacheInner::Paged(Box::new(PagedKvCache::new(
                    num_layers,
                    num_heads,
                    config.block_size,
                    config.total_blocks,
                    head_dim,
                    config.eviction_policy,
                ))),
                mode: KvCacheMode::Paged,
            },
        }
    }

    pub fn mode(&self) -> KvCacheMode {
        self.mode
    }

    pub fn set_active_sequences(&mut self, seq_ids: &[u64]) {
        if let KvCacheInner::Paged(cache) = &mut self.inner {
            cache.set_active_sequences(seq_ids);
        }
    }

    pub fn clear_active_sequences(&mut self) {
        if let KvCacheInner::Paged(cache) = &mut self.inner {
            cache.clear_active_sequences();
        }
    }

    pub fn drain_evicted_sequences(&mut self) -> Vec<u64> {
        if let KvCacheInner::Paged(cache) = &mut self.inner {
            return cache.drain_evicted_sequences();
        }
        Vec::new()
    }

    /// Update the eviction priority of an already-allocated sequence.
    ///
    /// Propagate `SequenceGroup::priority` here after `allocate_sequence` so
    /// that the KV cache uses the same priority ordering as the scheduler when
    /// choosing blocks to offload under memory pressure. No-op in dense mode.
    pub fn set_sequence_priority(&mut self, sequence_id: u64, priority: u8) {
        if let KvCacheInner::Paged(cache) = &mut self.inner {
            cache.set_sequence_priority(sequence_id, priority);
        }
    }

    /// Number of blocks currently held in the CPU offload store (paged mode only).
    pub fn cpu_offloaded_blocks(&self) -> u64 {
        if let KvCacheInner::Paged(cache) = &self.inner {
            return cache.cpu_store.offloaded_block_count() as u64;
        }
        0
    }

    pub fn rollback_sequence(&mut self, sequence_id: u64, length: usize) {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.rollback_sequence(sequence_id, length),
            KvCacheInner::Paged(cache) => cache.rollback_sequence(sequence_id, length),
        }
    }

    pub fn allocate_sequence(
        &mut self,
        sequence_id: u64,
        tokens: &[u32],
    ) -> Result<usize, KvCacheError> {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.allocate_sequence(sequence_id, tokens),
            KvCacheInner::Paged(cache) => cache.allocate_sequence(sequence_id, tokens),
        }
    }

    pub fn append_token(
        &mut self,
        sequence_id: u64,
        layer_index: usize,
        pos: usize,
        key: &[f16],
        value: &[f16],
        token_id: Option<u64>,
    ) -> Result<(), KvCacheError> {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => {
                cache.append_token(sequence_id, layer_index, pos, key, value, token_id)
            }
            KvCacheInner::Paged(cache) => {
                cache.append_token(sequence_id, layer_index, pos, key, value, token_id)
            }
        }
    }

    pub fn set_packed_layer(
        &mut self,
        sequence_id: u64,
        layer_index: usize,
        length: usize,
        key: &[f16],
        value: &[f16],
    ) {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => {
                cache.set_packed_layer(sequence_id, layer_index, length, key, value)
            }
            KvCacheInner::Paged(cache) => {
                cache.set_packed_layer(sequence_id, layer_index, length, key, value)
            }
        }
    }

    pub fn clear_packed_layer(&mut self, sequence_id: u64, layer_index: usize) {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.clear_packed_layer(sequence_id, layer_index),
            KvCacheInner::Paged(cache) => cache.clear_packed_layer(sequence_id, layer_index),
        }
    }

    pub fn get_packed_layer(
        &mut self,
        sequence_id: u64,
        layer_index: usize,
    ) -> Option<PackedKvView> {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.get_packed_layer(sequence_id, layer_index),
            KvCacheInner::Paged(cache) => cache.get_packed_layer(sequence_id, layer_index),
        }
    }

    pub fn append_head_range_seq_first(
        &mut self,
        sequence_id: u64,
        layer_index: usize,
        head: usize,
        pos_start: usize,
        key_values: &[f16],
        value_values: &[f16],
    ) -> Result<(), KvCacheError> {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.append_head_range_seq_first(
                sequence_id,
                layer_index,
                head,
                pos_start,
                key_values,
                value_values,
            ),
            KvCacheInner::Paged(cache) => cache.append_head_range_seq_first(
                sequence_id,
                layer_index,
                head,
                pos_start,
                key_values,
                value_values,
            ),
        }
    }

    pub fn advance_sequence(&mut self, sequence_id: u64) {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.advance_sequence(sequence_id),
            KvCacheInner::Paged(cache) => cache.advance_sequence(sequence_id),
        }
    }

    pub fn advance_sequence_by(&mut self, sequence_id: u64, delta: usize) {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.advance_sequence_by(sequence_id, delta),
            KvCacheInner::Paged(cache) => cache.advance_sequence_by(sequence_id, delta),
        }
    }

    pub fn remove_sequence(&mut self, sequence_id: u64) {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.remove_sequence(sequence_id),
            KvCacheInner::Paged(cache) => cache.remove_sequence(sequence_id),
        }
    }

    pub fn has_sequence(&self, sequence_id: u64) -> bool {
        match &self.inner {
            KvCacheInner::Dense(cache) => cache.has_sequence(sequence_id),
            KvCacheInner::Paged(cache) => cache.has_sequence(sequence_id),
        }
    }

    pub fn sequence_length(&self, sequence_id: u64) -> Option<usize> {
        match &self.inner {
            KvCacheInner::Dense(cache) => cache.sequence_length(sequence_id),
            KvCacheInner::Paged(cache) => cache.sequence_length(sequence_id),
        }
    }

    pub fn get_layer_view(&mut self, sequence_id: u64, layer_index: usize) -> Option<KvView> {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.get_layer_view(sequence_id, layer_index),
            KvCacheInner::Paged(cache) => cache.get_layer_view(sequence_id, layer_index),
        }
    }

    pub fn get_layer_as_onnx(&mut self, sequence_id: u64, layer: usize) -> Option<Array4<f16>> {
        match &mut self.inner {
            KvCacheInner::Dense(cache) => cache.get_layer_as_onnx(sequence_id, layer),
            KvCacheInner::Paged(cache) => cache.get_layer_as_onnx(sequence_id, layer),
        }
    }

    pub fn stats(&self) -> KvCacheStats {
        match &self.inner {
            KvCacheInner::Dense(cache) => cache.stats(),
            KvCacheInner::Paged(cache) => cache.stats(),
        }
    }
}

#[path = "kv_cache_tests.rs"]
mod kv_cache_tests;
