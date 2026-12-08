//! The dense host KV cache: every sequence owns its own key and value
//! tensors per layer.

use crate::kv_cache::{
    pack_layer_view_as_onnx, KvCacheError, KvCacheMode, KvCacheStats, KvView, PackedKvView,
    PackedLayerKv, SequenceKvCache,
};
use crate::turboquant::{KvCacheConfig as TqConfig, KvCacheQuantizer};
use half::f16;
use ndarray::Array4;
use std::collections::HashMap;
use std::sync::Arc;

pub struct DenseKvCache {
    sequences: HashMap<u64, SequenceKvCache>,
    free_list: Vec<SequenceKvCache>,
    free_list_cap: usize,
    scratch_key: Vec<f16>,
    scratch_value: Vec<f16>,
    scratch_key_compact: Vec<f16>,
    scratch_val_compact: Vec<f16>,
    max_seq_len: usize,
    initial_seq_len: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    /// Per-sequence TurboQuant KV quantizers. Populated lazily when
    /// `tq_compression_bits` is set and `head_dim` is a power of two.
    tq_quantizers: HashMap<u64, KvCacheQuantizer>,
    tq_compression_bits: Option<u8>,
}

impl DenseKvCache {
    pub fn new(num_layers: usize, num_heads: usize, max_seq_len: usize, head_dim: usize) -> Self {
        Self::new_with_config(num_layers, num_heads, max_seq_len, head_dim, 0, 256)
    }

    pub fn new_with_config(
        num_layers: usize,
        num_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        free_list_cap: usize,
        initial_seq_len: usize,
    ) -> Self {
        Self::new_with_full_config(
            num_layers,
            num_heads,
            max_seq_len,
            head_dim,
            free_list_cap,
            initial_seq_len,
            None,
        )
    }

    pub fn new_with_full_config(
        num_layers: usize,
        num_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        free_list_cap: usize,
        initial_seq_len: usize,
        tq_compression_bits: Option<u8>,
    ) -> Self {
        let expected = num_heads * head_dim;
        Self {
            sequences: HashMap::new(),
            free_list: Vec::new(),
            free_list_cap,
            scratch_key: vec![f16::ZERO; expected],
            scratch_value: vec![f16::ZERO; expected],
            scratch_key_compact: Vec::new(),
            scratch_val_compact: Vec::new(),
            num_layers,
            num_heads,
            max_seq_len,
            initial_seq_len,
            head_dim,
            tq_quantizers: HashMap::new(),
            tq_compression_bits,
        }
    }

    /// Returns true if TurboQuant compression is active for this cache.
    fn tq_enabled(&self) -> bool {
        let total_dim = self.num_heads * self.head_dim;
        self.tq_compression_bits.is_some() && total_dim > 0 && total_dim.is_power_of_two()
    }

    /// Get or create a TQ quantizer for a sequence.
    fn get_or_create_tq(&mut self, sequence_id: u64) -> Option<&mut KvCacheQuantizer> {
        let bits = self.tq_compression_bits?;
        let total_dim = self.num_heads * self.head_dim;
        if !total_dim.is_power_of_two() {
            return None;
        }
        let num_layers = self.num_layers;
        Some(self.tq_quantizers.entry(sequence_id).or_insert_with(|| {
            let cfg = TqConfig::new(bits, total_dim, num_layers)
                .expect("tq_compression_bits and head_dim already validated");
            KvCacheQuantizer::new(cfg, 0)
        }))
    }

    pub fn allocate_sequence(
        &mut self,
        sequence_id: u64,
        _tokens: &[u32],
    ) -> Result<usize, KvCacheError> {
        if let Some(seq) = self.sequences.get(&sequence_id) {
            return Ok(seq.current_len.min(_tokens.len().saturating_sub(1)));
        }

        let mut seq = if let Some(seq) = self.free_list.pop() {
            seq
        } else {
            SequenceKvCache::new(
                self.num_layers,
                self.num_heads,
                self.max_seq_len,
                self.head_dim,
                self.initial_seq_len,
            )
        };
        seq.current_len = 0;
        if seq.packed_layers.len() != self.num_layers {
            seq.packed_layers.clear();
            seq.packed_layers.resize_with(self.num_layers, || None);
        } else {
            for slot in seq.packed_layers.iter_mut() {
                *slot = None;
            }
        }
        self.sequences.insert(sequence_id, seq);
        Ok(0)
    }

    pub fn append_token(
        &mut self,
        sequence_id: u64,
        layer_index: usize,
        pos: usize,
        key: &[f16],
        value: &[f16],
        _token_id: Option<u64>,
    ) -> Result<(), KvCacheError> {
        let seq = self
            .sequences
            .get_mut(&sequence_id)
            .expect("sequence not allocated");

        assert!(pos < self.max_seq_len, "KV cache overflow");

        seq.ensure_capacity(pos + 1);
        let layer = &mut seq.layers[layer_index];

        let expected = self.num_heads * self.head_dim;
        if self.scratch_key.len() != expected {
            self.scratch_key.resize(expected, f16::ZERO);
        }
        if self.scratch_value.len() != expected {
            self.scratch_value.resize(expected, f16::ZERO);
        }

        let key_slice = if key.len() >= expected {
            &key[..expected]
        } else {
            self.scratch_key[..key.len()].copy_from_slice(key);
            self.scratch_key[key.len()..].fill(f16::ZERO);
            &self.scratch_key[..]
        };

        let value_slice = if value.len() >= expected {
            &value[..expected]
        } else {
            self.scratch_value[..value.len()].copy_from_slice(value);
            self.scratch_value[value.len()..].fill(f16::ZERO);
            &self.scratch_value[..]
        };

        for h in 0..self.num_heads {
            let offset = h * self.head_dim;
            let end = offset + self.head_dim;
            layer.key.write_head(h, pos, &key_slice[offset..end]);
            layer.value.write_head(h, pos, &value_slice[offset..end]);
        }
        Ok(())
    }

    pub fn set_packed_layer(
        &mut self,
        sequence_id: u64,
        layer_index: usize,
        length: usize,
        key: &[f16],
        value: &[f16],
    ) {
        let expected = self.num_heads * self.head_dim * length;
        if key.len() != expected || value.len() != expected {
            log::warn!(
                "Packed KV length mismatch for seq {} layer {}: key={}, value={}, expected={}",
                sequence_id,
                layer_index,
                key.len(),
                value.len(),
                expected
            );
            return;
        }

        // TurboQuant compression path.
        if self.tq_enabled() {
            let num_heads = self.num_heads;
            let head_dim = self.head_dim;
            if let Some(tq) = self.get_or_create_tq(sequence_id) {
                tq.clear();
                match tq.push_packed_layer(layer_index, length, num_heads, head_dim, key, value) {
                    Ok(()) => return,
                    Err(e) => {
                        log::warn!(
                        "TQ push_packed_layer failed for seq {} layer {}: {}; falling back to f16",
                        sequence_id, layer_index, e
                    )
                    }
                }
            }
        }

        // Raw f16 storage path.
        let seq = self
            .sequences
            .get_mut(&sequence_id)
            .expect("sequence not allocated");
        if layer_index >= seq.packed_layers.len() {
            return;
        }
        seq.packed_layers[layer_index] = Some(PackedLayerKv {
            key: Arc::from(key),
            value: Arc::from(value),
            length,
        });
    }

    pub fn clear_packed_layer(&mut self, sequence_id: u64, layer_index: usize) {
        if let Some(seq) = self.sequences.get_mut(&sequence_id) {
            if layer_index < seq.packed_layers.len() {
                seq.packed_layers[layer_index] = None;
            }
        }
    }

    pub fn get_packed_layer(&self, sequence_id: u64, layer_index: usize) -> Option<PackedKvView> {
        // TurboQuant decompression path.
        if let Some(tq) = self.tq_quantizers.get(&sequence_id) {
            if tq.entry_count(layer_index) > 0 {
                match tq.dequantize_packed_layer(layer_index, self.num_heads, self.head_dim) {
                    Ok((key, value, length)) => {
                        return Some(PackedKvView {
                            key: Arc::from(key.as_slice()),
                            value: Arc::from(value.as_slice()),
                            length,
                        });
                    }
                    Err(e) => log::warn!(
                        "TQ dequantize failed for seq {} layer {}: {}; falling back to f16",
                        sequence_id,
                        layer_index,
                        e
                    ),
                }
            }
        }

        // Raw f16 path.
        let seq = self.sequences.get(&sequence_id)?;
        let packed = seq.packed_layers.get(layer_index)?.as_ref()?;
        Some(PackedKvView {
            key: packed.key.clone(),
            value: packed.value.clone(),
            length: packed.length,
        })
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
        let seq = self
            .sequences
            .get_mut(&sequence_id)
            .expect("sequence not allocated");

        let layer = &mut seq.layers[layer_index];
        layer.key.write_head_range(head, pos_start, key_values);
        layer.value.write_head_range(head, pos_start, value_values);
        Ok(())
    }

    pub fn advance_sequence(&mut self, sequence_id: u64) {
        let seq = self.sequences.get_mut(&sequence_id).unwrap();
        seq.current_len += 1;
    }

    pub fn advance_sequence_by(&mut self, sequence_id: u64, delta: usize) {
        let seq = self.sequences.get_mut(&sequence_id).unwrap();
        seq.current_len += delta;
    }

    pub fn rollback_sequence(&mut self, sequence_id: u64, length: usize) {
        if let Some(seq) = self.sequences.get_mut(&sequence_id) {
            if length < seq.current_len {
                seq.current_len = length;
                // Dense cache reuses memory, no need to free blocks

                // Invalidate packed layers
                for slot in seq.packed_layers.iter_mut() {
                    *slot = None;
                }
            }
        }
    }

    pub fn remove_sequence(&mut self, sequence_id: u64) {
        self.tq_quantizers.remove(&sequence_id);
        if let Some(seq) = self.sequences.remove(&sequence_id) {
            if self.free_list.len() < self.free_list_cap {
                self.free_list.push(seq);
            }
            // else: drop the allocation immediately
        }
    }

    pub fn has_sequence(&self, sequence_id: u64) -> bool {
        self.sequences.contains_key(&sequence_id)
    }

    pub fn sequence_length(&self, sequence_id: u64) -> Option<usize> {
        self.sequences.get(&sequence_id).map(|s| s.current_len)
    }

    pub fn get_layer_view(&mut self, sequence_id: u64, layer_index: usize) -> Option<KvView> {
        let seq = self.sequences.get(&sequence_id)?;
        let length = seq.current_len;
        let layer = &seq.layers[layer_index];

        if length == 0 {
            return Some(KvView {
                key: Arc::from([] as [f16; 0]),
                value: Arc::from([] as [f16; 0]),
                length: 0,
            });
        }

        // Build compact [num_heads, length, head_dim] instead of copying the full
        // [num_heads, allocated_seq_len, head_dim] buffer. Each head's used positions are
        // contiguous (layout: head * allocated_seq_len * head_dim + pos * head_dim + dim).
        // NOTE: must use allocated_seq_len (not max_seq_len) because KvTensor grows lazily.
        let alloc_seq_len = layer.key.allocated_seq_len();
        let stride = alloc_seq_len * self.head_dim;
        let compact_per_head = length * self.head_dim;
        let compact_len = self.num_heads * compact_per_head;

        // Reuse workspace buffers instead of allocating new Vecs each call.
        self.scratch_key_compact.clear();
        self.scratch_key_compact.reserve(compact_len);
        self.scratch_val_compact.clear();
        self.scratch_val_compact.reserve(compact_len);

        let key_slice = layer.key.as_slice();
        let val_slice = layer.value.as_slice();
        for h in 0..self.num_heads {
            let src = h * stride;
            self.scratch_key_compact
                .extend_from_slice(&key_slice[src..src + compact_per_head]);
            self.scratch_val_compact
                .extend_from_slice(&val_slice[src..src + compact_per_head]);
        }

        Some(KvView {
            key: Arc::from(self.scratch_key_compact.as_slice()),
            value: Arc::from(self.scratch_val_compact.as_slice()),
            length,
        })
    }

    pub fn get_layer_as_onnx(&mut self, sequence_id: u64, layer: usize) -> Option<Array4<f16>> {
        let (num_heads, head_dim) = (self.num_heads, self.head_dim);
        let view = self.get_layer_view(sequence_id, layer)?;
        pack_layer_view_as_onnx(&view, num_heads, head_dim)
    }

    pub fn stats(&self) -> KvCacheStats {
        let sequence_bytes = |sequence: &SequenceKvCache| {
            let tensor_bytes = sequence
                .layers
                .iter()
                .map(|layer| {
                    layer
                        .key
                        .as_slice()
                        .len()
                        .saturating_add(layer.value.as_slice().len())
                        .saturating_mul(std::mem::size_of::<f16>())
                })
                .fold(0usize, usize::saturating_add);
            let packed_bytes = sequence
                .packed_layers
                .iter()
                .filter_map(Option::as_ref)
                .map(|layer| {
                    layer
                        .key
                        .len()
                        .saturating_add(layer.value.len())
                        .saturating_mul(std::mem::size_of::<f16>())
                })
                .fold(0usize, usize::saturating_add);
            tensor_bytes.saturating_add(packed_bytes)
        };
        let bytes_used = self
            .sequences
            .values()
            .map(sequence_bytes)
            .fold(0usize, usize::saturating_add);
        let bytes_capacity = bytes_used.saturating_add(
            self.free_list
                .iter()
                .map(sequence_bytes)
                .fold(0usize, usize::saturating_add),
        );
        let packed_layers = self
            .sequences
            .values()
            .map(|seq| seq.packed_layers.iter().filter(|v| v.is_some()).count())
            .sum();
        KvCacheStats {
            mode: KvCacheMode::Dense,
            bytes_used,
            bytes_capacity,
            blocks_total: 0,
            blocks_free: 0,
            sequences: self.sequences.len(),
            evicted_blocks: 0,
            evicted_sequences: 0,
            packed_layers,
            cpu_offloaded_blocks: 0,
            prefix_reuse_hits: 0,
            prefix_reuse_tokens_saved: 0,
        }
    }
}
