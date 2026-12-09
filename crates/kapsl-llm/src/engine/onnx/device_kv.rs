//! KV state that stays on the device between steps: the per-sequence
//! tensors, the contract a model must meet to use them, a decode step
//! over them, and the fallback that copies them to the host cache.

use crate::allocation_scope::DeviceAllocationClass;
use crate::engine::{binding_execution, empty_kv_shape_with_seq_len, KvLayout, LLMEngine};
use crate::sequence::{Sequence, SequenceGroup};
use half::f16;
use kapsl_engine_api::EngineError;
use ndarray::Array2;
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::tensor::TensorElementType;
use ort::value::{DynTensorValueType, DynValue, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

/// One layer of an ONNX sequence cache held entirely in execution-provider
/// memory. `DynValue` owns the ORT allocation, so dropping/replacing a layer
/// returns its CUDA extent to the registered `GpuDevicePool` allocator.
struct DeviceKvLayer {
    key: DynValue,
    value: DynValue,
}

pub(super) struct DeviceKvSequence {
    layers: Vec<Option<DeviceKvLayer>>,
    pub(super) length: usize,
}

impl DeviceKvSequence {
    pub(super) fn empty(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        layers.resize_with(num_layers, || None);
        Self { layers, length: 0 }
    }

    pub(super) fn logical_bytes(&self) -> usize {
        self.layers
            .iter()
            .flatten()
            .map(|layer| device_tensor_bytes(&layer.key) + device_tensor_bytes(&layer.value))
            .sum()
    }
}

fn device_tensor_bytes(value: &DynValue) -> usize {
    let elements = value
        .shape()
        .iter()
        .try_fold(1usize, |product, &dim| {
            (dim >= 0).then(|| product.saturating_mul(dim as usize))
        })
        .unwrap_or(0);
    value.data_type().byte_size(elements)
}

pub(super) fn device_kv_sequence_len(shape: &[i64], layout: KvLayout) -> Option<usize> {
    if shape.len() != 4 || shape[0] != 1 {
        return None;
    }
    let axis = match layout {
        KvLayout::SeqFirst => 2,
        KvLayout::HeadDimFirst => 3,
    };
    (shape[axis] >= 0).then_some(shape[axis] as usize)
}

fn validate_device_kv_tensor(
    value: &DynValue,
    label: &str,
    layout: KvLayout,
    expected_len: usize,
    num_heads: usize,
    head_dim: usize,
    device_id: i32,
) -> Result<(), EngineError> {
    let tensor = value
        .downcast_ref::<DynTensorValueType>()
        .map_err(|error| EngineError::backend(error.to_string()))?;
    if tensor.memory_info().allocation_device() != AllocationDevice::CUDA
        || tensor.memory_info().device_id() != device_id
    {
        return Err(EngineError::backend(format!(
            "{} was not retained on CUDA device {} (got {:?} device {})",
            label,
            device_id,
            tensor.memory_info().allocation_device(),
            tensor.memory_info().device_id()
        )));
    }
    if !matches!(
        value.data_type(),
        TensorElementType::Float16 | TensorElementType::Float32
    ) {
        return Err(EngineError::backend(format!(
            "Unsupported device KV dtype for {}: {:?}",
            label,
            value.data_type()
        )));
    }

    let shape = value.shape().to_vec();
    let seq_len = device_kv_sequence_len(&shape, layout).ok_or_else(|| {
        EngineError::backend(format!(
            "Device-resident KV requires rank-4 batch-1 tensors; {} has shape {:?}",
            label, shape
        ))
    })?;
    let (heads, dim) = match layout {
        KvLayout::SeqFirst => (shape[1], shape[3]),
        KvLayout::HeadDimFirst => (shape[1], shape[2]),
    };
    if heads != num_heads as i64 || dim != head_dim as i64 || seq_len != expected_len {
        return Err(EngineError::backend(format!(
            "Device-resident KV output {} has shape {:?}; expected heads={}, head_dim={}, full sequence length={}",
            label, shape, num_heads, head_dim, expected_len
        )));
    }
    Ok(())
}

fn copy_device_tensor_to_f16(
    value: &DynValue,
    label: &str,
) -> Result<(Vec<i64>, Vec<f16>), EngineError> {
    let tensor = value
        .downcast_ref::<DynTensorValueType>()
        .map_err(|error| EngineError::backend(error.to_string()))?;
    let cpu = tensor.to(AllocationDevice::CPU, 0).map_err(|error| {
        EngineError::backend(format!("Failed to copy {} to CPU: {}", label, error))
    })?;
    match cpu.data_type() {
        TensorElementType::Float16 => {
            let (shape, data) = cpu
                .try_extract_tensor::<f16>()
                .map_err(|error| EngineError::backend(error.to_string()))?;
            Ok((shape.to_vec(), data.to_vec()))
        }
        TensorElementType::Float32 => {
            let (shape, data) = cpu
                .try_extract_tensor::<f32>()
                .map_err(|error| EngineError::backend(error.to_string()))?;
            Ok((
                shape.to_vec(),
                data.iter().map(|value| f16::from_f32(*value)).collect(),
            ))
        }
        other => Err(EngineError::backend(format!(
            "Unsupported device KV dtype for {}: {:?}",
            label, other
        ))),
    }
}

fn validate_host_materialization_shape(
    shape: &[i64],
    layout: KvLayout,
    expected_len: usize,
    num_heads: usize,
    head_dim: usize,
    layer_index: usize,
) -> Result<(), EngineError> {
    let seq_len = device_kv_sequence_len(shape, layout).ok_or_else(|| {
        EngineError::backend(format!(
            "Cannot materialize device KV layer {} with shape {:?}",
            layer_index, shape
        ))
    })?;
    let (heads, dim) = match layout {
        KvLayout::SeqFirst => (shape[1], shape[3]),
        KvLayout::HeadDimFirst => (shape[1], shape[2]),
    };
    if heads != num_heads as i64 || dim != head_dim as i64 || seq_len != expected_len {
        return Err(EngineError::backend(format!(
            "Cannot materialize device KV layer {} with shape {:?}; expected heads={}, head_dim={}, sequence={}",
            layer_index, shape, num_heads, head_dim, expected_len
        )));
    }
    Ok(())
}

impl LLMEngine {
    fn device_kv_contract_supported_for(
        &self,
        input_names: &HashSet<String>,
        input_shapes: &HashMap<String, Vec<i64>>,
        input_types: &HashMap<String, TensorElementType>,
        output_names: &HashSet<String>,
    ) -> bool {
        if !output_names.contains("logits") {
            return false;
        }

        let mut found_layer = false;
        for layer in 0..self.num_layers {
            let past_key = format!("past_key_values.{}.key", layer);
            let past_value = format!("past_key_values.{}.value", layer);
            let present_key = format!("present.{}.key", layer);
            let present_value = format!("present.{}.value", layer);
            let has_past_key = input_names.contains(&past_key);
            let has_past_value = input_names.contains(&past_value);
            let has_present_key = output_names.contains(&present_key);
            let has_present_value = output_names.contains(&present_value);

            if !has_past_key && !has_past_value && !has_present_key && !has_present_value {
                continue;
            }
            found_layer = true;
            if !(has_past_key && has_past_value && has_present_key && has_present_value) {
                return false;
            }
            for name in [&past_key, &past_value] {
                if input_shapes.get(name).is_none_or(|shape| shape.len() != 4) {
                    return false;
                }
                if !matches!(
                    input_types.get(name).copied(),
                    Some(TensorElementType::Float16 | TensorElementType::Float32)
                ) {
                    return false;
                }
            }
        }
        found_layer
    }

    pub(super) fn device_kv_contract_supported(&self) -> bool {
        if !self.device_kv_contract_supported_for(
            &self.model_input_names,
            &self.model_input_shapes,
            &self.model_input_types,
            &self.model_output_names,
        ) {
            return false;
        }
        self.decode_session.is_none()
            || self.device_kv_contract_supported_for(
                &self.decode_model_input_names,
                &self.decode_model_input_shapes,
                &self.decode_model_input_types,
                &self.decode_model_output_names,
            )
    }

    /// Execute all scheduled sequences with persistent KV values bound directly
    /// from CUDA memory. Only logits are bound to CPU memory. The existing host
    /// implementation remains the fallback for CPU/non-pooled sessions.
    pub(super) fn try_execute_device_kv_step(
        &mut self,
        groups: &[Arc<Mutex<SequenceGroup>>],
    ) -> Result<bool, EngineError> {
        if !self.device_kv_enabled {
            return Ok(false);
        }

        let mut processed_any = false;
        for group_arc in groups {
            if Self::cancel_group_if_needed(group_arc) {
                continue;
            }
            let seqs: Vec<_> = {
                let group = group_arc.lock().unwrap();
                group.sequences.values().cloned().collect()
            };

            for seq_arc in seqs {
                let Some((input_tokens, seq_id, total_len, kv_cached_len)) =
                    Self::decode_inputs_for_sequence(&seq_arc, true)
                else {
                    continue;
                };
                let old_cache = self
                    .device_kv_cache
                    .remove(&seq_id)
                    .unwrap_or_else(|| DeviceKvSequence::empty(self.num_layers));

                match self.execute_device_kv_sequence(
                    group_arc,
                    &seq_arc,
                    seq_id,
                    &input_tokens,
                    total_len,
                    kv_cached_len,
                    &old_cache,
                ) {
                    Ok(new_cache) => {
                        self.device_kv_cache.insert(seq_id, new_cache);
                        processed_any = true;
                    }
                    Err(error) => {
                        self.device_kv_cache.insert(seq_id, old_cache);
                        log::warn!(
                            "Disabling ONNX device-resident KV after an I/O-binding execution failure; materializing the retained history on CPU: {}",
                            error
                        );
                        self.fallback_device_kv_to_host()?;
                        if processed_any {
                            return Err(error);
                        }
                        return Ok(false);
                    }
                }
            }
        }

        Ok(true)
    }

    fn fallback_device_kv_to_host(&mut self) -> Result<(), EngineError> {
        let sequence_ids: Vec<u64> = self.device_kv_cache.keys().copied().collect();
        for &sequence_id in &sequence_ids {
            // A previous failed materialization may have left a partial host
            // entry. Always rebuild each sequence from the retained device
            // value as one transaction.
            self.kv_cache.remove_sequence(sequence_id);
        }
        self.kv_cache.set_active_sequences(&sequence_ids);
        let materialized = self.materialize_device_kv_to_host();
        self.kv_cache.clear_active_sequences();

        if let Err(error) = materialized {
            for sequence_id in sequence_ids {
                self.kv_cache.remove_sequence(sequence_id);
            }
            return Err(error);
        }

        // Drop device values only after every sequence was copied successfully.
        self.device_kv_cache.clear();
        self.device_kv_enabled = false;
        Ok(())
    }

    fn materialize_device_kv_to_host(&mut self) -> Result<(), EngineError> {
        for (&sequence_id, sequence) in &self.device_kv_cache {
            self.kv_cache
                .allocate_sequence(sequence_id, &[])
                .map_err(|error| EngineError::resource_exhausted(error.to_string()))?;

            for (layer_index, layer) in sequence.layers.iter().enumerate() {
                let Some(layer) = layer else {
                    continue;
                };
                let key_label = format!("device key layer {}", layer_index);
                let value_label = format!("device value layer {}", layer_index);
                let (key_shape, key) = copy_device_tensor_to_f16(&layer.key, &key_label)?;
                let (value_shape, value) = copy_device_tensor_to_f16(&layer.value, &value_label)?;
                if key_shape != value_shape {
                    return Err(EngineError::backend(format!(
                        "Cannot materialize device KV layer {}: key/value shapes differ ({:?} vs {:?})",
                        layer_index, key_shape, value_shape
                    )));
                }
                validate_host_materialization_shape(
                    &key_shape,
                    self.kv_layout,
                    sequence.length,
                    self.num_heads,
                    self.head_dim,
                    layer_index,
                )?;

                let mut packed_key =
                    Vec::with_capacity(self.num_heads * sequence.length * self.head_dim);
                let mut packed_value =
                    Vec::with_capacity(self.num_heads * sequence.length * self.head_dim);
                match self.kv_layout {
                    KvLayout::SeqFirst => {
                        for head in 0..self.num_heads {
                            let start = head * sequence.length * self.head_dim;
                            let end = start + sequence.length * self.head_dim;
                            self.kv_cache
                                .append_head_range_seq_first(
                                    sequence_id,
                                    layer_index,
                                    head,
                                    0,
                                    &key[start..end],
                                    &value[start..end],
                                )
                                .map_err(|error| {
                                    EngineError::resource_exhausted(error.to_string())
                                })?;
                            packed_key.extend_from_slice(&key[start..end]);
                            packed_value.extend_from_slice(&value[start..end]);
                        }
                    }
                    KvLayout::HeadDimFirst => {
                        for head in 0..self.num_heads {
                            let mut head_key = vec![f16::ZERO; sequence.length * self.head_dim];
                            let mut head_value = vec![f16::ZERO; sequence.length * self.head_dim];
                            for dim in 0..self.head_dim {
                                for position in 0..sequence.length {
                                    let source =
                                        (head * self.head_dim + dim) * sequence.length + position;
                                    let target = position * self.head_dim + dim;
                                    head_key[target] = key[source];
                                    head_value[target] = value[source];
                                }
                            }
                            self.kv_cache
                                .append_head_range_seq_first(
                                    sequence_id,
                                    layer_index,
                                    head,
                                    0,
                                    &head_key,
                                    &head_value,
                                )
                                .map_err(|error| {
                                    EngineError::resource_exhausted(error.to_string())
                                })?;
                            packed_key.extend_from_slice(&head_key);
                            packed_value.extend_from_slice(&head_value);
                        }
                    }
                }
                if sequence.length > 0 {
                    self.kv_cache.set_packed_layer(
                        sequence_id,
                        layer_index,
                        sequence.length,
                        &packed_key,
                        &packed_value,
                    );
                }
            }
            if sequence.length > 0 {
                self.kv_cache
                    .advance_sequence_by(sequence_id, sequence.length);
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_device_kv_sequence(
        &mut self,
        group_arc: &Arc<Mutex<SequenceGroup>>,
        seq_arc: &Arc<Mutex<Sequence>>,
        seq_id: u64,
        input_tokens: &[u32],
        total_len: usize,
        kv_cached_len: usize,
        old_cache: &DeviceKvSequence,
    ) -> Result<DeviceKvSequence, EngineError> {
        if old_cache.length != kv_cached_len {
            return Err(EngineError::backend(format!(
                "Device KV cursor mismatch for sequence {}: cache={}, sequence={}",
                seq_id, old_cache.length, kv_cached_len
            )));
        }
        let input_len = input_tokens.len();
        if old_cache.length.saturating_add(input_len) != total_len {
            return Err(EngineError::backend(format!(
                "Device KV input length mismatch for sequence {}: past {} + input {} != total {}",
                seq_id, old_cache.length, input_len, total_len
            )));
        }

        let use_decode_session =
            self.decode_session.is_some() && old_cache.length > 0 && input_len == 1;
        let input_names = if use_decode_session {
            self.decode_model_input_names.clone()
        } else {
            self.model_input_names.clone()
        };
        let input_shapes = if use_decode_session {
            self.decode_model_input_shapes.clone()
        } else {
            self.model_input_shapes.clone()
        };
        let input_types = if use_decode_session {
            self.decode_model_input_types.clone()
        } else {
            self.model_input_types.clone()
        };
        let output_names = if use_decode_session {
            self.decode_model_output_names()
        } else {
            self.model_output_names.clone()
        };

        if !input_names.contains("input_ids") {
            return Err(EngineError::backend(
                "Model input 'input_ids' not found".to_string(),
            ));
        }

        // CPU-resident scalar/token inputs. I/O binding copies only these to
        // the EP; past KV is bound below from its existing CUDA OrtValue.
        let mut owned_inputs: Vec<(String, DynValue)> = Vec::with_capacity(3 + self.num_layers * 2);
        let input_ids_type = input_types
            .get("input_ids")
            .copied()
            .unwrap_or(TensorElementType::Int64);
        let input_ids: DynValue = match input_ids_type {
            TensorElementType::Int64 => Value::from_array(
                Array2::from_shape_vec(
                    (1, input_len),
                    input_tokens.iter().map(|&token| token as i64).collect(),
                )
                .map_err(|error| EngineError::backend(error.to_string()))?,
            )
            .map_err(|error| EngineError::backend(error.to_string()))?
            .into_dyn(),
            TensorElementType::Int32 => Value::from_array(
                Array2::from_shape_vec(
                    (1, input_len),
                    input_tokens.iter().map(|&token| token as i32).collect(),
                )
                .map_err(|error| EngineError::backend(error.to_string()))?,
            )
            .map_err(|error| EngineError::backend(error.to_string()))?
            .into_dyn(),
            other => {
                return Err(EngineError::backend(format!(
                    "Unsupported input_ids dtype: {:?}",
                    other
                )))
            }
        };
        owned_inputs.push(("input_ids".to_string(), input_ids));

        if input_names.contains("attention_mask") {
            let mask_type = input_types
                .get("attention_mask")
                .copied()
                .unwrap_or(TensorElementType::Int64);
            let mask: DynValue = match mask_type {
                TensorElementType::Int64 => {
                    Value::from_array(Array2::from_elem((1, total_len), 1i64))
                        .map_err(|error| EngineError::backend(error.to_string()))?
                        .into_dyn()
                }
                TensorElementType::Int32 => {
                    Value::from_array(Array2::from_elem((1, total_len), 1i32))
                        .map_err(|error| EngineError::backend(error.to_string()))?
                        .into_dyn()
                }
                TensorElementType::Bool => {
                    Value::from_array(Array2::from_elem((1, total_len), true))
                        .map_err(|error| EngineError::backend(error.to_string()))?
                        .into_dyn()
                }
                TensorElementType::Float32 => {
                    Value::from_array(Array2::from_elem((1, total_len), 1.0f32))
                        .map_err(|error| EngineError::backend(error.to_string()))?
                        .into_dyn()
                }
                other => {
                    return Err(EngineError::backend(format!(
                        "Unsupported attention_mask dtype: {:?}",
                        other
                    )))
                }
            };
            owned_inputs.push(("attention_mask".to_string(), mask));
        }

        if input_names.contains("position_ids") {
            let position_start = total_len.saturating_sub(input_len);
            let position_type = input_types
                .get("position_ids")
                .copied()
                .unwrap_or(TensorElementType::Int64);
            let positions: DynValue = match position_type {
                TensorElementType::Int64 => Value::from_array(
                    Array2::from_shape_vec(
                        (1, input_len),
                        (position_start..total_len)
                            .map(|position| position as i64)
                            .collect(),
                    )
                    .map_err(|error| EngineError::backend(error.to_string()))?,
                )
                .map_err(|error| EngineError::backend(error.to_string()))?
                .into_dyn(),
                TensorElementType::Int32 => Value::from_array(
                    Array2::from_shape_vec(
                        (1, input_len),
                        (position_start..total_len)
                            .map(|position| position as i32)
                            .collect(),
                    )
                    .map_err(|error| EngineError::backend(error.to_string()))?,
                )
                .map_err(|error| EngineError::backend(error.to_string()))?
                .into_dyn(),
                other => {
                    return Err(EngineError::backend(format!(
                        "Unsupported position_ids dtype: {:?}",
                        other
                    )))
                }
            };
            owned_inputs.push(("position_ids".to_string(), positions));
        }

        // CUDA accepts true zero-length past tensors, so unlike the CoreML
        // fallback there is no dummy timestep to carry through the cache.
        if old_cache.length == 0 {
            for layer in 0..self.num_layers {
                for suffix in ["key", "value"] {
                    let name = format!("past_key_values.{}.{}", layer, suffix);
                    if !input_names.contains(&name) {
                        continue;
                    }
                    let dtype = input_types
                        .get(&name)
                        .copied()
                        .unwrap_or(TensorElementType::Float16);
                    let shape = empty_kv_shape_with_seq_len(
                        input_shapes.get(&name),
                        self.kv_layout,
                        self.num_heads,
                        self.head_dim,
                        0,
                    );
                    let value = self.get_empty_kv_value(&name, dtype, &shape)?;
                    owned_inputs.push((name, value));
                }
            }
        }

        let cuda_memory = MemoryInfo::new(
            AllocationDevice::CUDA,
            self.device_kv_device_id,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .map_err(|error| EngineError::backend(error.to_string()))?;
        let cpu_output_memory = MemoryInfo::new(
            AllocationDevice::CPU,
            0,
            AllocatorType::Device,
            MemoryType::CPUOutput,
        )
        .map_err(|error| EngineError::backend(error.to_string()))?;

        let allocation_request_ids =
            self.allocation_request_ids(std::slice::from_ref(group_arc))?;
        let _allocation_scope = self.enter_allocation_scope(
            self.device_kv_device_id,
            DeviceAllocationClass::KvCache,
            &allocation_request_ids,
        )?;
        let session = if use_decode_session {
            self.decode_session
                .as_mut()
                .ok_or(EngineError::ModelNotLoaded)?
        } else {
            self.session.as_mut().ok_or(EngineError::ModelNotLoaded)?
        };
        let mut binding = session
            .create_binding()
            .map_err(|error| EngineError::backend(error.to_string()))?;
        for (name, value) in &owned_inputs {
            binding
                .bind_input(name, value)
                .map_err(|error| EngineError::backend(error.to_string()))?;
        }
        if old_cache.length > 0 {
            for layer in 0..self.num_layers {
                let key_name = format!("past_key_values.{}.key", layer);
                let value_name = format!("past_key_values.{}.value", layer);
                if !input_names.contains(&key_name) && !input_names.contains(&value_name) {
                    continue;
                }
                let cached = old_cache
                    .layers
                    .get(layer)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        EngineError::backend(format!(
                            "Missing device KV layer {} for sequence {}",
                            layer, seq_id
                        ))
                    })?;
                binding
                    .bind_input(&key_name, &cached.key)
                    .map_err(|error| EngineError::backend(error.to_string()))?;
                binding
                    .bind_input(&value_name, &cached.value)
                    .map_err(|error| EngineError::backend(error.to_string()))?;
            }
        }

        binding
            .bind_output_to_device("logits", &cpu_output_memory)
            .map_err(|error| EngineError::backend(error.to_string()))?;
        let mut bound_layers = Vec::new();
        for layer in 0..self.num_layers {
            let key_name = format!("present.{}.key", layer);
            let value_name = format!("present.{}.value", layer);
            if !output_names.contains(&key_name) && !output_names.contains(&value_name) {
                continue;
            }
            if !output_names.contains(&key_name) || !output_names.contains(&value_name) {
                return Err(EngineError::backend(format!(
                    "ONNX layer {} does not expose paired present key/value outputs",
                    layer
                )));
            }
            binding
                .bind_output_to_device(&key_name, &cuda_memory)
                .map_err(|error| EngineError::backend(error.to_string()))?;
            binding
                .bind_output_to_device(&value_name, &cuda_memory)
                .map_err(|error| EngineError::backend(error.to_string()))?;
            bound_layers.push(layer);
        }

        let mut outputs = binding_execution::run_device_kv_binding(session, &binding)?;

        let mut new_cache = DeviceKvSequence::empty(self.num_layers);
        new_cache.length = total_len;
        for layer in bound_layers {
            let key_name = format!("present.{}.key", layer);
            let value_name = format!("present.{}.value", layer);
            let key = outputs.remove(&key_name).ok_or_else(|| {
                EngineError::backend(format!("Missing bound output {}", key_name))
            })?;
            let value = outputs.remove(&value_name).ok_or_else(|| {
                EngineError::backend(format!("Missing bound output {}", value_name))
            })?;
            validate_device_kv_tensor(
                &key,
                &key_name,
                self.kv_layout,
                total_len,
                self.num_heads,
                self.head_dim,
                self.device_kv_device_id,
            )?;
            validate_device_kv_tensor(
                &value,
                &value_name,
                self.kv_layout,
                total_len,
                self.num_heads,
                self.head_dim,
                self.device_kv_device_id,
            )?;
            if key.shape() != value.shape() {
                return Err(EngineError::backend(format!(
                    "Device KV key/value shape mismatch on layer {}: {:?} vs {:?}",
                    layer,
                    key.shape(),
                    value.shape()
                )));
            }
            new_cache.layers[layer] = Some(DeviceKvLayer { key, value });
        }

        Self::sample_and_emit(
            outputs,
            self.vocab_size,
            self.tokenizer.as_ref().ok_or(EngineError::ModelNotLoaded)?,
            group_arc,
            seq_arc,
            seq_id,
            true,
            input_len,
        )?;
        Ok(new_cache)
    }
}
