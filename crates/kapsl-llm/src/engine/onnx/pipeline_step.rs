//! One step of a single sequence on a pipeline model, whose stages run
//! as separate sessions.

use crate::allocation_scope::DeviceAllocationClass;
use crate::engine::{
    build_kv_array_f16, build_kv_array_f32_from_f16, build_kv_array_f32_from_packed,
    build_packed_kv_input_f16, empty_kv_shape, extract_tensor_f16, get_empty_kv_value_cached,
    KvLayout, LLMEngine,
};
use crate::sequence::SequenceGroup;
use half::f16;
use kapsl_engine_api::EngineError;
use ndarray::Array2;
use ort::session::SessionInputValue;
use ort::tensor::TensorElementType;
use ort::value::{DynValue, Value};
use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

impl LLMEngine {
    pub(super) async fn execute_pipeline_step(
        &mut self,
        groups: &[Arc<Mutex<SequenceGroup>>],
    ) -> Result<(), EngineError> {
        let allocation_request_ids = self.allocation_request_ids(groups)?;
        let _allocation_scope = self.enter_allocation_scope(
            self.device_kv_device_id,
            DeviceAllocationClass::TransientWorkspace,
            &allocation_request_ids,
        )?;
        let stages = match self.pipeline_stages.as_mut() {
            Some(stages) => stages,
            None => return Err(EngineError::ModelNotLoaded),
        };
        let use_kv_cache = self.use_kv_cache;
        let empty_kv_cache = &mut self.empty_kv_cache;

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
                    Self::decode_inputs_for_sequence(&seq_arc, use_kv_cache)
                else {
                    continue;
                };
                let input_len = input_tokens.len();

                let input_tokens_i64: Vec<i64> = input_tokens.iter().map(|&x| x as i64).collect();
                let input_ids_i64 =
                    Array2::from_shape_vec((1, input_len), input_tokens_i64).unwrap();

                let uses_dummy_past = use_kv_cache && kv_cached_len == 0;
                let mask_len = if uses_dummy_past {
                    1 + total_len
                } else {
                    total_len
                };
                let mask_data_i64: Vec<i64> = if uses_dummy_past {
                    std::iter::once(0i64)
                        .chain((0..total_len).map(|_| 1i64))
                        .collect()
                } else {
                    (0..total_len).map(|_| 1i64).collect()
                };
                let mask_i64 = Array2::from_shape_vec((1, mask_len), mask_data_i64).unwrap();

                let pos_start = total_len.saturating_sub(input_len);
                let pos_ids_vec: Vec<i64> = (pos_start..total_len).map(|v| v as i64).collect();
                let pos_ids_i64 = Array2::from_shape_vec((1, input_len), pos_ids_vec).unwrap();

                let mut prev_outputs: Option<ort::session::SessionOutputs<'_>> = None;

                for (stage_idx, stage) in stages.iter_mut().enumerate() {
                    let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                        Vec::with_capacity(stage.input_names.len());
                    let mut provided: HashSet<String> = HashSet::new();

                    if stage.input_names.contains("input_ids") {
                        let input_ids_type = stage
                            .input_types
                            .get("input_ids")
                            .copied()
                            .unwrap_or(TensorElementType::Int64);
                        let input_ids_value: DynValue = match input_ids_type {
                            TensorElementType::Int64 => Value::from_array(input_ids_i64.clone())
                                .map_err(|e| EngineError::backend(e.to_string()))?
                                .into_dyn(),
                            TensorElementType::Int32 => {
                                let input_ids_i32 = Array2::from_shape_vec(
                                    (1, input_len),
                                    input_tokens.iter().map(|&x| x as i32).collect::<Vec<i32>>(),
                                )
                                .unwrap();
                                Value::from_array(input_ids_i32)
                                    .map_err(|e| EngineError::backend(e.to_string()))?
                                    .into_dyn()
                            }
                            other => {
                                return Err(EngineError::backend(format!(
                                    "Unsupported input_ids dtype: {:?}",
                                    other
                                )))
                            }
                        };
                        inputs.push(("input_ids".into(), input_ids_value.into()));
                        provided.insert("input_ids".to_string());
                    } else if stage_idx == 0 {
                        return Err(EngineError::backend(
                            "Model input 'input_ids' not found".to_string(),
                        ));
                    }

                    if stage.input_names.contains("attention_mask") {
                        let mask_type = stage
                            .input_types
                            .get("attention_mask")
                            .copied()
                            .unwrap_or(TensorElementType::Int64);
                        let mask_value: DynValue = match mask_type {
                            TensorElementType::Int64 => Value::from_array(mask_i64.clone())
                                .map_err(|e| EngineError::backend(e.to_string()))?
                                .into_dyn(),
                            TensorElementType::Int32 => {
                                let data: Vec<i32> = if uses_dummy_past {
                                    std::iter::once(0i32)
                                        .chain((0..total_len).map(|_| 1i32))
                                        .collect()
                                } else {
                                    (0..total_len).map(|_| 1i32).collect()
                                };
                                let mask_i32 = Array2::from_shape_vec((1, mask_len), data).unwrap();
                                Value::from_array(mask_i32)
                                    .map_err(|e| EngineError::backend(e.to_string()))?
                                    .into_dyn()
                            }
                            TensorElementType::Bool => {
                                let data: Vec<bool> = if uses_dummy_past {
                                    std::iter::once(false)
                                        .chain((0..total_len).map(|_| true))
                                        .collect()
                                } else {
                                    (0..total_len).map(|_| true).collect()
                                };
                                let mask_bool =
                                    Array2::from_shape_vec((1, mask_len), data).unwrap();
                                Value::from_array(mask_bool)
                                    .map_err(|e| EngineError::backend(e.to_string()))?
                                    .into_dyn()
                            }
                            TensorElementType::Float32 => {
                                let data: Vec<f32> = if uses_dummy_past {
                                    std::iter::once(0.0f32)
                                        .chain((0..total_len).map(|_| 1.0f32))
                                        .collect()
                                } else {
                                    (0..total_len).map(|_| 1.0f32).collect()
                                };
                                let mask_f32 = Array2::from_shape_vec((1, mask_len), data).unwrap();
                                Value::from_array(mask_f32)
                                    .map_err(|e| EngineError::backend(e.to_string()))?
                                    .into_dyn()
                            }
                            other => {
                                return Err(EngineError::backend(format!(
                                    "Unsupported attention_mask dtype: {:?}",
                                    other
                                )))
                            }
                        };
                        inputs.push(("attention_mask".into(), mask_value.into()));
                        provided.insert("attention_mask".to_string());
                    }

                    if stage.input_names.contains("position_ids") {
                        let pos_type = stage
                            .input_types
                            .get("position_ids")
                            .copied()
                            .unwrap_or(TensorElementType::Int64);
                        let pos_value: DynValue = match pos_type {
                            TensorElementType::Int64 => Value::from_array(pos_ids_i64.clone())
                                .map_err(|e| EngineError::backend(e.to_string()))?
                                .into_dyn(),
                            TensorElementType::Int32 => {
                                let pos_i32 = Array2::from_shape_vec(
                                    (1, input_len),
                                    (pos_start..total_len)
                                        .map(|v| v as i32)
                                        .collect::<Vec<i32>>(),
                                )
                                .unwrap();
                                Value::from_array(pos_i32)
                                    .map_err(|e| EngineError::backend(e.to_string()))?
                                    .into_dyn()
                            }
                            other => {
                                return Err(EngineError::backend(format!(
                                    "Unsupported position_ids dtype: {:?}",
                                    other
                                )))
                            }
                        };
                        inputs.push(("position_ids".into(), pos_value.into()));
                        provided.insert("position_ids".to_string());
                    }

                    if use_kv_cache {
                        enum KvPlan {
                            Packed,
                            View,
                            Empty,
                            Skip,
                        }

                        let mut plans = Vec::with_capacity(self.num_layers);
                        let mut present_names: HashSet<String> = HashSet::new();

                        for layer in 0..self.num_layers {
                            let key_name = format!("past_key_values.{}.key", layer);
                            let val_name = format!("past_key_values.{}.value", layer);

                            if !stage.input_names.contains(&key_name)
                                && !stage.input_names.contains(&val_name)
                            {
                                plans.push(KvPlan::Skip);
                                continue;
                            }

                            let packed_len = self
                                .kv_cache
                                .get_packed_layer(seq_id, layer)
                                .map(|v| v.length)
                                .unwrap_or(0);
                            if packed_len > 0 {
                                plans.push(KvPlan::Packed);
                                if stage.input_names.contains(&key_name) {
                                    present_names.insert(key_name.clone());
                                }
                                if stage.input_names.contains(&val_name) {
                                    present_names.insert(val_name.clone());
                                }
                                continue;
                            }

                            let view_len = self
                                .kv_cache
                                .get_layer_view(seq_id, layer)
                                .map(|v| v.length)
                                .unwrap_or(0);
                            if view_len > 0 {
                                plans.push(KvPlan::View);
                                if stage.input_names.contains(&key_name) {
                                    present_names.insert(key_name.clone());
                                }
                                if stage.input_names.contains(&val_name) {
                                    present_names.insert(val_name.clone());
                                }
                            } else {
                                plans.push(KvPlan::Empty);
                            }
                        }

                        let mut empty_inputs: Vec<(String, DynValue)> = Vec::new();
                        for layer in 0..self.num_layers {
                            let key_name = format!("past_key_values.{}.key", layer);
                            let val_name = format!("past_key_values.{}.value", layer);
                            if stage.input_names.contains(&key_name)
                                && !present_names.contains(&key_name)
                            {
                                let kv_type = stage
                                    .input_types
                                    .get(&key_name)
                                    .copied()
                                    .unwrap_or(TensorElementType::Float16);
                                let target_shape = empty_kv_shape(
                                    stage.input_shapes.get(&key_name),
                                    self.kv_layout,
                                    self.num_heads,
                                    self.head_dim,
                                );
                                let v = get_empty_kv_value_cached(
                                    empty_kv_cache,
                                    &key_name,
                                    kv_type,
                                    &target_shape,
                                )?;
                                empty_inputs.push((key_name, v));
                            }
                            if stage.input_names.contains(&val_name)
                                && !present_names.contains(&val_name)
                            {
                                let kv_type = stage
                                    .input_types
                                    .get(&val_name)
                                    .copied()
                                    .unwrap_or(TensorElementType::Float16);
                                let target_shape = empty_kv_shape(
                                    stage.input_shapes.get(&val_name),
                                    self.kv_layout,
                                    self.num_heads,
                                    self.head_dim,
                                );
                                let v = get_empty_kv_value_cached(
                                    empty_kv_cache,
                                    &val_name,
                                    kv_type,
                                    &target_shape,
                                )?;
                                empty_inputs.push((val_name, v));
                            }
                        }

                        for (layer, plan) in plans.iter().enumerate().take(self.num_layers) {
                            let key_name = format!("past_key_values.{}.key", layer);
                            let val_name = format!("past_key_values.{}.value", layer);

                            match plan {
                                KvPlan::Skip | KvPlan::Empty => {}
                                KvPlan::Packed => {
                                    if let Some(packed) =
                                        self.kv_cache.get_packed_layer(seq_id, layer)
                                    {
                                        if packed.length > 0 {
                                            if stage.input_names.contains(&key_name) {
                                                let key_type = stage
                                                    .input_types
                                                    .get(&key_name)
                                                    .copied()
                                                    .unwrap_or(TensorElementType::Float16);
                                                let k_input: SessionInputValue<'_> = match key_type
                                                {
                                                    TensorElementType::Float16 => {
                                                        build_packed_kv_input_f16(
                                                            packed.key.clone(),
                                                            self.num_heads,
                                                            packed.length,
                                                            self.head_dim,
                                                            self.kv_layout,
                                                            "key",
                                                        )?
                                                    }
                                                    TensorElementType::Float32 => {
                                                        let arr = build_kv_array_f32_from_packed(
                                                            packed.key.as_ref(),
                                                            self.num_heads,
                                                            packed.length,
                                                            self.head_dim,
                                                            self.kv_layout,
                                                            "key",
                                                        )
                                                        .and_then(|arr| {
                                                            Value::from_array(arr).map_err(|e| {
                                                                EngineError::backend(e.to_string())
                                                            })
                                                        })?;
                                                        arr.into()
                                                    }
                                                    other => {
                                                        return Err(EngineError::backend(format!(
                                                            "Unsupported KV key dtype for {}: {:?}",
                                                            key_name, other
                                                        )))
                                                    }
                                                };
                                                inputs.push((key_name.clone().into(), k_input));
                                                provided.insert(key_name.clone());
                                            }

                                            if stage.input_names.contains(&val_name) {
                                                let val_type = stage
                                                    .input_types
                                                    .get(&val_name)
                                                    .copied()
                                                    .unwrap_or(TensorElementType::Float16);
                                                let v_input: SessionInputValue<'_> =
                                                    match val_type {
                                                        TensorElementType::Float16 => {
                                                            let arr = build_kv_array_f16(
                                                                packed.value.as_ref(),
                                                                self.num_heads,
                                                                packed.length,
                                                                self.head_dim,
                                                                self.kv_layout,
                                                                "value",
                                                            )
                                                            .and_then(|arr| {
                                                                Value::from_array(arr).map_err(
                                                                    |e| {
                                                                        EngineError::backend(
                                                                            e.to_string(),
                                                                        )
                                                                    },
                                                                )
                                                            })?;
                                                            arr.into()
                                                        }
                                                        TensorElementType::Float32 => {
                                                            let arr =
                                                                build_kv_array_f32_from_packed(
                                                                    packed.value.as_ref(),
                                                                    self.num_heads,
                                                                    packed.length,
                                                                    self.head_dim,
                                                                    self.kv_layout,
                                                                    "value",
                                                                )
                                                                .and_then(|arr| {
                                                                    Value::from_array(arr).map_err(
                                                                        |e| {
                                                                            EngineError::backend(
                                                                                e.to_string(),
                                                                            )
                                                                        },
                                                                    )
                                                                })?;
                                                            arr.into()
                                                        }
                                                        other => {
                                                            return Err(EngineError::backend(
                                                                format!(
                                                                    "Unsupported KV value dtype for {}: {:?}",
                                                                    val_name, other
                                                                ),
                                                            ))
                                                        }
                                                    };
                                                inputs.push((val_name.clone().into(), v_input));
                                                provided.insert(val_name.clone());
                                            }
                                        }
                                    }
                                }
                                KvPlan::View => {
                                    if let Some(view) = self.kv_cache.get_layer_view(seq_id, layer)
                                    {
                                        if view.length > 0 {
                                            let key_type = stage
                                                .input_types
                                                .get(&key_name)
                                                .copied()
                                                .unwrap_or(TensorElementType::Float16);
                                            let val_type = stage
                                                .input_types
                                                .get(&val_name)
                                                .copied()
                                                .unwrap_or(TensorElementType::Float16);

                                            if stage.input_names.contains(&key_name) {
                                                let k: DynValue = match key_type {
                                                    TensorElementType::Float16 => {
                                                        build_kv_array_f16(
                                                            view.key.as_ref(),
                                                            self.num_heads,
                                                            view.length,
                                                            self.head_dim,
                                                            self.kv_layout,
                                                            "key",
                                                        )
                                                        .and_then(|arr| {
                                                            Value::from_array(arr).map_err(|e| {
                                                                EngineError::backend(e.to_string())
                                                            })
                                                        })?
                                                        .into_dyn()
                                                    }
                                                    TensorElementType::Float32 => {
                                                        build_kv_array_f32_from_f16(
                                                            view.key.as_ref(),
                                                            self.num_heads,
                                                            view.length,
                                                            self.head_dim,
                                                            self.kv_layout,
                                                            "key",
                                                        )
                                                        .and_then(|arr| {
                                                            Value::from_array(arr).map_err(|e| {
                                                                EngineError::backend(e.to_string())
                                                            })
                                                        })?
                                                        .into_dyn()
                                                    }
                                                    other => {
                                                        return Err(EngineError::backend(format!(
                                                            "Unsupported KV key dtype for {}: {:?}",
                                                            key_name, other
                                                        )))
                                                    }
                                                };
                                                inputs.push((key_name.clone().into(), k.into()));
                                                provided.insert(key_name.clone());
                                            }

                                            if stage.input_names.contains(&val_name) {
                                                let v: DynValue = match val_type {
                                                    TensorElementType::Float16 => {
                                                        build_kv_array_f16(
                                                            view.value.as_ref(),
                                                            self.num_heads,
                                                            view.length,
                                                            self.head_dim,
                                                            self.kv_layout,
                                                            "value",
                                                        )
                                                        .and_then(|arr| {
                                                            Value::from_array(arr).map_err(|e| {
                                                                EngineError::backend(
                                                                    e.to_string(),
                                                                )
                                                            })
                                                        })?
                                                        .into_dyn()
                                                    }
                                                    TensorElementType::Float32 => {
                                                        build_kv_array_f32_from_f16(
                                                            view.value.as_ref(),
                                                            self.num_heads,
                                                            view.length,
                                                            self.head_dim,
                                                            self.kv_layout,
                                                            "value",
                                                        )
                                                        .and_then(|arr| {
                                                            Value::from_array(arr).map_err(|e| {
                                                                EngineError::backend(
                                                                    e.to_string(),
                                                                )
                                                            })
                                                        })?
                                                        .into_dyn()
                                                    }
                                                    other => {
                                                        return Err(EngineError::backend(
                                                            format!(
                                                                "Unsupported KV value dtype for {}: {:?}",
                                                                val_name, other
                                                            ),
                                                        ))
                                                    }
                                                };
                                                inputs.push((val_name.clone().into(), v.into()));
                                                provided.insert(val_name.clone());
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        for (name, value) in empty_inputs {
                            inputs.push((name.clone().into(), value.into()));
                            provided.insert(name);
                        }
                    }

                    let mut prev_map = prev_outputs.take();
                    for name in stage.input_names.iter() {
                        if provided.contains(name) {
                            continue;
                        }
                        if let Some(prev) = prev_map.as_mut() {
                            if let Some(value) = prev.remove(name) {
                                inputs.push((name.clone().into(), value.into()));
                                provided.insert(name.clone());
                                continue;
                            }
                        }
                        return Err(EngineError::backend(format!(
                            "Missing pipeline input '{}' for stage {}",
                            name, stage_idx
                        )));
                    }

                    let stage_outputs = stage
                        .session
                        .run(inputs)
                        .map_err(|e| EngineError::backend(e.to_string()))?;
                    prev_outputs = Some(stage_outputs);
                }

                let outputs = prev_outputs.ok_or(EngineError::ModelNotLoaded)?;

                // === Write delta KV into production cache ===
                if use_kv_cache {
                    let mut delta_positions: Option<usize> = None;
                    for layer in 0..self.num_layers {
                        if let (Some(k_out), Some(v_out)) = (
                            outputs.get(format!("present.{}.key", layer)),
                            outputs.get(format!("present.{}.value", layer)),
                        ) {
                            let (k_shape_vec, k_data) = extract_tensor_f16(
                                k_out,
                                &format!("pipeline present key tensor for layer {}", layer),
                            )?;
                            let (_v_shape, v_data) = extract_tensor_f16(
                                v_out,
                                &format!("pipeline present value tensor for layer {}", layer),
                            )?;
                            let mut idx_head_dim: Option<usize> = None;
                            let mut idx_num_heads: Option<usize> = None;
                            let mut idx_seq_dim: Option<usize> = None;

                            for (i, _) in k_shape_vec.iter().enumerate() {
                                if k_shape_vec[i] == self.head_dim {
                                    idx_head_dim = Some(i);
                                }
                                if k_shape_vec[i] == self.num_heads {
                                    idx_num_heads = Some(i);
                                }
                            }

                            for (i, _) in k_shape_vec.iter().enumerate() {
                                if i == 0 {
                                    continue;
                                }
                                if Some(i) == idx_head_dim || Some(i) == idx_num_heads {
                                    continue;
                                }
                                idx_seq_dim = Some(i);
                                break;
                            }

                            if idx_head_dim.is_none() || idx_num_heads.is_none() {
                                if k_shape_vec.len() >= 4 {
                                    idx_num_heads = Some(1);
                                    idx_seq_dim = Some(2);
                                    idx_head_dim = Some(3);
                                } else if k_shape_vec.len() == 3 {
                                    idx_head_dim =
                                        k_shape_vec.iter().position(|&d| d == self.head_dim);
                                    idx_num_heads =
                                        k_shape_vec.iter().position(|&d| d == self.num_heads);
                                    if idx_seq_dim.is_none() {
                                        for i in 0..k_shape_vec.len() {
                                            if Some(i) != idx_head_dim && Some(i) != idx_num_heads {
                                                idx_seq_dim = Some(i);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }

                            if idx_head_dim.is_none()
                                || idx_num_heads.is_none()
                                || idx_seq_dim.is_none()
                            {
                                log::warn!(
                                "Skipping present KV append for layer {} due to ambiguous tensor shape: {:?}",
                                layer,
                                k_shape_vec
                            );
                                continue;
                            }

                            let idx_head_dim = idx_head_dim.unwrap();
                            let idx_num_heads = idx_num_heads.unwrap();
                            let idx_seq_dim = idx_seq_dim.unwrap();

                            let ndim = k_shape_vec.len();
                            let mut strides = vec![0usize; ndim];
                            let mut acc = 1usize;
                            for i in (0..ndim).rev() {
                                strides[i] = acc;
                                acc *= k_shape_vec[i];
                            }

                            let num_heads = k_shape_vec[idx_num_heads];
                            let seq_dim = k_shape_vec[idx_seq_dim];
                            let base_pos = total_len.saturating_sub(seq_dim);
                            let append_start = seq_dim.saturating_sub(input_len);
                            let appended = seq_dim.saturating_sub(append_start);
                            if let Some(prev) = delta_positions {
                                if prev != appended {
                                    log::warn!(
                                        "Inconsistent present seq_len across layers: {} vs {}",
                                        prev,
                                        appended
                                    );
                                }
                            } else {
                                delta_positions = Some(appended);
                            }
                            let head_dim = k_shape_vec[idx_head_dim];

                            if num_heads == 0 || head_dim == 0 {
                                log::warn!(
                                    "Invalid present tensor dims for layer {}: {:?}",
                                    layer,
                                    k_shape_vec
                                );
                                continue;
                            }

                            let delta_len = seq_dim.saturating_sub(append_start);
                            // When uses_dummy_past, the first real token belongs at cache position 0.
                            let abs_pos_start = if uses_dummy_past {
                                0
                            } else {
                                base_pos + append_start
                            };

                            let seq_first_fast = ndim == 4
                                && idx_num_heads == 1
                                && idx_seq_dim == 2
                                && idx_head_dim == 3;
                            let head_dim_fast = ndim == 4
                                && idx_num_heads == 1
                                && idx_head_dim == 2
                                && idx_seq_dim == 3;

                            if seq_first_fast && delta_len > 0 {
                                for h in 0..num_heads {
                                    let src_base = (h * seq_dim + append_start) * head_dim;
                                    let src_end = src_base + delta_len * head_dim;
                                    if src_end > k_data.len() || src_end > v_data.len() {
                                        log::warn!(
                                            "Present tensor out of bounds for layer {}: src_end={}, k_len={}, v_len={}",
                                            layer,
                                            src_end,
                                            k_data.len(),
                                            v_data.len()
                                        );
                                        break;
                                    }
                                    self.kv_cache
                                        .append_head_range_seq_first(
                                            seq_id,
                                            layer,
                                            h,
                                            abs_pos_start,
                                            &k_data[src_base..src_end],
                                            &v_data[src_base..src_end],
                                        )
                                        .map_err(|e| {
                                            EngineError::resource_exhausted(e.to_string())
                                        })?;
                                }
                            } else {
                                for pos in append_start..seq_dim {
                                    let abs_pos = base_pos + pos;
                                    let mut key_token: Vec<f16> =
                                        Vec::with_capacity(num_heads * head_dim);
                                    let mut val_token: Vec<f16> =
                                        Vec::with_capacity(num_heads * head_dim);

                                    for h in 0..num_heads {
                                        for d in 0..head_dim {
                                            let mut coords = vec![0usize; ndim];
                                            coords[idx_num_heads] = h;
                                            coords[idx_seq_dim] = pos;
                                            coords[idx_head_dim] = d;
                                            let mut flat = 0usize;
                                            for i in 0..ndim {
                                                flat += coords[i] * strides[i];
                                            }
                                            if flat >= k_data.len() || flat >= v_data.len() {
                                                log::warn!("Present tensor index out of bounds (layer={}, flat={}, k_len={}, v_len={})", layer, flat, k_data.len(), v_data.len());
                                                continue;
                                            }
                                            key_token.push(k_data[flat]);
                                            val_token.push(v_data[flat]);
                                        }
                                    }

                                    if key_token.len() == num_heads * head_dim
                                        && val_token.len() == num_heads * head_dim
                                    {
                                        self.kv_cache
                                            .append_token(
                                                seq_id, layer, abs_pos, &key_token, &val_token,
                                                None,
                                            )
                                            .map_err(|e| {
                                                EngineError::resource_exhausted(e.to_string())
                                            })?;
                                    } else {
                                        log::warn!("Assembled token KV length mismatch for layer {}: key_token={}, val_token={}, expected={}", layer, key_token.len(), val_token.len(), num_heads * head_dim);
                                    }
                                }
                            }

                            let can_store_packed = (seq_first_fast
                                && self.kv_layout == KvLayout::SeqFirst
                                && seq_dim == total_len)
                                || (head_dim_fast
                                    && self.kv_layout == KvLayout::HeadDimFirst
                                    && seq_dim == total_len);
                            if can_store_packed {
                                self.kv_cache
                                    .set_packed_layer(seq_id, layer, seq_dim, &k_data, &v_data);
                            } else {
                                self.kv_cache.clear_packed_layer(seq_id, layer);
                            }
                        }
                    }

                    if let Some(current_len) = self.kv_cache.sequence_length(seq_id) {
                        if total_len > current_len {
                            self.kv_cache
                                .advance_sequence_by(seq_id, total_len - current_len);
                        } else if total_len < current_len {
                            log::warn!(
                                "Sequence length regressed: current_len={} target_len={}",
                                current_len,
                                total_len
                            );
                        }
                    } else {
                        let fallback = delta_positions.unwrap_or(total_len);
                        self.kv_cache.advance_sequence_by(seq_id, fallback);
                    }
                }

                // === Sampling ===
                Self::sample_and_emit(
                    outputs,
                    self.vocab_size,
                    self.tokenizer.as_ref().unwrap(),
                    group_arc,
                    &seq_arc,
                    seq_id,
                    use_kv_cache,
                    input_len,
                )?;
            }
        }

        Ok(())
    }
}
