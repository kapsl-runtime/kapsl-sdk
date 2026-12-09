//! One step of a single sequence on a single-session model, and the
//! decode inputs of a sequence that every single-sequence path builds.

use crate::allocation_scope::DeviceAllocationClass;
use crate::engine::{
    build_kv_array_f16, build_kv_array_f32_from_f16, build_kv_array_f32_from_packed,
    build_packed_kv_input_f16, empty_kv_shape, extract_tensor_f16, KvLayout, LLMEngine,
};
use crate::sequence::{Sequence, SequenceGroup};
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
    pub(super) async fn execute_step(
        &mut self,
        groups: &[Arc<Mutex<SequenceGroup>>],
    ) -> Result<(), EngineError> {
        if self.pipeline_stages.is_some() {
            return self.execute_pipeline_step(groups).await;
        }
        if self.try_execute_device_kv_step(groups)? {
            return Ok(());
        }
        // Arc-clone model-declared inputs & shapes (O(1) pointer bump) to avoid borrowing self
        // while mutably borrowing session.
        let model_input_names = self.model_input_names.clone();
        let model_input_shapes = self.model_input_shapes.clone();
        let model_input_types = self.model_input_types.clone();
        let decode_model_input_names = self.decode_model_input_names();
        let decode_model_input_shapes = self.decode_model_input_shapes();
        let decode_model_input_types = self.decode_model_input_types();
        let use_kv_cache = self.use_kv_cache;

        if self.try_execute_batched_prefill_step(groups, &model_input_names, &model_input_types)? {
            return Ok(());
        }

        let mut fallback_groups: Vec<Arc<Mutex<SequenceGroup>>> = groups.to_vec();
        if use_kv_cache && groups.len() > 1 {
            let mut decode_groups = Vec::new();
            let mut non_decode_groups = Vec::new();
            for group_arc in groups {
                if Self::group_is_batched_decode_eligible(group_arc, use_kv_cache) {
                    decode_groups.push(group_arc.clone());
                } else {
                    non_decode_groups.push(group_arc.clone());
                }
            }

            if !decode_groups.is_empty() && non_decode_groups.is_empty() {
                if self.try_execute_batched_decode_step(
                    &decode_groups,
                    &decode_model_input_names,
                    &decode_model_input_types,
                )? {
                    return Ok(());
                }
            } else if !decode_groups.is_empty()
                && self.try_execute_batched_decode_step(
                    &decode_groups,
                    &decode_model_input_names,
                    &decode_model_input_types,
                )?
            {
                fallback_groups = non_decode_groups;
            }
        } else if self.try_execute_batched_decode_step(
            groups,
            &decode_model_input_names,
            &decode_model_input_types,
        )? {
            return Ok(());
        }

        for group_arc in &fallback_groups {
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

                // attention_mask: use total sequence length (past + current).
                // When kv_cached_len == 0 we send a dummy past KV of length 1 to avoid
                // zero-element tensors rejected by CoreML; prepend a 0 to mask it out.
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

                // position_ids: [batch, input_len] with absolute positions into total sequence.
                let pos_start = total_len.saturating_sub(input_len);
                let pos_ids_vec: Vec<i64> = (pos_start..total_len).map(|v| v as i64).collect();
                let pos_ids_i64 = Array2::from_shape_vec((1, input_len), pos_ids_vec).unwrap();

                let use_dedicated_decode_session = self.decode_session.is_some()
                    && use_kv_cache
                    && kv_cached_len > 0
                    && input_len == 1;
                let active_input_names = if use_dedicated_decode_session {
                    &decode_model_input_names
                } else {
                    &model_input_names
                };
                let active_input_shapes = if use_dedicated_decode_session {
                    &decode_model_input_shapes
                } else {
                    &model_input_shapes
                };
                let active_input_types = if use_dedicated_decode_session {
                    &decode_model_input_types
                } else {
                    &model_input_types
                };

                if !active_input_names.contains("input_ids") {
                    return Err(EngineError::backend(
                        "Model input 'input_ids' not found".to_string(),
                    ));
                }

                let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(3);
                let input_ids_type = active_input_types
                    .get("input_ids")
                    .copied()
                    .unwrap_or(TensorElementType::Int64);
                let input_ids_value: DynValue = match input_ids_type {
                    TensorElementType::Int64 => Value::from_array(input_ids_i64)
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

                if active_input_names.contains("attention_mask") {
                    let mask_type = active_input_types
                        .get("attention_mask")
                        .copied()
                        .unwrap_or(TensorElementType::Int64);
                    let mask_value: DynValue = match mask_type {
                        TensorElementType::Int64 => Value::from_array(mask_i64)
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
                            let mask_bool = Array2::from_shape_vec((1, mask_len), data).unwrap();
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
                }

                if active_input_names.contains("position_ids") {
                    let pos_type = active_input_types
                        .get("position_ids")
                        .copied()
                        .unwrap_or(TensorElementType::Int64);
                    let pos_value: DynValue = match pos_type {
                        TensorElementType::Int64 => Value::from_array(pos_ids_i64)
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
                }

                // === Feed KV from production cache ===
                // Only send past_key_values inputs if the model declares the names.
                // If the model declares them but our view length is zero, create and send a zero-length
                // tensor matching the model-declared rank (using captured shapes) so runtime ops like Concat
                // that expect the inputs won't fail due to missing inputs.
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

                        if !active_input_names.contains(&key_name)
                            && !active_input_names.contains(&val_name)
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
                            if active_input_names.contains(&key_name) {
                                present_names.insert(key_name.clone());
                            }
                            if active_input_names.contains(&val_name) {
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
                            if active_input_names.contains(&key_name) {
                                present_names.insert(key_name.clone());
                            }
                            if active_input_names.contains(&val_name) {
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
                        if active_input_names.contains(&key_name)
                            && !present_names.contains(&key_name)
                        {
                            let kv_type = active_input_types
                                .get(&key_name)
                                .copied()
                                .unwrap_or(TensorElementType::Float16);
                            let target_shape = empty_kv_shape(
                                active_input_shapes.get(&key_name),
                                self.kv_layout,
                                self.num_heads,
                                self.head_dim,
                            );
                            let v = self.get_empty_kv_value(&key_name, kv_type, &target_shape)?;
                            empty_inputs.push((key_name, v));
                        }
                        if active_input_names.contains(&val_name)
                            && !present_names.contains(&val_name)
                        {
                            let kv_type = active_input_types
                                .get(&val_name)
                                .copied()
                                .unwrap_or(TensorElementType::Float16);
                            let target_shape = empty_kv_shape(
                                active_input_shapes.get(&val_name),
                                self.kv_layout,
                                self.num_heads,
                                self.head_dim,
                            );
                            let v = self.get_empty_kv_value(&val_name, kv_type, &target_shape)?;
                            empty_inputs.push((val_name, v));
                        }
                    }

                    for (layer, plan) in plans.iter().enumerate().take(self.num_layers) {
                        let key_name = format!("past_key_values.{}.key", layer);
                        let val_name = format!("past_key_values.{}.value", layer);

                        match plan {
                            KvPlan::Skip | KvPlan::Empty => {}
                            KvPlan::Packed => {
                                if let Some(packed) = self.kv_cache.get_packed_layer(seq_id, layer)
                                {
                                    if packed.length > 0 {
                                        if active_input_names.contains(&key_name) {
                                            let key_type = active_input_types
                                                .get(&key_name)
                                                .copied()
                                                .unwrap_or(TensorElementType::Float16);
                                            let k_input: SessionInputValue<'_> = match key_type {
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
                                        }

                                        if active_input_names.contains(&val_name) {
                                            let val_type = active_input_types
                                                .get(&val_name)
                                                .copied()
                                                .unwrap_or(TensorElementType::Float16);
                                            let v_input: SessionInputValue<'_> = match val_type {
                                                TensorElementType::Float16 => {
                                                    build_packed_kv_input_f16(
                                                        packed.value.clone(),
                                                        self.num_heads,
                                                        packed.length,
                                                        self.head_dim,
                                                        self.kv_layout,
                                                        "value",
                                                    )?
                                                }
                                                TensorElementType::Float32 => {
                                                    let arr = build_kv_array_f32_from_packed(
                                                        packed.value.as_ref(),
                                                        self.num_heads,
                                                        packed.length,
                                                        self.head_dim,
                                                        self.kv_layout,
                                                        "value",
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
                                                        "Unsupported KV value dtype for {}: {:?}",
                                                        val_name, other
                                                    )))
                                                }
                                            };
                                            inputs.push((val_name.clone().into(), v_input));
                                        }
                                    }
                                }
                            }
                            KvPlan::View => {
                                if let Some(view) = self.kv_cache.get_layer_view(seq_id, layer) {
                                    if view.length > 0 {
                                        let key_type = active_input_types
                                            .get(&key_name)
                                            .copied()
                                            .unwrap_or(TensorElementType::Float16);
                                        let val_type = active_input_types
                                            .get(&val_name)
                                            .copied()
                                            .unwrap_or(TensorElementType::Float16);

                                        if active_input_names.contains(&key_name) {
                                            let k: DynValue = match key_type {
                                                TensorElementType::Float16 => build_kv_array_f16(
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
                                                .into_dyn(),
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
                                        }

                                        if active_input_names.contains(&val_name) {
                                            let v: DynValue = match val_type {
                                                TensorElementType::Float16 => build_kv_array_f16(
                                                    view.value.as_ref(),
                                                    self.num_heads,
                                                    view.length,
                                                    self.head_dim,
                                                    self.kv_layout,
                                                    "value",
                                                )
                                                .and_then(|arr| {
                                                    Value::from_array(arr).map_err(|e| {
                                                        EngineError::backend(e.to_string())
                                                    })
                                                })?
                                                .into_dyn(),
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
                                                            EngineError::backend(e.to_string())
                                                        })
                                                    })?
                                                    .into_dyn()
                                                }
                                                other => {
                                                    return Err(EngineError::backend(format!(
                                                        "Unsupported KV value dtype for {}: {:?}",
                                                        val_name, other
                                                    )))
                                                }
                                            };
                                            inputs.push((val_name.clone().into(), v.into()));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for (name, value) in empty_inputs {
                        inputs.push((name.into(), value.into()));
                    }
                }

                // Run inference.
                let allocation_request_ids =
                    self.allocation_request_ids(std::slice::from_ref(group_arc))?;
                let _allocation_scope = self.enter_allocation_scope(
                    self.device_kv_device_id,
                    DeviceAllocationClass::TransientWorkspace,
                    &allocation_request_ids,
                )?;
                let outputs = if use_dedicated_decode_session {
                    self.decode_session
                        .as_mut()
                        .ok_or(EngineError::ModelNotLoaded)?
                        .run(inputs)
                        .map_err(|e| EngineError::backend(e.to_string()))?
                } else {
                    self.session
                        .as_mut()
                        .ok_or(EngineError::ModelNotLoaded)?
                        .run(inputs)
                        .map_err(|e| EngineError::backend(e.to_string()))?
                };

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
                                &format!("present key tensor for layer {}", layer),
                            )?;
                            let (_v_shape, v_data) = extract_tensor_f16(
                                v_out,
                                &format!("present value tensor for layer {}", layer),
                            )?;

                            // Robust handling:
                            // Determine dimensionality and layout heuristically. We try to find
                            // axes corresponding to num_heads and head_dim; if not found, fall back
                            // to the conventional layout [1, num_heads, delta_len, head_dim].
                            // Find axis indices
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

                            // Choose seq axis as an axis that is not batch (0) and not head dim or num_heads
                            for (i, _) in k_shape_vec.iter().enumerate() {
                                if i == 0 {
                                    continue;
                                }
                                if Some(i) == idx_head_dim || Some(i) == idx_num_heads {
                                    continue;
                                }
                                // pick first candidate
                                idx_seq_dim = Some(i);
                                break;
                            }

                            // If any index missing, try conventional fallback positions for common layouts
                            if idx_head_dim.is_none() || idx_num_heads.is_none() {
                                // common layout: [1, num_heads, delta_len, head_dim]
                                if k_shape_vec.len() >= 4 {
                                    idx_num_heads = Some(1);
                                    idx_seq_dim = Some(2);
                                    idx_head_dim = Some(3);
                                } else if k_shape_vec.len() == 3 {
                                    // Maybe [1, num_heads, head_dim] or [num_heads, seq, head_dim]
                                    idx_head_dim =
                                        k_shape_vec.iter().position(|&d| d == self.head_dim);
                                    idx_num_heads =
                                        k_shape_vec.iter().position(|&d| d == self.num_heads);
                                    if idx_seq_dim.is_none() {
                                        // pick the remaining axis if possible
                                        for i in 0..k_shape_vec.len() {
                                            if Some(i) != idx_head_dim && Some(i) != idx_num_heads {
                                                idx_seq_dim = Some(i);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }

                            // If still missing critical indices, skip this layer to avoid panics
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

                            // Compute C-order strides for k_shape_vec
                            let ndim = k_shape_vec.len();
                            let mut strides = vec![0usize; ndim];
                            let mut acc = 1usize;
                            for i in (0..ndim).rev() {
                                strides[i] = acc;
                                acc *= k_shape_vec[i];
                            }

                            let num_heads = k_shape_vec[idx_num_heads];
                            let seq_dim = k_shape_vec[idx_seq_dim];
                            // Map present seq axis to absolute cache positions (handles delta-only outputs).
                            // When uses_dummy_past, position 0 in the present KV is the dummy zero-filled
                            // timestep; append_start=1 skips it. abs_pos_start is always 0 so actual tokens
                            // are cached starting at position 0 (not 1).
                            let base_pos = total_len.saturating_sub(seq_dim);
                            let append_start = if uses_dummy_past {
                                1
                            } else {
                                seq_dim.saturating_sub(input_len)
                            };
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

                            // Validate reasonable sizes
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
                                // Fast path for [1, num_heads, seq_len, head_dim]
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
                                // Fallback: append only new positions (past is already cached).
                                for pos in append_start..seq_dim {
                                    let abs_pos = base_pos + pos;
                                    // Build per-token flattened key/value slice in engine's expected format:
                                    // concatenation of heads, each of head_dim length: [h0_d0..dN, h1_d0..dN, ...]
                                    let mut key_token: Vec<f16> =
                                        Vec::with_capacity(num_heads * head_dim);
                                    let mut val_token: Vec<f16> =
                                        Vec::with_capacity(num_heads * head_dim);

                                    for h in 0..num_heads {
                                        for d in 0..head_dim {
                                            // Build coords vector for k_shape_vec dims
                                            // Default 0 for axes we don't set
                                            let mut coords = vec![0usize; ndim];
                                            coords[idx_num_heads] = h;
                                            coords[idx_seq_dim] = pos;
                                            coords[idx_head_dim] = d;
                                            // compute flat index
                                            let mut flat = 0usize;
                                            for i in 0..ndim {
                                                flat += coords[i] * strides[i];
                                            }
                                            // bounds check
                                            if flat >= k_data.len() || flat >= v_data.len() {
                                                log::warn!("Present tensor index out of bounds (layer={}, flat={}, k_len={}, v_len={})", layer, flat, k_data.len(), v_data.len());
                                                continue;
                                            }
                                            key_token.push(k_data[flat]);
                                            val_token.push(v_data[flat]);
                                        }
                                    }

                                    // Append assembled token to KV cache
                                    // Note: append_token expects slice length == num_heads * head_dim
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

                    // Advance sequence cursor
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
                        // Fallback: advance by total sequence length if cache is missing.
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

    /// Build the decode inputs for one sequence: the token slice to feed this
    /// step (only the uncached suffix when the KV cache is live), plus its id and
    /// lengths.
    ///
    /// Returns `None` when the caller should skip this sequence -- it has already
    /// finished, or there is nothing left to feed. Shared by `execute_step` and
    /// `execute_pipeline_step`.
    pub(super) fn decode_inputs_for_sequence(
        seq_arc: &Arc<Mutex<Sequence>>,
        use_kv_cache: bool,
    ) -> Option<(Vec<u32>, u64, usize, usize)> {
        let seq = seq_arc.lock().unwrap();
        if seq.is_finished() {
            return None;
        }

        let total_len = seq.get_len();
        let kv_cached_len = seq.kv_cached_len;
        let input_tokens = if use_kv_cache {
            let prompt_len = seq.prompt_token_ids.len();
            let start = kv_cached_len;
            if start < prompt_len {
                let mut tokens = seq.prompt_token_ids[start..].to_vec();
                tokens.extend_from_slice(&seq.output_token_ids);
                tokens
            } else {
                let start_out = start.saturating_sub(prompt_len);
                seq.output_token_ids[start_out..].to_vec()
            }
        } else {
            let mut tokens = seq.prompt_token_ids.clone();
            tokens.extend(seq.output_token_ids.iter().copied());
            tokens
        };

        if input_tokens.is_empty() {
            return None;
        }
        Some((input_tokens, seq.sequence_id, total_len, kv_cached_len))
    }
}
