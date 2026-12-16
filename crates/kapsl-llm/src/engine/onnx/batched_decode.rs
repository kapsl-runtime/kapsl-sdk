//! One decode step for several sequences in a single session run.

use crate::allocation_scope::DeviceAllocationClass;
use crate::engine::{
    llm_decode_bucket_granularity, llm_decode_profile_enabled, round_up_to_granularity, BatchItem,
    KvLayout, LLMEngine,
};
use crate::sequence::{FinishReason, SequenceGroup, SequenceGroupOutput, SequenceStatus};
use half::f16;
use kapsl_engine_api::EngineError;
use ndarray::{Array2, Array4};
use ort::session::SessionInputValue;
use ort::tensor::TensorElementType;
use ort::value::{DynValue, Value};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

impl LLMEngine {
    pub(super) fn try_execute_batched_decode_step(
        &mut self,
        groups: &[Arc<Mutex<SequenceGroup>>],
        model_input_names: &HashSet<String>,
        model_input_types: &HashMap<String, TensorElementType>,
    ) -> Result<bool, EngineError> {
        if !self.use_kv_cache {
            return Ok(false);
        }

        let mut items = std::mem::take(&mut self.decode_items_pool);
        items.clear();

        for group_arc in groups {
            if Self::cancel_group_if_needed(group_arc) {
                continue;
            }
            let seqs: Vec<_> = {
                let group = group_arc.lock().unwrap();
                group.sequences.values().cloned().collect()
            };
            for seq_arc in seqs {
                let (input_tokens, seq_id, total_len) = {
                    let seq = seq_arc.lock().unwrap();
                    if seq.is_finished() {
                        continue;
                    }
                    (
                        Self::compute_input_tokens(&seq, self.use_kv_cache),
                        seq.sequence_id,
                        seq.get_len(),
                    )
                };
                if input_tokens.len() != 1 || total_len == 0 {
                    items.clear();
                    self.decode_items_pool = items;
                    return Ok(false);
                }
                items.push(BatchItem {
                    group_arc: group_arc.clone(),
                    seq_arc,
                    seq_id,
                    input_token: input_tokens[0],
                    total_len,
                });
            }
        }

        if items.is_empty() {
            items.clear();
            self.decode_items_pool = items;
            return Ok(false);
        }

        let actual_max_total_len = items.iter().map(|item| item.total_len).max().unwrap_or(0);
        if actual_max_total_len <= 1 {
            items.clear();
            self.decode_items_pool = items;
            return Ok(false);
        }

        let decode_bucket_granularity = llm_decode_bucket_granularity();
        let max_total_len =
            round_up_to_granularity(actual_max_total_len, decode_bucket_granularity)
                .max(actual_max_total_len);
        let max_past_len = max_total_len - 1;
        let batch_size = items.len();
        let profile_decode = llm_decode_profile_enabled();
        let step_started = profile_decode.then(Instant::now);
        let input_prep_started = profile_decode.then(Instant::now);
        let input_tokens_i64 = items
            .iter()
            .map(|item| item.input_token as i64)
            .collect::<Vec<i64>>();
        let attention_mask_i64 = items
            .iter()
            .flat_map(|item| {
                let pad_len = max_total_len.saturating_sub(item.total_len);
                std::iter::repeat_n(0i64, pad_len).chain(std::iter::repeat_n(1i64, item.total_len))
            })
            .collect::<Vec<i64>>();
        let position_ids_i64 = items
            .iter()
            .map(|item| item.total_len.saturating_sub(1) as i64)
            .collect::<Vec<i64>>();

        let input_ids_i64 =
            Array2::from_shape_vec((batch_size, 1), input_tokens_i64.clone()).unwrap();
        let mask_i64 =
            Array2::from_shape_vec((batch_size, max_total_len), attention_mask_i64.clone())
                .unwrap();
        let pos_ids_i64 =
            Array2::from_shape_vec((batch_size, 1), position_ids_i64.clone()).unwrap();

        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(3 + (self.num_layers * 2));

        let input_ids_type = model_input_types
            .get("input_ids")
            .copied()
            .unwrap_or(TensorElementType::Int64);
        let input_ids_value: DynValue = match input_ids_type {
            TensorElementType::Int64 => Value::from_array(input_ids_i64)
                .map_err(|e| EngineError::backend(e.to_string()))?
                .into_dyn(),
            TensorElementType::Int32 => {
                let input_ids_i32 = Array2::from_shape_vec(
                    (batch_size, 1),
                    input_tokens_i64
                        .iter()
                        .map(|token| *token as i32)
                        .collect::<Vec<i32>>(),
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

        if model_input_names.contains("attention_mask") {
            let mask_type = model_input_types
                .get("attention_mask")
                .copied()
                .unwrap_or(TensorElementType::Int64);
            let mask_value: DynValue = match mask_type {
                TensorElementType::Int64 => Value::from_array(mask_i64)
                    .map_err(|e| EngineError::backend(e.to_string()))?
                    .into_dyn(),
                TensorElementType::Int32 => {
                    let mask_i32 = Array2::from_shape_vec(
                        (batch_size, max_total_len),
                        attention_mask_i64
                            .iter()
                            .map(|value| *value as i32)
                            .collect::<Vec<i32>>(),
                    )
                    .unwrap();
                    Value::from_array(mask_i32)
                        .map_err(|e| EngineError::backend(e.to_string()))?
                        .into_dyn()
                }
                TensorElementType::Bool => {
                    let mask_bool = Array2::from_shape_vec(
                        (batch_size, max_total_len),
                        attention_mask_i64
                            .iter()
                            .map(|value| *value != 0)
                            .collect::<Vec<bool>>(),
                    )
                    .unwrap();
                    Value::from_array(mask_bool)
                        .map_err(|e| EngineError::backend(e.to_string()))?
                        .into_dyn()
                }
                TensorElementType::Float32 => {
                    let mask_f32 = Array2::from_shape_vec(
                        (batch_size, max_total_len),
                        attention_mask_i64
                            .iter()
                            .map(|value| *value as f32)
                            .collect::<Vec<f32>>(),
                    )
                    .unwrap();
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

        if model_input_names.contains("position_ids") {
            let pos_type = model_input_types
                .get("position_ids")
                .copied()
                .unwrap_or(TensorElementType::Int64);
            let pos_value: DynValue = match pos_type {
                TensorElementType::Int64 => Value::from_array(pos_ids_i64)
                    .map_err(|e| EngineError::backend(e.to_string()))?
                    .into_dyn(),
                TensorElementType::Int32 => {
                    let pos_i32 = Array2::from_shape_vec(
                        (batch_size, 1),
                        position_ids_i64
                            .iter()
                            .map(|pos| *pos as i32)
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

        let input_prep_ms = input_prep_started
            .map(|started| started.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let kv_pack_started = profile_decode.then(Instant::now);

        for layer in 0..self.num_layers {
            let key_name = format!("past_key_values.{}.key", layer);
            let val_name = format!("past_key_values.{}.value", layer);
            let needs_key = model_input_names.contains(&key_name);
            let needs_val = model_input_names.contains(&val_name);
            if !needs_key && !needs_val {
                continue;
            }

            let key_type = model_input_types
                .get(&key_name)
                .copied()
                .unwrap_or(TensorElementType::Float16);
            let val_type = model_input_types
                .get(&val_name)
                .copied()
                .unwrap_or(TensorElementType::Float16);

            let seq_first_size = batch_size * self.num_heads * max_past_len * self.head_dim;
            // Reuse workspace buffers to avoid per-layer heap allocation.
            self.kv_workspace_key.clear();
            self.kv_workspace_key.resize(seq_first_size, f16::ZERO);
            self.kv_workspace_val.clear();
            self.kv_workspace_val.resize(seq_first_size, f16::ZERO);
            let key_seq_first = &mut self.kv_workspace_key;
            let val_seq_first = &mut self.kv_workspace_val;

            for (batch_idx, item) in items.iter().enumerate() {
                let past_len = item.total_len.saturating_sub(1);
                let pad_len = max_past_len.saturating_sub(past_len);

                if let Some(packed) = self.kv_cache.get_packed_layer(item.seq_id, layer) {
                    if packed.length < past_len {
                        return Ok(false);
                    }
                    let packed_head_stride = packed.length * self.head_dim;
                    let copy_len = past_len * self.head_dim;
                    for h in 0..self.num_heads {
                        let src_start = h * packed_head_stride;
                        let dst_start = ((batch_idx * self.num_heads + h) * max_past_len + pad_len)
                            * self.head_dim;
                        key_seq_first[dst_start..dst_start + copy_len]
                            .copy_from_slice(&packed.key[src_start..src_start + copy_len]);
                        val_seq_first[dst_start..dst_start + copy_len]
                            .copy_from_slice(&packed.value[src_start..src_start + copy_len]);
                    }
                    continue;
                }

                let view = match self.kv_cache.get_layer_view(item.seq_id, layer) {
                    Some(view) => view,
                    None => return Ok(false),
                };
                if view.length < past_len {
                    return Ok(false);
                }

                let stride = self.num_heads * self.head_dim;
                if stride == 0
                    || !view.key.len().is_multiple_of(stride)
                    || !view.value.len().is_multiple_of(stride)
                {
                    return Ok(false);
                }
                let max_seq_len = view.key.len() / stride;
                if past_len > max_seq_len {
                    return Ok(false);
                }

                let copy_len = past_len * self.head_dim;
                for h in 0..self.num_heads {
                    let src_start = h * max_seq_len * self.head_dim;
                    let dst_start =
                        ((batch_idx * self.num_heads + h) * max_past_len + pad_len) * self.head_dim;
                    key_seq_first[dst_start..dst_start + copy_len]
                        .copy_from_slice(&view.key[src_start..src_start + copy_len]);
                    val_seq_first[dst_start..dst_start + copy_len]
                        .copy_from_slice(&view.value[src_start..src_start + copy_len]);
                }
            }

            let reorder_to_head_dim_first = |src: &[f16]| -> Vec<f16> {
                let mut dst = vec![f16::ZERO; src.len()];
                for b in 0..batch_size {
                    for h in 0..self.num_heads {
                        for pos in 0..max_past_len {
                            for d in 0..self.head_dim {
                                let src_idx = (((b * self.num_heads + h) * max_past_len + pos)
                                    * self.head_dim)
                                    + d;
                                let dst_idx = (((b * self.num_heads + h) * self.head_dim + d)
                                    * max_past_len)
                                    + pos;
                                dst[dst_idx] = src[src_idx];
                            }
                        }
                    }
                }
                dst
            };

            let (key_data, val_data, shape): (Vec<f16>, Vec<f16>, (usize, usize, usize, usize)) =
                match self.kv_layout {
                    // Clone from workspace — workspace retains capacity for next layer.
                    KvLayout::SeqFirst => (
                        key_seq_first.clone(),
                        val_seq_first.clone(),
                        (batch_size, self.num_heads, max_past_len, self.head_dim),
                    ),
                    KvLayout::HeadDimFirst => (
                        reorder_to_head_dim_first(key_seq_first),
                        reorder_to_head_dim_first(val_seq_first),
                        (batch_size, self.num_heads, self.head_dim, max_past_len),
                    ),
                };

            if needs_key {
                // key_data is moved into Array4 — no extra clone.
                let key_input: SessionInputValue<'_> = match key_type {
                    TensorElementType::Float16 => {
                        Value::from_array(Array4::from_shape_vec(shape, key_data).map_err(|e| {
                            EngineError::backend(format!("KV key shape error: {e}"))
                        })?)
                        .map_err(|e| EngineError::backend(e.to_string()))?
                        .into()
                    }
                    TensorElementType::Float32 => {
                        let key_f32: Vec<f32> = key_data.iter().map(|v| v.to_f32()).collect();
                        Value::from_array(Array4::from_shape_vec(shape, key_f32).map_err(|e| {
                            EngineError::backend(format!("KV key shape error: {e}"))
                        })?)
                        .map_err(|e| EngineError::backend(e.to_string()))?
                        .into()
                    }
                    other => {
                        return Err(EngineError::backend(format!(
                            "Unsupported KV key dtype for {}: {:?}",
                            key_name, other
                        )))
                    }
                };
                inputs.push((key_name.clone().into(), key_input));
            }
            if needs_val {
                // val_data is moved into Array4 — no extra clone.
                let val_input: SessionInputValue<'_> = match val_type {
                    TensorElementType::Float16 => {
                        Value::from_array(Array4::from_shape_vec(shape, val_data).map_err(|e| {
                            EngineError::backend(format!("KV value shape error: {e}"))
                        })?)
                        .map_err(|e| EngineError::backend(e.to_string()))?
                        .into()
                    }
                    TensorElementType::Float32 => {
                        let val_f32: Vec<f32> = val_data.iter().map(|v| v.to_f32()).collect();
                        Value::from_array(Array4::from_shape_vec(shape, val_f32).map_err(|e| {
                            EngineError::backend(format!("KV value shape error: {e}"))
                        })?)
                        .map_err(|e| EngineError::backend(e.to_string()))?
                        .into()
                    }
                    other => {
                        return Err(EngineError::backend(format!(
                            "Unsupported KV value dtype for {}: {:?}",
                            val_name, other
                        )))
                    }
                };
                inputs.push((val_name.clone().into(), val_input));
            }
        }

        let kv_pack_ms = kv_pack_started
            .map(|started| started.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let ort_started = profile_decode.then(Instant::now);
        let allocation_request_ids = self.allocation_request_ids(groups)?;
        let _allocation_scope = self.enter_allocation_scope(
            self.device_kv_device_id,
            DeviceAllocationClass::TransientWorkspace,
            &allocation_request_ids,
        )?;
        let outputs = if let Some(decode_session) = self.decode_session.as_mut() {
            decode_session
                .run(inputs)
                .map_err(|e| EngineError::backend(e.to_string()))?
        } else {
            self.session
                .as_mut()
                .ok_or(EngineError::ModelNotLoaded)?
                .run(inputs)
                .map_err(|e| EngineError::backend(e.to_string()))?
        };
        let ort_run_ms = ort_started
            .map(|started| started.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let kv_writeback_started = profile_decode.then(Instant::now);
        let mut first_present_shape: Option<Vec<usize>> = None;

        for layer in 0..self.num_layers {
            let key_name = format!("present.{}.key", layer);
            let val_name = format!("present.{}.value", layer);
            let (Some(k_out), Some(v_out)) = (outputs.get(&key_name), outputs.get(&val_name))
            else {
                continue;
            };

            let (k_shape, k_data) = match k_out.try_extract_tensor::<f16>() {
                Ok((shape, data)) => (shape.to_vec(), data.to_vec()),
                Err(f16_err) => {
                    let (shape, data_f32) =
                        k_out.try_extract_tensor::<f32>().map_err(|f32_err| {
                            EngineError::backend(format!(
                                "Failed to extract present key tensor as f16 ({:?}) or f32 ({:?})",
                                f16_err, f32_err
                            ))
                        })?;
                    (
                        shape.to_vec(),
                        data_f32.iter().map(|v| f16::from_f32(*v)).collect(),
                    )
                }
            };
            let (v_shape, v_data) = match v_out.try_extract_tensor::<f16>() {
                Ok((shape, data)) => (shape.to_vec(), data.to_vec()),
                Err(f16_err) => {
                    let (shape, data_f32) =
                        v_out.try_extract_tensor::<f32>().map_err(|f32_err| {
                            EngineError::backend(format!(
                                "Failed to extract present value tensor as f16 ({:?}) or f32 ({:?})",
                                f16_err, f32_err
                            ))
                        })?;
                    (
                        shape.to_vec(),
                        data_f32.iter().map(|v| f16::from_f32(*v)).collect(),
                    )
                }
            };

            if first_present_shape.is_none() {
                first_present_shape = Some(k_shape.iter().map(|&dim| dim as usize).collect());
            }
            if k_shape.len() < 4 || v_shape.len() < 4 {
                return Err(EngineError::backend(format!(
                    "Unsupported present KV rank for layer {}: key={:?} value={:?}",
                    layer, k_shape, v_shape
                )));
            }

            let (k_batch, k_heads, k_seq, k_head_dim) = match self.kv_layout {
                KvLayout::SeqFirst => (
                    k_shape[0].max(1) as usize,
                    k_shape[1].max(1) as usize,
                    k_shape[2].max(1) as usize,
                    k_shape[3].max(1) as usize,
                ),
                KvLayout::HeadDimFirst => (
                    k_shape[0].max(1) as usize,
                    k_shape[1].max(1) as usize,
                    k_shape[3].max(1) as usize,
                    k_shape[2].max(1) as usize,
                ),
            };
            if k_batch < batch_size || k_heads < self.num_heads || k_head_dim < self.head_dim {
                return Err(EngineError::backend(format!(
                    "Present KV shape too small for batch decode on layer {}: {:?}",
                    layer, k_shape
                )));
            }

            for (batch_idx, item) in items.iter().enumerate() {
                let past_len = item.total_len.saturating_sub(1);
                let pad_len = max_past_len.saturating_sub(past_len);
                let abs_pos = past_len;
                let output_pos = if k_seq == max_total_len {
                    let pos = pad_len + past_len;
                    if pos >= k_seq {
                        return Err(EngineError::backend(format!(
                            "Present KV sequence dim too small on layer {}: output_pos={} seq_dim={}",
                            layer, pos, k_seq
                        )));
                    }
                    pos
                } else if k_seq == 1 {
                    0
                } else {
                    return Err(EngineError::backend(format!(
                        "Unsupported batched decode present seq dim on layer {}: seq_dim={} expected {} (full history) or 1 (delta-only)",
                        layer, k_seq, max_total_len
                    )));
                };

                let mut key_token = vec![f16::ZERO; self.num_heads * self.head_dim];
                let mut val_token = vec![f16::ZERO; self.num_heads * self.head_dim];
                for h in 0..self.num_heads {
                    for d in 0..self.head_dim {
                        let key_idx = match self.kv_layout {
                            KvLayout::SeqFirst => {
                                (((batch_idx * k_heads + h) * k_seq + output_pos) * k_head_dim) + d
                            }
                            KvLayout::HeadDimFirst => {
                                (((batch_idx * k_heads + h) * k_head_dim + d) * k_seq) + output_pos
                            }
                        };
                        let val_idx = key_idx;
                        if key_idx >= k_data.len() || val_idx >= v_data.len() {
                            return Err(EngineError::backend(format!(
                                "Present KV index out of bounds on layer {} (key_idx={}, val_idx={})",
                                layer, key_idx, val_idx
                            )));
                        }
                        key_token[h * self.head_dim + d] = k_data[key_idx];
                        val_token[h * self.head_dim + d] = v_data[val_idx];
                    }
                }

                self.kv_cache
                    .append_token(item.seq_id, layer, abs_pos, &key_token, &val_token, None)
                    .map_err(|e| EngineError::resource_exhausted(e.to_string()))?;
                let can_store_packed = k_seq == max_total_len
                    && batch_size == 1
                    && self.kv_layout == KvLayout::SeqFirst
                    && item.total_len == max_total_len;
                if can_store_packed {
                    self.kv_cache
                        .set_packed_layer(item.seq_id, layer, k_seq, &k_data, &v_data);
                } else {
                    self.kv_cache.clear_packed_layer(item.seq_id, layer);
                }
            }
        }

        for item in &items {
            if let Some(current_len) = self.kv_cache.sequence_length(item.seq_id) {
                if item.total_len > current_len {
                    self.kv_cache
                        .advance_sequence_by(item.seq_id, item.total_len - current_len);
                }
            } else {
                self.kv_cache
                    .advance_sequence_by(item.seq_id, item.total_len);
            }
        }

        let kv_writeback_ms = kv_writeback_started
            .map(|started| started.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let sampling_started = profile_decode.then(Instant::now);
        let (logits_shape, logits_data) = {
            let logits = outputs
                .get("logits")
                .ok_or_else(|| EngineError::backend("Missing logits output".to_string()))?;
            match logits.try_extract_tensor::<f32>() {
                Ok((shape, data)) => (shape.to_vec(), data.to_vec()),
                Err(f32_err) => {
                    let (shape, data_f16) =
                        logits.try_extract_tensor::<f16>().map_err(|f16_err| {
                            EngineError::backend(format!(
                                "Failed to extract logits as f32 ({:?}) or f16 ({:?})",
                                f32_err, f16_err
                            ))
                        })?;
                    (
                        shape.to_vec(),
                        data_f16.iter().map(|v| v.to_f32()).collect(),
                    )
                }
            }
        };
        drop(outputs);

        let vocab = logits_shape
            .last()
            .copied()
            .filter(|v| *v > 0)
            .map(|v| v as usize)
            .or(self.vocab_size)
            .ok_or_else(|| EngineError::backend("Unable to infer logits vocab size".to_string()))?;
        if vocab == 0 || logits_data.len() < vocab {
            return Err(EngineError::backend(
                "Invalid logits output length".to_string(),
            ));
        }

        let seq_len = if logits_shape.len() >= 2 {
            logits_shape
                .get(logits_shape.len() - 2)
                .copied()
                .filter(|v| *v > 0)
                .map(|v| v as usize)
                .unwrap_or(1)
        } else {
            1
        };
        let rows = logits_data.len() / vocab;
        if rows == 0 || rows < batch_size {
            return Err(EngineError::backend(format!(
                "Unexpected logits row count: rows={} batch_size={}",
                rows, batch_size
            )));
        }
        let rows_per_batch = (rows / batch_size).max(1);

        for (batch_idx, item) in items.iter().enumerate() {
            let row = batch_idx * rows_per_batch + (seq_len.min(rows_per_batch).saturating_sub(1));
            let start = row * vocab;
            let end = start + vocab;
            if end > logits_data.len() {
                return Err(EngineError::backend(format!(
                    "Logits slice out of bounds for batch {} (start={}, end={}, len={})",
                    batch_idx,
                    start,
                    end,
                    logits_data.len()
                )));
            }

            let (request_id, response_tx, sampling_params) = {
                let group = item.group_arc.lock().unwrap();
                (
                    group.request_id.clone(),
                    group.response_tx.clone(),
                    group.sampling_params.clone(),
                )
            };

            let (token_ids_for_penalty, generated_this_turn, mut rng_state) = {
                let seq = item.seq_arc.lock().unwrap();
                let token_ids = (sampling_params.repetition_penalty > 1.0).then(|| {
                    seq.prompt_token_ids
                        .iter()
                        .chain(seq.output_token_ids.iter())
                        .copied()
                        .collect::<Vec<u32>>()
                });
                (token_ids, seq.generated_this_turn, seq.rng_state)
            };
            let next = if let Some(token_ids) = token_ids_for_penalty {
                let penalty = sampling_params.repetition_penalty;
                self.logits_workspace.clear();
                self.logits_workspace
                    .extend_from_slice(&logits_data[start..end]);
                for token_id in token_ids {
                    let idx = token_id as usize;
                    if idx < self.logits_workspace.len() {
                        let val = self.logits_workspace[idx];
                        self.logits_workspace[idx] = if val > 0.0 {
                            val / penalty
                        } else {
                            val * penalty
                        };
                    }
                }
                Self::sample_next_token(
                    &self.logits_workspace,
                    &sampling_params,
                    generated_this_turn,
                    &mut rng_state,
                )
            } else {
                Self::sample_next_token(
                    &logits_data[start..end],
                    &sampling_params,
                    generated_this_turn,
                    &mut rng_state,
                )
            };
            let mut finish_reason = None;
            let (old_len, old_status, new_len, new_status, outcome, text) = {
                let mut seq = item.seq_arc.lock().unwrap();
                let old_len = seq.get_len();
                let old_status = seq.status;
                seq.kv_cached_len = seq.kv_cached_len.saturating_add(1);
                seq.rng_state = rng_state;
                seq.append_token_id(next, 0.0);
                if sampling_params.stop_token_ids.contains(&next)
                    && seq.generated_this_turn >= sampling_params.min_tokens
                {
                    seq.status = SequenceStatus::Finished(FinishReason::Stop);
                    finish_reason = Some(FinishReason::Stop);
                } else if seq.generated_this_turn >= sampling_params.max_tokens {
                    seq.status = SequenceStatus::Finished(FinishReason::Length);
                    finish_reason = Some(FinishReason::Length);
                }
                let text =
                    Self::decode_next_token(self.tokenizer.as_ref().unwrap(), &mut seq, next);
                (
                    old_len,
                    old_status,
                    seq.get_len(),
                    seq.status,
                    seq.generation_outcome(),
                    text,
                )
            };

            if old_len != new_len || old_status != new_status {
                let mut group = item.group_arc.lock().unwrap();
                if old_len != new_len {
                    group.update_seq_len(item.seq_id, new_len);
                }
                if old_status != new_status {
                    group.update_seq_status(old_status, new_status);
                }
                if let Some(outcome) = outcome {
                    group.report_generation(outcome);
                }
            }

            let _ = response_tx.try_send(SequenceGroupOutput {
                request_id,
                text,
                finish_reason,
            });
        }

        let sampling_ms = sampling_started
            .map(|started| started.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let total_ms = step_started
            .map(|started| started.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        if profile_decode {
            eprintln!(
                "[decode-profile] batch_size={} actual_max_total_len={} padded_max_total_len={} bucket_granularity={} input_prep_ms={:.3} kv_pack_ms={:.3} ort_run_ms={:.3} kv_writeback_ms={:.3} sampling_ms={:.3} total_ms={:.3} present0={:?} logits_shape={:?}",
                batch_size,
                actual_max_total_len,
                max_total_len,
                decode_bucket_granularity,
                input_prep_ms,
                kv_pack_ms,
                ort_run_ms,
                kv_writeback_ms,
                sampling_ms,
                total_ms,
                first_present_shape,
                logits_shape,
            );
        }

        items.clear();
        self.decode_items_pool = items;
        Ok(true)
    }
}
