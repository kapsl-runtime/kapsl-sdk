//! One prefill step for several sequences in a single session run.

use crate::allocation_scope::DeviceAllocationClass;
use crate::engine::{KvLayout, LLMEngine, PrefillItem};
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

impl LLMEngine {
    pub(super) fn try_execute_batched_prefill_step(
        &mut self,
        groups: &[Arc<Mutex<SequenceGroup>>],
        model_input_names: &HashSet<String>,
        model_input_types: &HashMap<String, TensorElementType>,
    ) -> Result<bool, EngineError> {
        if !self.use_kv_cache {
            return Ok(false);
        }
        // Only the SeqFirst fast path is implemented here.
        if self.kv_layout != KvLayout::SeqFirst {
            return Ok(false);
        }

        let mut items = std::mem::take(&mut self.prefill_items_pool);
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
                let (input_tokens, seq_id, total_len, kv_cached_len) = {
                    let seq = seq_arc.lock().unwrap();
                    if seq.is_finished() {
                        continue;
                    }
                    let total_len = seq.get_len();
                    let kv_cached_len = seq.kv_cached_len;
                    let input_tokens = Self::compute_input_tokens(&seq, true);
                    (input_tokens, seq.sequence_id, total_len, kv_cached_len)
                };
                // Only batch fresh prefill: full prompt, no prior KV
                if input_tokens.len() <= 1 || kv_cached_len != 0 {
                    items.clear();
                    self.prefill_items_pool = items;
                    return Ok(false);
                }
                items.push(PrefillItem {
                    group_arc: group_arc.clone(),
                    seq_arc,
                    seq_id,
                    input_len: input_tokens.len(),
                    total_len,
                    input_tokens,
                });
            }
        }

        if items.len() < 2 {
            items.clear();
            self.prefill_items_pool = items;
            return Ok(false);
        }

        // All must share the same prompt length for a rectangular batch.
        let input_len = items[0].input_len;
        if items.iter().any(|item| item.input_len != input_len) {
            items.clear();
            self.prefill_items_pool = items;
            return Ok(false);
        }

        let batch_size = items.len();
        log::debug!("batched prefill: {batch_size} sequences x {input_len} tokens");

        // --- Build input tensors ---
        let input_ids_flat: Vec<i64> = items
            .iter()
            .flat_map(|item| item.input_tokens.iter().map(|&t| t as i64))
            .collect();
        let input_ids_i64 =
            Array2::from_shape_vec((batch_size, input_len), input_ids_flat).unwrap();
        // CoreML rejects zero-element KV tensors, so we feed a dummy past KV of length 1 (zeros).
        // The attention mask must cover past + present positions: prepend a 0 to mask out the dummy.
        let mask_len = 1 + input_len;
        let mask_data: Vec<i64> = (0..batch_size)
            .flat_map(|_| std::iter::once(0i64).chain(std::iter::repeat_n(1i64, input_len)))
            .collect();
        let mask_i64 = Array2::from_shape_vec((batch_size, mask_len), mask_data).unwrap();
        let pos_ids_flat: Vec<i64> = (0..batch_size).flat_map(|_| 0..input_len as i64).collect();
        let pos_ids_i64 = Array2::from_shape_vec((batch_size, input_len), pos_ids_flat).unwrap();

        if !model_input_names.contains("input_ids") {
            return Err(EngineError::backend(
                "Model input 'input_ids' not found".to_string(),
            ));
        }

        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(3 + self.num_layers * 2);

        let input_ids_type = model_input_types
            .get("input_ids")
            .copied()
            .unwrap_or(TensorElementType::Int64);
        let input_ids_value: DynValue = match input_ids_type {
            TensorElementType::Int64 => Value::from_array(input_ids_i64)
                .map_err(|e| EngineError::backend(e.to_string()))?
                .into_dyn(),
            TensorElementType::Int32 => {
                let arr = Array2::from_shape_vec(
                    (batch_size, input_len),
                    items
                        .iter()
                        .flat_map(|item| item.input_tokens.iter().map(|&t| t as i32))
                        .collect::<Vec<i32>>(),
                )
                .unwrap();
                Value::from_array(arr)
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
                    let data: Vec<i32> = (0..batch_size)
                        .flat_map(|_| {
                            std::iter::once(0i32).chain(std::iter::repeat_n(1i32, input_len))
                        })
                        .collect();
                    Value::from_array(Array2::from_shape_vec((batch_size, mask_len), data).unwrap())
                        .map_err(|e| EngineError::backend(e.to_string()))?
                        .into_dyn()
                }
                TensorElementType::Bool => {
                    let data: Vec<bool> = (0..batch_size)
                        .flat_map(|_| {
                            std::iter::once(false).chain(std::iter::repeat_n(true, input_len))
                        })
                        .collect();
                    Value::from_array(Array2::from_shape_vec((batch_size, mask_len), data).unwrap())
                        .map_err(|e| EngineError::backend(e.to_string()))?
                        .into_dyn()
                }
                TensorElementType::Float32 => {
                    let data: Vec<f32> = (0..batch_size)
                        .flat_map(|_| {
                            std::iter::once(0.0f32).chain(std::iter::repeat_n(1.0f32, input_len))
                        })
                        .collect();
                    Value::from_array(Array2::from_shape_vec((batch_size, mask_len), data).unwrap())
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
                    let pos_i32: Vec<i32> =
                        (0..batch_size).flat_map(|_| 0..input_len as i32).collect();
                    Value::from_array(
                        Array2::from_shape_vec((batch_size, input_len), pos_i32).unwrap(),
                    )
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

        // Past KV: all sequences are fresh (kv_cached_len == 0), so send empty tensors.
        // Shape [batch, num_heads, 0, head_dim] has zero elements — valid for any batch size.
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
            // Dummy past KV of length 1 (zeros) — CoreML rejects zero-element tensors.
            // The attention mask already masks out this dummy position (leading 0).
            let empty_shape = (batch_size, self.num_heads, 1usize, self.head_dim);
            let kv_num_elems = batch_size * self.num_heads * self.head_dim;
            if needs_key {
                let k_input: SessionInputValue<'_> = match key_type {
                    TensorElementType::Float16 => Value::from_array(
                        Array4::<f16>::from_shape_vec(empty_shape, vec![f16::ZERO; kv_num_elems])
                            .map_err(|e| EngineError::backend(e.to_string()))?,
                    )
                    .map_err(|e| EngineError::backend(e.to_string()))?
                    .into(),
                    TensorElementType::Float32 => Value::from_array(
                        Array4::<f32>::from_shape_vec(empty_shape, vec![0.0f32; kv_num_elems])
                            .map_err(|e| EngineError::backend(e.to_string()))?,
                    )
                    .map_err(|e| EngineError::backend(e.to_string()))?
                    .into(),
                    other => {
                        return Err(EngineError::backend(format!(
                            "Unsupported KV dtype for {}: {:?}",
                            key_name, other
                        )))
                    }
                };
                inputs.push((key_name.clone().into(), k_input));
            }
            if needs_val {
                let v_input: SessionInputValue<'_> = match val_type {
                    TensorElementType::Float16 => Value::from_array(
                        Array4::<f16>::from_shape_vec(empty_shape, vec![f16::ZERO; kv_num_elems])
                            .map_err(|e| EngineError::backend(e.to_string()))?,
                    )
                    .map_err(|e| EngineError::backend(e.to_string()))?
                    .into(),
                    TensorElementType::Float32 => Value::from_array(
                        Array4::<f32>::from_shape_vec(empty_shape, vec![0.0f32; kv_num_elems])
                            .map_err(|e| EngineError::backend(e.to_string()))?,
                    )
                    .map_err(|e| EngineError::backend(e.to_string()))?
                    .into(),
                    other => {
                        return Err(EngineError::backend(format!(
                            "Unsupported KV dtype for {}: {:?}",
                            val_name, other
                        )))
                    }
                };
                inputs.push((val_name.clone().into(), v_input));
            }
        }

        let allocation_request_ids = self.allocation_request_ids(groups)?;
        let _allocation_scope = self.enter_allocation_scope(
            self.device_kv_device_id,
            DeviceAllocationClass::TransientWorkspace,
            &allocation_request_ids,
        )?;
        let outputs = self
            .session
            .as_mut()
            .ok_or(EngineError::ModelNotLoaded)?
            .run(inputs)
            .map_err(|e| EngineError::backend(e.to_string()))?;

        // === Store present KV for each sequence ===
        // Expected present shape: [batch, num_heads, prompt_len, head_dim] (SeqFirst)
        for layer in 0..self.num_layers {
            let key_name = format!("present.{}.key", layer);
            let val_name = format!("present.{}.value", layer);
            let (Some(k_out), Some(v_out)) = (outputs.get(&key_name), outputs.get(&val_name))
            else {
                continue;
            };

            let (k_shape, k_data) = match k_out.try_extract_tensor::<f16>() {
                Ok((shape, data)) => (shape.to_vec(), data.to_vec()),
                Err(_) => {
                    let (shape, data_f32) =
                        k_out.try_extract_tensor::<f32>().map_err(|f32_err| {
                            EngineError::backend(format!(
                                "Failed to extract present key for prefill layer {}: {:?}",
                                layer, f32_err
                            ))
                        })?;
                    (
                        shape.to_vec(),
                        data_f32.iter().map(|v| f16::from_f32(*v)).collect(),
                    )
                }
            };
            let (_v_shape, v_data) = match v_out.try_extract_tensor::<f16>() {
                Ok((shape, data)) => (shape.to_vec(), data.to_vec()),
                Err(_) => {
                    let (shape, data_f32) =
                        v_out.try_extract_tensor::<f32>().map_err(|f32_err| {
                            EngineError::backend(format!(
                                "Failed to extract present value for prefill layer {}: {:?}",
                                layer, f32_err
                            ))
                        })?;
                    (
                        shape.to_vec(),
                        data_f32.iter().map(|v| f16::from_f32(*v)).collect(),
                    )
                }
            };

            if k_shape.len() < 4 {
                log::warn!(
                    "Batched prefill: unexpected present KV rank {} for layer {}",
                    k_shape.len(),
                    layer
                );
                continue;
            }
            let k_out_heads = k_shape[1] as usize;
            let k_out_seq = k_shape[2] as usize;
            let k_out_dim = k_shape[3] as usize;

            for (batch_idx, item) in items.iter().enumerate() {
                // k_out_seq = 1 + input_len (dummy past position 0 + actual tokens 1..input_len+1).
                // Skip position 0 (dummy) and store only the actual input_len positions at cache pos 0.
                let actual_seq = k_out_seq.saturating_sub(1); // = input_len
                let skip_elems = k_out_dim; // one dummy position per head to skip
                let packed_len = self.num_heads * actual_seq * k_out_dim;
                let mut packed_key = Vec::with_capacity(packed_len);
                let mut packed_val = Vec::with_capacity(packed_len);
                for h in 0..self.num_heads {
                    let head_start = (batch_idx * k_out_heads + h) * k_out_seq * k_out_dim;
                    let actual_start = head_start + skip_elems;
                    let actual_end = head_start + k_out_seq * k_out_dim;
                    if actual_end > k_data.len() || actual_end > v_data.len() {
                        log::warn!(
                            "Batched prefill: KV out-of-bounds layer {} batch {} head {}",
                            layer,
                            batch_idx,
                            h
                        );
                        continue;
                    }
                    if actual_seq == 0 {
                        continue;
                    }
                    packed_key.extend_from_slice(&k_data[actual_start..actual_end]);
                    packed_val.extend_from_slice(&v_data[actual_start..actual_end]);
                    self.kv_cache
                        .append_head_range_seq_first(
                            item.seq_id,
                            layer,
                            h,
                            0,
                            &k_data[actual_start..actual_end],
                            &v_data[actual_start..actual_end],
                        )
                        .map_err(|e| EngineError::resource_exhausted(e.to_string()))?;
                }
                if actual_seq > 0
                    && packed_key.len() == packed_len
                    && packed_val.len() == packed_len
                {
                    self.kv_cache.set_packed_layer(
                        item.seq_id,
                        layer,
                        actual_seq,
                        &packed_key,
                        &packed_val,
                    );
                } else {
                    self.kv_cache.clear_packed_layer(item.seq_id, layer);
                }
            }
        }

        // Advance KV cursors.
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

        // === Logits → sample next token ===
        let (logits_shape, logits_data) = {
            let logits = outputs
                .get("logits")
                .ok_or_else(|| EngineError::backend("Missing logits output".to_string()))?;
            match logits.try_extract_tensor::<f32>() {
                Ok((shape, data)) => (shape.to_vec(), data.to_vec()),
                Err(_) => {
                    let (shape, data_f16) =
                        logits.try_extract_tensor::<f16>().map_err(|f16_err| {
                            EngineError::backend(format!(
                                "Failed to extract logits as f32 or f16: {:?}",
                                f16_err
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
            .ok_or_else(|| EngineError::backend("Unable to infer vocab size".to_string()))?;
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
        if rows < batch_size {
            return Err(EngineError::backend(format!(
                "Unexpected logits rows={} < batch_size={}",
                rows, batch_size
            )));
        }
        let rows_per_batch = (rows / batch_size).max(1);

        for (batch_idx, item) in items.iter().enumerate() {
            // Take the last position's logits for each batch element.
            let row = batch_idx * rows_per_batch + (seq_len.min(rows_per_batch).saturating_sub(1));
            let start = row * vocab;
            let end = start + vocab;
            if end > logits_data.len() {
                return Err(EngineError::backend(format!(
                    "Logits slice out of bounds for batch {}",
                    batch_idx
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
            // Only clone into workspace when repetition penalty is active; otherwise
            // sample directly from logits_data to avoid a ~600 KB/vocab copy per step.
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
                seq.kv_cached_len = seq.kv_cached_len.saturating_add(item.input_len);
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

        items.clear();
        self.prefill_items_pool = items;
        Ok(true)
    }
}
