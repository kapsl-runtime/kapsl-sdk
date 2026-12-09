//! Running one request on a session, and reducing logits to the top-k
//! packet a caller asked for.

use crate::memory_measure::{creation_tracker, process_resident_bytes};
use crate::onnx::{
    copy_primitive_slice_as_ne_bytes, ensure_unique_additional_input_names,
    find_additional_input_by_name, get_shape_usize, tensor_packet_to_session_input, ModelMetadata,
    PooledSession,
};
use half::f16;
use kapsl_engine_api::{BinaryTensorPacket, EngineError, InferenceRequest, TensorDtype};
use ndarray::ArrayD;
use ort::session::run_options::{OutputSelector, RunOptions};
use ort::session::{Session, SessionInputValue};
use ort::value::Value;
use std::borrow::Cow;

fn run_inference_with_session(
    session: &mut Session,
    request: &InferenceRequest,
    metadata: &ModelMetadata,
    shape_usize: Vec<usize>,
    main_input_tensor: SessionInputValue<'_>,
) -> Result<BinaryTensorPacket, EngineError> {
    // We assume the first input maps to the provided input packet
    if metadata.input_names.is_empty() {
        return Err(EngineError::InferenceError {
            reason: "Model has no inputs defined".to_string(),
            source: None,
        });
    }
    if metadata.output_names.is_empty() {
        return Err(EngineError::InferenceError {
            reason: "Model has no outputs defined".to_string(),
            source: None,
        });
    }
    let run_options = if metadata.output_names.len() > 1 {
        let primary_output_name = &metadata.output_names[0];
        Some(
            RunOptions::new()
                .map_err(|e| EngineError::InferenceError {
                    reason: "Failed to create ONNX run options".to_string(),
                    source: Some(Box::new(e)),
                })?
                .with_outputs(OutputSelector::no_default().with(primary_output_name.as_str())),
        )
    } else {
        None
    };

    let outputs = if metadata.input_names.len() == 1 && request.additional_inputs.is_empty() {
        if let Some(run_options) = run_options.as_ref() {
            session
                .run_with_options([main_input_tensor], run_options)
                .map_err(|e| {
                    log::error!("ONNX Runtime inference error: {:?}", e);
                    EngineError::InferenceError {
                        reason: format!("Inference failed: {}", e),
                        source: Some(Box::new(e)),
                    }
                })?
        } else {
            session.run([main_input_tensor]).map_err(|e| {
                log::error!("ONNX Runtime inference error: {:?}", e);
                EngineError::InferenceError {
                    reason: format!("Inference failed: {}", e),
                    source: Some(Box::new(e)),
                }
            })?
        }
    } else {
        // Prepare named input map only when required by multi-input models.
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue)> =
            Vec::with_capacity(metadata.input_names.len());
        inputs.push((
            Cow::Borrowed(metadata.input_names[0].as_str()),
            main_input_tensor,
        ));
        ensure_unique_additional_input_names(&request.additional_inputs)?;

        // Get batch size from main input (assume dim 0 is batch)
        let batch_size = if !shape_usize.is_empty() {
            shape_usize[0]
        } else {
            1
        };
        let seq_len = if shape_usize.len() > 1 {
            shape_usize[1]
        } else {
            1
        };

        // Fill other inputs
        // Workaround: ORT Value::from_array rejects 0-dimension (e.g. past_seq_len=0).
        // Try to use ndarray which might handle it better, or maybe it was just a vector check.
        // We set workaround length to 0 (correct behavior).
        let workaround_past_len = 0;

        for (i, name) in metadata.input_names.iter().enumerate().skip(1) {
            let shape_def = &metadata.input_shapes[i];
            if let Some(named_input) =
                find_additional_input_by_name(&request.additional_inputs, name)
            {
                let (_, value) = tensor_packet_to_session_input(named_input)?;
                inputs.push((Cow::Borrowed(name.as_str()), value));
                continue;
            }

            if name.contains("attention_mask") {
                // Attention mask: [batch, total_seq_len] -> 1s for active, 0 for past workaround
                // Total len = seq_len + workaround_past_len
                let total_len = seq_len + workaround_past_len;
                // Attention mask: [batch, total_seq_len] -> 1s for active
                let mask_shape = vec![batch_size as i64, total_len as i64];

                let mut mask_data = Vec::with_capacity(batch_size * total_len);
                for _ in 0..batch_size {
                    // Mask out the dummy past
                    mask_data.extend(std::iter::repeat_n(0i64, workaround_past_len));
                    // Active sequence
                    mask_data.extend(std::iter::repeat_n(1i64, seq_len));
                }

                log::debug!(
                    "Creating attention_mask tensor for {} with shape {:?}",
                    name,
                    mask_shape
                );

                let mask_tensor = Value::from_array((get_shape_usize(&mask_shape), mask_data))
                    .map_err(|e| EngineError::InferenceError {
                        reason: format!("Failed to create attention_mask tensor for {}", name),
                        source: Some(Box::new(e)),
                    })?;
                inputs.push((Cow::Borrowed(name.as_str()), mask_tensor.into()));
            } else if name.contains("position_ids") {
                let pos_shape = vec![batch_size as i64, seq_len as i64];
                let mut pos_data = Vec::with_capacity(batch_size * seq_len);
                // Position IDs should likely start after past? Or 0?
                // If we have dummy past at 0..1, then real tokens start at 0?
                // Actually if past is masked, it's effectively like it doesn't exist.
                // So we keep pos ids 0-based.
                for _ in 0..batch_size {
                    for s in 0..seq_len {
                        pos_data.push(s as i64);
                    }
                }
                let pos_tensor = Value::from_array((get_shape_usize(&pos_shape), pos_data))
                    .map_err(|e| EngineError::InferenceError {
                        reason: format!("Failed to create position_ids tensor for {}", name),
                        source: Some(Box::new(e)),
                    })?;
                inputs.push((Cow::Borrowed(name.as_str()), pos_tensor.into()));
            } else if name.starts_with("past_key_values") {
                let mut new_shape = Vec::new();
                new_shape.push(batch_size); // dim 0

                if shape_def.len() == 4 {
                    let dim1 = if shape_def[1] > 0 {
                        shape_def[1] as usize
                    } else {
                        1
                    };
                    new_shape.push(dim1);

                    new_shape.push(workaround_past_len); // dim 2: 0

                    let dim3 = if shape_def[3] > 0 {
                        shape_def[3] as usize
                    } else {
                        64
                    };
                    new_shape.push(dim3);

                    log::debug!("Creating KV tensor for {} with shape {:?}", name, new_shape);

                    let count: usize = new_shape.iter().product();
                    let empty_data: Vec<f16> = vec![f16::ZERO; count];

                    // Use ndarray to construct possibly 0-dim tensor
                    let kv_array = ArrayD::from_shape_vec(new_shape, empty_data).map_err(|e| {
                        EngineError::InferenceError {
                            reason: format!("Failed to create ndarray for {}: {:?}", name, e),
                            source: Some(Box::new(e)),
                        }
                    })?;

                    let kv_tensor =
                        Value::from_array(kv_array).map_err(|e| EngineError::InferenceError {
                            reason: format!(
                                "Failed to create empty KV tensor for {}: {:?}",
                                name, e
                            ),
                            source: Some(Box::new(e)),
                        })?;
                    inputs.push((Cow::Borrowed(name.as_str()), kv_tensor.into()));
                } else {
                    log::warn!(
                        "Skipping input {} due to unknown shape pattern {:?}",
                        name,
                        shape_def
                    );
                }
            } else {
                log::warn!(
                    "Skipping input {} as it is not recognized as auto-fillable",
                    name
                );
            }
        }

        if let Some(run_options) = run_options.as_ref() {
            session.run_with_options(inputs, run_options).map_err(|e| {
                log::error!("ONNX Runtime inference error: {:?}", e);
                EngineError::InferenceError {
                    reason: format!("Inference failed: {}", e),
                    source: Some(Box::new(e)),
                }
            })?
        } else {
            session.run(inputs).map_err(|e| {
                log::error!("ONNX Runtime inference error: {:?}", e);
                EngineError::InferenceError {
                    reason: format!("Inference failed: {}", e),
                    source: Some(Box::new(e)),
                }
            })?
        }
    };

    // For LLMs, we often get multiple outputs (logits + KV cache).
    // We currently only ignore the KV cache return values and just use the first output (logits).
    if outputs.len() > 1 {
        log::debug!(
            "Backend received {} outputs, using only the first one (logits)",
            outputs.len()
        );
    }

    let logits_top_k = request
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.top_k)
        .and_then(|top_k| usize::try_from(top_k).ok())
        .filter(|top_k| *top_k > 0);

    // Handle output - try f32 first, otherwise return an error.
    let output_value = &outputs[0];
    let output_packet = if let Ok((shape_ref, data)) = output_value.try_extract_tensor::<f32>() {
        if let Some(top_k) = logits_top_k {
            return top_k_last_logits_packet(shape_ref, data.iter().copied(), top_k);
        }
        BinaryTensorPacket {
            shape: shape_ref.to_vec(),
            dtype: TensorDtype::Float32,
            data: copy_primitive_slice_as_ne_bytes(data),
        }
    } else if let Ok((shape_ref, data)) = output_value.try_extract_tensor::<f64>() {
        if let Some(top_k) = logits_top_k {
            return top_k_last_logits_packet(shape_ref, data.iter().map(|&x| x as f32), top_k);
        }
        BinaryTensorPacket {
            shape: shape_ref.to_vec(),
            dtype: TensorDtype::Float64,
            data: copy_primitive_slice_as_ne_bytes(data),
        }
    } else if let Ok((shape_ref, data)) = output_value.try_extract_tensor::<f16>() {
        if let Some(top_k) = logits_top_k {
            return top_k_last_logits_packet(shape_ref, data.iter().map(|x| x.to_f32()), top_k);
        }
        BinaryTensorPacket {
            shape: shape_ref.to_vec(),
            dtype: TensorDtype::Float16,
            data: copy_primitive_slice_as_ne_bytes(data),
        }
    } else if let Ok((shape_ref, data)) = output_value.try_extract_tensor::<i32>() {
        BinaryTensorPacket {
            shape: shape_ref.to_vec(),
            dtype: TensorDtype::Int32,
            data: copy_primitive_slice_as_ne_bytes(data),
        }
    } else if let Ok((shape_ref, data)) = output_value.try_extract_tensor::<i64>() {
        BinaryTensorPacket {
            shape: shape_ref.to_vec(),
            dtype: TensorDtype::Int64,
            data: copy_primitive_slice_as_ne_bytes(data),
        }
    } else if let Ok((shape_ref, data)) = output_value.try_extract_tensor::<u8>() {
        BinaryTensorPacket {
            shape: shape_ref.to_vec(),
            dtype: TensorDtype::Uint8,
            data: data.to_vec(),
        }
    } else {
        return Err(EngineError::InferenceError {
            reason: "Failed to extract output tensor. Supported output dtypes: float32, float64, float16, int32, int64, uint8"
                .to_string(),
            source: None,
        });
    };

    Ok(output_packet)
}

pub(super) fn run_inference_with_pooled_session(
    session: &mut PooledSession<'_>,
    request: &InferenceRequest,
    metadata: &ModelMetadata,
    shape_usize: Vec<usize>,
    main_input_tensor: SessionInputValue<'_>,
) -> Result<BinaryTensorPacket, EngineError> {
    // The window also tells the meter whether anything else ran meanwhile, so
    // a resident-size delta is only trusted when this run was alone.
    let window = creation_tracker().begin();
    let first_run_rss = session
        .pool
        .meter
        .wants_first_run_rss(session)
        .then(process_resident_bytes)
        .flatten();
    let result =
        run_inference_with_session(session, request, metadata, shape_usize, main_input_tensor);
    let alone = window.finish();
    if first_run_rss.is_some() {
        session.pool.meter.record_first_run(
            session,
            first_run_rss,
            process_resident_bytes(),
            alone,
        );
    }
    if result.is_ok() {
        session.pool.meter.refresh(session, false);
    }
    if result.is_err() {
        log::warn!("Discarding ONNX session after inference failure");
        session.discard();
    }
    result
}

pub(super) fn top_k_last_logits_packet<I>(
    shape: &[i64],
    scores: I,
    top_k: usize,
) -> Result<BinaryTensorPacket, EngineError>
where
    I: ExactSizeIterator<Item = f32>,
{
    let vocab_size = shape
        .last()
        .copied()
        .filter(|dim| *dim > 0)
        .ok_or_else(|| EngineError::InvalidInput {
            message: "Cannot apply ONNX top_k output reduction to tensor without a positive last dimension".to_string(),
            source: None,
        })? as usize;
    let total_scores = scores.len();
    if total_scores < vocab_size {
        return Err(EngineError::InvalidInput {
            message: format!(
                "Cannot apply ONNX top_k output reduction: tensor has {} values but vocab dimension is {}",
                total_scores, vocab_size
            ),
            source: None,
        });
    }

    let last_row_offset = total_scores - vocab_size;
    let requested = top_k.min(vocab_size);
    let candidates = if requested <= 64 {
        select_top_k_logits(scores.skip(last_row_offset), requested)
    } else {
        let mut candidates: Vec<(usize, f32)> = scores.skip(last_row_offset).enumerate().collect();
        candidates.sort_unstable_by(compare_logits_desc);
        candidates.truncate(requested);
        candidates
    };

    let mut data = Vec::with_capacity(candidates.len() * 2 * std::mem::size_of::<f32>());
    for (token_id, score) in candidates {
        data.extend_from_slice(&(token_id as f32).to_ne_bytes());
        data.extend_from_slice(&score.to_ne_bytes());
    }

    BinaryTensorPacket::new(vec![(data.len() / 8) as i64, 2], TensorDtype::Float32, data)
}

fn compare_logits_desc(
    (_, left_score): &(usize, f32),
    (_, right_score): &(usize, f32),
) -> std::cmp::Ordering {
    match (left_score.is_nan(), right_score.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => right_score.total_cmp(left_score),
    }
}

fn select_top_k_logits<I>(scores: I, top_k: usize) -> Vec<(usize, f32)>
where
    I: Iterator<Item = f32>,
{
    if top_k == 0 {
        return Vec::new();
    }

    let mut candidates: Vec<(usize, f32)> = Vec::with_capacity(top_k);
    for (token_id, score) in scores.enumerate() {
        let candidate = (token_id, score);
        if candidates.len() < top_k {
            candidates.push(candidate);
            candidates.sort_unstable_by(compare_logits_desc);
            continue;
        }

        let Some(worst) = candidates.last() else {
            continue;
        };
        if compare_logits_desc(&candidate, worst).is_lt() {
            let insert_at = candidates
                .binary_search_by(|existing| compare_logits_desc(existing, &candidate))
                .unwrap_or_else(|index| index);
            candidates.insert(insert_at, candidate);
            candidates.pop();
        }
    }
    candidates
}
