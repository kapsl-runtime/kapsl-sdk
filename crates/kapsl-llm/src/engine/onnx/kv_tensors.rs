//! Host-side KV tensors: the layout a model's inputs declare, building
//! the past-key-value inputs from cached blocks, reading the present
//! outputs back, and the cached empty values of a first step.

use crate::engine::KvLayout;
use half::f16;
use kapsl_engine_api::EngineError;
use ndarray::{Array4, ArrayD, IxDyn};
use ort::session::SessionInputValue;
use ort::tensor::TensorElementType;
use ort::value::{DynValue, TensorRef, Value};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

pub(super) fn infer_kv_layout(
    input_shapes: &HashMap<String, Vec<i64>>,
    num_heads: usize,
    head_dim: usize,
) -> KvLayout {
    let key_name = "past_key_values.0.key";
    if let Some(shape) = input_shapes.get(key_name) {
        if shape.len() >= 4 {
            let head_dim_axis = shape.iter().position(|&d| d == head_dim as i64);
            if head_dim_axis == Some(2) {
                return KvLayout::HeadDimFirst;
            }
            if head_dim_axis == Some(3) {
                return KvLayout::SeqFirst;
            }
            let num_heads_axis = shape.iter().position(|&d| d == num_heads as i64);
            if num_heads_axis == Some(1) {
                if shape.get(2) == Some(&(head_dim as i64)) {
                    return KvLayout::HeadDimFirst;
                }
                if shape.get(3) == Some(&(head_dim as i64)) {
                    return KvLayout::SeqFirst;
                }
            }
        }
    }
    KvLayout::SeqFirst
}

pub(super) fn build_kv_array_f16(
    data: &[f16],
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
    layout: KvLayout,
    label: &str,
) -> Result<Array4<f16>, EngineError> {
    let stride = num_heads * head_dim;
    if stride == 0 {
        return Err(EngineError::backend(format!(
            "Invalid KV tensor config for {}: num_heads={}, head_dim={}",
            label, num_heads, head_dim
        )));
    }
    if !data.len().is_multiple_of(stride) {
        return Err(EngineError::backend(format!(
            "KV tensor data length {} not divisible by head stride {} for {}",
            data.len(),
            stride,
            label
        )));
    }
    let max_seq_len = data.len() / stride;
    if seq_len > max_seq_len {
        return Err(EngineError::backend(format!(
            "KV tensor seq_len {} exceeds cache capacity {} for {}",
            seq_len, max_seq_len, label
        )));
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
            if src_end <= data.len() {
                packed[dst..dst_end].copy_from_slice(&data[src..src_end]);
            }
        }
    }
    match layout {
        KvLayout::SeqFirst => Array4::from_shape_vec((1, num_heads, seq_len, head_dim), packed)
            .map_err(|e| EngineError::backend(format!("Failed to make {} array: {:?}", label, e))),
        KvLayout::HeadDimFirst => {
            let mut reordered = vec![f16::ZERO; total];
            for h in 0..num_heads {
                for pos in 0..seq_len {
                    for d in 0..head_dim {
                        let src = (h * seq_len * head_dim) + (pos * head_dim) + d;
                        let dst = (h * head_dim * seq_len) + (d * seq_len) + pos;
                        reordered[dst] = packed[src];
                    }
                }
            }
            Array4::from_shape_vec((1, num_heads, head_dim, seq_len), reordered).map_err(|e| {
                EngineError::backend(format!("Failed to make {} array: {:?}", label, e))
            })
        }
    }
}

pub(super) fn build_kv_array_f32_from_f16(
    data: &[f16],
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
    layout: KvLayout,
    label: &str,
) -> Result<Array4<f32>, EngineError> {
    let stride = num_heads * head_dim;
    if stride == 0 {
        return Err(EngineError::backend(format!(
            "Invalid KV tensor config for {}: num_heads={}, head_dim={}",
            label, num_heads, head_dim
        )));
    }
    if !data.len().is_multiple_of(stride) {
        return Err(EngineError::backend(format!(
            "KV tensor data length {} not divisible by head stride {} for {}",
            data.len(),
            stride,
            label
        )));
    }
    let max_seq_len = data.len() / stride;
    if seq_len > max_seq_len {
        return Err(EngineError::backend(format!(
            "KV tensor seq_len {} exceeds cache capacity {} for {}",
            seq_len, max_seq_len, label
        )));
    }

    let total = num_heads * seq_len * head_dim;
    let mut packed = vec![0f32; total];
    for h in 0..num_heads {
        let head_offset = h * max_seq_len * head_dim;
        let packed_offset = h * seq_len * head_dim;
        for pos in 0..seq_len {
            let src = head_offset + pos * head_dim;
            let dst = packed_offset + pos * head_dim;
            let src_end = src + head_dim;
            let dst_end = dst + head_dim;
            if src_end <= data.len() {
                for (out, val) in packed[dst..dst_end].iter_mut().zip(&data[src..src_end]) {
                    *out = val.to_f32();
                }
            }
        }
    }
    match layout {
        KvLayout::SeqFirst => Array4::from_shape_vec((1, num_heads, seq_len, head_dim), packed)
            .map_err(|e| EngineError::backend(format!("Failed to make {} array: {:?}", label, e))),
        KvLayout::HeadDimFirst => {
            let mut reordered = vec![0f32; total];
            for h in 0..num_heads {
                for pos in 0..seq_len {
                    for d in 0..head_dim {
                        let src = (h * seq_len * head_dim) + (pos * head_dim) + d;
                        let dst = (h * head_dim * seq_len) + (d * seq_len) + pos;
                        reordered[dst] = packed[src];
                    }
                }
            }
            Array4::from_shape_vec((1, num_heads, head_dim, seq_len), reordered).map_err(|e| {
                EngineError::backend(format!("Failed to make {} array: {:?}", label, e))
            })
        }
    }
}

fn build_kv_array_f16_from_packed(
    data: &[f16],
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
    layout: KvLayout,
    label: &str,
) -> Result<Array4<f16>, EngineError> {
    let expected = num_heads * seq_len * head_dim;
    if expected == 0 {
        return Err(EngineError::backend(format!(
            "Invalid KV tensor config for {}: num_heads={}, seq_len={}, head_dim={}",
            label, num_heads, seq_len, head_dim
        )));
    }
    if data.len() != expected {
        return Err(EngineError::backend(format!(
            "Packed KV length {} does not match expected {} for {}",
            data.len(),
            expected,
            label
        )));
    }

    match layout {
        KvLayout::SeqFirst => {
            Array4::from_shape_vec((1, num_heads, seq_len, head_dim), data.to_vec()).map_err(|e| {
                EngineError::backend(format!("Failed to make {} array: {:?}", label, e))
            })
        }
        KvLayout::HeadDimFirst => {
            let mut reordered = vec![f16::ZERO; expected];
            for h in 0..num_heads {
                for pos in 0..seq_len {
                    for d in 0..head_dim {
                        let src = (h * seq_len * head_dim) + (pos * head_dim) + d;
                        let dst = (h * head_dim * seq_len) + (d * seq_len) + pos;
                        reordered[dst] = data[src];
                    }
                }
            }
            Array4::from_shape_vec((1, num_heads, head_dim, seq_len), reordered).map_err(|e| {
                EngineError::backend(format!("Failed to make {} array: {:?}", label, e))
            })
        }
    }
}

pub(super) fn build_kv_array_f32_from_packed(
    data: &[f16],
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
    layout: KvLayout,
    label: &str,
) -> Result<Array4<f32>, EngineError> {
    let expected = num_heads * seq_len * head_dim;
    if expected == 0 {
        return Err(EngineError::backend(format!(
            "Invalid KV tensor config for {}: num_heads={}, seq_len={}, head_dim={}",
            label, num_heads, seq_len, head_dim
        )));
    }
    if data.len() != expected {
        return Err(EngineError::backend(format!(
            "Packed KV length {} does not match expected {} for {}",
            data.len(),
            expected,
            label
        )));
    }
    let mut packed = Vec::with_capacity(expected);
    packed.extend(data.iter().map(|v| v.to_f32()));
    match layout {
        KvLayout::SeqFirst => Array4::from_shape_vec((1, num_heads, seq_len, head_dim), packed)
            .map_err(|e| EngineError::backend(format!("Failed to make {} array: {:?}", label, e))),
        KvLayout::HeadDimFirst => Array4::from_shape_vec((1, num_heads, head_dim, seq_len), packed)
            .map_err(|e| EngineError::backend(format!("Failed to make {} array: {:?}", label, e))),
    }
}

pub(super) fn extract_tensor_f16<'a>(
    value: &'a DynValue,
    label: &str,
) -> Result<(Vec<usize>, Cow<'a, [f16]>), EngineError> {
    match value.try_extract_tensor::<f16>() {
        Ok((shape, data)) => Ok((
            shape.iter().map(|&dim| dim as usize).collect(),
            Cow::Borrowed(data),
        )),
        Err(f16_err) => {
            let (shape, data_f32) = value.try_extract_tensor::<f32>().map_err(|f32_err| {
                EngineError::backend(format!(
                    "Failed to extract {} as f16 ({:?}) or f32 ({:?})",
                    label, f16_err, f32_err
                ))
            })?;
            Ok((
                shape.iter().map(|&dim| dim as usize).collect(),
                Cow::Owned(data_f32.iter().map(|v| f16::from_f32(*v)).collect()),
            ))
        }
    }
}

pub(super) fn extract_tensor_f32<'a>(
    value: &'a DynValue,
    label: &str,
) -> Result<(Vec<usize>, Cow<'a, [f32]>), EngineError> {
    match value.try_extract_tensor::<f32>() {
        Ok((shape, data)) => Ok((
            shape.iter().map(|&dim| dim as usize).collect(),
            Cow::Borrowed(data),
        )),
        Err(f32_err) => {
            let (shape, data_f16) = value.try_extract_tensor::<f16>().map_err(|f16_err| {
                EngineError::backend(format!(
                    "Failed to extract {} as f32 ({:?}) or f16 ({:?})",
                    label, f32_err, f16_err
                ))
            })?;
            Ok((
                shape.iter().map(|&dim| dim as usize).collect(),
                Cow::Owned(data_f16.iter().map(|v| v.to_f32()).collect()),
            ))
        }
    }
}

pub(super) fn build_packed_kv_input_f16<'a>(
    data: Arc<[f16]>,
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
    layout: KvLayout,
    label: &str,
) -> Result<SessionInputValue<'a>, EngineError> {
    match layout {
        KvLayout::SeqFirst => {
            TensorRef::from_array_view(([1usize, num_heads, seq_len, head_dim], data))
                .map(|tensor| tensor.into())
                .map_err(|e| {
                    EngineError::backend(format!("Failed to make {} tensor view: {}", label, e))
                })
        }
        KvLayout::HeadDimFirst => {
            let arr = build_kv_array_f16_from_packed(
                data.as_ref(),
                num_heads,
                seq_len,
                head_dim,
                layout,
                label,
            )?;
            Value::from_array(arr)
                .map(|value| value.into())
                .map_err(|e| EngineError::backend(e.to_string()))
        }
    }
}

#[derive(Clone)]
pub(super) enum EmptyKvArray {
    F16(Arc<ArrayD<f16>>),
    F32(Arc<ArrayD<f32>>),
}

pub(super) fn empty_kv_shape(
    shape_def: Option<&Vec<i64>>,
    kv_layout: KvLayout,
    num_heads: usize,
    head_dim: usize,
) -> Vec<usize> {
    empty_kv_shape_with_seq_len(shape_def, kv_layout, num_heads, head_dim, 1)
}

pub(super) fn empty_kv_shape_with_seq_len(
    shape_def: Option<&Vec<i64>>,
    kv_layout: KvLayout,
    num_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Vec<usize> {
    // Host/CoreML callers pass seq_len=1 because CoreML rejects zero-element
    // tensors. The CUDA I/O-binding path passes 0 and does not need a dummy.
    if let Some(def) = shape_def {
        if def.len() == 4 {
            return match kv_layout {
                KvLayout::SeqFirst => vec![1, num_heads, seq_len, head_dim],
                KvLayout::HeadDimFirst => vec![1, num_heads, head_dim, seq_len],
            };
        }

        let mut shape: Vec<usize> = def
            .iter()
            .map(|&d| if d > 0 { d as usize } else { 1 })
            .collect();
        if !shape.is_empty() {
            shape[0] = 1;
        }
        return shape;
    }

    match kv_layout {
        KvLayout::SeqFirst => vec![1, num_heads, seq_len, head_dim],
        KvLayout::HeadDimFirst => vec![1, num_heads, head_dim, seq_len],
    }
}

fn empty_kv_cache_key(name: &str, dtype: TensorElementType, shape: &[usize]) -> String {
    format!("{}|{:?}|{:?}", name, dtype, shape)
}

pub(super) fn get_empty_kv_value_cached(
    empty_kv_cache: &mut HashMap<String, EmptyKvArray>,
    name: &str,
    dtype: TensorElementType,
    shape: &[usize],
) -> Result<DynValue, EngineError> {
    let key = empty_kv_cache_key(name, dtype, shape);
    let entry = if let Some(cached) = empty_kv_cache.get(&key) {
        cached.clone()
    } else {
        let total_elems: usize = shape.iter().product();
        let new_entry = match dtype {
            TensorElementType::Float16 => EmptyKvArray::F16(Arc::new(
                ArrayD::<f16>::from_shape_vec(IxDyn(shape), vec![f16::ZERO; total_elems]).map_err(
                    |e| {
                        EngineError::backend(format!(
                            "Failed to build empty {} tensor: {:?}",
                            name, e
                        ))
                    },
                )?,
            )),
            TensorElementType::Float32 => EmptyKvArray::F32(Arc::new(
                ArrayD::<f32>::from_shape_vec(IxDyn(shape), vec![0f32; total_elems]).map_err(
                    |e| {
                        EngineError::backend(format!(
                            "Failed to build empty {} tensor: {:?}",
                            name, e
                        ))
                    },
                )?,
            )),
            other => {
                return Err(EngineError::backend(format!(
                    "Unsupported KV tensor dtype for {}: {:?}",
                    name, other
                )))
            }
        };
        empty_kv_cache.insert(key, new_entry.clone());
        new_entry
    };

    match &entry {
        EmptyKvArray::F16(arr) => Value::from_array(arr.as_ref().clone())
            .map_err(|e| EngineError::backend(e.to_string()))
            .map(|v| v.into_dyn()),
        EmptyKvArray::F32(arr) => Value::from_array(arr.as_ref().clone())
            .map_err(|e| EngineError::backend(e.to_string()))
            .map(|v| v.into_dyn()),
    }
}
