//! From a request's tensors to session inputs: byte-length and dtype
//! validation, additional named inputs, and zero-copy views where the
//! bytes are aligned.

use crate::onnx::get_shape_usize;
use half::f16;
use kapsl_engine_api::{BinaryTensorPacket, EngineError, TensorDtype};
use ort::session::SessionInputValue;
use ort::value::{TensorRef, Value};
use std::borrow::Cow;

/// PreparedInput is returned by the input validation helper. It contains the
/// typed vector of elements parsed from raw bytes.
///
/// Note: kept at module scope so tests can access it.
#[derive(Debug)]
pub(super) enum PreparedInput<'a> {
    F32(Cow<'a, [f32]>),
    F64(Cow<'a, [f64]>),
    F16(Vec<f16>),
    I32(Cow<'a, [i32]>),
    I64(Cow<'a, [i64]>),
    U8(Cow<'a, [u8]>),
}

fn validate_byte_len(
    input: &BinaryTensorPacket,
    num_elements: usize,
    elem_size: usize,
    dtype_label: &str,
) -> Result<(), EngineError> {
    let expected =
        num_elements
            .checked_mul(elem_size)
            .ok_or_else(|| EngineError::InvalidInput {
                message: "Data size overflow".to_string(),
                source: None,
            })?;
    if input.data.len() != expected {
        return Err(EngineError::InvalidInput {
            message: format!(
                "Data length mismatch: expected {} bytes ({} {} values) but got {} bytes",
                expected,
                num_elements,
                dtype_label,
                input.data.len()
            ),
            source: None,
        });
    }
    Ok(())
}

pub(super) fn parse_ne_f32(bytes: &[u8], num_elements: usize) -> Cow<'_, [f32]> {
    if let Some(values) = try_aligned_slice::<f32>(bytes) {
        return Cow::Borrowed(values);
    }
    let mut values = Vec::with_capacity(num_elements);
    for chunk in bytes.as_chunks::<4>().0 {
        values.push(f32::from_ne_bytes(*chunk));
    }
    Cow::Owned(values)
}

fn parse_ne_f64(bytes: &[u8], num_elements: usize) -> Cow<'_, [f64]> {
    if let Some(values) = try_aligned_slice::<f64>(bytes) {
        return Cow::Borrowed(values);
    }
    let mut values = Vec::with_capacity(num_elements);
    for chunk in bytes.as_chunks::<8>().0 {
        values.push(f64::from_ne_bytes(*chunk));
    }
    Cow::Owned(values)
}

fn parse_ne_f16(bytes: &[u8], num_elements: usize) -> Vec<f16> {
    if let Some(values) = try_aligned_slice::<u16>(bytes) {
        let mut out = Vec::with_capacity(num_elements);
        out.extend(values.iter().copied().map(f16::from_bits));
        return out;
    }
    let mut values = Vec::with_capacity(num_elements);
    for chunk in bytes.as_chunks::<2>().0 {
        values.push(f16::from_bits(u16::from_ne_bytes(*chunk)));
    }
    values
}

fn parse_ne_i32(bytes: &[u8], num_elements: usize) -> Cow<'_, [i32]> {
    if let Some(values) = try_aligned_slice::<i32>(bytes) {
        return Cow::Borrowed(values);
    }
    let mut values = Vec::with_capacity(num_elements);
    for chunk in bytes.as_chunks::<4>().0 {
        values.push(i32::from_ne_bytes(*chunk));
    }
    Cow::Owned(values)
}

fn parse_ne_i64(bytes: &[u8], num_elements: usize) -> Cow<'_, [i64]> {
    if let Some(values) = try_aligned_slice::<i64>(bytes) {
        return Cow::Borrowed(values);
    }
    let mut values = Vec::with_capacity(num_elements);
    for chunk in bytes.as_chunks::<8>().0 {
        values.push(i64::from_ne_bytes(*chunk));
    }
    Cow::Owned(values)
}

pub(super) fn find_additional_input_by_name<'a>(
    additional_inputs: &'a [kapsl_engine_api::NamedTensor],
    name: &str,
) -> Option<&'a BinaryTensorPacket> {
    additional_inputs
        .iter()
        .find(|entry| entry.name == name)
        .map(|entry| &entry.tensor)
}

pub(super) fn ensure_unique_additional_input_names(
    additional_inputs: &[kapsl_engine_api::NamedTensor],
) -> Result<(), EngineError> {
    for i in 0..additional_inputs.len() {
        for j in (i + 1)..additional_inputs.len() {
            if additional_inputs[i].name == additional_inputs[j].name {
                return Err(EngineError::InvalidInput {
                    message: format!(
                        "Duplicate additional input name: {}",
                        additional_inputs[i].name
                    ),
                    source: None,
                });
            }
        }
    }
    Ok(())
}

fn try_aligned_slice<T: Copy>(bytes: &[u8]) -> Option<&[T]> {
    // SAFETY: The concrete call sites only use plain numeric POD types.
    let (prefix, aligned, suffix) = unsafe { bytes.align_to::<T>() };
    if prefix.is_empty() && suffix.is_empty() {
        Some(aligned)
    } else {
        None
    }
}

pub(super) fn copy_primitive_slice_as_ne_bytes<T: Copy>(values: &[T]) -> Vec<u8> {
    let byte_len = values
        .len()
        .checked_mul(std::mem::size_of::<T>())
        .expect("primitive tensor byte length overflow");
    // SAFETY: ORT exposes output tensors as contiguous initialized slices. Call
    // sites use primitive numeric tensor element types, whose in-memory bytes
    // are the native-endian representation expected by BinaryTensorPacket.
    let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) };
    bytes.to_vec()
}

/// Validate an incoming BinaryTensorPacket and return the shape and a typed
/// vector if valid. This performs:
///  - dtype support checking
///  - shape -> element count computation
///  - buffer length validation (must equal element_count * dtype_size)
///  - safe byte->value conversion
pub(super) fn validate_and_prepare_input(
    input: &kapsl_engine_api::BinaryTensorPacket,
) -> Result<(Vec<i64>, PreparedInput<'_>), EngineError> {
    // Compute number of elements from shape; treat empty shape as scalar (1 element)
    let num_elements: usize = if input.shape.is_empty() {
        1
    } else {
        // If any dimension is <= 0, reject as invalid shape
        let mut prod: usize = 1;
        for &d in &input.shape {
            if d <= 0 {
                return Err(EngineError::InvalidInput {
                    message: format!("Invalid shape dimension: {}", d),
                    source: None,
                });
            }
            prod = prod
                .checked_mul(d as usize)
                .ok_or_else(|| EngineError::InvalidInput {
                    message: "Shape multiplication overflow".to_string(),
                    source: None,
                })?;
        }
        prod
    };

    // Determine element size and branch by dtype
    match input.dtype {
        TensorDtype::Float32 => {
            validate_byte_len(input, num_elements, 4, "float32")?;
            let values = parse_ne_f32(&input.data, num_elements);
            Ok((input.shape.clone(), PreparedInput::F32(values)))
        }
        TensorDtype::Float64 => {
            validate_byte_len(input, num_elements, 8, "float64")?;
            let values = parse_ne_f64(&input.data, num_elements);
            Ok((input.shape.clone(), PreparedInput::F64(values)))
        }
        TensorDtype::Float16 => {
            validate_byte_len(input, num_elements, 2, "float16")?;
            let values = parse_ne_f16(&input.data, num_elements);
            Ok((input.shape.clone(), PreparedInput::F16(values)))
        }
        TensorDtype::Int32 => {
            validate_byte_len(input, num_elements, 4, "int32")?;
            let values = parse_ne_i32(&input.data, num_elements);
            Ok((input.shape.clone(), PreparedInput::I32(values)))
        }
        TensorDtype::Int64 => {
            validate_byte_len(input, num_elements, 8, "int64")?;
            let values = parse_ne_i64(&input.data, num_elements);
            Ok((input.shape.clone(), PreparedInput::I64(values)))
        }
        TensorDtype::Uint8 => {
            validate_byte_len(input, num_elements, 1, "uint8")?;
            Ok((
                input.shape.clone(),
                PreparedInput::U8(Cow::Borrowed(&input.data)),
            ))
        }
        other => Err(EngineError::InvalidInput {
            message: format!(
                "Unsupported dtype: {}. Supported: float32, float64, float16, int32, int64, uint8",
                other
            ),
            source: None,
        }),
    }
}

pub(super) fn tensor_packet_to_session_input(
    input: &BinaryTensorPacket,
) -> Result<(Vec<usize>, SessionInputValue<'_>), EngineError> {
    let (shape_i64, prepared) = validate_and_prepare_input(input)?;
    let shape_usize = get_shape_usize(&shape_i64);

    let value: SessionInputValue = match prepared {
        PreparedInput::F32(v) => match v {
            Cow::Borrowed(values) => {
                TensorRef::from_array_view((shape_usize.clone(), values)).map(|v| v.into())
            }
            Cow::Owned(values) => {
                Value::from_array((shape_usize.clone(), values)).map(|v| v.into())
            }
        },
        PreparedInput::F64(v) => match v {
            Cow::Borrowed(values) => {
                TensorRef::from_array_view((shape_usize.clone(), values)).map(|v| v.into())
            }
            Cow::Owned(values) => {
                Value::from_array((shape_usize.clone(), values)).map(|v| v.into())
            }
        },
        PreparedInput::F16(v) => Value::from_array((shape_usize.clone(), v)).map(|v| v.into()),
        PreparedInput::I32(v) => match v {
            Cow::Borrowed(values) => {
                TensorRef::from_array_view((shape_usize.clone(), values)).map(|v| v.into())
            }
            Cow::Owned(values) => {
                Value::from_array((shape_usize.clone(), values)).map(|v| v.into())
            }
        },
        PreparedInput::I64(v) => match v {
            Cow::Borrowed(values) => {
                TensorRef::from_array_view((shape_usize.clone(), values)).map(|v| v.into())
            }
            Cow::Owned(values) => {
                Value::from_array((shape_usize.clone(), values)).map(|v| v.into())
            }
        },
        PreparedInput::U8(v) => match v {
            Cow::Borrowed(values) => {
                TensorRef::from_array_view((shape_usize.clone(), values)).map(|v| v.into())
            }
            Cow::Owned(values) => {
                Value::from_array((shape_usize.clone(), values)).map(|v| v.into())
            }
        },
    }
    .map_err(|e| EngineError::InferenceError {
        reason: "Failed to create input tensor".to_string(),
        source: Some(Box::new(e)),
    })?;

    Ok((shape_usize, value))
}
