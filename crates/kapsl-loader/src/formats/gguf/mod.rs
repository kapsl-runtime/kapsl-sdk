//! GGUF file parser and weight loader.
//!
//! Reads GGUF v1/v2/v3.  Projection weights (Q/K/V/O, gate/up/down) are kept
//! in their native Q8_0 or Q4_K format so the GPU backend can dequantize
//! on-the-fly during inference.  All other tensors (norms, embeddings, lm_head,
//! and unsupported quant formats) are dequantized to f16 on load.
//!
//! Supported quantization types: F32, F16, BF16, Q4_0, Q4_1, Q8_0,
//! Q4_K, Q5_K, Q6_K.

use half::{bf16, f16};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use thiserror::Error;

use crate::config::ModelConfig;
use crate::weights::{DType, LayerWeights, ModelWeights, TensorData};

// ─── Error ────────────────────────────────────────────────────────────────────

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid GGUF magic — not a GGUF file")]
    BadMagic,
    #[error("Unsupported GGUF version {0}")]
    UnsupportedVersion(u32),
    #[error("Parse error at offset {offset}: {msg}")]
    Parse { offset: usize, msg: String },
    #[error("Missing required metadata key: {0}")]
    MissingKey(String),
    #[error("Unsupported quantization type id {0}")]
    UnsupportedQuant(u32),
    #[error("Missing tensor: {0}")]
    MissingTensor(String),
}

// ─── GGUF value type enum ─────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u32)]
enum GgufValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    Str = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl GgufValueType {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::U8),
            1 => Some(Self::I8),
            2 => Some(Self::U16),
            3 => Some(Self::I16),
            4 => Some(Self::U32),
            5 => Some(Self::I32),
            6 => Some(Self::F32),
            7 => Some(Self::Bool),
            8 => Some(Self::Str),
            9 => Some(Self::Array),
            10 => Some(Self::U64),
            11 => Some(Self::I64),
            12 => Some(Self::F64),
            _ => None,
        }
    }
}

/// One metadata value, mirroring the GGUF spec's value-type table.
///
/// Every variant has to exist for the reader to consume its bytes and advance
/// to the next key, so the payloads of variants no accessor currently reads
/// (the narrow ints and `Bool`) are deliberately kept rather than elided.
#[allow(dead_code)]
#[derive(Debug, Clone)]
enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::U32(v) => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }
    fn array_len(&self) -> Option<usize> {
        match self {
            Self::Array(v) => Some(v.len()),
            _ => None,
        }
    }
}

// ─── GGML quantization type ───────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u32)]
enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    BF16 = 30,
}

impl GgmlType {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            30 => Some(Self::BF16),
            _ => None,
        }
    }

    /// (elements_per_block, bytes_per_block)
    fn block_params(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
        }
    }
}

// ─── Binary reader ────────────────────────────────────────────────────────────

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).ok_or_else(|| GgufError::Parse {
            offset: self.pos,
            msg: format!("byte range overflow while reading {n} bytes"),
        })?;
        let Some(bytes) = self.data.get(self.pos..end) else {
            return Err(GgufError::Parse {
                offset: self.pos,
                msg: format!(
                    "need {n} bytes, {} remain",
                    self.data.len().saturating_sub(self.pos)
                ),
            });
        };
        self.pos = end;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, GgufError> {
        Ok(self.u16()? as i16)
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, GgufError> {
        Ok(self.u32()? as i32)
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, GgufError> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let offset = self.pos;
        let encoded_len = self.u64()?;
        let len = usize::try_from(encoded_len).map_err(|_| GgufError::Parse {
            offset,
            msg: format!("string length {encoded_len} does not fit in memory"),
        })?;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| GgufError::Parse {
            offset,
            msg: format!("non-UTF8 string: {e}"),
        })
    }

    fn value(&mut self, vtype: GgufValueType) -> Result<GgufValue, GgufError> {
        match vtype {
            GgufValueType::U8 => Ok(GgufValue::U8(self.u8()?)),
            GgufValueType::I8 => Ok(GgufValue::I8(self.i8()?)),
            GgufValueType::U16 => Ok(GgufValue::U16(self.u16()?)),
            GgufValueType::I16 => Ok(GgufValue::I16(self.i16()?)),
            GgufValueType::U32 => Ok(GgufValue::U32(self.u32()?)),
            GgufValueType::I32 => Ok(GgufValue::I32(self.i32()?)),
            GgufValueType::F32 => Ok(GgufValue::F32(self.f32()?)),
            GgufValueType::Bool => Ok(GgufValue::Bool(self.u8()? != 0)),
            GgufValueType::Str => Ok(GgufValue::Str(self.string()?)),
            GgufValueType::U64 => Ok(GgufValue::U64(self.u64()?)),
            GgufValueType::I64 => Ok(GgufValue::I64(self.i64()?)),
            GgufValueType::F64 => Ok(GgufValue::F64(self.f64()?)),
            GgufValueType::Array => {
                let elem_type_raw = self.u32()?;
                let elem_type =
                    GgufValueType::from_u32(elem_type_raw).ok_or_else(|| GgufError::Parse {
                        offset: self.pos,
                        msg: format!("unknown array element type {elem_type_raw}"),
                    })?;
                let offset = self.pos;
                let encoded_count = self.u64()?;
                let count = usize::try_from(encoded_count).map_err(|_| GgufError::Parse {
                    offset,
                    msg: format!("array length {encoded_count} does not fit in memory"),
                })?;
                let mut items = Vec::with_capacity(count.min(1 << 20));
                for _ in 0..count {
                    items.push(self.value(elem_type)?);
                }
                Ok(GgufValue::Array(items))
            }
        }
    }
}

// ─── Tensor info ──────────────────────────────────────────────────────────────

struct TensorInfo {
    /// Shape in PyTorch convention [out, in, ...] — reversed from GGUF storage
    shape: Vec<usize>,
    dtype: GgmlType,
    /// Byte offset from start of the data section
    offset: u64,
    numel: usize,
}

// ─── GgufFile ─────────────────────────────────────────────────────────────────

pub struct GgufFile {
    mmap: Mmap,
    metadata: HashMap<String, GgufValue>,
    tensors: HashMap<String, TensorInfo>,
    data_start: usize,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        // SAFETY: we hold a reference to `file` for the duration of the mmap.
        let mmap = unsafe { Mmap::map(&file)? };

        let mut r = Reader::new(&mmap);

        if r.read_bytes(4)? != b"GGUF" {
            return Err(GgufError::BadMagic);
        }
        let version = r.u32()?;
        if !(1..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count_raw = r.u64()?;
        let tensor_count = usize::try_from(tensor_count_raw).map_err(|_| GgufError::Parse {
            offset: r.pos,
            msg: format!("tensor count {tensor_count_raw} does not fit in memory"),
        })?;
        let kv_count_raw = r.u64()?;
        let kv_count = usize::try_from(kv_count_raw).map_err(|_| GgufError::Parse {
            offset: r.pos,
            msg: format!("metadata count {kv_count_raw} does not fit in memory"),
        })?;

        let mut metadata = HashMap::with_capacity(kv_count.min(1 << 20));
        for _ in 0..kv_count {
            let key = r.string()?;
            let vtype_raw = r.u32()?;
            let vtype = GgufValueType::from_u32(vtype_raw).ok_or_else(|| GgufError::Parse {
                offset: r.pos,
                msg: format!("unknown value type {vtype_raw}"),
            })?;
            let val = r.value(vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count.min(1 << 20));
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = usize::try_from(r.u32()?).map_err(|_| GgufError::Parse {
                offset: r.pos,
                msg: "tensor dimension count does not fit in memory".to_string(),
            })?;
            let mut dims_gguf = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let dimension_raw = r.u64()?;
                let dimension = usize::try_from(dimension_raw).map_err(|_| GgufError::Parse {
                    offset: r.pos,
                    msg: format!("tensor dimension {dimension_raw} does not fit in memory"),
                })?;
                dims_gguf.push(dimension);
            }

            let dtype_raw = r.u32()?;
            let dtype =
                GgmlType::from_u32(dtype_raw).ok_or(GgufError::UnsupportedQuant(dtype_raw))?;
            let offset = r.u64()?;

            // GGUF stores dims innermost-first; reverse for PyTorch convention.
            let shape: Vec<usize> = dims_gguf.into_iter().rev().collect();
            let numel = shape
                .iter()
                .try_fold(1usize, |count, dimension| count.checked_mul(*dimension))
                .ok_or_else(|| GgufError::Parse {
                    offset: r.pos,
                    msg: format!("tensor '{name}' element count overflows usize"),
                })?;

            tensors.insert(
                name,
                TensorInfo {
                    shape,
                    dtype,
                    offset,
                    numel,
                },
            );
        }

        // Data section is 32-byte aligned after all tensor infos.
        let data_start = r.pos.checked_add(31).ok_or_else(|| GgufError::Parse {
            offset: r.pos,
            msg: "data-section alignment overflow".to_string(),
        })? & !31;

        Ok(Self {
            mmap,
            metadata,
            tensors,
            data_start,
        })
    }

    // ── Metadata helpers ─────────────────────────────────────────────────────

    fn meta_u64(&self, key: &str) -> Result<u64, GgufError> {
        self.metadata
            .get(key)
            .ok_or_else(|| GgufError::MissingKey(key.into()))?
            .as_u64()
            .ok_or_else(|| GgufError::Parse {
                offset: 0,
                msg: format!("key '{key}' is not a uint"),
            })
    }
    fn meta_u32(&self, key: &str) -> Result<u32, GgufError> {
        let value = self.meta_u64(key)?;
        u32::try_from(value).map_err(|_| GgufError::Parse {
            offset: 0,
            msg: format!("key '{key}' value {value} does not fit in u32"),
        })
    }
    fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key)?.as_f32()
    }
    fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key)?.as_str()
    }

    /// Whether the file contains a tensor with this exact GGUF name (for
    /// example `cls.output.weight`).
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The `general.architecture` metadata value, when present.
    pub fn architecture(&self) -> Option<&str> {
        self.meta_str("general.architecture")
    }

    /// Per-head key and value widths, in elements:
    /// `{arch}.attention.key_length` and `{arch}.attention.value_length`, each
    /// falling back to `embedding_length / head_count` as in llama.cpp. Size KV
    /// caches from these, not [`ModelConfig::head_dim`]: Qwen3 and Gemma heads
    /// are not that quotient wide (Qwen3-0.6B declares 128 against 1024 / 16).
    pub fn attention_head_widths(&self) -> Result<(usize, usize), GgufError> {
        let arch = self.meta_str("general.architecture").unwrap_or("llama");
        let n_embd = self.meta_u32(&format!("{arch}.embedding_length"))? as usize;
        let n_head = self.meta_u32(&format!("{arch}.attention.head_count"))? as usize;
        let quotient = n_embd.checked_div(n_head).unwrap_or(0);
        let width = |name: &str| {
            self.meta_u32(&format!("{arch}.attention.{name}"))
                .map_or(quotient, |value| value as usize)
        };
        Ok((width("key_length"), width("value_length")))
    }

    /// Whether attention is causal. Encoder conversions (BERT and its
    /// relatives) write `{arch}.attention.causal = false`; llama.cpp treats a
    /// missing key as causal, and so does this.
    pub fn causal_attention(&self) -> bool {
        let arch = self.meta_str("general.architecture").unwrap_or("llama");
        self.metadata
            .get(&format!("{arch}.attention.causal"))
            .and_then(GgufValue::as_bool)
            .unwrap_or(true)
    }

    // ── Config extraction ────────────────────────────────────────────────────

    pub fn extract_config(&self) -> Result<ModelConfig, GgufError> {
        let arch = self.meta_str("general.architecture").unwrap_or("llama");

        let hidden_size = self.meta_u32(&format!("{arch}.embedding_length"))? as usize;
        let intermediate_size = self.meta_u32(&format!("{arch}.feed_forward_length"))? as usize;
        let num_hidden_layers = self.meta_u32(&format!("{arch}.block_count"))? as usize;
        let num_attention_heads = self.meta_u32(&format!("{arch}.attention.head_count"))? as usize;
        let num_kv_heads = self
            .meta_u32(&format!("{arch}.attention.head_count_kv"))
            .ok()
            .map(|v| v as usize);

        let vocab_size = if let Ok(v) = self.meta_u32(&format!("{arch}.vocab_size")) {
            v as usize
        } else if let Some(n) = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.array_len())
        {
            n
        } else {
            return Err(GgufError::MissingKey(format!("{arch}.vocab_size")));
        };

        let rms_norm_eps = self
            .meta_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5) as f64;
        let rope_theta = self
            .meta_f32(&format!("{arch}.rope.freq_base"))
            .unwrap_or(10_000.0) as f64;
        let max_position_embeddings = self
            .meta_u32(&format!("{arch}.context_length"))
            .unwrap_or(4096) as usize;

        Ok(ModelConfig {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads: num_kv_heads,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            architectures: vec![arch.to_string()],
        })
    }

    // ── Tensor dequantization ────────────────────────────────────────────────

    fn tensor_bytes<'a>(&'a self, name: &str, info: &TensorInfo) -> Result<&'a [u8], GgufError> {
        let (elements_per_block, bytes_per_block) = info.dtype.block_params();
        if !info.numel.is_multiple_of(elements_per_block) {
            return Err(GgufError::Parse {
                offset: self.data_start,
                msg: format!(
                    "tensor '{name}' has {} elements, which is not divisible by the {}-element {:?} block size",
                    info.numel, elements_per_block, info.dtype
                ),
            });
        }

        let block_count = info.numel / elements_per_block;
        let byte_count =
            block_count
                .checked_mul(bytes_per_block)
                .ok_or_else(|| GgufError::Parse {
                    offset: self.data_start,
                    msg: format!("tensor '{name}' byte count overflows usize"),
                })?;
        let relative_offset = usize::try_from(info.offset).map_err(|_| GgufError::Parse {
            offset: self.data_start,
            msg: format!(
                "tensor '{name}' offset {} does not fit in memory",
                info.offset
            ),
        })?;
        let start = self
            .data_start
            .checked_add(relative_offset)
            .ok_or_else(|| GgufError::Parse {
                offset: self.data_start,
                msg: format!("tensor '{name}' start offset overflows usize"),
            })?;
        let end = start
            .checked_add(byte_count)
            .ok_or_else(|| GgufError::Parse {
                offset: start,
                msg: format!("tensor '{name}' end offset overflows usize"),
            })?;

        self.mmap.get(start..end).ok_or_else(|| GgufError::Parse {
            offset: start,
            msg: format!(
                "tensor '{name}' requires bytes {start}..{end}, but file length is {}",
                self.mmap.len()
            ),
        })
    }

    fn dequantize(&self, name: &str, info: &TensorInfo) -> Result<Vec<u8>, GgufError> {
        let raw = self.tensor_bytes(name, info)?;
        let n = info.numel;

        let f16s: Vec<f16> = match info.dtype {
            GgmlType::F32 => deq_f32(raw, n),
            GgmlType::F16 => deq_f16(raw, n),
            GgmlType::BF16 => deq_bf16(raw, n),
            GgmlType::Q4_0 => deq_q4_0(raw, n),
            GgmlType::Q4_1 => deq_q4_1(raw, n),
            GgmlType::Q8_0 => deq_q8_0(raw, n),
            GgmlType::Q4K => deq_q4_k(raw, n),
            GgmlType::Q5K => deq_q5_k(raw, n),
            GgmlType::Q6K => deq_q6_k(raw, n),
            t => return Err(GgufError::UnsupportedQuant(t as u32)),
        };

        let mut bytes = vec![0u8; f16s.len() * 2];
        for (i, v) in f16s.iter().enumerate() {
            let le = v.to_bits().to_le_bytes();
            bytes[i * 2] = le[0];
            bytes[i * 2 + 1] = le[1];
        }
        Ok(bytes)
    }

    fn tensor(&self, name: &str) -> Result<TensorData, GgufError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.into()))?;
        let bytes = self.dequantize(name, info)?;
        Ok(TensorData::new(bytes, DType::F16, info.shape.clone()))
    }

    /// Like `tensor()` but preserves Q8_0 and Q4_K in their native quantized form.
    /// Other quantization formats are still dequantized to f16.
    fn tensor_raw(&self, name: &str) -> Result<TensorData, GgufError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(name.into()))?;
        match info.dtype {
            GgmlType::Q8_0 => {
                let raw = self.tensor_bytes(name, info)?.to_vec();
                Ok(TensorData::new(raw, DType::Q8_0, info.shape.clone()))
            }
            GgmlType::Q4K => {
                let raw = self.tensor_bytes(name, info)?.to_vec();
                Ok(TensorData::new(raw, DType::Q4_K, info.shape.clone()))
            }
            _ => self.tensor(name),
        }
    }

    // ── Weight assembly ──────────────────────────────────────────────────────

    pub fn load_weights(&self, config: &ModelConfig) -> Result<ModelWeights, GgufError> {
        let n = config.num_hidden_layers;

        let embed_tokens = self.tensor("token_embd.weight")?;
        let norm = self.tensor("output_norm.weight")?;
        // Some models tie lm_head with embed_tokens (output.weight absent).
        let lm_head = match self.tensor("output.weight") {
            Ok(weights) => weights,
            Err(GgufError::MissingTensor(_)) => embed_tokens.clone(),
            Err(error) => return Err(error),
        };

        let mut layers = Vec::with_capacity(n);
        for i in 0..n {
            log::info!("[gguf_loader] loading layer {}/{n}", i + 1);
            layers.push(LayerWeights {
                // Norm weights are element-wise scalars — always keep as f16.
                input_layernorm: self.tensor(&format!("blk.{i}.attn_norm.weight"))?,
                post_attention_layernorm: self.tensor(&format!("blk.{i}.ffn_norm.weight"))?,
                // Projection weights: preserve Q8_0/Q4_K for on-device dequant.
                q_proj: self.tensor_raw(&format!("blk.{i}.attn_q.weight"))?,
                k_proj: self.tensor_raw(&format!("blk.{i}.attn_k.weight"))?,
                v_proj: self.tensor_raw(&format!("blk.{i}.attn_v.weight"))?,
                o_proj: self.tensor_raw(&format!("blk.{i}.attn_output.weight"))?,
                gate_proj: self.tensor_raw(&format!("blk.{i}.ffn_gate.weight"))?,
                up_proj: self.tensor_raw(&format!("blk.{i}.ffn_up.weight"))?,
                down_proj: self.tensor_raw(&format!("blk.{i}.ffn_down.weight"))?,
            });
        }

        Ok(ModelWeights {
            config: config.clone(),
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }
}

/// Open a GGUF file, extract its config, and load its model weights.
///
/// Q8_0 and Q4_K projection matrices remain quantized for device-side
/// dequantization. Other supported tensors are converted to f16.
pub fn load_gguf_weights(path: &Path) -> Result<ModelWeights, GgufError> {
    let gguf = GgufFile::open(path)?;
    let config = gguf.extract_config()?;
    gguf.load_weights(&config)
}

// ─── Dequantization implementations ──────────────────────────────────────────

fn deq_f32(data: &[u8], n: usize) -> Vec<f16> {
    data.as_chunks::<4>()
        .0
        .iter()
        .take(n)
        .map(|b| f16::from_f32(f32::from_le_bytes(*b)))
        .collect()
}

fn deq_f16(data: &[u8], n: usize) -> Vec<f16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .take(n)
        .map(|b| f16::from_bits(u16::from_le_bytes(*b)))
        .collect()
}

fn deq_bf16(data: &[u8], n: usize) -> Vec<f16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .take(n)
        .map(|b| f16::from_f32(bf16::from_bits(u16::from_le_bytes(*b)).to_f32()))
        .collect()
}

// Q4_0: [f16 d, u8 qs[16]]  per 32 values
fn deq_q4_0(data: &[u8], n: usize) -> Vec<f16> {
    const B: usize = 32;
    const BY: usize = 18;
    let mut out = Vec::with_capacity(n);
    for blk in data.as_chunks::<BY>().0.iter().take(n / B) {
        let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let start = out.len();
        out.resize(start + B, f16::ZERO);
        let values = &mut out[start..];
        for (index, &q) in blk[2..18].iter().enumerate() {
            values[index] = f16::from_f32(((q & 0xf) as i8 - 8) as f32 * d);
            values[index + B / 2] = f16::from_f32(((q >> 4) as i8 - 8) as f32 * d);
        }
    }
    out
}

// Q4_1: [f16 d, f16 m, u8 qs[16]]  per 32 values
fn deq_q4_1(data: &[u8], n: usize) -> Vec<f16> {
    const B: usize = 32;
    const BY: usize = 20;
    let mut out = Vec::with_capacity(n);
    for blk in data.as_chunks::<BY>().0.iter().take(n / B) {
        let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let m = f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])).to_f32();
        let start = out.len();
        out.resize(start + B, f16::ZERO);
        let values = &mut out[start..];
        for (index, &q) in blk[4..20].iter().enumerate() {
            values[index] = f16::from_f32((q & 0xf) as f32 * d + m);
            values[index + B / 2] = f16::from_f32((q >> 4) as f32 * d + m);
        }
    }
    out
}

// Q8_0: [f16 d, i8 qs[32]]  per 32 values
fn deq_q8_0(data: &[u8], n: usize) -> Vec<f16> {
    const B: usize = 32;
    const BY: usize = 34;
    let mut out = Vec::with_capacity(n);
    for blk in data.as_chunks::<BY>().0.iter().take(n / B) {
        let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        for &q in &blk[2..34] {
            out.push(f16::from_f32(q as i8 as f32 * d));
        }
    }
    out
}

// Q4_K: [f16 d, f16 dmin, u8 scales[12], u8 qs[128]]  per 256 values
fn deq_q4_k(data: &[u8], n: usize) -> Vec<f16> {
    const QK: usize = 256;
    const BY: usize = 144;
    let mut out = Vec::with_capacity(n);
    for blk in data.as_chunks::<BY>().0.iter().take(n / QK) {
        let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])).to_f32();
        let sc = &blk[4..16];
        let qs = &blk[16..144];

        let start = out.len();
        out.resize(start + QK, f16::ZERO);
        let o = &mut out[start..];

        let mut is = 0usize;
        let mut qi = 0usize;
        let mut oi = 0usize;
        for _ in (0..QK).step_by(64) {
            let (s0, m0) = scale_min_k4(is, sc);
            let (s1, m1) = scale_min_k4(is + 1, sc);
            let d1 = d * s0 as f32;
            let m1v = dmin * m0 as f32;
            let d2 = d * s1 as f32;
            let m2v = dmin * m1 as f32;
            for l in 0..32 {
                o[oi + l] = f16::from_f32(d1 * (qs[qi + l] & 0xf) as f32 - m1v);
                o[oi + 32 + l] = f16::from_f32(d2 * (qs[qi + l] >> 4) as f32 - m2v);
            }
            qi += 32;
            is += 2;
            oi += 64;
        }
    }
    out
}

// Q5_K: [f16 d, f16 dmin, u8 scales[12], u8 qh[32], u8 qs[128]]  per 256 values
fn deq_q5_k(data: &[u8], n: usize) -> Vec<f16> {
    const QK: usize = 256;
    const BY: usize = 176;
    let mut out = Vec::with_capacity(n);
    for blk in data.as_chunks::<BY>().0.iter().take(n / QK) {
        let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let dmin = f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])).to_f32();
        let sc = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let start = out.len();
        out.resize(start + QK, f16::ZERO);
        let o = &mut out[start..];

        let mut is = 0usize;
        let mut qi = 0usize;
        let mut oi = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for _ in (0..QK).step_by(64) {
            let (s0, m0) = scale_min_k4(is, sc);
            let (s1, m1) = scale_min_k4(is + 1, sc);
            let d1 = d * s0 as f32;
            let m1v = dmin * m0 as f32;
            let d2 = d * s1 as f32;
            let m2v = dmin * m1 as f32;
            for l in 0..32 {
                let hi0 = if qh[l] & u1 != 0 { 16.0f32 } else { 0.0 };
                let hi1 = if qh[l] & u2 != 0 { 16.0f32 } else { 0.0 };
                o[oi + l] = f16::from_f32(d1 * ((qs[qi + l] & 0xf) as f32 + hi0) - m1v);
                o[oi + 32 + l] = f16::from_f32(d2 * ((qs[qi + l] >> 4) as f32 + hi1) - m2v);
            }
            qi += 32;
            is += 2;
            oi += 64;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
    out
}

// Q6_K: [u8 ql[128], u8 qh[64], i8 scales[16], f16 d]  per 256 values
//
// Matches ggml-quants.c `dequantize_row_q6_K`. There is one scale per 16
// values, so each 128-value half reads 8 of them: value `l + 32 * j` of the
// half (l < 32, j < 4) uses scale `l / 16 + 2 * j`.
fn deq_q6_k(data: &[u8], n: usize) -> Vec<f16> {
    const QK: usize = 256;
    const BY: usize = 210;
    let mut out = Vec::with_capacity(n);
    for blk in data.as_chunks::<BY>().0.iter().take(n / QK) {
        let d = f16::from_bits(u16::from_le_bytes([blk[208], blk[209]])).to_f32();

        let start = out.len();
        out.resize(start + QK, f16::ZERO);

        // Per 128-value half: 64 ql bytes, 32 qh bytes, 8 i8 scales.
        let halves = blk[..128]
            .as_chunks::<64>()
            .0
            .iter()
            .zip(blk[128..192].as_chunks::<32>().0)
            .zip(blk[192..208].as_chunks::<8>().0)
            .zip(out[start..].as_chunks_mut::<128>().0);
        for (((ql, qh), sc), y) in halves {
            for l in 0..32 {
                let is = l / 16;
                let scale = |j: usize| d * f32::from(sc[is + 2 * j] as i8);
                let q1 = i32::from((ql[l] & 0xf) | ((qh[l] & 3) << 4)) - 32;
                let q2 = i32::from((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = f16::from_f32(scale(0) * q1 as f32);
                y[l + 32] = f16::from_f32(scale(1) * q2 as f32);
                y[l + 64] = f16::from_f32(scale(2) * q3 as f32);
                y[l + 96] = f16::from_f32(scale(3) * q4 as f32);
            }
        }
    }
    out
}

// ─── K-quantization scale/min helper ─────────────────────────────────────────
// Matches ggml-quants.c: get_scale_min_k4

#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    enum Meta {
        U32(u32),
        Bool(bool),
        Str(&'static str),
    }

    /// Writes a GGUF v3 file with `entries` as metadata and no tensors.
    fn metadata_only_gguf(name: &str, entries: &[(&str, Meta)]) -> std::path::PathBuf {
        fn put_str(out: &mut Vec<u8>, value: &str) {
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
        }
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (key, value) in entries {
            put_str(&mut out, key);
            match value {
                Meta::U32(v) => {
                    out.extend_from_slice(&(GgufValueType::U32 as u32).to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Meta::Bool(v) => {
                    out.extend_from_slice(&(GgufValueType::Bool as u32).to_le_bytes());
                    out.push(u8::from(*v));
                }
                Meta::Str(v) => {
                    out.extend_from_slice(&(GgufValueType::Str as u32).to_le_bytes());
                    put_str(&mut out, v);
                }
            }
        }
        let path =
            std::env::temp_dir().join(format!("kapsl-loader-{}-{name}.gguf", std::process::id()));
        std::fs::write(&path, out).unwrap();
        path
    }

    #[test]
    fn attention_shape_uses_declared_head_widths_and_causality() {
        // Qwen3-Embedding-0.6B: 1024 / 16 = 64, but its heads are 128 wide.
        let qwen3 = metadata_only_gguf(
            "qwen3",
            &[
                ("general.architecture", Meta::Str("qwen3")),
                ("qwen3.embedding_length", Meta::U32(1024)),
                ("qwen3.attention.head_count", Meta::U32(16)),
                ("qwen3.attention.key_length", Meta::U32(128)),
                ("qwen3.attention.value_length", Meta::U32(128)),
            ],
        );
        let file = GgufFile::open(&qwen3).unwrap();
        assert_eq!(file.attention_head_widths().unwrap(), (128, 128));
        assert!(file.causal_attention());
        drop(file);
        std::fs::remove_file(qwen3).unwrap();

        // bge-small: no declared widths, and the encoder marks itself non-causal.
        let bert = metadata_only_gguf(
            "bert",
            &[
                ("general.architecture", Meta::Str("bert")),
                ("bert.embedding_length", Meta::U32(384)),
                ("bert.attention.head_count", Meta::U32(12)),
                ("bert.attention.causal", Meta::Bool(false)),
            ],
        );
        let file = GgufFile::open(&bert).unwrap();
        assert_eq!(file.attention_head_widths().unwrap(), (32, 32));
        assert!(!file.causal_attention());
        drop(file);
        std::fs::remove_file(bert).unwrap();
    }

    #[test]
    fn reader_reports_truncated_and_overflowing_ranges() {
        let mut truncated = Reader::new(&[1, 2, 3]);
        assert!(matches!(
            truncated.read_bytes(4),
            Err(GgufError::Parse { offset: 0, .. })
        ));

        let mut overflowing = Reader {
            data: &[],
            pos: usize::MAX,
        };
        assert!(matches!(
            overflowing.read_bytes(1),
            Err(GgufError::Parse {
                offset: usize::MAX,
                ..
            })
        ));
    }

    #[test]
    fn q4_0_uses_ggml_low_half_then_high_half_order() {
        let mut block = vec![0_u8; 18];
        block[..2].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        for (index, byte) in block[2..].iter_mut().enumerate() {
            *byte = (((15 - index) as u8) << 4) | index as u8;
        }

        let values = deq_q4_0(&block, 32);
        let decoded: Vec<f32> = values.into_iter().map(f16::to_f32).collect();

        assert_eq!(
            decoded[..16],
            (-8..=7).map(|value| value as f32).collect::<Vec<_>>()
        );
        assert_eq!(
            decoded[16..],
            (-8..=7).rev().map(|value| value as f32).collect::<Vec<_>>()
        );
    }

    #[test]
    fn q4_1_uses_ggml_low_half_then_high_half_order() {
        let mut block = vec![0_u8; 20];
        block[..2].copy_from_slice(&f16::from_f32(2.0).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        for (index, byte) in block[4..].iter_mut().enumerate() {
            *byte = (((15 - index) as u8) << 4) | index as u8;
        }

        let values = deq_q4_1(&block, 32);
        let decoded: Vec<f32> = values.into_iter().map(f16::to_f32).collect();

        assert_eq!(
            decoded[..16],
            (0..16)
                .map(|value| value as f32 * 2.0 + 1.0)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            decoded[16..],
            (0..16)
                .rev()
                .map(|value| value as f32 * 2.0 + 1.0)
                .collect::<Vec<_>>()
        );
    }

    // The K-quant tests below pack blocks the way ggml's `quantize_row_*_ref`
    // functions do and check every value against `d * scale * q (- dmin * min)`
    // for the sub-block it belongs to. All the numbers are exact in f16.

    fn put_f16(out: &mut [u8], value: f32) {
        out.copy_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
    }

    /// Packs eight 6-bit scales and mins the way `quantize_row_q4_K_ref` does.
    fn pack_k4_scales(scales: &[u8; 8], mins: &[u8; 8]) -> [u8; 12] {
        let mut packed = [0_u8; 12];
        for j in 0..8 {
            let (ls, lm) = (scales[j], mins[j]);
            if j < 4 {
                packed[j] = ls;
                packed[j + 4] = lm;
            } else {
                packed[j + 4] = (ls & 0xf) | ((lm & 0xf) << 4);
                packed[j - 4] |= (ls >> 4) << 6;
                packed[j] |= (lm >> 4) << 6;
            }
        }
        packed
    }

    // Distinct 6-bit scales and mins; values >= 16 exercise the two high bits
    // that sub-blocks 4..8 store in the top of bytes 0..8.
    const K4_SCALES: [u8; 8] = [1, 63, 17, 40, 5, 33, 48, 22];
    const K4_MINS: [u8; 8] = [0, 7, 60, 31, 16, 45, 2, 63];

    fn k4_expected(d: f32, dmin: f32, levels: &[u8]) -> Vec<f32> {
        levels
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                let sub = i / 32;
                d * K4_SCALES[sub] as f32 * q as f32 - dmin * K4_MINS[sub] as f32
            })
            .collect()
    }

    #[test]
    fn q4_k_uses_one_scale_and_min_per_32_values() {
        let (d, dmin) = (0.25, 0.5);
        let levels: Vec<u8> = (0..256).map(|i| ((i * 7 + 3) % 16) as u8).collect();

        let mut block = vec![0_u8; 144];
        put_f16(&mut block[0..2], d);
        put_f16(&mut block[2..4], dmin);
        block[4..16].copy_from_slice(&pack_k4_scales(&K4_SCALES, &K4_MINS));
        for (group, qs) in block[16..].as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let base = group * 64;
            for (l, byte) in qs.iter_mut().enumerate() {
                *byte = levels[base + l] | (levels[base + l + 32] << 4);
            }
        }

        let decoded: Vec<f32> = deq_q4_k(&block, 256).into_iter().map(f16::to_f32).collect();
        assert_eq!(decoded, k4_expected(d, dmin, &levels));
    }

    #[test]
    fn q5_k_uses_one_scale_and_min_per_32_values() {
        let (d, dmin) = (0.25, 0.5);
        let levels: Vec<u8> = (0..256).map(|i| ((i * 13 + 5) % 32) as u8).collect();

        let mut block = vec![0_u8; 176];
        put_f16(&mut block[0..2], d);
        put_f16(&mut block[2..4], dmin);
        block[4..16].copy_from_slice(&pack_k4_scales(&K4_SCALES, &K4_MINS));
        let (qh, qs) = block[16..].split_at_mut(32);
        for (group, qs) in qs.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let base = group * 64;
            let (low_bit, high_bit) = (1_u8 << (2 * group), 2_u8 << (2 * group));
            for l in 0..32 {
                let (q1, q2) = (levels[base + l], levels[base + l + 32]);
                if q1 > 15 {
                    qh[l] |= low_bit;
                }
                if q2 > 15 {
                    qh[l] |= high_bit;
                }
                qs[l] = (q1 & 0xf) | ((q2 & 0xf) << 4);
            }
        }

        let decoded: Vec<f32> = deq_q5_k(&block, 256).into_iter().map(f16::to_f32).collect();
        assert_eq!(decoded, k4_expected(d, dmin, &levels));
    }

    /// Packs 256 6-bit levels the way `quantize_row_q6_K_ref` does.
    fn pack_q6_k(levels: &[u8], scales: &[i8; 16], d: f32) -> Vec<u8> {
        let mut block = vec![0_u8; 210];
        let (ql, rest) = block.split_at_mut(128);
        let (qh, rest) = rest.split_at_mut(64);
        let (sc, dst) = rest.split_at_mut(16);
        let halves = ql
            .as_chunks_mut::<64>()
            .0
            .iter_mut()
            .zip(qh.as_chunks_mut::<32>().0);
        for (half, (ql, qh)) in halves.enumerate() {
            let level = |offset: usize| levels[half * 128 + offset];
            for l in 0..32 {
                ql[l] = (level(l) & 0xf) | ((level(l + 64) & 0xf) << 4);
                ql[l + 32] = (level(l + 32) & 0xf) | ((level(l + 96) & 0xf) << 4);
                qh[l] = (level(l) >> 4)
                    | ((level(l + 32) >> 4) << 2)
                    | ((level(l + 64) >> 4) << 4)
                    | ((level(l + 96) >> 4) << 6);
            }
        }
        for (byte, &scale) in sc.iter_mut().zip(scales) {
            *byte = scale as u8;
        }
        put_f16(dst, d);
        block
    }

    #[test]
    fn q6_k_uses_one_scale_per_16_values() {
        // Sixteen distinct scales, negative ones included: a decoder that picks
        // the wrong sub-block's scale cannot produce the expected values.
        let scales: [i8; 16] = [3, -5, 7, -2, 8, -1, 4, -6, 1, -8, 6, -3, 5, -7, 2, -4];
        let blocks = [(0.5_f32, 29_usize, 5_usize), (0.25, 37, 11)];

        let mut data = Vec::new();
        let mut expected = Vec::new();
        for (d, stride, offset) in blocks {
            let levels: Vec<u8> = (0..256)
                .map(|i| ((i * stride + offset) % 64) as u8)
                .collect();
            data.extend(pack_q6_k(&levels, &scales, d));
            expected.extend(
                levels
                    .iter()
                    .enumerate()
                    .map(|(i, &q)| d * scales[i / 16] as f32 * (q as f32 - 32.0)),
            );
        }

        let decoded: Vec<f32> = deq_q6_k(&data, 512).into_iter().map(f16::to_f32).collect();
        assert_eq!(decoded, expected);
    }
}
