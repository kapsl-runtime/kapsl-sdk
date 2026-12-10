//! Tests for the GGUF reader and its dequantization of quantized blocks.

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
