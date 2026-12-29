/// `(n_embd, n_ff, n_ubatch, n_ctx, measured compute-buffer bytes)` read from
/// `LlamaContext::device_compute_memory` after the scheduler reserve, on
/// Metal with the kapsl llama.cpp fork, via
/// `tests/gguf_memory_probe.rs`. All rows have n_vocab = 151,936.
#[cfg(feature = "gguf")]
const COMPUTE_BUFFER_MEASUREMENTS: &[(usize, usize, usize, usize, usize)] = &[
    // Qwen2.5-0.5B-Instruct Q4_K_M
    (896, 4864, 544, 65536, 668_252_480),
    (896, 4864, 520, 16384, 638_797_568),
    (896, 4864, 514, 4096, 631_433_920),
    (896, 4864, 136, 16384, 168_126_720),
    (896, 4864, 1032, 16384, 1_267_169_024),
    (896, 4864, 520, 4096, 637_466_368),
    (896, 4864, 520, 65536, 651_577_088),
    // Qwen2.5-3B-Instruct Q4_K_M
    (2048, 11008, 544, 65536, 670_759_232),
    (2048, 11008, 520, 16384, 641_193_728),
    (2048, 11008, 514, 4096, 633_802_432),
    (2048, 11008, 136, 16384, 168_753_408),
    (2048, 11008, 1032, 16384, 1_271_924_480),
    (2048, 11008, 520, 4096, 642_258_688),
    (2048, 11008, 520, 65536, 653_973_248),
];

#[cfg(feature = "gguf")]
#[test]
fn compute_buffer_estimate_covers_measurements_without_wild_overshoot() {
    for &(n_embd, n_ff, n_ubatch, n_ctx, measured) in COMPUTE_BUFFER_MEASUREMENTS {
        let planned = super::estimate_compute_buffer_bytes(super::ComputeBufferShape {
            n_vocab: 151_936,
            n_embd,
            n_ff,
            n_ubatch,
            n_ctx,
        });
        let ratio = planned as f64 / measured as f64;
        assert!(
            planned >= measured,
            "estimate {planned} below measured {measured} \
                 (n_embd={n_embd} n_ubatch={n_ubatch} n_ctx={n_ctx})"
        );
        assert!(
            ratio <= 1.20,
            "estimate {planned} is {ratio:.3}x measured {measured} \
                 (n_embd={n_embd} n_ubatch={n_ubatch} n_ctx={n_ctx})"
        );
    }
}

#[cfg(feature = "gguf")]
#[test]
fn compute_buffer_estimate_scales_with_ubatch_and_never_underflows_the_floor() {
    let shape = |n_ubatch| super::ComputeBufferShape {
        n_vocab: 151_936,
        n_embd: 896,
        n_ff: 4864,
        n_ubatch,
        n_ctx: 4096,
    };
    assert!(
        super::estimate_compute_buffer_bytes(shape(1024))
            > super::estimate_compute_buffer_bytes(shape(512))
    );
    let tiny = super::ComputeBufferShape {
        n_vocab: 1,
        n_embd: 1,
        n_ff: 1,
        n_ubatch: 1,
        n_ctx: 1,
    };
    assert_eq!(super::estimate_compute_buffer_bytes(tiny), 64 * 1024 * 1024);
}

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
use super::gguf_external_kv_block_count;
use super::{
    gguf_cpu_threads, gguf_cross_session_prefix_cache_opt_in, gguf_shared_kv_topology,
    highest_priority_index, planned_gguf_request_kv_bytes, tokens_until_context_is_full,
    GgufServingConfig,
};
#[cfg(feature = "gguf-external-kv")]
use super::{GgufExternalKvPool, GgufExternalKvPoolGeometry};
use kapsl_kv_abi::KvCachePolicy;
#[cfg(feature = "gguf-external-kv")]
use llama_cpp_sys_2::{llama_kapsl_kv_pool_desc, LLAMA_KAPSL_KV_DTYPE_F16};
#[cfg(feature = "gguf-external-kv")]
use std::ffi::c_void;
#[cfg(feature = "gguf-external-kv")]
use std::sync::Arc;
use std::time::Duration;

#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
#[test]
fn external_kv_block_counter_is_available_for_every_shared_pool_build() {
    let counter: fn(usize, GgufServingConfig, usize) -> usize = gguf_external_kv_block_count;
    std::hint::black_box(counter);
}

#[cfg(feature = "gguf-external-kv")]
unsafe extern "C" fn external_test_reserve(
    _user_data: *mut c_void,
    _session_id: u64,
    _tokens_needed: u32,
    _block_table_device_out: *mut *mut u32,
    _blocks_out: *mut u32,
) -> bool {
    true
}

#[cfg(feature = "gguf-external-kv")]
unsafe extern "C" fn external_test_commit(
    _user_data: *mut c_void,
    _block_table_device_out: *mut *mut u32,
) -> bool {
    true
}

#[cfg(feature = "gguf-external-kv")]
unsafe extern "C" fn external_test_release(_user_data: *mut c_void, _sequence_id: u64) {}

#[cfg(feature = "gguf-external-kv")]
fn external_test_geometry() -> GgufExternalKvPoolGeometry {
    GgufExternalKvPoolGeometry {
        device_id: 2,
        requested_blocks: 64,
        block_size_tokens: 16,
        num_layers: 8,
        num_kv_heads: 4,
        key_head_dim: 64,
        value_head_dim: 64,
        max_sequences: 3,
        max_blocks_per_sequence: 32,
        model_fingerprint: 0xA11CE,
    }
}

#[cfg(feature = "gguf-external-kv")]
fn external_test_descriptor(geometry: GgufExternalKvPoolGeometry) -> llama_kapsl_kv_pool_desc {
    llama_kapsl_kv_pool_desc {
        user_data: std::ptr::dangling_mut::<c_void>(),
        device_id: geometry.device_id as u32,
        block_size: geometry.block_size_tokens as u32,
        num_blocks: geometry.requested_blocks as u32,
        num_kv_heads: geometry.num_kv_heads as u32,
        head_dim: geometry.key_head_dim as u32,
        dtype: LLAMA_KAPSL_KV_DTYPE_F16,
        device_base: std::ptr::dangling_mut::<c_void>(),
        block_table_device: std::ptr::dangling_mut::<u32>(),
        block_table_layer_stride: geometry.max_blocks_per_sequence as u32,
        n_layers: geometry.num_layers as u32,
        max_blocks_per_seq: geometry.max_blocks_per_sequence as u32,
        block_table_seq_stride: geometry
            .num_layers
            .saturating_mul(geometry.max_blocks_per_sequence)
            as u32,
        n_seq_slots: geometry.max_sequences as u32,
        model_fingerprint: geometry.model_fingerprint,
        reserve: Some(external_test_reserve),
        reserve_seq: Some(external_test_reserve),
        commit_seq: Some(external_test_commit),
        release: Some(external_test_release),
        touch: None,
        reserve_prefix: None,
        promote_prefix: None,
        needs_restore: None,
    }
}

#[cfg(feature = "gguf-external-kv")]
#[test]
fn external_kv_descriptor_accepts_exact_runtime_geometry() {
    let geometry = external_test_geometry();
    let descriptor = external_test_descriptor(geometry);
    let pool = unsafe {
        GgufExternalKvPool::from_raw_on_ordinal(
            geometry,
            descriptor,
            Box::new(()),
            Arc::new(|| 4096),
            geometry.device_id,
        )
    }
    .expect("valid runtime-owned descriptor");
    assert_eq!((pool.usage_bytes)(), 4096);
    pool.topology.validate().expect("valid derived topology");
}

#[cfg(feature = "gguf-cuda")]
#[test]
fn weights_are_keyed_and_charged_per_device() {
    use super::{gguf_allocation_id, gguf_weights_key};
    let path = std::path::Path::new("/models/qwen.gguf");
    // Replicas of one model on different GPUs must not share a loaded model
    // (it lives on one GPU) nor an allocation id (each device is charged).
    assert_ne!(gguf_weights_key(path, 0), gguf_weights_key(path, 1));
    assert_ne!(gguf_allocation_id(path, 0), gguf_allocation_id(path, 1));
    // Replicas on one device still share.
    assert_eq!(gguf_weights_key(path, 1), gguf_weights_key(path, 1));
    assert_eq!(gguf_allocation_id(path, 1), gguf_allocation_id(path, 1));
    assert!(gguf_allocation_id(path, 1).starts_with("llama-gguf:"));
}

#[cfg(feature = "gguf-external-kv")]
#[test]
fn external_kv_descriptor_reaches_llama_cpp_with_the_cuda_ordinal() {
    // Engine device 2 is CUDA ordinal 0 (CUDA_VISIBLE_DEVICES=2): the
    // descriptor is validated against the engine id, then llama.cpp gets 0.
    let geometry = external_test_geometry();
    assert_eq!(geometry.device_id, 2);
    let descriptor = external_test_descriptor(geometry);
    assert_eq!(descriptor.device_id, 2);
    let pool = unsafe {
        GgufExternalKvPool::from_raw_on_ordinal(
            geometry,
            descriptor,
            Box::new(()),
            Arc::new(|| 0),
            0,
        )
    }
    .expect("valid runtime-owned descriptor");
    assert_eq!(pool.desc.device_id, 0);
    // A descriptor that names another engine device is still refused.
    let mut other = external_test_descriptor(geometry);
    other.device_id = 0;
    assert!(unsafe {
        GgufExternalKvPool::from_raw_on_ordinal(geometry, other, Box::new(()), Arc::new(|| 0), 0)
    }
    .is_err());
}

#[cfg(feature = "gguf-external-kv")]
#[test]
fn external_kv_descriptor_rejects_geometry_or_sequence_contract_mismatch() {
    let geometry = external_test_geometry();
    let mut wrong_geometry = external_test_descriptor(geometry);
    wrong_geometry.head_dim += 1;
    assert!(unsafe {
        GgufExternalKvPool::from_raw(geometry, wrong_geometry, Box::new(()), Arc::new(|| 0))
    }
    .is_err());

    let mut missing_sequence_callbacks = external_test_descriptor(geometry);
    missing_sequence_callbacks.reserve_seq = None;
    assert!(unsafe {
        GgufExternalKvPool::from_raw(
            geometry,
            missing_sequence_callbacks,
            Box::new(()),
            Arc::new(|| 0),
        )
    }
    .is_err());
}

#[test]
fn highest_priority_index_prefers_lowest_value_then_earliest() {
    // Empty → None.
    assert_eq!(highest_priority_index(std::iter::empty()), None);

    // Single element.
    assert_eq!(highest_priority_index([3u8]), Some(0));

    // Latency-critical (0) jumps ahead of throughput (1), regardless of
    // arrival order.
    assert_eq!(highest_priority_index([1u8, 1, 0, 1]), Some(2));

    // Ties on priority break toward the earliest arrival (FIFO within a
    // level): two 0s at indices 1 and 3 → picks 1.
    assert_eq!(highest_priority_index([2u8, 0, 1, 0]), Some(1));

    // All equal → front (pure FIFO fallback).
    assert_eq!(highest_priority_index([5u8, 5, 5]), Some(0));
}

#[test]
fn generation_stops_where_the_context_is_full() {
    // 10 prompt tokens leave 90 free positions, and the last token is never
    // fed back.
    assert_eq!(tokens_until_context_is_full(500, 10, Some(100)), 91);
    assert_eq!(tokens_until_context_is_full(91, 10, Some(100)), 91);
    assert_eq!(tokens_until_context_is_full(20, 10, Some(100)), 20);
    // A prompt that fills the context still gets its first token.
    assert_eq!(tokens_until_context_is_full(500, 100, Some(100)), 1);
    assert_eq!(tokens_until_context_is_full(0, 10, Some(100)), 0);
    // A recurrent state does not grow with the tokens.
    assert_eq!(tokens_until_context_is_full(500, 10, None), 500);
}

#[test]
fn cpu_threads_come_only_from_a_positive_setting() {
    for unset in [None, Some(""), Some("0"), Some("-2"), Some("all")] {
        assert_eq!(gguf_cpu_threads(unset), None, "{unset:?}");
    }
    assert_eq!(gguf_cpu_threads(Some("12")), Some(12));
    assert_eq!(gguf_cpu_threads(Some(" 3 ")), Some(3));
}

#[test]
fn cross_session_prefix_cache_requires_explicit_opt_in() {
    for disabled in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("no"),
        Some("off"),
    ] {
        assert!(!gguf_cross_session_prefix_cache_opt_in(disabled));
    }
    for enabled in [Some("1"), Some("true"), Some("YES"), Some(" on ")] {
        assert!(gguf_cross_session_prefix_cache_opt_in(enabled));
    }
}

fn test_config(
    ctx_per_seq: u32,
    max_concurrent: usize,
    prefill_chunk_size: usize,
) -> GgufServingConfig {
    GgufServingConfig {
        max_concurrent,
        ctx_per_seq,
        queue_delay: Duration::ZERO,
        prefill_chunk_size,
        exact_prompt_kv_reuse: false,
        kv_bytes_per_cell: 0,
        uses_state_space_memory: false,
    }
}

#[test]
fn gguf_batch_capacity_tracks_prefill_chunk_instead_of_full_ctx() {
    let config = test_config(2048, 1, 512);

    assert_eq!(config.total_ctx(), 2048);
    assert_eq!(config.n_batch(), 513);
}

#[test]
fn gguf_batch_capacity_reserves_decode_slots_for_all_sequences() {
    let config = test_config(4096, 8, 128);

    assert_eq!(config.total_ctx(), 32_768);
    assert_eq!(config.n_batch(), 136);
}

#[test]
fn shared_kv_request_plan_reserves_one_sequence_not_all_slots() {
    // Qwen2.5-0.5B: 24 layers, 2 KV heads, 64-dim K/V in f16.
    let bytes_per_cell = 24 * 2 * (64 + 64) * std::mem::size_of::<u16>();
    let one_full_context = 2048 * bytes_per_cell;
    let planned = planned_gguf_request_kv_bytes(0, 2048, 2048, 16, bytes_per_cell);

    assert_eq!(planned, one_full_context);
    assert_eq!(one_full_context, 24 * 1024 * 1024);
    assert_ne!(planned, 32 * one_full_context);
}

#[test]
fn shared_kv_request_plan_rounds_blocks_and_exposes_pool_overflow() {
    let bytes_per_cell = 12_288;

    assert_eq!(
        planned_gguf_request_kv_bytes(17, 1, 2048, 16, bytes_per_cell),
        32 * bytes_per_cell,
    );
    // Do not clamp an oversized request to the physical pool: returning
    // the true requirement lets runtime admission reject it before decode.
    assert_eq!(
        planned_gguf_request_kv_bytes(2048, 512, 2048, 16, bytes_per_cell),
        2048 * bytes_per_cell,
    );
}

#[test]
fn shared_kv_bridge_reports_backend_neutral_cache_groups() {
    let swa_layers = [false, true, false, true];
    let topology = gguf_shared_kv_topology(
        0x1234,
        swa_layers.len(),
        16,
        8,
        128,
        Some((&swa_layers, 4096)),
    );

    topology.validate().expect("valid neutral topology");
    assert_eq!(topology.model_fingerprint, "llama-gguf:0000000000001234");
    assert_eq!(topology.cache_groups.len(), 2);
    assert_eq!(topology.cache_groups[0].layers.len(), 2);
    assert_eq!(
        topology.cache_groups[1].policy,
        KvCachePolicy::SlidingWindow {
            window_tokens: 4096
        }
    );
}

// ── shared-KV architecture guard (classify_shared_kv_support) ──────────────

use super::classify_shared_kv_support;

/// Build the `has_key` closure over a fixed set of architecture-scoped
/// metadata keys → values, mirroring how `gguf_shared_kv_disable_reason`
/// prefixes lookups with `<arch>.`.
fn classify_swa(arch: &str, n_swa: u32, allow_swa: bool, keys: &[(&str, &str)]) -> Option<String> {
    let has_key = |suffix: &str| keys.iter().any(|(k, _)| *k == suffix);
    classify_shared_kv_support(arch, n_swa, allow_swa, has_key)
}

fn classify(arch: &str, n_swa: u32, keys: &[(&str, &str)]) -> Option<String> {
    classify_swa(arch, n_swa, false, keys)
}

#[test]
fn shared_kv_allows_plain_causal_transformer() {
    // Qwen2 / TinyLlama-style: uniform KV, no SWA, no latent/recurrent state.
    assert!(classify("qwen2", 0, &[("attention.head_count_kv", "8")]).is_none());
}

#[test]
fn shared_kv_rejects_unknown_architecture() {
    assert!(classify("", 0, &[]).is_some());
}

#[test]
fn shared_kv_rejects_standard_sliding_window() {
    // Gemma 2: llama.cpp loads the window from the GGUF key (default 4096).
    let reason = classify("gemma2", 4096, &[("attention.sliding_window", "4096")])
        .expect("SWA model must be rejected");
    assert!(reason.contains("sliding-window"), "reason: {reason}");
}

#[test]
fn shared_kv_allows_a_window_key_that_llama_cpp_turned_off() {
    // Phi-3 / Phi-4 GGUFs carry `phi3.attention.sliding_window`, but
    // llama.cpp's phi3 loader disables Phi SWA (swa_type = NONE, n_swa = 0)
    // and runs full attention, which the shared pool serves. Refusing it made
    // phi-4-mini fail to load on the CUDA pack.
    assert!(classify("phi3", 0, &[("attention.sliding_window", "262144")]).is_none());
    assert!(classify_swa("phi3", 0, true, &[("attention.sliding_window", "2048")]).is_none());
}

#[test]
fn shared_kv_rejects_chunked_attention_without_metadata_key() {
    // Llama 4 hard-codes swa_type=CHUNKED / n_swa=8192 when the
    // `attention.sliding_window` key is absent — only n_swa catches it.
    let reason = classify("llama4", 8192, &[]).expect("chunked-attention model must be rejected");
    assert!(reason.contains("n_swa=8192"), "reason: {reason}");
}

#[test]
fn shared_kv_rejects_multi_head_latent_attention() {
    let reason = classify("deepseek2", 0, &[("attention.kv_lora_rank", "512")])
        .expect("MLA model must be rejected");
    assert!(reason.contains("latent"), "reason: {reason}");
}

#[test]
fn shared_kv_rejects_recurrent_and_hybrid_state_space() {
    for (arch, key) in [
        ("mamba", "ssm.state_size"),
        ("jamba", "ssm.conv_kernel"),
        ("rwkv6", "wkv.head_size"),
    ] {
        let reason =
            classify(arch, 0, &[(key, "16")]).unwrap_or_else(|| panic!("{arch} must be rejected"));
        assert!(reason.contains("recurrent/hybrid"), "reason: {reason}");
    }
}

// ── state-space memory detection (feeds KV metrics, Phase 3) ────────────────

use super::gguf_uses_state_space_memory;

#[test]
fn state_space_memory_detected_by_any_ssm_or_wkv_key() {
    let has = |present: &'static [&'static str]| move |suffix: &str| present.contains(&suffix);
    assert!(gguf_uses_state_space_memory(has(&["ssm.state_size"])));
    assert!(gguf_uses_state_space_memory(has(&["ssm.conv_kernel"])));
    assert!(gguf_uses_state_space_memory(has(&["wkv.head_size"])));
    // Hybrid archs (Jamba/Granite) carry both attention and ssm keys.
    assert!(gguf_uses_state_space_memory(has(&[
        "attention.head_count",
        "ssm.state_size"
    ])));
}

#[test]
fn state_space_memory_not_detected_for_plain_attention() {
    assert!(!gguf_uses_state_space_memory(has_none));
    let has = |present: &'static [&'static str]| move |suffix: &str| present.contains(&suffix);
    assert!(!gguf_uses_state_space_memory(has(&[
        "attention.head_count",
        "attention.sliding_window"
    ])));
}

fn has_none(_: &str) -> bool {
    false
}

#[test]
fn shared_kv_sliding_window_key_value_zero_is_not_swa() {
    // A present-but-zero window is not SWA (n_swa is the source of truth and
    // is 0 here).
    assert!(classify("qwen2", 0, &[("attention.sliding_window", "0")]).is_none());
}

#[test]
fn shared_kv_allow_swa_admits_verified_gemma_family_only() {
    // Phase 1 opt-in admits SWA only for the quality-verified Gemma family.
    assert!(classify_swa(
        "gemma2",
        4096,
        true,
        &[("attention.sliding_window", "4096")]
    )
    .is_none());
    assert!(classify_swa("gemma3", 8192, true, &[]).is_none());
}

#[test]
fn shared_kv_allow_swa_still_gates_unverified_families() {
    // Even with the opt-in set, non-allowlisted SWA archs stay native:
    // cohere2 regresses (NoPE), llama4 is not eval-verified yet.
    assert!(classify_swa(
        "cohere2",
        4096,
        true,
        &[("attention.sliding_window", "4096")]
    )
    .is_some());
    assert!(classify_swa("llama4", 8192, true, &[]).is_some());
}

#[test]
fn shared_kv_allow_swa_still_rejects_recurrent_and_mla() {
    // The SWA opt-in must not admit architectures the kernel cannot serve.
    assert!(classify_swa("deepseek2", 0, true, &[("attention.kv_lora_rank", "512")]).is_some());
    assert!(classify_swa("mamba", 0, true, &[("ssm.state_size", "16")]).is_some());
}

// ── SWA windowed KV ring math (Phase 2) ─────────────────────────────────────

use super::{swa_window_blocks, windowed_layer_capacity};

#[test]
fn swa_window_blocks_covers_window_plus_ubatch() {
    // Gemma3 1B defaults: n_swa=512, n_batch=512+32, block_size=16.
    assert_eq!(swa_window_blocks(512, 544, 16), 67);
    // Gemma2: n_swa=4096.
    assert_eq!(swa_window_blocks(4096, 544, 16), 291);
    // Degenerate block size clamps to 1.
    assert_eq!(swa_window_blocks(4, 2, 0), 7);
}

#[test]
fn windowed_layer_capacity_caps_only_windowed_layers() {
    assert_eq!(windowed_layer_capacity(500, Some(67)), 67);
    assert_eq!(windowed_layer_capacity(50, Some(67)), 50);
    assert_eq!(windowed_layer_capacity(500, None), 500);
}

/// The ring must never recycle a block that any live query can still read.
///
/// Brute-force the invariant behind `swa_window_blocks`: after writing up
/// to position `p_max`, every query in the current ubatch
/// (`p_max - n_ubatch + 1 ..= p_max`) must find all keys in its standard
/// window (`p - n_swa + 1 ..= p`, the loosest of the three window types)
/// in logical blocks whose ring slot has not been overwritten — i.e.
/// within the last `window_blocks` logical blocks written.
#[test]
fn swa_window_ring_never_recycles_live_blocks() {
    for &(block_size, n_swa, n_ubatch) in &[
        (4usize, 6usize, 3usize),
        (4, 8, 8),
        (16, 512, 544),
        (16, 4096, 544),
        (1, 5, 2),
        (7, 13, 29),
    ] {
        let wb = swa_window_blocks(n_swa, n_ubatch, block_size);
        for p_max in 0..(4 * (n_swa + n_ubatch) + 64) {
            let newest_block = p_max / block_size;
            for p in p_max.saturating_sub(n_ubatch - 1)..=p_max {
                let win_start = p.saturating_sub(n_swa - 1);
                let oldest_live_block = win_start / block_size;
                assert!(
                    oldest_live_block + wb > newest_block,
                    "recycled live block: bs={block_size} n_swa={n_swa} \
                         n_ubatch={n_ubatch} wb={wb} p_max={p_max} p={p}"
                );
            }
        }
    }
}

/// The block-table ring mapping (`pos % ring_len`) must keep all blocks in
/// any `window_blocks`-sized span of logical positions distinct, and reuse
/// exactly the slot from one ring revolution ago.
#[test]
fn swa_ring_mapping_wraps_without_collisions() {
    let wb = 5usize;
    let ring: Vec<u32> = (100..100 + wb as u32).collect();
    let entry = |pos: usize| ring[pos % ring.len()];
    for start in 0..3 * wb {
        let span: Vec<u32> = (start..start + wb).map(entry).collect();
        let mut dedup = span.clone();
        dedup.sort_unstable();
        dedup.dedup();
        assert_eq!(dedup.len(), wb, "collision within one window span");
    }
    for pos in wb..4 * wb {
        assert_eq!(
            entry(pos),
            entry(pos - wb),
            "slot not reused after one revolution"
        );
    }
}

// ── SSM recurrent-state checkpoint cache (Phase 4) ──────────────────────

use super::{SsmStateCache, SsmStateEntry};
use llama_cpp_2::token::LlamaToken;

fn toks(ids: &[i32]) -> Vec<LlamaToken> {
    ids.iter().copied().map(LlamaToken).collect()
}

/// Insert an entry directly, bypassing the size/eviction policy, so lookup
/// tests don't depend on insert behavior.
fn put(cache: &mut SsmStateCache, hash: u64, n_tokens: usize, bytes: usize) {
    cache.total_bytes += bytes;
    cache.entries.insert(
        hash,
        SsmStateEntry {
            n_tokens,
            data: vec![0u8; bytes],
            last_used: cache.tick,
        },
    );
}

#[test]
fn ssm_prefix_hashes_chain_and_align_to_chunks() {
    let cache = SsmStateCache::new(4, 1 << 20, 1 << 20);
    let a = cache.prefix_hashes(&toks(&[1, 2, 3, 4, 5, 6, 7, 8, 9]));
    // 9 tokens, chunk 4 -> checkpoints at 4 and 8 only.
    assert_eq!(a.len(), 2);
    // Shared prefix -> shared leading hash; divergence changes the rest.
    let b = cache.prefix_hashes(&toks(&[1, 2, 3, 4, 99, 6, 7, 8]));
    assert_eq!(a[0], b[0]);
    assert_ne!(a[1], b[1]);
}

#[test]
fn ssm_lookup_picks_longest_strict_prefix_checkpoint() {
    let mut cache = SsmStateCache::new(4, 1 << 20, 1 << 20);
    let prompt = toks(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    let hashes = cache.prefix_hashes(&prompt);
    put(&mut cache, hashes[0], 4, 10);
    put(&mut cache, hashes[1], 8, 10);

    // Longest checkpoint (8) is a strict prefix of the 9-token prompt.
    assert_eq!(cache.lookup_longest(&hashes, 9), Some((hashes[1], 8)));

    // For an 8-token prompt the position-8 checkpoint covers the WHOLE
    // prompt: no token would remain to decode for first-token logits, so
    // the shorter checkpoint must win.
    assert_eq!(cache.lookup_longest(&hashes, 8), Some((hashes[0], 4)));

    // Unrelated prompt: no hit.
    let other = cache.prefix_hashes(&toks(&[9, 9, 9, 9, 9, 9, 9, 9, 9]));
    assert_eq!(cache.lookup_longest(&other, 9), None);
}

#[test]
fn ssm_insert_evicts_lru_and_caps_entry_size() {
    let mut cache = SsmStateCache::new(4, 100, 60);

    // Oversized entry (> max_entry_bytes) is refused outright.
    cache.insert(1, 4, vec![0u8; 61]);
    assert!(!cache.contains(1));

    cache.insert(2, 4, vec![0u8; 50]);
    cache.insert(3, 8, vec![0u8; 40]);
    assert_eq!(cache.total_bytes, 90);

    // Touch entry 2 so entry 3 becomes the LRU victim.
    let hashes = [2u64];
    assert!(cache.lookup_longest(&hashes, 5).is_some());

    cache.insert(4, 4, vec![0u8; 30]);
    assert!(cache.contains(2), "recently used entry evicted");
    assert!(
        !cache.contains(3),
        "LRU entry survived over-capacity insert"
    );
    assert!(cache.contains(4));
    assert_eq!(cache.total_bytes, 80);
}

#[test]
fn ssm_insert_refreshes_existing_entry_without_double_count() {
    let mut cache = SsmStateCache::new(4, 100, 100);
    cache.insert(7, 4, vec![0u8; 40]);
    cache.insert(7, 4, vec![0u8; 40]);
    assert_eq!(cache.total_bytes, 40);
    cache.remove(7);
    assert_eq!(cache.total_bytes, 0);
    assert!(!cache.contains(7));
}

#[test]
fn ssm_session_matches_longest_strict_token_prefix() {
    let mut cache = SsmStateCache::new(4, 1 << 20, 1 << 20);
    // A session holds up to two snapshots at arbitrary positions: the
    // post-prompt state and the post-retirement state.
    cache.insert_session("s1", toks(&[1, 2, 3, 4, 5]), vec![0u8; 10]);
    cache.insert_session("s1", toks(&[1, 2, 3, 4, 5, 6, 7]), vec![0u8; 10]);

    // Next turn resends the full history: the longer snapshot wins.
    let hit = cache.session_match("s1", &toks(&[1, 2, 3, 4, 5, 6, 7, 8, 9]));
    assert_eq!(hit.map(|(_, n)| n), Some(7));

    // Reply-seam retokenization drift kills only the longer snapshot; the
    // post-prompt one still matches.
    let hit = cache.session_match("s1", &toks(&[1, 2, 3, 4, 5, 99, 7, 8, 9]));
    assert_eq!(hit.map(|(_, n)| n), Some(5));

    // Identical prompt (no token left to decode): miss.
    assert_eq!(
        cache
            .session_match("s1", &toks(&[1, 2, 3, 4, 5, 6, 7]))
            .map(|(_, n)| n),
        Some(5)
    );
    assert_eq!(cache.session_match("s1", &toks(&[1, 2, 3, 4, 5])), None);
    // Unknown session: miss.
    assert_eq!(
        cache.session_match("s2", &toks(&[1, 2, 3, 4, 5, 6, 7, 8])),
        None
    );
}

#[test]
fn ssm_session_slots_cap_and_share_byte_budget_with_checkpoints() {
    let mut cache = SsmStateCache::new(4, 100, 100);
    cache.insert_session("s1", toks(&[1, 2]), vec![0u8; 20]);
    cache.insert_session("s1", toks(&[1, 2, 3]), vec![0u8; 20]);
    assert_eq!(cache.total_bytes, 40);
    // Third snapshot exceeds the per-session slot cap: the oldest goes.
    cache.insert_session("s1", toks(&[1, 2, 3, 4]), vec![0u8; 20]);
    assert_eq!(cache.total_bytes, 40);
    assert!(!cache.session_is_current("s1", &toks(&[1, 2])));
    assert!(cache.session_is_current("s1", &toks(&[1, 2, 3])));
    assert!(cache.session_is_current("s1", &toks(&[1, 2, 3, 4])));
    // Re-inserting an identical snapshot only refreshes it.
    cache.insert_session("s1", toks(&[1, 2, 3, 4]), vec![0u8; 20]);
    assert_eq!(cache.total_bytes, 40);

    // A chunk checkpoint overflowing the shared budget evicts session
    // snapshots (LRU across both kinds) — only as many as needed: the
    // refreshed [1,2,3,4] snapshot survives at exactly full budget.
    cache.insert(11, 4, vec![0u8; 80]);
    assert!(cache.contains(11));
    assert!(!cache.session_is_current("s1", &toks(&[1, 2, 3])));
    assert!(cache.session_is_current("s1", &toks(&[1, 2, 3, 4])));
    assert_eq!(cache.total_bytes, 100);

    // And a session insert can evict LRU chunk checkpoints in turn.
    cache.insert_session("s2", toks(&[9, 9]), vec![0u8; 70]);
    assert!(!cache.contains(11));
    assert!(cache.session_is_current("s2", &toks(&[9, 9])));
    assert_eq!(cache.total_bytes, 70);
}
