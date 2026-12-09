//! Environment settings that size the KV pool, and the KV bytes a
//! model is planned to hold.

use half::f16;
use kapsl_engine_api::EngineError;
use kapsl_loader::gguf_loader::GgufFile;
use kapsl_loader::ModelConfig;
use std::path::Path;

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
}

fn parse_byte_size(value: &str) -> Option<usize> {
    let lower = value.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    let (number, multiplier) = if let Some(number) = lower.strip_suffix("gib") {
        (number, 1024usize.pow(3))
    } else if let Some(number) = lower.strip_suffix("mib") {
        (number, 1024usize.pow(2))
    } else if let Some(number) = lower.strip_suffix("gb") {
        (number, 1000usize.pow(3))
    } else if let Some(number) = lower.strip_suffix("mb") {
        (number, 1000usize.pow(2))
    } else if let Some(number) = lower.strip_suffix('b') {
        (number, 1)
    } else {
        (lower.as_str(), 1)
    };
    number
        .trim()
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_mul(multiplier))
}

fn env_byte_size(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| parse_byte_size(&v))
        .filter(|v| *v > 0)
}

fn kv_max_ctx(config: &ModelConfig) -> usize {
    env_usize("KAPSL_KV_MAX_CTX")
        .unwrap_or(config.max_position_embeddings)
        .min(config.max_position_embeddings)
        .max(1)
}

pub(super) fn kv_pool_block_count(config: &ModelConfig, block_size: usize) -> usize {
    let num_layers = config.num_hidden_layers.max(1);
    if let Some(blocks) = env_usize("KAPSL_GGUF_NATIVE_KV_POOL_BLOCKS") {
        return blocks.max(num_layers);
    }

    let bytes_per_block = 2usize
        .saturating_mul(config.num_kv_heads())
        .saturating_mul(block_size)
        .saturating_mul(config.head_dim())
        .saturating_mul(std::mem::size_of::<f16>());
    if let Some(bytes) = env_byte_size("KAPSL_GGUF_NATIVE_KV_POOL_BYTES") {
        return (bytes / bytes_per_block.max(1)).max(num_layers);
    }
    if let Some(mib) = env_usize("KAPSL_GGUF_NATIVE_KV_POOL_MIB") {
        let bytes = mib.saturating_mul(1024 * 1024);
        return (bytes / bytes_per_block.max(1)).max(num_layers);
    }

    let max_sequences = env_usize("KAPSL_GGUF_NATIVE_KV_POOL_SEQS").unwrap_or(8);
    let blocks_per_sequence = kv_max_ctx(config).div_ceil(block_size);
    num_layers
        .saturating_mul(max_sequences.max(1))
        .saturating_mul(blocks_per_sequence.max(1))
}

pub(super) fn planned_kv_bytes(model_path: &Path) -> Result<usize, EngineError> {
    let file = GgufFile::open(model_path)
        .map_err(|error| EngineError::backend(format!("read GGUF metadata: {error}")))?;
    let config = file
        .extract_config()
        .map_err(|error| EngineError::backend(format!("read GGUF config: {error}")))?;
    let block_size = 16usize;
    Ok(kv_pool_block_count(&config, block_size)
        .saturating_mul(2)
        .saturating_mul(config.num_kv_heads())
        .saturating_mul(block_size)
        .saturating_mul(config.head_dim())
        .saturating_mul(std::mem::size_of::<f16>()))
}
