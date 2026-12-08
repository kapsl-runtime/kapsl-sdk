//! What the environment and the model package configure: safe-load,
//! host threads, the BOS token, decode profiling, device KV, byte sizes
//! and the decode bucket granularity.

use crate::model_paths::find_model_asset;
use std::path::Path;
use std::sync::OnceLock;
use tokenizers::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SafeLoadSetting {
    ForceOn,
    ForceOff,
    Auto,
}

pub(super) fn parse_safe_load_setting(value: &serde_json::Value) -> Option<SafeLoadSetting> {
    if let Some(enabled) = value.as_bool() {
        return Some(if enabled {
            SafeLoadSetting::ForceOn
        } else {
            SafeLoadSetting::ForceOff
        });
    }
    let value = value.as_str()?.trim().to_ascii_lowercase();
    match value.as_str() {
        "1" | "true" | "on" | "yes" => Some(SafeLoadSetting::ForceOn),
        "0" | "false" | "off" | "no" => Some(SafeLoadSetting::ForceOff),
        "auto" => Some(SafeLoadSetting::Auto),
        _ => None,
    }
}

/// Intra-op threads the host gives each ONNX Runtime session, as
/// `KAPSL_ORT_INTRA_OP_THREADS` states them. A package that sets
/// `hardware_requirements.intra_op_threads` keeps its own value.
pub(super) fn parse_host_intra_op_threads(value: Option<&str>) -> Option<usize> {
    value
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|threads| *threads > 0)
}

pub(super) fn parse_safe_load_env_setting(value: &str) -> Option<SafeLoadSetting> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(SafeLoadSetting::ForceOn),
        "0" | "false" | "off" | "no" => Some(SafeLoadSetting::ForceOff),
        "auto" => Some(SafeLoadSetting::Auto),
        _ => None,
    }
}

pub(super) fn normalize_metadata_safe_load_setting(setting: SafeLoadSetting) -> SafeLoadSetting {
    match setting {
        SafeLoadSetting::ForceOn => SafeLoadSetting::Auto,
        other => other,
    }
}

pub(super) fn tokenizer_add_bos_token(model_path: &Path) -> Option<bool> {
    let path = find_model_asset(model_path, "tokenizer_config.json")?;
    let file = std::fs::File::open(path).ok()?;
    serde_json::from_reader::<_, serde_json::Value>(file)
        .ok()?
        .get("add_bos_token")?
        .as_bool()
}

pub(super) fn tokenizer_declared_bos_token_id(
    model_path: &Path,
    tokenizer: &Tokenizer,
) -> Option<u32> {
    if let Some(path) = find_model_asset(model_path, "tokenizer_config.json") {
        if let Ok(file) = std::fs::File::open(path) {
            if let Ok(config) = serde_json::from_reader::<_, serde_json::Value>(file) {
                let bos_token = config.get("bos_token").and_then(|value| {
                    value
                        .as_str()
                        .or_else(|| value.get("content").and_then(serde_json::Value::as_str))
                });
                if let Some(id) = bos_token.and_then(|token| tokenizer.token_to_id(token)) {
                    return Some(id);
                }
            }
        }
    }

    let path = find_model_asset(model_path, "tokenizer.json")?;
    let file = std::fs::File::open(path).ok()?;
    let tokenizer_json = serde_json::from_reader::<_, serde_json::Value>(file).ok()?;
    let single = tokenizer_json
        .get("post_processor")?
        .get("single")?
        .as_array()?;
    single.iter().find_map(|entry| {
        let token = entry.get("SpecialToken")?.get("id")?.as_str()?;
        let normalized = token.to_ascii_lowercase();
        (normalized == "<s>" || normalized.contains("bos") || normalized.contains("begin"))
            .then(|| tokenizer.token_to_id(token))
            .flatten()
    })
}

pub(super) fn resolve_prepend_bos_token_id(
    configured_bos_token_id: Option<u32>,
    add_bos_token: Option<bool>,
) -> Option<u32> {
    match add_bos_token {
        Some(false) => None,
        // Preserve the existing config.json fallback for packages that predate
        // tokenizer_config.json, while honoring models that explicitly enable BOS.
        Some(true) | None => configured_bos_token_id,
    }
}

pub(super) fn env_var_alias(primary: &str, legacy: &str) -> Option<String> {
    std::env::var(primary)
        .or_else(|_| std::env::var(legacy))
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub(super) fn llm_decode_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("KAPSL_LLM_PROFILE_DECODE")
            .ok()
            .map(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false)
    })
}

/// Device-resident ONNX KV is enabled automatically when the runtime has
/// installed its CUDA pool as the ORT environment allocator. Keep an escape
/// hatch for models whose exported present tensors are not full-history KV.
pub(super) fn onnx_device_kv_enabled() -> bool {
    std::env::var("KAPSL_LLM_ONNX_DEVICE_KV")
        .ok()
        .and_then(|value| match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Some(true),
            "0" | "false" | "no" | "off" => Some(false),
            _ => None,
        })
        .unwrap_or(true)
}

pub(super) fn parse_byte_size(value: &str) -> Option<usize> {
    let lower = value.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }

    let (number, multiplier) = if let Some(number) = lower.strip_suffix("gib") {
        (number, 1024usize.pow(3))
    } else if let Some(number) = lower.strip_suffix("mib") {
        (number, 1024usize.pow(2))
    } else if let Some(number) = lower.strip_suffix("kib") {
        (number, 1024usize)
    } else if let Some(number) = lower.strip_suffix("gb") {
        (number, 1000usize.pow(3))
    } else if let Some(number) = lower.strip_suffix("mb") {
        (number, 1000usize.pow(2))
    } else if let Some(number) = lower.strip_suffix("kb") {
        (number, 1000usize)
    } else if let Some(number) = lower.strip_suffix('b') {
        (number, 1usize)
    } else {
        (lower.as_str(), 1usize)
    };

    number
        .trim()
        .parse::<usize>()
        .ok()
        .and_then(|parsed| parsed.checked_mul(multiplier))
}

pub(super) fn parse_byte_size_json(value: &serde_json::Value) -> Option<usize> {
    match value {
        serde_json::Value::Number(number) => number.as_u64().and_then(|v| usize::try_from(v).ok()),
        serde_json::Value::String(text) => parse_byte_size(text),
        _ => None,
    }
}

pub(super) fn llm_decode_bucket_granularity() -> usize {
    static GRANULARITY: OnceLock<usize> = OnceLock::new();
    *GRANULARITY.get_or_init(|| {
        std::env::var("KAPSL_LLM_DECODE_BUCKET_GRANULARITY")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|value| *value > 1)
            .unwrap_or(1)
    })
}

pub(super) fn round_up_to_granularity(value: usize, granularity: usize) -> usize {
    if value == 0 || granularity <= 1 {
        return value;
    }
    value
        .saturating_add(granularity - 1)
        .checked_div(granularity)
        .unwrap_or(0)
        .saturating_mul(granularity)
}
