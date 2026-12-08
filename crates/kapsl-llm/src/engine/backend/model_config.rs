//! What a model package configures for the runtime: the prompt template,
//! sampling defaults and special tokens read from its manifest, tokenizer
//! and generation files, and the host KV bytes it plans before loading.

use crate::model_paths::{find_model_asset, find_model_root};
use crate::prompt_adapter::{
    chat_template_from_explicit_name, chat_template_from_model_identifiers,
    chat_template_from_template_source, ChatPromptTemplate,
};
use crate::sequence::SamplingParams;
use serde_json::Value;
use std::fs;
use std::path::Path;

#[derive(Clone)]
pub(super) struct ModelRuntimeConfig {
    pub(super) prompt_template: Option<ChatPromptTemplate>,
    pub(super) sampling: SamplingParams,
}

pub(super) fn default_sampling_params() -> SamplingParams {
    SamplingParams {
        max_tokens: 512,
        min_tokens: 0,
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        stop_token_ids: Vec::new(),
        repetition_penalty: 1.15,
        seed: None,
    }
}

/// Estimate KV bytes that are physically materialized while the model loads.
/// Dense/device KV stays request-elastic; paged host KV owns its full backing
/// vectors immediately, so it must appear in the pre-load authority plan.
pub(super) fn planned_host_kv_backing_bytes(model_path: &Path, block_cap: Option<usize>) -> usize {
    const DEFAULT_LAYERS: usize = 32;
    const DEFAULT_HEADS: usize = 32;
    const DEFAULT_HEAD_DIM: usize = 128;
    const DEFAULT_MAX_SEQ_LEN: usize = 4096;

    let model_config =
        find_model_asset(model_path, "config.json").and_then(|path| read_json(&path));
    let metadata = read_json(&find_model_root(model_path).join("metadata.json"));
    let llm = metadata
        .as_ref()
        .and_then(|value| value.get("metadata"))
        .and_then(|value| value.get("llm"));
    let kv = llm.and_then(|value| value.get("kv_cache"));

    let from_json = |value: Option<&Value>, keys: &[&str]| {
        keys.iter().find_map(|key| {
            value
                .and_then(|value| value.get(*key))
                .and_then(Value::as_u64)
                .filter(|value| *value > 0)
                .map(|value| value as usize)
        })
    };
    let layers = from_json(llm, &["num_layers"])
        .or_else(|| from_json(model_config.as_ref(), &["num_hidden_layers", "n_layer"]))
        .unwrap_or(DEFAULT_LAYERS);
    let attention_heads = from_json(model_config.as_ref(), &["num_attention_heads", "n_head"])
        .unwrap_or(DEFAULT_HEADS);
    let kv_heads = from_json(llm, &["num_kv_heads", "num_key_value_heads"])
        .or_else(|| {
            from_json(
                model_config.as_ref(),
                &["num_key_value_heads", "num_attention_heads", "n_head"],
            )
        })
        .unwrap_or(attention_heads);
    let head_dim = from_json(llm, &["head_dim"])
        .or_else(|| from_json(model_config.as_ref(), &["head_dim"]))
        .or_else(|| {
            from_json(model_config.as_ref(), &["hidden_size", "n_embd"])
                .map(|hidden| hidden / attention_heads.max(1))
        })
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_HEAD_DIM);
    let max_seq_len = from_json(llm, &["max_sequence_length", "max_seq_len"])
        .or_else(|| {
            from_json(
                model_config.as_ref(),
                &["max_position_embeddings", "n_positions"],
            )
        })
        .unwrap_or(DEFAULT_MAX_SEQ_LEN);

    let env_usize = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
    };
    let mode = std::env::var("KAPSL_LLM_KV_CACHE_MODE")
        .ok()
        .or_else(|| {
            kv.and_then(|value| value.get("mode"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "dense".to_string());
    let block_size = env_usize("KAPSL_LLM_KV_CACHE_BLOCK_SIZE")
        .or_else(|| from_json(kv, &["block_size"]))
        .unwrap_or(16);
    let total_blocks = env_usize("KAPSL_LLM_KV_CACHE_TOTAL_BLOCKS")
        .or_else(|| from_json(kv, &["total_blocks"]))
        .unwrap_or(2048);
    let total_blocks = block_cap
        .filter(|cap| *cap > 0)
        .map_or(total_blocks, |cap| total_blocks.min(cap));
    let dense_free_list_cap = env_usize("KAPSL_LLM_KV_FREE_LIST_CAP")
        .or_else(|| {
            kv.and_then(|value| value.get("dense_free_list_cap"))
                .and_then(Value::as_u64)
                .map(|value| value as usize)
        })
        .unwrap_or(0);
    let bytes_per_token = layers
        .saturating_mul(kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<half::f16>());

    if mode.eq_ignore_ascii_case("paged") {
        total_blocks
            .saturating_mul(block_size)
            .saturating_mul(bytes_per_token)
    } else {
        dense_free_list_cap
            .saturating_mul(max_seq_len)
            .saturating_mul(bytes_per_token)
    }
}

fn read_json(path: &Path) -> Option<Value> {
    let content = fs::read_to_string(path).ok()?;
    serde_json::from_str(&content).ok()
}

pub(super) fn extract_bos_token(tokenizer_json: &Value) -> Option<String> {
    let post_processor = tokenizer_json.get("post_processor")?;
    if let Some(single) = post_processor.get("single").and_then(|v| v.as_array()) {
        if let Some(first) = single.first() {
            if let Some(id) = first
                .get("SpecialToken")
                .and_then(|v| v.get("id"))
                .and_then(|v| v.as_str())
            {
                return Some(id.to_string());
            }
        }
    }
    post_processor
        .get("special_tokens")
        .and_then(|v| v.as_object())
        .and_then(|map| map.keys().next())
        .map(|k| k.to_string())
}

fn extract_added_token_content_by_id(tokenizer_json: &Value, token_id: u32) -> Option<String> {
    tokenizer_json
        .get("added_tokens")
        .and_then(|v| v.as_array())
        .and_then(|tokens| {
            tokens.iter().find_map(|entry| {
                let id = entry.get("id").and_then(|v| v.as_u64())? as u32;
                if id != token_id {
                    return None;
                }
                entry
                    .get("content")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            })
        })
}

pub(super) fn extract_tag(template: &str, label: &str) -> Option<String> {
    let label_lower = label.to_ascii_lowercase();
    let mut search_start = 0usize;
    while let Some(found) = template[search_start..].find('<') {
        let start = search_start + found;
        let rest = &template[start..];
        let end_rel = rest.find('>')?;
        let end = start + end_rel;
        let tag = &template[start..=end];
        if tag.to_ascii_lowercase().contains(&label_lower) {
            return Some(tag.to_string());
        }
        search_start = end + 1;
    }
    None
}

pub(super) fn load_model_runtime_config(model_path: &Path) -> ModelRuntimeConfig {
    let mut config = ModelRuntimeConfig {
        prompt_template: None,
        sampling: default_sampling_params(),
    };

    let mut cfg_json: Option<Value> = None;
    let manifest_llm_json = read_manifest_llm_metadata(model_path);
    let manifest_model_identifiers = read_manifest_model_identifiers(model_path);
    if let Some(gen_path) = find_model_asset(model_path, "generation_config.json") {
        if let Some(gen) = read_json(&gen_path) {
            if let Some(temp) = gen.get("temperature").and_then(|v| v.as_f64()) {
                config.sampling.temperature = temp as f32;
            }
            if let Some(max_new) = gen.get("max_new_tokens").and_then(|v| v.as_u64()) {
                if max_new > 0 {
                    config.sampling.max_tokens = max_new as usize;
                }
            } else if let Some(max_len) = gen.get("max_length").and_then(|v| v.as_u64()) {
                if max_len > 0 {
                    config.sampling.max_tokens = max_len as usize;
                }
            }
            if let Some(top_p) = gen.get("top_p").and_then(|v| v.as_f64()) {
                config.sampling.top_p = top_p as f32;
            }
            if let Some(top_k) = gen.get("top_k").and_then(|v| v.as_u64()) {
                config.sampling.top_k = top_k as usize;
            }
            if let Some(penalty) = gen.get("repetition_penalty").and_then(|v| v.as_f64()) {
                config.sampling.repetition_penalty = penalty as f32;
            }
            let mut stop_ids = Vec::new();

            let mut push_stop_id = |id: u64| {
                let id = id as u32;
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            };

            if let Some(ids) = gen.get("eos_token_ids").and_then(|v| v.as_array()) {
                for id in ids {
                    if let Some(val) = id.as_u64() {
                        push_stop_id(val);
                    }
                }
            }

            // HF configs may encode eos_token_id as either a scalar or an array.
            if let Some(eos_token_id) = gen.get("eos_token_id") {
                if let Some(eos) = eos_token_id.as_u64() {
                    push_stop_id(eos);
                } else if let Some(ids) = eos_token_id.as_array() {
                    for id in ids {
                        if let Some(val) = id.as_u64() {
                            push_stop_id(val);
                        }
                    }
                }
            }
            if let Some(bos) = gen.get("bos_token_id").and_then(|v| v.as_u64()) {
                push_stop_id(bos);
            }
            if !stop_ids.is_empty() {
                config.sampling.stop_token_ids = stop_ids;
            }
        }
    }

    if let Some(cfg_path) = find_model_asset(model_path, "config.json") {
        if let Some(cfg) = read_json(&cfg_path) {
            cfg_json = Some(cfg.clone());
        }
    }

    let template_path = find_model_asset(model_path, "chat_template.jinja");
    let template_text = template_path
        .as_ref()
        .and_then(|p| fs::read_to_string(p).ok());

    let tokenizer_path = find_model_asset(model_path, "tokenizer.json");
    let tokenizer_json = tokenizer_path.as_ref().and_then(|p| read_json(p));
    let tokenizer_config_json = find_model_asset(model_path, "tokenizer_config.json")
        .as_ref()
        .and_then(|p| read_json(p));
    let embedded_chat_template = tokenizer_config_json
        .as_ref()
        .and_then(tokenizer_config_chat_template);

    if config.sampling.stop_token_ids.is_empty() {
        if let Some(cfg) = cfg_json.as_ref() {
            let mut stop_ids = Vec::new();

            let mut push_stop_id = |id: u64| {
                let id = id as u32;
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            };

            // HF config.json may encode eos_token_id as either a scalar or an array.
            if let Some(eos_token_id) = cfg.get("eos_token_id") {
                if let Some(eos) = eos_token_id.as_u64() {
                    push_stop_id(eos);
                } else if let Some(ids) = eos_token_id.as_array() {
                    for id in ids {
                        if let Some(val) = id.as_u64() {
                            push_stop_id(val);
                        }
                    }
                }
            }

            if let Some(bos) = cfg.get("bos_token_id").and_then(|v| v.as_u64()) {
                push_stop_id(bos);
            }

            if !stop_ids.is_empty() {
                config.sampling.stop_token_ids = stop_ids;
            }
        }
    }

    // Added special tokens are not user-visible when the tokenizer decodes
    // with skip_special_tokens=true. Treat them like the configured EOS ids so
    // min_tokens suppresses them instead of counting an invisible token toward
    // the requested output floor.
    if let Some(tokenizer) = tokenizer_json.as_ref() {
        if let Some(added_tokens) = tokenizer.get("added_tokens").and_then(|v| v.as_array()) {
            for entry in added_tokens {
                if entry.get("special").and_then(|v| v.as_bool()) != Some(true) {
                    continue;
                }
                let Some(id) = entry.get("id").and_then(|v| v.as_u64()) else {
                    continue;
                };
                let id = id as u32;
                if !config.sampling.stop_token_ids.contains(&id) {
                    config.sampling.stop_token_ids.push(id);
                }
            }
        }
    }

    if template_text.is_some() {
        let think_suffix = template_text
            .as_deref()
            .filter(|t| t.contains("<think>"))
            .map(|_| "<think>\n".to_string())
            .unwrap_or_default();

        let template_uses_role_header_format = template_text
            .as_deref()
            .map(|t| {
                t.contains("<|start_header_id|>")
                    && t.contains("<|end_header_id|>")
                    && t.contains("<|eot_id|>")
            })
            .unwrap_or(false);

        if template_uses_role_header_format {
            // Role-header templates use:
            //   <|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n...<|eot_id|>
            //   <|start_header_id|>assistant<|end_header_id|>\n\n
            let bos_token_id = cfg_json
                .as_ref()
                .and_then(|cfg| cfg.get("bos_token_id"))
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            let bos_token = bos_token_id
                .and_then(|id| {
                    tokenizer_json
                        .as_ref()
                        .and_then(|tok| extract_added_token_content_by_id(tok, id))
                })
                .unwrap_or_default();

            config.prompt_template = Some(ChatPromptTemplate::Boundary {
                prefix: format!("{}<|start_header_id|>user<|end_header_id|>\n\n", bos_token),
                suffix: format!(
                    "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{}",
                    think_suffix
                ),
            });
        } else {
            let bos_token_id = cfg_json
                .as_ref()
                .and_then(|cfg| cfg.get("bos_token_id"))
                .and_then(|v| v.as_u64())
                .map(|v| v as u32);
            let bos_token = tokenizer_json
                .as_ref()
                .and_then(extract_bos_token)
                .or_else(|| {
                    bos_token_id.and_then(|id| {
                        tokenizer_json
                            .as_ref()
                            .and_then(|tok| extract_added_token_content_by_id(tok, id))
                    })
                })
                .unwrap_or_default();

            let user_tag = template_text
                .as_deref()
                .and_then(|t| extract_tag(t, "User"))
                .unwrap_or_else(|| "<|user|>".to_string());
            let assistant_tag = template_text
                .as_deref()
                .and_then(|t| extract_tag(t, "Assistant"))
                .unwrap_or_else(|| "<|assistant|>".to_string());

            config.prompt_template = Some(ChatPromptTemplate::Boundary {
                prefix: format!("{}{}", bos_token, user_tag),
                suffix: format!("{}{}", assistant_tag, think_suffix),
            });
        }
    } else if let Some(template) =
        embedded_chat_template.and_then(chat_template_from_template_source)
    {
        config.prompt_template = Some(template);
    } else {
        config.prompt_template = prompt_template_from_manifest_or_config(
            manifest_llm_json.as_ref(),
            cfg_json.as_ref(),
            &manifest_model_identifiers,
        );
    }

    config
}

fn read_manifest_llm_metadata(model_path: &Path) -> Option<Value> {
    let meta_path = find_model_root(model_path).join("metadata.json");
    read_json(&meta_path).and_then(|meta| meta.get("metadata").and_then(|m| m.get("llm")).cloned())
}

fn read_manifest_model_identifiers(model_path: &Path) -> Vec<String> {
    let meta_path = find_model_root(model_path).join("metadata.json");
    let Some(meta) = read_json(&meta_path) else {
        return Vec::new();
    };
    ["project_name", "model_type"]
        .into_iter()
        .filter_map(|key| json_string_field(&meta, key).map(str::to_string))
        .collect()
}

fn json_string_field<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(|v| v.as_str()).map(str::trim)
}

fn tokenizer_config_chat_template(config: &Value) -> Option<&str> {
    let template = config.get("chat_template")?;
    template
        .as_str()
        .or_else(|| template.get("default").and_then(Value::as_str))
}

fn prompt_template_from_manifest_or_config(
    llm_meta: Option<&Value>,
    cfg_json: Option<&Value>,
    manifest_identifiers: &[String],
) -> Option<ChatPromptTemplate> {
    if let Some(llm) = llm_meta {
        for key in ["chat_template", "prompt_template", "model_family"] {
            if let Some(template) =
                json_string_field(llm, key).and_then(chat_template_from_explicit_name)
            {
                return Some(template);
            }
        }
    }

    let mut identifiers = manifest_identifiers.to_vec();
    if let Some(cfg) = cfg_json {
        if let Some(name_or_path) = json_string_field(cfg, "_name_or_path") {
            identifiers.push(name_or_path.to_string());
        }
        if let Some(model_type) = json_string_field(cfg, "model_type") {
            identifiers.push(model_type.to_string());
        }
        if let Some(architectures) = cfg.get("architectures").and_then(|v| v.as_array()) {
            identifiers.extend(
                architectures
                    .iter()
                    .filter_map(|v| v.as_str())
                    .map(str::to_string),
            );
        }
    }

    chat_template_from_model_identifiers(identifiers.iter().map(String::as_str))
}
