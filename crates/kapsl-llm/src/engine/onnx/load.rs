//! Loading a model: metadata and environment settings, the session
//! builder for the chosen provider with its fallbacks, pipeline stages,
//! the inputs and outputs each session declares, KV geometry detection
//! and the KV cache it sizes.

use crate::allocation_scope::DeviceAllocationClass;
use crate::engine::{
    configure_adapter_session, ensure_external_data_near_model, env_var_alias,
    fastest_llm_auto_provider, has_dot_external_data, infer_kv_layout, llm_provider_available,
    normalize_metadata_safe_load_setting, onnx_device_kv_enabled, parse_byte_size,
    parse_byte_size_json, parse_host_intra_op_threads, parse_safe_load_env_setting,
    parse_safe_load_setting, resolve_prepend_bos_token_id, resolve_stage_path,
    tokenizer_add_bos_token, tokenizer_declared_bos_token_id, validate_scoped_device_provider,
    LLMEngine, PipelineStage, SafeLoadSetting, DEFAULT_HEAD_DIM, DEFAULT_NUM_HEADS,
    DEFAULT_NUM_LAYERS, MAX_SEQ_LEN,
};
use crate::kv_cache::{KvCache, KvCacheConfig, KvCacheMode, KvEvictionPolicy};
use crate::model_paths::{find_model_asset, find_model_root};
use crate::onnx_session::OnnxSessionContext;
use kapsl_core::ProviderPolicy;
use kapsl_engine_api::EngineError;
use ort::ep::ExecutionProvider;
#[cfg(target_os = "windows")]
use ort::execution_providers::DirectMLExecutionProvider;
use ort::execution_providers::{
    CUDAExecutionProvider, CoreMLExecutionProvider, OpenVINOExecutionProvider,
    ROCmExecutionProvider, TensorRTExecutionProvider,
};
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::tensor::TensorElementType;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::Tokenizer;

type SessionIo = (
    HashSet<String>,
    HashMap<String, Vec<i64>>,
    HashMap<String, TensorElementType>,
    HashSet<String>,
);

fn capture_session_io(session: &Session) -> SessionIo {
    let mut input_names = HashSet::new();
    let mut input_shapes = HashMap::new();
    let mut input_types = HashMap::new();
    for input in session.inputs() {
        let name = input.name().to_string();
        input_names.insert(name.clone());
        let shape = match input.dtype() {
            ort::value::ValueType::Tensor { ty, shape, .. } => {
                input_types.insert(name.clone(), *ty);
                shape.iter().copied().collect()
            }
            _ => vec![],
        };
        input_shapes.insert(name, shape);
    }

    let mut output_names = HashSet::new();
    for output in session.outputs() {
        output_names.insert(output.name().to_string());
    }

    (input_names, input_shapes, input_types, output_names)
}

impl LLMEngine {
    /// Load model and capture its input names and shapes. Detect KV geometry
    /// (num_layers, num_heads, head_dim) from declared inputs when possible and
    /// reinitialize kv_cache accordingly.
    pub async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        if !model_path.exists() {
            return Err(EngineError::backend(format!(
                "Model file does not exist: {}",
                model_path.display()
            )));
        }

        self.model_path = Some(model_path.to_path_buf());
        self.coreml_cpu_fallback_attempted = false;
        // Release values from a previously loaded session before replacing it.
        // Each value owns a live ORT/GpuDevicePool allocation.
        self.device_kv_cache.clear();
        self.device_kv_enabled = false;
        // Reset to default each load; metadata and model capabilities may override.
        self.use_kv_cache = true;
        let model_root = find_model_root(model_path);
        ensure_external_data_near_model(model_path, &model_root);
        let mut metadata_disable_kv_cache = false;
        let mut metadata_safe_load: Option<SafeLoadSetting> = None;
        let mut preferred_provider: Option<String> = None;
        let mut preferred_device_id: i32 = 0;
        let mut optimization_level: GraphOptimizationLevel = GraphOptimizationLevel::Level2;
        let mut preferred_intra_threads: Option<usize> = parse_host_intra_op_threads(
            std::env::var("KAPSL_ORT_INTRA_OP_THREADS").ok().as_deref(),
        );
        let mut kv_cache_config = KvCacheConfig::default();
        let mut pipeline_stage_files: Vec<String> = Vec::new();
        // Manifest hints for model architecture — used as fallbacks when ONNX / config.json
        // detection doesn't find geometry, and to right-size max_seq_len.
        let mut manifest_num_layers: Option<usize> = None;
        let mut manifest_num_kv_heads: Option<usize> = None;
        let mut manifest_head_dim: Option<usize> = None;
        let mut manifest_max_seq_len: Option<usize> = None;
        let mut manifest_vocab_size: Option<usize> = None;
        let mut manifest_max_session_tokens: Option<usize> = None;
        let mut trt_model_settings = crate::trt_profile::ModelProfileSettings::default();
        let mut decode_model_file: Option<String> = None;
        let mut kv_admission_soft_limit_bytes: Option<usize> = None;
        let mut kv_admission_hard_limit_bytes: Option<usize> = None;

        let meta_path = model_root.join("metadata.json");
        if let Ok(file) = std::fs::File::open(meta_path) {
            if let Ok(meta) = serde_json::from_reader::<_, serde_json::Value>(file) {
                if let Some(hr) = meta.get("hardware_requirements") {
                    preferred_provider = hr
                        .get("preferred_provider")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                    preferred_device_id =
                        hr.get("device_id").and_then(|v| v.as_i64()).unwrap_or(0) as i32;

                    if let Some(opt) = hr.get("graph_optimization_level").and_then(|v| v.as_str()) {
                        optimization_level = match opt.to_lowercase().as_str() {
                            "none" | "disabled" => GraphOptimizationLevel::Disable,
                            "basic" | "level1" => GraphOptimizationLevel::Level1,
                            "extended" | "level2" => GraphOptimizationLevel::Level2,
                            "all" | "level3" => GraphOptimizationLevel::Level3,
                            _ => GraphOptimizationLevel::Level2,
                        };
                    }
                    if let Some(t) = hr.get("intra_op_threads").and_then(|v| v.as_u64()) {
                        if t > 0 {
                            preferred_intra_threads = Some(t as usize);
                        }
                    }
                }

                let disable = meta
                    .get("metadata")
                    .and_then(|m| m.get("llm"))
                    .and_then(|m| m.get("disable_kv_cache"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if disable {
                    metadata_disable_kv_cache = true;
                }
                let safe_load_value = meta
                    .get("metadata")
                    .and_then(|m| m.get("llm"))
                    .and_then(|m| m.get("safe_load"));
                if let Some(value) = safe_load_value {
                    metadata_safe_load = parse_safe_load_setting(value);
                    if metadata_safe_load.is_none() {
                        log::warn!("Unknown metadata.llm.safe_load value; expected bool or 'auto'");
                    }
                }
                if let Some(value) = meta
                    .get("metadata")
                    .and_then(|m| m.get("llm"))
                    .and_then(|m| m.get("decode_model_file"))
                    .and_then(|v| v.as_str())
                {
                    let trimmed = value.trim();
                    if !trimmed.is_empty() {
                        decode_model_file = Some(trimmed.to_string());
                    }
                }

                if let Some(kv) = meta
                    .get("metadata")
                    .and_then(|m| m.get("llm"))
                    .and_then(|m| m.get("kv_cache"))
                {
                    if let Some(mode) = kv.get("mode").and_then(|v| v.as_str()) {
                        match mode.to_ascii_lowercase().as_str() {
                            "paged" => kv_cache_config.mode = KvCacheMode::Paged,
                            "dense" => kv_cache_config.mode = KvCacheMode::Dense,
                            other => {
                                log::warn!("Unknown kv_cache mode '{}', defaulting to dense", other)
                            }
                        }
                    }
                    if let Some(block_size) = kv.get("block_size").and_then(|v| v.as_u64()) {
                        if block_size > 0 {
                            kv_cache_config.block_size = block_size as usize;
                        }
                    }
                    if let Some(total_blocks) = kv.get("total_blocks").and_then(|v| v.as_u64()) {
                        if total_blocks > 0 {
                            kv_cache_config.total_blocks = total_blocks as usize;
                        }
                    }
                    if let Some(eviction) = kv.get("eviction").and_then(|v| v.as_str()) {
                        match eviction.to_ascii_lowercase().as_str() {
                            "none" => kv_cache_config.eviction_policy = KvEvictionPolicy::None,
                            "lru" | "lru_inactive" => {
                                kv_cache_config.eviction_policy = KvEvictionPolicy::LruInactive
                            }
                            other => log::warn!(
                                "Unknown kv_cache eviction policy '{}', defaulting to none",
                                other
                            ),
                        }
                    }
                    if let Some(v) = kv.get("initial_seq_len").and_then(|v| v.as_u64()) {
                        if v > 0 {
                            kv_cache_config.initial_seq_len = v as usize;
                        }
                    }
                    if let Some(v) = kv.get("dense_free_list_cap").and_then(|v| v.as_u64()) {
                        kv_cache_config.dense_free_list_cap = v as usize;
                    }
                    if let Some(bits) = kv.get("tq_compression_bits").and_then(|v| v.as_u64()) {
                        if (2..=4).contains(&bits) {
                            kv_cache_config.tq_compression_bits = Some(bits as u8);
                        } else {
                            log::warn!(
                                "Invalid tq_compression_bits {} in metadata (must be 2, 3, or 4); ignoring",
                                bits
                            );
                        }
                    }
                    if let Some(v) = kv
                        .get("admission_soft_limit_bytes")
                        .and_then(parse_byte_size_json)
                    {
                        if v > 0 {
                            kv_admission_soft_limit_bytes = Some(v);
                        }
                    }
                    if let Some(v) = kv
                        .get("admission_hard_limit_bytes")
                        .and_then(parse_byte_size_json)
                    {
                        if v > 0 {
                            kv_admission_hard_limit_bytes = Some(v);
                        }
                    }
                }

                if let Some(stages) = meta
                    .get("metadata")
                    .and_then(|m| m.get("llm"))
                    .and_then(|m| m.get("pipeline"))
                    .and_then(|m| m.get("stages"))
                    .and_then(|v| v.as_array())
                {
                    for stage in stages {
                        if let Some(name) = stage.as_str() {
                            pipeline_stage_files.push(name.to_string());
                        }
                    }
                }

                let llm_meta = meta.get("metadata").and_then(|m| m.get("llm"));
                if let Some(llm) = llm_meta {
                    if let Some(v) = llm.get("num_layers").and_then(|v| v.as_u64()) {
                        if v > 0 {
                            manifest_num_layers = Some(v as usize);
                        }
                    }
                    if let Some(v) = llm
                        .get("num_kv_heads")
                        .or_else(|| llm.get("num_key_value_heads"))
                        .and_then(|v| v.as_u64())
                    {
                        if v > 0 {
                            manifest_num_kv_heads = Some(v as usize);
                        }
                    }
                    if let Some(v) = llm.get("head_dim").and_then(|v| v.as_u64()) {
                        if v > 0 {
                            manifest_head_dim = Some(v as usize);
                        }
                    }
                    if let Some(v) = llm
                        .get("max_sequence_length")
                        .or_else(|| llm.get("max_seq_len"))
                        .and_then(|v| v.as_u64())
                    {
                        if v > 0 {
                            manifest_max_seq_len = Some(v as usize);
                        }
                    }
                    if let Some(v) = llm.get("vocab_size").and_then(|v| v.as_u64()) {
                        if v > 0 {
                            manifest_vocab_size = Some(v as usize);
                        }
                    }
                    if let Some(trt) = llm.get("tensorrt") {
                        trt_model_settings =
                            crate::trt_profile::ModelProfileSettings::from_json(trt);
                    }
                    if let Some(v) = llm.get("max_session_tokens").and_then(|v| v.as_u64()) {
                        if v > 0 {
                            manifest_max_session_tokens = Some(v as usize);
                        }
                    }
                }
            }
        }

        if let Some(provider) = &self.provider_override {
            preferred_provider = Some(provider.clone());
        }
        if let Some(device_id) = self.device_id_override {
            preferred_device_id = device_id;
        }
        if self.provider_override.is_some() || self.device_id_override.is_some() {
            log::info!(
                "LLM using overridden device selection: provider={:?}, device_id={}",
                preferred_provider,
                preferred_device_id
            );
        }
        if self.provider_override.is_none() && ProviderPolicy::from_env().uses_fastest() {
            let provider_is_cpu_or_missing = preferred_provider
                .as_deref()
                .map(|provider| provider.trim().eq_ignore_ascii_case("cpu"))
                .unwrap_or(true);
            if provider_is_cpu_or_missing {
                let fastest = fastest_llm_auto_provider().to_string();
                if fastest != "cpu" {
                    log::info!(
                        "LLM auto-selecting fastest provider `{}` (set KAPSL_PROVIDER_POLICY=manifest to keep package provider)",
                        fastest
                    );
                }
                preferred_provider = Some(fastest);
            }
        }
        let scoped_device_provider = self.allocation_scope_provider.is_some();
        if scoped_device_provider {
            validate_scoped_device_provider(preferred_provider.as_deref())?;
        }
        if let Some(provider) = preferred_provider.as_ref() {
            if !scoped_device_provider
                && self.onnx_session_configurator.is_none()
                && !llm_provider_available(provider)
            {
                log::warn!(
                    "Requested LLM provider `{}` is unavailable, falling back to CPU",
                    provider
                );
                preferred_provider = Some("cpu".to_string());
            }
        }
        if preferred_provider
            .as_deref()
            .map(|provider| {
                matches!(
                    provider.trim().to_ascii_lowercase().as_str(),
                    "coreml" | "metal"
                )
            })
            .unwrap_or(false)
            && has_dot_external_data(model_path)
        {
            log::warn!(
                "Model uses `{}` external tensor data; forcing CPU because CoreML may fail to resolve this layout.",
                model_path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .map(|name| format!("{name}.data"))
                    .unwrap_or_else(|| "model .data".to_string())
            );
            preferred_provider = Some("cpu".to_string());
        }

        if let Some(mode) = env_var_alias("KAPSL_LLM_KV_CACHE_MODE", "KAPSL_LLM_KV_CACHE_MODE") {
            match mode.to_ascii_lowercase().as_str() {
                "paged" => kv_cache_config.mode = KvCacheMode::Paged,
                "dense" => kv_cache_config.mode = KvCacheMode::Dense,
                other => log::warn!(
                    "Unknown KAPSL_LLM_KV_CACHE_MODE '{}', using metadata/default",
                    other
                ),
            }
        }
        if let Some(block_size) = env_var_alias(
            "KAPSL_LLM_KV_CACHE_BLOCK_SIZE",
            "KAPSL_LLM_KV_CACHE_BLOCK_SIZE",
        ) {
            if let Ok(parsed) = block_size.parse::<usize>() {
                if parsed > 0 {
                    kv_cache_config.block_size = parsed;
                }
            }
        }
        if let Some(total_blocks) = env_var_alias(
            "KAPSL_LLM_KV_CACHE_TOTAL_BLOCKS",
            "KAPSL_LLM_KV_CACHE_TOTAL_BLOCKS",
        ) {
            if let Ok(parsed) = total_blocks.parse::<usize>() {
                if parsed > 0 {
                    kv_cache_config.total_blocks = parsed;
                }
            }
        }
        // Apply per-replica block cap set by the auto-scaler. The env var above
        // acts as an absolute override; this cap is a soft upper bound that the
        // auto-scaler uses to distribute the block budget across replicas.
        if let Some(cap) = self.kv_blocks_cap {
            if cap > 0 && kv_cache_config.total_blocks > cap {
                log::info!(
                    "KV cache total_blocks reduced from {} to {} (per-replica cap)",
                    kv_cache_config.total_blocks,
                    cap,
                );
                kv_cache_config.total_blocks = cap;
            }
        }
        if let Some(eviction) =
            env_var_alias("KAPSL_LLM_KV_CACHE_EVICTION", "KAPSL_LLM_KV_CACHE_EVICTION")
        {
            match eviction.to_ascii_lowercase().as_str() {
                "none" => kv_cache_config.eviction_policy = KvEvictionPolicy::None,
                "lru" | "lru_inactive" => {
                    kv_cache_config.eviction_policy = KvEvictionPolicy::LruInactive
                }
                other => log::warn!(
                    "Unknown KAPSL_LLM_KV_CACHE_EVICTION '{}', using metadata/default",
                    other
                ),
            }
        }
        if let Some(v) = env_var_alias(
            "KAPSL_LLM_KV_INITIAL_SEQ_LEN",
            "KAPSL_LLM_KV_INITIAL_SEQ_LEN",
        ) {
            if let Ok(parsed) = v.parse::<usize>() {
                if parsed > 0 {
                    kv_cache_config.initial_seq_len = parsed;
                }
            }
        }
        if let Some(v) = env_var_alias("KAPSL_LLM_KV_FREE_LIST_CAP", "KAPSL_LLM_KV_FREE_LIST_CAP") {
            if let Ok(parsed) = v.parse::<usize>() {
                kv_cache_config.dense_free_list_cap = parsed;
            }
        }
        if let Some(v) = env_var_alias(
            "KAPSL_LLM_KV_COMPRESSION_BITS",
            "KAPSL_LLM_KV_COMPRESSION_BITS",
        ) {
            match v.trim() {
                "0" | "off" | "none" => kv_cache_config.tq_compression_bits = None,
                s => match s.parse::<u8>() {
                    Ok(bits) if (2..=4).contains(&bits) => {
                        kv_cache_config.tq_compression_bits = Some(bits);
                    }
                    _ => log::warn!(
                        "Invalid KAPSL_LLM_KV_COMPRESSION_BITS '{}' (must be 2, 3, or 4); ignoring",
                        v
                    ),
                },
            }
        }
        if let Some(v) = env_var_alias(
            "KAPSL_LLM_KV_ADMISSION_SOFT_LIMIT_BYTES",
            "KAPSL_LLM_KV_ADMISSION_SOFT_LIMIT_BYTES",
        ) {
            if let Some(parsed) = parse_byte_size(&v) {
                if parsed > 0 {
                    kv_admission_soft_limit_bytes = Some(parsed);
                }
            }
        }
        if let Some(v) = env_var_alias(
            "KAPSL_LLM_KV_ADMISSION_HARD_LIMIT_BYTES",
            "KAPSL_LLM_KV_ADMISSION_HARD_LIMIT_BYTES",
        ) {
            if let Some(parsed) = parse_byte_size(&v) {
                if parsed > 0 {
                    kv_admission_hard_limit_bytes = Some(parsed);
                }
            }
        }
        // Programmatic override (highest precedence — set via LLMBackend::with_kv_compression_bits
        // or LLMEngine::set_kv_compression_bits, e.g. from the CLI --kv-compression-bits flag).
        if let Some(bits) = self.kv_compression_bits_override {
            kv_cache_config.tq_compression_bits = Some(bits);
        }
        let tokenizer_path = find_model_asset(model_path, "tokenizer.json").ok_or_else(|| {
            EngineError::backend(format!(
                "Tokenizer file not found near model or package root for {}",
                model_path.display()
            ))
        })?;
        self.tokenizer_path = Some(tokenizer_path.clone());
        self.tokenizer = Some(
            Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| EngineError::backend(e.to_string()))?,
        );
        let tokenizer_adds_bos = tokenizer_add_bos_token(model_path);
        let tokenizer_bos_token_id = self
            .tokenizer
            .as_ref()
            .and_then(|tokenizer| tokenizer_declared_bos_token_id(model_path, tokenizer));

        // Build the ONNX session so we can inspect its declared inputs.
        let trt_profile_limit: std::cell::Cell<Option<usize>> = std::cell::Cell::new(None);
        let make_builder = |path: &Path,
                            provider: Option<&str>,
                            device_id: i32|
         -> Result<SessionBuilder, EngineError> {
            let mut builder =
                Session::builder().map_err(|e| EngineError::backend(e.to_string()))?;
            trt_profile_limit.set(None);

            if let Some(provider) = provider.filter(|_| self.onnx_session_configurator.is_none()) {
                let p_lower = provider.to_lowercase();
                match p_lower.as_str() {
                    "coreml" | "metal" => {
                        if CoreMLExecutionProvider::default()
                            .is_available()
                            .unwrap_or(false)
                        {
                            builder = builder
                                .with_execution_providers([
                                    CoreMLExecutionProvider::default().build()
                                ])
                                .map_err(|e| {
                                    EngineError::backend(format!("Failed to enable CoreML: {}", e))
                                })?;
                            log::info!("LLM using CoreML execution provider");
                        } else {
                            log::warn!("CoreML requested but not available, falling back to CPU");
                        }
                    }
                    "directml" => {
                        #[cfg(target_os = "windows")]
                        {
                            if DirectMLExecutionProvider::default()
                                .is_available()
                                .unwrap_or(false)
                            {
                                builder = builder
                                    .with_execution_providers([DirectMLExecutionProvider::default(
                                    )
                                    .with_device_id(device_id)
                                    .build()])
                                    .map_err(|e| {
                                        EngineError::backend(format!(
                                            "Failed to enable DirectML: {}",
                                            e
                                        ))
                                    })?;
                                log::info!("LLM using DirectML on device {}", device_id);
                            } else {
                                log::warn!(
                                    "DirectML requested but not available, falling back to CPU"
                                );
                            }
                        }
                        #[cfg(not(target_os = "windows"))]
                        {
                            log::warn!(
                                "DirectML requested on non-Windows host, falling back to CPU"
                            );
                        }
                    }
                    "cuda" => {
                        if CUDAExecutionProvider::default()
                            .is_available()
                            .unwrap_or(false)
                        {
                            builder = builder
                                .with_execution_providers([CUDAExecutionProvider::default()
                                    .with_device_id(
                                        crate::cuda_ordinal::to_cuda_ordinal_i32(device_id)
                                            .map_err(|e| EngineError::backend(e.to_string()))?,
                                    )
                                    .build()
                                    .error_on_failure()])
                                .map_err(|e| {
                                    EngineError::backend(format!("Failed to enable CUDA: {}", e))
                                })?;
                            log::info!("LLM using CUDA on device {}", device_id);
                        } else {
                            if scoped_device_provider {
                                return Err(EngineError::backend(
                                    "CUDA became unavailable after scoped provider validation; CPU fallback is disabled",
                                ));
                            }
                            log::warn!("CUDA requested but not available, falling back to CPU");
                        }
                    }
                    "tensorrt" => {
                        if TensorRTExecutionProvider::default()
                            .is_available()
                            .unwrap_or(false)
                        {
                            let mut tensorrt_options = TensorRTExecutionProvider::default()
                                .with_device_id(
                                    crate::cuda_ordinal::to_cuda_ordinal_i32(device_id)
                                        .map_err(|e| EngineError::backend(e.to_string()))?,
                                );
                            // Without an explicit profile TensorRT derives min/opt/max from the first
                            // call and rejects the causal-mask `Where` of KV-cache graphs at build time.
                            let trt_hints = crate::trt_profile::ModelHints {
                                settings: trt_model_settings.clone(),
                                declared_context: manifest_max_seq_len
                                    .and_then(|v| i64::try_from(v).ok())
                                    .or_else(|| {
                                        let dir = path.parent().unwrap_or(Path::new("."));
                                        crate::trt_profile::declared_context_length(&[
                                            dir,
                                            model_root.as_path(),
                                        ])
                                    }),
                            };
                            if let Some(profile) = crate::trt_profile::profile_for_model(
                                path,
                                self.scheduler.config_max_num_seqs(),
                                &trt_hints,
                            ) {
                                trt_profile_limit
                                    .set(profile.max_seq.and_then(|v| usize::try_from(v).ok()));
                                tensorrt_options = tensorrt_options
                                    .with_profile_min_shapes(profile.min)
                                    .with_profile_opt_shapes(profile.opt)
                                    .with_profile_max_shapes(profile.max);
                            }
                            let mut tensorrt = tensorrt_options.build();
                            if scoped_device_provider {
                                tensorrt = tensorrt.error_on_failure();
                            }
                            builder = builder
                                .with_execution_providers([
                                    tensorrt,
                                    CUDAExecutionProvider::default()
                                        .with_device_id(
                                            crate::cuda_ordinal::to_cuda_ordinal_i32(device_id)
                                                .map_err(|e| EngineError::backend(e.to_string()))?,
                                        )
                                        .build()
                                        .error_on_failure(),
                                ])
                                .map_err(|e| {
                                    EngineError::backend(format!(
                                        "Failed to enable TensorRT: {}",
                                        e
                                    ))
                                })?;
                            log::info!(
                                "LLM using TensorRT (+ CUDA fallback) on device {}",
                                device_id
                            );
                        } else {
                            if scoped_device_provider {
                                return Err(EngineError::backend(
                                    "TensorRT became unavailable after scoped provider validation; CPU fallback is disabled",
                                ));
                            }
                            log::warn!("TensorRT requested but not available, falling back to CPU");
                        }
                    }
                    "rocm" => {
                        if ROCmExecutionProvider::default()
                            .is_available()
                            .unwrap_or(false)
                        {
                            builder = builder
                                .with_execution_providers([ROCmExecutionProvider::default()
                                    .with_device_id(device_id)
                                    .build()])
                                .map_err(|e| {
                                    EngineError::backend(format!("Failed to enable ROCm: {}", e))
                                })?;
                            log::info!("LLM using ROCm on device {}", device_id);
                        } else {
                            log::warn!("ROCm requested but not available, falling back to CPU");
                        }
                    }
                    "openvino" => {
                        if OpenVINOExecutionProvider::default()
                            .is_available()
                            .unwrap_or(false)
                        {
                            builder = builder
                                .with_execution_providers([
                                    OpenVINOExecutionProvider::default().build()
                                ])
                                .map_err(|e| {
                                    EngineError::backend(format!(
                                        "Failed to enable OpenVINO: {}",
                                        e
                                    ))
                                })?;
                            log::info!("LLM using OpenVINO execution provider");
                        } else {
                            log::warn!("OpenVINO requested but not available, falling back to CPU");
                        }
                    }
                    "cpu" => {
                        log::info!("LLM using CPU execution");
                    }
                    _ => {
                        log::warn!("Unknown provider '{}', falling back to CPU", provider);
                    }
                }
            }

            builder = configure_adapter_session(
                builder,
                OnnxSessionContext {
                    model_path: path,
                    provider: provider.unwrap_or("cpu"),
                    device_id,
                },
                self.onnx_session_configurator.as_deref(),
                self.use_env_allocators,
                scoped_device_provider,
            )?;
            builder = builder
                .with_optimization_level(optimization_level)
                .map_err(|e| EngineError::backend(e.to_string()))?;
            builder = builder
                .with_memory_pattern(false)
                .map_err(|e| EngineError::backend(e.to_string()))?;
            if let Some(threads) = preferred_intra_threads {
                builder = builder
                    .with_intra_threads(threads)
                    .map_err(|e| EngineError::backend(e.to_string()))?;
            }
            Ok(builder)
        };
        let apply_safe_load = |mut builder: SessionBuilder| -> Result<SessionBuilder, EngineError> {
            builder = builder
                .with_prepacking(false)
                .map_err(|e| EngineError::backend(e.to_string()))?
                .with_intra_threads(1)
                .map_err(|e| EngineError::backend(e.to_string()))?
                .with_inter_threads(1)
                .map_err(|e| EngineError::backend(e.to_string()))?
                .with_parallel_execution(false)
                .map_err(|e| EngineError::backend(e.to_string()))?
                .with_config_entry("session.disable_cpu_mem_arena", "1")
                .map_err(|e| EngineError::backend(e.to_string()))?;
            Ok(builder)
        };

        let safe_load_env = env_var_alias("KAPSL_LLM_SAFE_LOAD", "KAPSL_LLM_SAFE_LOAD");
        let safe_load_setting = if let Some(value) = safe_load_env.as_deref() {
            parse_safe_load_env_setting(value).unwrap_or(SafeLoadSetting::ForceOn)
        } else if let Some(metadata_setting) = metadata_safe_load {
            let normalized = normalize_metadata_safe_load_setting(metadata_setting);
            if metadata_setting == SafeLoadSetting::ForceOn && normalized == SafeLoadSetting::Auto {
                log::info!(
                    "metadata.llm.safe_load=true is treated as auto; using fast load first and retrying with safe-load settings only if needed. Set KAPSL_LLM_SAFE_LOAD=1 to force safe-load."
                );
            }
            normalized
        } else {
            SafeLoadSetting::Auto
        };
        let safe_load = match safe_load_setting {
            SafeLoadSetting::ForceOn => true,
            SafeLoadSetting::ForceOff => false,
            SafeLoadSetting::Auto => false,
        };

        let allow_cpu_fallback = self.provider_override.is_none()
            && !scoped_device_provider
            && self.onnx_session_configurator.is_none();
        let try_build_session_with_provider = |path: &Path,
                                               provider: Option<&str>,
                                               device_id: i32|
         -> Result<Session, EngineError> {
            let _allocation_scope = self.enter_allocation_scope(
                device_id,
                DeviceAllocationClass::PersistentWeights,
                &[],
            )?;
            let mut builder = make_builder(path, provider, device_id)?;
            if safe_load {
                builder = apply_safe_load(builder)?;
                log::info!(
                    "LLM safe-load enabled: limiting ORT threads and disabling CPU mem arena."
                );
            }

            let session = match builder.commit_from_file(path) {
                Ok(session) => session,
                Err(err) => {
                    if !safe_load && safe_load_setting == SafeLoadSetting::Auto {
                        log::warn!(
                            "LLM safe-load disabled by default, but session creation failed; retrying with safe-load settings."
                        );
                        let mut builder = make_builder(path, provider, device_id)?;
                        builder = apply_safe_load(builder)?;
                        log::info!(
                            "LLM safe-load enabled: limiting ORT threads and disabling CPU mem arena."
                        );
                        builder
                            .commit_from_file(path)
                            .map_err(|e| EngineError::backend(e.to_string()))?
                    } else {
                        return Err(EngineError::backend(err.to_string()));
                    }
                }
            };

            Ok(session)
        };
        let build_session = |path: &Path, device_id: i32| -> Result<(Session, bool), EngineError> {
            let primary_provider = preferred_provider.as_deref();
            let requested_pooled_device = primary_provider
                .map(|provider| {
                    matches!(
                        provider.trim().to_ascii_lowercase().as_str(),
                        "cuda" | "tensorrt"
                    )
                })
                .unwrap_or(false);
            match try_build_session_with_provider(path, primary_provider, device_id) {
                Ok(session) => Ok((session, requested_pooled_device)),
                Err(primary_error) => {
                    let provider_name = primary_provider.unwrap_or("cpu");
                    if !allow_cpu_fallback || provider_name.eq_ignore_ascii_case("cpu") {
                        return Err(primary_error);
                    }

                    let primary_error_message = primary_error.to_string();
                    log::warn!(
                        "LLM provider `{}` failed to create session ({}). Retrying on CPU.",
                        provider_name,
                        primary_error_message
                    );
                    try_build_session_with_provider(path, Some("cpu"), 0)
                        .map(|session| (session, false))
                        .map_err(|cpu_error| {
                            EngineError::backend(format!(
                                "Failed to create session with provider `{}` ({}); CPU fallback also failed ({})",
                                provider_name,
                                primary_error_message,
                                cpu_error
                            ))
                        })
                }
            }
        };

        let mut input_names_set: HashSet<String> = HashSet::new();
        let mut input_shapes_map: HashMap<String, Vec<i64>> = HashMap::new();
        let mut input_types_map: HashMap<String, TensorElementType> = HashMap::new();
        let mut output_names_set: HashSet<String> = HashSet::new();
        let mut decode_input_names_set: HashSet<String> = HashSet::new();
        let mut decode_input_shapes_map: HashMap<String, Vec<i64>> = HashMap::new();
        let mut decode_input_types_map: HashMap<String, TensorElementType> = HashMap::new();
        let mut decode_output_names_set: HashSet<String> = HashSet::new();
        let mut pipeline_stages: Option<Vec<PipelineStage>> = None;
        let mut session: Option<Session> = None;
        let mut decode_session: Option<Session> = None;
        let mut primary_session_uses_pooled_device = false;
        let mut decode_session_uses_pooled_device = false;

        if !pipeline_stage_files.is_empty() {
            if decode_model_file.is_some() {
                log::warn!(
                    "Ignoring metadata.llm.decode_model_file because pipeline execution uses staged sessions."
                );
            }
            let device_ids = if let Some(ids) = &self.device_ids_override {
                ids.clone()
            } else {
                vec![preferred_device_id; pipeline_stage_files.len()]
            };

            if device_ids.len() < pipeline_stage_files.len() {
                return Err(EngineError::backend(format!(
                    "Pipeline stages ({}) exceed available device ids ({})",
                    pipeline_stage_files.len(),
                    device_ids.len()
                )));
            }

            let mut stages = Vec::new();
            for (idx, stage_name) in pipeline_stage_files.iter().enumerate() {
                let stage_path = resolve_stage_path(&model_root, model_path, stage_name)
                    .ok_or_else(|| {
                        EngineError::backend(format!("Pipeline stage not found: {}", stage_name))
                    })?;
                let stage_device_id = device_ids.get(idx).copied().unwrap_or(preferred_device_id);
                log::info!(
                    "Loading pipeline stage {} from {} on device {}",
                    idx,
                    stage_path.display(),
                    stage_device_id
                );

                let (stage_session, _) = build_session(&stage_path, stage_device_id)?;
                let (stage_inputs, stage_shapes, stage_types, stage_outputs) =
                    capture_session_io(&stage_session);

                for name in stage_inputs.iter() {
                    input_names_set.insert(name.clone());
                }
                for (name, shape) in stage_shapes.iter() {
                    input_shapes_map
                        .entry(name.clone())
                        .or_insert_with(|| shape.clone());
                }
                for (name, ty) in stage_types.iter() {
                    input_types_map.entry(name.clone()).or_insert(*ty);
                }
                if idx + 1 == pipeline_stage_files.len() {
                    output_names_set = stage_outputs.clone();
                }

                stages.push(PipelineStage {
                    session: stage_session,
                    input_names: stage_inputs,
                    input_shapes: stage_shapes,
                    input_types: stage_types,
                });
            }

            if stages.is_empty() {
                return Err(EngineError::backend(
                    "Pipeline stages were requested but none were loaded".to_string(),
                ));
            }

            pipeline_stages = Some(stages);
        } else {
            let (built_session, uses_pooled_device) =
                build_session(model_path, preferred_device_id)?;
            primary_session_uses_pooled_device = uses_pooled_device;
            let (names, shapes, types, outputs) = capture_session_io(&built_session);
            input_names_set = names;
            input_shapes_map = shapes;
            input_types_map = types;
            output_names_set = outputs;

            if let Some(decode_name) = decode_model_file.as_deref() {
                if let Some(decode_path) = resolve_stage_path(&model_root, model_path, decode_name)
                {
                    if decode_path != model_path {
                        ensure_external_data_near_model(&decode_path, &model_root);
                        match build_session(&decode_path, preferred_device_id) {
                            Ok((built_decode_session, uses_pooled_device)) => {
                                let (dn, dsh, dt, dout) = capture_session_io(&built_decode_session);
                                decode_input_names_set = dn;
                                decode_input_shapes_map = dsh;
                                decode_input_types_map = dt;
                                decode_output_names_set = dout;
                                log::info!(
                                    "Loaded dedicated decode session from {}",
                                    decode_path.display()
                                );
                                decode_session_uses_pooled_device = uses_pooled_device;
                                decode_session = Some(built_decode_session);
                            }
                            Err(e) => {
                                log::warn!(
                                    "Failed to load dedicated decode model {}: {}. Falling back to primary session.",
                                    decode_path.display(),
                                    e
                                );
                            }
                        }
                    }
                } else {
                    log::warn!(
                        "Dedicated decode model '{}' was configured but could not be resolved; falling back to primary session.",
                        decode_name
                    );
                }
            }

            session = Some(built_session);
        }

        log::info!(
            "Model declared inputs: {:?}",
            input_names_set.iter().collect::<Vec<_>>()
        );

        let mut config_num_layers: Option<usize> = None;
        let mut config_num_heads: Option<usize> = None;
        let mut config_head_dim: Option<usize> = None;
        let mut config_bos_token_id: Option<u32> = None;
        let mut cfg_paths: Vec<PathBuf> = Vec::new();
        if let Some(parent) = model_path.parent() {
            cfg_paths.push(parent.join("config.json"));
            cfg_paths.push(parent.join("onnx-export").join("config.json"));
        }
        if model_path
            .parent()
            .map(|dir| dir != model_root.as_path())
            .unwrap_or(true)
        {
            cfg_paths.push(model_root.join("config.json"));
            cfg_paths.push(model_root.join("onnx-export").join("config.json"));
        }
        for cfg_path in cfg_paths {
            if let Ok(file) = std::fs::File::open(&cfg_path) {
                if let Ok(cfg) = serde_json::from_reader::<_, serde_json::Value>(file) {
                    if let Some(nl) = cfg.get("num_hidden_layers").and_then(|v| v.as_u64()) {
                        config_num_layers = Some(nl as usize);
                    }
                    if let Some(nkv) = cfg.get("num_key_value_heads").and_then(|v| v.as_u64()) {
                        config_num_heads = Some(nkv as usize);
                    } else if config_num_heads.is_none() {
                        if let Some(nh) = cfg.get("num_attention_heads").and_then(|v| v.as_u64()) {
                            config_num_heads = Some(nh as usize);
                        }
                    }
                    if let Some(hd) = cfg.get("head_dim").and_then(|v| v.as_u64()) {
                        config_head_dim = Some(hd as usize);
                    } else if config_head_dim.is_none() {
                        let hidden = cfg.get("hidden_size").and_then(|v| v.as_u64());
                        let attn = cfg.get("num_attention_heads").and_then(|v| v.as_u64());
                        if let (Some(hidden), Some(attn)) = (hidden, attn) {
                            if attn > 0 && hidden % attn == 0 {
                                config_head_dim = Some((hidden / attn) as usize);
                            }
                        }
                    }
                    if let Some(bos) = cfg.get("bos_token_id").and_then(|v| v.as_u64()) {
                        config_bos_token_id = Some(bos as u32);
                    }
                }
            }
        }

        let has_kv_inputs = input_names_set
            .iter()
            .any(|name| name.starts_with("past_key_values."));
        let has_kv_outputs = output_names_set
            .iter()
            .any(|name| name.starts_with("present."));
        if metadata_disable_kv_cache {
            log::info!("Disabling KV cache via metadata.json");
            self.use_kv_cache = false;
        } else if !has_kv_inputs || !has_kv_outputs {
            if !has_kv_inputs {
                log::info!("Model declares no past_key_values inputs; disabling KV cache");
            }
            if !has_kv_outputs {
                log::info!("Model declares no present KV outputs; disabling KV cache");
            }
            self.use_kv_cache = false;
        }

        // Detect KV geometry heuristically from declared past_key_values inputs.
        // Typical shape: [batch, num_heads, seq_len, head_dim]
        // Look for any "past_key_values.{layer}.key" entry and use its positive dims.
        let mut detected_num_layers: Option<usize> = None;
        let mut detected_num_heads: Option<usize> = None;
        let mut detected_head_dim: Option<usize> = None;

        for (name, shape) in &input_shapes_map {
            // try to match "past_key_values.{n}.key"
            if name.starts_with("past_key_values.") && name.ends_with(".key") {
                // shape is Vec<i64>, convert to Vec<i64> for checking
                if shape.len() >= 4 {
                    let heads = shape[1];
                    let hd = shape[3];
                    if heads > 0 {
                        detected_num_heads = Some(heads as usize);
                    }
                    if hd > 0 {
                        detected_head_dim = Some(hd as usize);
                    }
                } else if shape.len() == 3 {
                    // some exported graphs collapse batch dim; try best-effort
                    // possible layouts: [1, NUM_HEADS, HEAD_DIM] or [NUM_HEADS, seq, HEAD_DIM]
                    // we prefer to extract heads and head_dim if available
                    if shape[0] > 0 && shape[1] > 0 {
                        // ambiguous - pick conservative values only if not already detected.
                        // Use explicit Some(...) assignments instead of get_or_insert to avoid
                        // mutable-borrow / inference issues in certain toolchains.
                        if detected_num_heads.is_none() {
                            detected_num_heads = Some(shape[0] as usize);
                        }
                        if detected_head_dim.is_none() {
                            detected_head_dim = Some(shape[shape.len() - 1] as usize);
                        }
                    }
                }
            }

            // Also consider "present.{n}.key" outputs if they were present as inputs (some graphs declare them)
            if name.starts_with("present.") && name.ends_with(".key") && shape.len() >= 4 {
                let heads = shape[1];
                let hd = shape[3];
                if detected_num_heads.is_none() && heads > 0 {
                    detected_num_heads = Some(heads as usize);
                }
                if detected_head_dim.is_none() && hd > 0 {
                    detected_head_dim = Some(hd as usize);
                }
            }

            // try to infer number of layers from model-declared count (count of past_key_values.*.key)
            if name.starts_with("past_key_values.") && name.ends_with(".key") {
                // extract layer index
                let parts: Vec<&str> = name.split('.').collect();
                if parts.len() >= 3 {
                    if let Ok(idx) = parts[1].parse::<usize>() {
                        detected_num_layers =
                            Some(detected_num_layers.map_or(idx + 1, |v| v.max(idx + 1)));
                    }
                }
            }
        }

        // Apply detections, falling back to manifest hints, then hardcoded defaults.
        if let Some(nh) = config_num_heads {
            self.num_heads = nh;
        } else if let Some(nh) = detected_num_heads {
            self.num_heads = nh;
        } else if let Some(nh) = manifest_num_kv_heads {
            self.num_heads = nh;
        } else {
            self.num_heads = DEFAULT_NUM_HEADS;
        }
        if let Some(hd) = config_head_dim {
            self.head_dim = hd;
        } else if let Some(hd) = detected_head_dim {
            self.head_dim = hd;
        } else if let Some(hd) = manifest_head_dim {
            self.head_dim = hd;
        } else {
            self.head_dim = DEFAULT_HEAD_DIM;
        }
        if let Some(nl) = config_num_layers {
            self.num_layers = nl;
        } else if let Some(nl) = detected_num_layers {
            self.num_layers = nl;
        } else if let Some(nl) = manifest_num_layers {
            self.num_layers = nl;
        } else {
            self.num_layers = DEFAULT_NUM_LAYERS;
        }
        self.max_seq_len = manifest_max_seq_len.unwrap_or(MAX_SEQ_LEN);
        self.trt_profile_max_seq = trt_profile_limit.get();
        self.max_session_tokens =
            manifest_max_session_tokens.unwrap_or(self.max_seq_len.saturating_mul(4));

        self.kv_layout = infer_kv_layout(&input_shapes_map, self.num_heads, self.head_dim);

        log::info!(
            "Detected KV geometry -> layers: {}, heads: {}, head_dim: {}, max_seq_len: {}",
            self.num_layers,
            self.num_heads,
            self.head_dim,
            self.max_seq_len,
        );
        log::info!("Detected KV layout: {:?}", self.kv_layout);

        // Validate KV cache config when paged mode is selected.
        if kv_cache_config.mode == KvCacheMode::Paged
            && (kv_cache_config.block_size == 0 || kv_cache_config.total_blocks == 0)
        {
            log::warn!(
                "Invalid paged KV cache config (block_size={}, total_blocks={}); falling back to dense.",
                kv_cache_config.block_size,
                kv_cache_config.total_blocks
            );
            kv_cache_config.mode = KvCacheMode::Dense;
        }

        self.kv_cache_config = kv_cache_config.clone();
        self.kv_admission_soft_limit_bytes = kv_admission_soft_limit_bytes;
        self.kv_admission_hard_limit_bytes = kv_admission_hard_limit_bytes;
        // Recreate kv_cache using detected geometry (max_seq_len from manifest or default).
        self.kv_cache = KvCache::new_with_config(
            self.num_layers,
            self.num_heads,
            self.max_seq_len,
            self.head_dim,
            kv_cache_config,
        );
        log::info!(
            "KV cache mode: {:?} (block_size={}, total_blocks={}, eviction={:?})",
            self.kv_cache_config.mode,
            self.kv_cache_config.block_size,
            self.kv_cache_config.total_blocks,
            self.kv_cache_config.eviction_policy
        );
        if self.kv_admission_soft_limit_bytes.is_some()
            || self.kv_admission_hard_limit_bytes.is_some()
        {
            log::info!(
                "KV admission budgets: soft_limit_bytes={:?}, hard_limit_bytes={:?}",
                self.kv_admission_soft_limit_bytes,
                self.kv_admission_hard_limit_bytes
            );
        }

        // Attempt to detect model vocab size from declared outputs (logits) as a best-effort.
        // Typical logits output shape: [batch, seq_len, vocab_size]
        let mut detected_vocab: Option<usize> = None;
        let final_outputs = if let Some(stages) = pipeline_stages.as_ref() {
            stages
                .last()
                .map(|stage| stage.session.outputs())
                .unwrap_or_default()
        } else {
            session
                .as_ref()
                .map(|sess| sess.outputs())
                .unwrap_or_default()
        };

        for output in final_outputs {
            // prefer outputs named 'logits' or containing 'logit' substring
            let out_name = output.name().to_lowercase();
            if out_name == "logits" || out_name.contains("logit") || out_name.contains("output") {
                let out_shape: Vec<i64> = match output.dtype() {
                    ort::value::ValueType::Tensor { shape, .. } => shape.iter().copied().collect(),
                    _ => vec![],
                };
                if out_shape.len() >= 3 {
                    let vocab_dim = out_shape[2];
                    if vocab_dim > 0 {
                        detected_vocab = Some(vocab_dim as usize);
                        break;
                    }
                }
            }
        }

        let resolved_vocab = detected_vocab.or(manifest_vocab_size);
        if let Some(vs) = resolved_vocab {
            if detected_vocab.is_some() {
                log::info!("Detected model vocab_size from outputs: {}", vs);
            } else {
                log::info!("Using manifest vocab_size hint: {}", vs);
            }
            self.vocab_size = Some(vs);
            // Pre-allocate logits workspace once so inference steps never need to grow the Vec.
            // This eliminates per-step reallocs for repetition penalty (extends vocab_size f32s).
            self.logits_workspace.reserve(vs);
        } else {
            log::info!("Could not detect model vocab_size; vocab_size remains unset");
            self.vocab_size = None;
        }
        let declared_bos_token_id = config_bos_token_id.or(tokenizer_bos_token_id);
        self.prepend_bos_token_id =
            resolve_prepend_bos_token_id(declared_bos_token_id, tokenizer_adds_bos);
        if config_bos_token_id.is_some() && tokenizer_adds_bos == Some(false) {
            log::info!(
                "Tokenizer explicitly disables BOS insertion; config.json bos_token_id will not be prepended"
            );
        }

        // Persist captured names & shapes and session.
        self.model_input_names = Arc::new(input_names_set);
        self.model_input_shapes = Arc::new(input_shapes_map);
        self.model_input_types = Arc::new(input_types_map);
        self.model_output_names = Arc::new(output_names_set);
        self.decode_model_input_names = Arc::new(decode_input_names_set);
        self.decode_model_input_shapes = Arc::new(decode_input_shapes_map);
        self.decode_model_input_types = Arc::new(decode_input_types_map);
        self.decode_model_output_names = Arc::new(decode_output_names_set);
        self.empty_kv_cache.clear();
        self.pipeline_stages = pipeline_stages;
        self.session = session;
        self.decode_session = decode_session;
        let sessions_use_pooled_device = primary_session_uses_pooled_device
            && (self.decode_session.is_none() || decode_session_uses_pooled_device);
        self.device_kv_device_id = preferred_device_id;
        self.device_kv_enabled = self.use_kv_cache
            && self.use_env_allocators
            && onnx_device_kv_enabled()
            && sessions_use_pooled_device
            && self.pipeline_stages.is_none();
        if self.device_kv_enabled && !self.device_kv_contract_supported() {
            log::warn!(
                "ONNX graph does not expose paired rank-4 past/present KV tensors; using the host KV cache"
            );
            self.device_kv_enabled = false;
        }
        if self.device_kv_enabled {
            log::info!(
                "ONNX persistent KV cache enabled on CUDA device {} (ORT I/O binding, pooled allocations)",
                self.device_kv_device_id
            );
        }
        self.update_kv_cache_metrics();

        Ok(())
    }
}
