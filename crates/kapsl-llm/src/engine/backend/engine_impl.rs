//! `Engine` for [`LLMBackend`]: the memory reports, load, inference and
//! streaming through the engine loop, unload and metrics.

use crate::allocation_scope::inference_request_id;
use crate::engine::LLMEngine;
use crate::llm_backend::{
    load_model_runtime_config, planned_host_kv_backing_bytes, shared_runtime, GlobalTokenGuard,
    LLMBackend,
};
use crate::model_paths::find_model_root;
use crate::scheduler::SchedulerConfig;
use crate::sequence::{FinishReason, SequenceGroup};
use async_stream::stream;
use async_trait::async_trait;
use futures::stream::{self, Stream, StreamExt};
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, Engine, EngineError, EngineMetrics, ExternalDeviceMemory,
    ExternalDeviceMemoryReport, InferenceRequest, MemoryAllocation, MemoryAllocationClass,
    MemoryAllocationSource, MemoryDomain, MemoryReport, TensorDtype,
};
use std::fs;
use std::path::Path;
use std::sync::atomic::Ordering;
use tokio::runtime::RuntimeFlavor;
use tokio::sync::{mpsc, oneshot};

#[async_trait]
impl Engine for LLMBackend {
    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        let model_bytes = fs::metadata(model_path)
            .map_err(|source| EngineError::ModelLoadError {
                path: model_path.display().to_string(),
                source: Box::new(source),
            })?
            .len() as usize;
        let mut report = MemoryReport::single(
            format!("{}:host-session", self.external_allocation_id),
            MemoryDomain::Host,
            MemoryAllocationClass::ModelSession,
            model_bytes,
        );
        let host_kv_backing = planned_host_kv_backing_bytes(model_path, self.kv_blocks_cap);
        let devices = self.cuda_device_ids();
        if devices.is_empty() {
            report.push(MemoryAllocation {
                allocation_id: format!("{}:host-weights", self.external_allocation_id),
                domain: MemoryDomain::Host,
                class: MemoryAllocationClass::PersistentWeights,
                source: MemoryAllocationSource::BackendManaged,
                bytes: model_bytes,
            });
            report.push(MemoryAllocation {
                allocation_id: format!("{}:host-kv", self.external_allocation_id),
                domain: MemoryDomain::Host,
                class: MemoryAllocationClass::KvCache,
                source: MemoryAllocationSource::BackendManaged,
                bytes: host_kv_backing,
            });
            return Ok(report);
        }

        let per_device_bytes =
            model_bytes.saturating_add(devices.len().saturating_sub(1)) / devices.len().max(1);
        let source = if self.use_env_allocators {
            MemoryAllocationSource::RuntimeManaged
        } else {
            MemoryAllocationSource::BackendManaged
        };
        for device_id in devices {
            report.push(MemoryAllocation {
                allocation_id: self.external_allocation_id.clone(),
                domain: MemoryDomain::Cuda { device_id },
                class: MemoryAllocationClass::PersistentWeights,
                source,
                bytes: per_device_bytes,
            });
            report.push(MemoryAllocation {
                allocation_id: format!("{}:workspace", self.external_allocation_id),
                domain: MemoryDomain::Cuda { device_id },
                class: MemoryAllocationClass::TransientWorkspace,
                source,
                bytes: (per_device_bytes / 4).max(64 * 1024 * 1024),
            });
            report.push(MemoryAllocation {
                allocation_id: format!("{}:kv", self.external_allocation_id),
                domain: if self.use_env_allocators {
                    MemoryDomain::Cuda { device_id }
                } else {
                    MemoryDomain::Host
                },
                class: MemoryAllocationClass::KvCache,
                source: if self.use_env_allocators {
                    source
                } else {
                    MemoryAllocationSource::BackendManaged
                },
                bytes: 0,
            });
        }
        if host_kv_backing > 0 {
            report.push(MemoryAllocation {
                allocation_id: format!("{}:host-kv", self.external_allocation_id),
                domain: MemoryDomain::Host,
                class: MemoryAllocationClass::KvCache,
                source: MemoryAllocationSource::BackendManaged,
                bytes: host_kv_backing,
            });
        }
        Ok(report)
    }

    fn planned_external_device_memory(
        &self,
        model_path: &Path,
    ) -> Result<ExternalDeviceMemoryReport, EngineError> {
        if self.use_env_allocators {
            return Ok(ExternalDeviceMemoryReport::default());
        }
        let device_ids = self.cuda_device_ids();
        if device_ids.is_empty() {
            return Ok(ExternalDeviceMemoryReport::default());
        }

        let model_bytes = fs::metadata(model_path)
            .map_err(|source| EngineError::ModelLoadError {
                path: model_path.display().to_string(),
                source: Box::new(source),
            })?
            .len() as usize;
        let per_device_bytes = model_bytes.saturating_add(device_ids.len().saturating_sub(1))
            / device_ids.len().max(1);
        Ok(ExternalDeviceMemoryReport {
            allocations: device_ids
                .into_iter()
                .map(|device_id| ExternalDeviceMemory {
                    allocation_id: self.external_allocation_id.clone(),
                    device_id,
                    bytes: per_device_bytes,
                })
                .collect(),
        })
    }

    fn actual_external_device_memory(&self) -> ExternalDeviceMemoryReport {
        if self.use_env_allocators {
            return ExternalDeviceMemoryReport::default();
        }
        let model_bytes = self.loaded_model_bytes.load(Ordering::Acquire);
        let devices = self.cuda_device_ids();
        if model_bytes == 0 || devices.is_empty() {
            return ExternalDeviceMemoryReport::default();
        }
        let per_device_bytes =
            model_bytes.saturating_add(devices.len().saturating_sub(1)) / devices.len().max(1);
        ExternalDeviceMemoryReport {
            allocations: devices
                .into_iter()
                .map(|device_id| ExternalDeviceMemory {
                    allocation_id: self.external_allocation_id.clone(),
                    device_id,
                    bytes: per_device_bytes,
                })
                .collect(),
        }
    }

    fn actual_memory(&self) -> MemoryReport {
        let model_bytes = self.loaded_model_bytes.load(Ordering::Acquire);
        if model_bytes == 0 {
            return MemoryReport::default();
        }
        let mut report = MemoryReport::single(
            format!("{}:host-session", self.external_allocation_id),
            MemoryDomain::Host,
            MemoryAllocationClass::ModelSession,
            model_bytes,
        );
        let devices = self.cuda_device_ids();
        if devices.is_empty() {
            report.push(MemoryAllocation {
                allocation_id: format!("{}:host-weights", self.external_allocation_id),
                domain: MemoryDomain::Host,
                class: MemoryAllocationClass::PersistentWeights,
                source: MemoryAllocationSource::BackendManaged,
                bytes: model_bytes,
            });
        } else {
            let per_device_bytes =
                model_bytes.saturating_add(devices.len().saturating_sub(1)) / devices.len().max(1);
            let source = if self.use_env_allocators {
                MemoryAllocationSource::RuntimeManaged
            } else {
                MemoryAllocationSource::BackendManaged
            };
            for device_id in devices.iter().copied() {
                report.push(MemoryAllocation {
                    allocation_id: self.external_allocation_id.clone(),
                    domain: MemoryDomain::Cuda { device_id },
                    class: MemoryAllocationClass::PersistentWeights,
                    source,
                    bytes: per_device_bytes,
                });
                report.push(MemoryAllocation {
                    allocation_id: format!("{}:workspace", self.external_allocation_id),
                    domain: MemoryDomain::Cuda { device_id },
                    class: MemoryAllocationClass::TransientWorkspace,
                    source,
                    bytes: (per_device_bytes / 4).max(64 * 1024 * 1024),
                });
            }
        }

        let metrics = self.metrics.lock().unwrap();
        if metrics.kv_cache_host_bytes_retained > 0 || !metrics.kv_cache_device_resident {
            report.push(MemoryAllocation {
                allocation_id: format!("{}:host-kv", self.external_allocation_id),
                domain: MemoryDomain::Host,
                class: MemoryAllocationClass::KvCache,
                source: MemoryAllocationSource::BackendManaged,
                bytes: metrics.kv_cache_host_bytes_retained,
            });
        }
        if metrics.kv_cache_device_resident {
            if let Some(device_id) = devices.first().copied() {
                report.push(MemoryAllocation {
                    allocation_id: format!("{}:kv", self.external_allocation_id),
                    domain: MemoryDomain::Cuda { device_id },
                    class: MemoryAllocationClass::KvCache,
                    source: MemoryAllocationSource::RuntimeManaged,
                    bytes: metrics.kv_cache_device_bytes_retained,
                });
            }
        }
        report
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        let bytes = request
            .additional_inputs
            .iter()
            .map(|input| input.tensor.data.len())
            .fold(request.input.data.len(), usize::saturating_add);
        let mut report = MemoryReport::single(
            "request:materialized-inputs",
            MemoryDomain::Host,
            MemoryAllocationClass::RequestTransient,
            bytes,
        );
        if let Some(device_id) = self.cuda_device_ids().first().copied() {
            report.push(MemoryAllocation {
                allocation_id: "request:cuda-staging".to_string(),
                domain: MemoryDomain::HostPinned {
                    provider: "cuda".to_string(),
                    device_id: Some(device_id),
                },
                class: MemoryAllocationClass::RequestTransient,
                source: MemoryAllocationSource::BackendManaged,
                bytes,
            });
            report.push(MemoryAllocation {
                allocation_id: "request:cuda-input-output".to_string(),
                domain: MemoryDomain::Cuda { device_id },
                class: MemoryAllocationClass::RequestTransient,
                source: if self.use_env_allocators {
                    MemoryAllocationSource::RuntimeManaged
                } else {
                    MemoryAllocationSource::BackendManaged
                },
                bytes,
            });
        }
        let metrics = self.metrics.lock().unwrap();
        let kv_bytes = metrics.kv_cache_request_reservation_bytes;
        if kv_bytes > 0 {
            if metrics.kv_cache_device_resident {
                if let Some(device_id) = self.cuda_device_ids().first().copied() {
                    report.push(MemoryAllocation {
                        allocation_id: "request:cuda-kv".to_string(),
                        domain: MemoryDomain::Cuda { device_id },
                        class: MemoryAllocationClass::KvCache,
                        source: MemoryAllocationSource::RuntimeManaged,
                        bytes: kv_bytes,
                    });
                    // Device-to-host fallback briefly holds both copies. Admit
                    // the destination up front so migration never allocates
                    // ungoverned host KV after a provider failure.
                    report.push(MemoryAllocation {
                        allocation_id: "request:host-kv-fallback".to_string(),
                        domain: MemoryDomain::Host,
                        class: MemoryAllocationClass::KvCache,
                        source: MemoryAllocationSource::BackendManaged,
                        bytes: metrics.kv_cache_host_fallback_reservation_bytes,
                    });
                }
            } else {
                report.push(MemoryAllocation {
                    allocation_id: "request:host-kv".to_string(),
                    domain: MemoryDomain::Host,
                    class: MemoryAllocationClass::KvCache,
                    source: MemoryAllocationSource::BackendManaged,
                    bytes: kv_bytes,
                });
            }
        }
        report
    }

    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        log::info!("Starting LLMEngine for model: {}", model_path.display());
        let loaded_model_bytes = fs::metadata(model_path)
            .map_err(|source| EngineError::ModelLoadError {
                path: model_path.display().to_string(),
                source: Box::new(source),
            })?
            .len() as usize;

        let runtime_cfg = load_model_runtime_config(model_path);
        {
            let mut cfg_guard = self.model_config.lock().unwrap();
            *cfg_guard = runtime_cfg;
        }

        let (request_tx, request_rx) = mpsc::channel(100);
        let (load_tx, load_rx) = oneshot::channel::<Result<(), EngineError>>();
        let (engine_done_tx, engine_done_rx) = std::sync::mpsc::channel::<()>();
        *self.engine_done_rx.lock().unwrap() = Some(engine_done_rx);

        // Read per-model tuning hints from metadata.json before constructing LLMEngine.
        // This ensures BlockManager and SchedulerConfig are sized for the actual model
        // rather than using one-size-fits-all defaults.
        struct ManifestHints {
            max_seq_len: usize,
            max_num_seqs: usize,
            max_paddings: usize,
            block_size: usize,
            num_gpu_blocks: usize,
        }
        let hints: ManifestHints = {
            let model_root = find_model_root(model_path);
            let meta_path = model_root.join("metadata.json");
            let llm_meta = std::fs::File::open(&meta_path)
                .ok()
                .and_then(|f| serde_json::from_reader::<_, serde_json::Value>(f).ok())
                .and_then(|meta| meta.get("metadata").and_then(|m| m.get("llm")).cloned());

            let get_usize = |llm: &serde_json::Value, key: &str| -> Option<usize> {
                llm.get(key)
                    .and_then(|v| v.as_u64())
                    .filter(|&v| v > 0)
                    .map(|v| v as usize)
            };

            if let Some(llm) = llm_meta.as_ref() {
                let max_seq_len = get_usize(llm, "max_sequence_length")
                    .or_else(|| get_usize(llm, "max_seq_len"))
                    .unwrap_or(2048);
                let sched = llm.get("scheduler");
                let kv = llm.get("kv_cache");
                ManifestHints {
                    max_seq_len,
                    max_num_seqs: sched
                        .and_then(|s| get_usize(s, "max_num_seqs"))
                        .unwrap_or(16),
                    max_paddings: sched
                        .and_then(|s| get_usize(s, "max_paddings"))
                        .unwrap_or(32),
                    block_size: kv.and_then(|k| get_usize(k, "block_size")).unwrap_or(16),
                    num_gpu_blocks: kv.and_then(|k| get_usize(k, "total_blocks")).unwrap_or(128),
                }
            } else {
                ManifestHints {
                    max_seq_len: 2048,
                    max_num_seqs: 16,
                    max_paddings: 32,
                    block_size: 16,
                    num_gpu_blocks: 128,
                }
            }
        };
        let config = SchedulerConfig {
            max_num_batched_tokens: hints.max_seq_len,
            max_num_seqs: hints.max_num_seqs,
            max_paddings: hints.max_paddings,
        };

        let engine_path = model_path.to_path_buf();
        let metrics = self.metrics.clone();
        let provider_override = self.provider_override.clone();
        let device_id_override = self.device_id_override;
        let device_ids_override = self.device_ids_override.clone();
        let use_env_allocators = self.use_env_allocators;
        let memory_owner = self.memory_owner;
        let allocation_scope_provider = self.allocation_scope_provider.clone();
        let onnx_session_configurator = self.onnx_session_configurator.clone();
        let allocation_scope_ids = self.allocation_scope_ids.clone();
        let engine_block_size = hints.block_size;
        let engine_num_gpu_blocks = hints.num_gpu_blocks;
        let shared_pool = self.shared_pool.clone();
        let kv_blocks_cap = self.kv_blocks_cap;
        let kv_compression_bits = self.kv_compression_bits;
        let global_scheduler_for_engine = self.global_scheduler.clone();
        let engine_id_for_engine = self.engine_id;
        let on_engine_death = self.on_engine_death.clone();
        let live_kv_cap_for_engine = self.live_kv_cap.clone();
        shared_runtime().spawn(async move {
            let engine = LLMEngine::new(
                config,
                engine_block_size,
                engine_num_gpu_blocks,
                request_rx,
                metrics,
                provider_override,
                device_id_override,
                device_ids_override,
                use_env_allocators,
            );
            let mut engine = engine;
            engine.set_onnx_session_configurator(onnx_session_configurator);
            if let Some((model_id, replica_id)) = memory_owner {
                engine.set_memory_owner(model_id, replica_id);
            }
            if let Some(provider) = allocation_scope_provider {
                engine.set_allocation_scope_provider(provider);
                engine.set_allocation_scope_id_source(allocation_scope_ids);
            }
            // If a shared pool was attached, replace the private allocator.
            let mut engine = if let Some(pool) = shared_pool {
                engine.with_shared_pool(pool)
            } else {
                engine
            };
            // Apply per-replica block cap if set.
            if let Some(cap) = kv_blocks_cap {
                engine.set_kv_blocks_cap(cap);
            }
            // Attach the live per-engine KV quota so the (shared-pool) block
            // manager hard-enforces this engine's fair share. Must come after
            // with_shared_pool, which rebuilds the scheduler/block manager.
            if let Some(cap) = live_kv_cap_for_engine {
                engine.set_live_kv_cap(cap);
            }
            // Apply TurboQuant KV-cache compression bit-width if set.
            if let Some(bits) = kv_compression_bits {
                engine.set_kv_compression_bits(bits);
            }
            // Attach the cross-model health reporter and start the stall
            // watchdog so circuit-breaker / hang transitions reach the global
            // scheduler and a stuck engine cannot starve healthy ones.
            if let Some(sched) = global_scheduler_for_engine {
                // Stamp block ownership with the real engine id assigned by the
                // runtime so shared-pool blocks are traceable to this engine.
                engine.set_block_engine_id(engine_id_for_engine);
                engine = engine.with_health_reporter(sched, engine_id_for_engine);
                engine.spawn_watchdog();
            }
            // Fire the runtime's deregistration callback when this engine drops
            // (load failure or run_loop exit), so dead engines don't leave stale
            // registry / cap entries behind.
            if let Some(cb) = on_engine_death {
                engine = engine.with_death_notifier(Box::new(move || cb(engine_id_for_engine)));
            }
            let load_result = engine.load(&engine_path).await;
            if let Err(e) = load_tx.send(load_result) {
                log::error!("Failed to send load result: {:?}", e);
            }

            // Only run the loop if loading was successful
            if engine.is_loaded() {
                engine.run_loop().await;
            }
            // Destroy ORT sessions and CUDA allocations before acknowledging
            // teardown to the runtime-owned device-memory lease.
            drop(engine);
            let _ = engine_done_tx.send(());
        });

        // Await the oneshot receiver instead of blocking the current runtime
        match load_rx.await {
            Ok(Ok(_)) => {
                let mut tx_guard = self.request_tx.write().unwrap();
                *tx_guard = Some(request_tx);
                self.loaded_model_bytes
                    .store(loaded_model_bytes, Ordering::Release);
                Ok(())
            }
            Ok(Err(e)) => Err(e),
            Err(e) => Err(EngineError::backend(format!(
                "Failed to receive load status: {}",
                e
            ))),
        }
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        let stream = self.infer_stream(request);
        let mut pinned_stream = Box::pin(stream);

        // Run the async stream to completion, reusing a shared runtime when possible.
        enum ExecMode {
            BlockInPlace(tokio::runtime::Handle),
            SharedRuntime,
            SpawnThread,
        }

        let exec_mode = match tokio::runtime::Handle::try_current() {
            Ok(handle) if handle.runtime_flavor() == RuntimeFlavor::CurrentThread => {
                ExecMode::SpawnThread
            }
            Ok(handle) => ExecMode::BlockInPlace(handle),
            Err(_) => ExecMode::SharedRuntime,
        };

        let run_stream = async move {
            let mut all_text = String::new();
            let mut last_packet = None;
            while let Some(packet_res) = pinned_stream.next().await {
                match packet_res {
                    Ok(packet) => {
                        if let Ok(text) = std::str::from_utf8(&packet.data) {
                            all_text.push_str(text);
                        }
                        last_packet = Some(packet);
                    }
                    Err(err) => return Err(err),
                }
            }
            Ok::<_, EngineError>((all_text, last_packet))
        };

        let result = match exec_mode {
            ExecMode::BlockInPlace(handle) => {
                Ok(tokio::task::block_in_place(|| handle.block_on(run_stream)))
            }
            ExecMode::SharedRuntime => Ok(shared_runtime().block_on(run_stream)),
            ExecMode::SpawnThread => {
                std::thread::spawn(move || shared_runtime().block_on(run_stream))
                    .join()
                    .map_err(|e| EngineError::backend(format!("Failed to join thread: {:?}", e)))
            }
        };
        let (all_text, last_packet) = result??;

        if let Some(mut packet) = last_packet {
            packet.data = all_text.into_bytes();
            packet.shape = vec![1, packet.data.len() as i64];
            Ok(packet)
        } else {
            Err(EngineError::backend("No output from LLM engine"))
        }
    }

    fn infer_stream(
        &self,
        request: &InferenceRequest,
    ) -> std::pin::Pin<Box<dyn Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>> {
        let (response_tx, mut response_rx) = mpsc::channel(100);

        if request.input.dtype != TensorDtype::Utf8 {
            return Box::pin(stream::once(async {
                Err(EngineError::invalid_input("LLM backend expects Utf8 input"))
            }));
        }

        let prompt = match String::from_utf8(request.input.data.clone()) {
            Ok(text) => text,
            Err(err) => {
                return Box::pin(stream::once(async {
                    Err(EngineError::invalid_input_with_source(
                        "Invalid UTF-8 input",
                        err,
                    ))
                }))
            }
        };

        let runtime_cfg = self.model_config.lock().unwrap().clone();
        let prompt = runtime_cfg
            .prompt_template
            .as_ref()
            .map(|template| template.render(&prompt))
            .unwrap_or(prompt);

        let mut sampling_params = runtime_cfg.sampling;
        if let Some(meta) = request.metadata.as_ref() {
            if let Some(max_new) = meta.max_new_tokens {
                if max_new > 0 {
                    sampling_params.max_tokens = max_new as usize;
                }
            }
            if let Some(min_new) = meta.min_new_tokens {
                sampling_params.min_tokens = min_new as usize;
            }
            if let Some(temp) = meta.temperature {
                sampling_params.temperature = temp;
            }
            if let Some(top_p) = meta.top_p {
                sampling_params.top_p = top_p;
            }
            if let Some(top_k) = meta.top_k {
                sampling_params.top_k = top_k as usize;
            }
            if let Some(penalty) = meta.repetition_penalty {
                sampling_params.repetition_penalty = penalty;
            }
            if let Some(seed) = meta.seed {
                sampling_params.seed = Some(seed);
            }
            if let Some(extra_stop) = meta.stop_token_ids.as_ref() {
                if !extra_stop.is_empty() {
                    for id in extra_stop {
                        if !sampling_params.stop_token_ids.contains(id) {
                            sampling_params.stop_token_ids.push(*id);
                        }
                    }
                }
            }
        }
        let request_id = request
            .metadata
            .as_ref()
            .and_then(|meta| meta.request_id.clone())
            .or_else(|| request.session_id.clone())
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let cancellation = request.cancellation.clone();

        // Estimate tokens before prompt and sampling_params are consumed.
        // prompt.len()/4 is a conservative byte→token heuristic; actual
        // tokenisation happens inside the engine after the request is queued.
        let estimated_tokens = sampling_params
            .max_tokens
            .saturating_add(prompt.len() / 4 + 1);

        // If a live cap is set, clamp estimated_tokens to the current block cap
        // (blocks can hold at most block_size tokens each; the live cap is in
        // blocks).  This prevents the admission estimate from being stale when
        // the runtime has already reduced the cap due to new models loading.
        let estimated_tokens = if let Some(ref cap_atom) = self.live_kv_cap {
            let cap_blocks = cap_atom.load(Ordering::Relaxed);
            // Assume block_size=16 as a safe lower bound; over-estimates are
            // harmless (more conservative) and avoid a runtime query for the
            // actual block size.
            let cap_tokens = cap_blocks.saturating_mul(16);
            estimated_tokens.min(cap_tokens.max(1))
        } else {
            estimated_tokens
        };

        let mut seq_group = SequenceGroup::new(
            request_id,
            request.session_id.clone(),
            prompt,
            vec![],
            sampling_params,
            cancellation.clone(),
            response_tx,
        );
        seq_group.allocation_request_id = inference_request_id();
        seq_group.priority = Self::sequence_priority(request);

        // Hard admission gate: reserve against the global budget.  If the budget
        // is exhausted we reject immediately rather than queuing silently.
        let global_guard: Option<GlobalTokenGuard> = if let Some(ref sched) = self.global_scheduler
        {
            let admitted = sched
                .lock()
                .try_reserve_tokens(self.engine_id, estimated_tokens);
            if !admitted {
                return Box::pin(stream::once(async {
                    Err(EngineError::overloaded(
                        "Global KV admission rejected: budget exhausted across all models",
                    ))
                }));
            }
            Some(GlobalTokenGuard {
                scheduler: sched.clone(),
                engine_id: self.engine_id,
                tokens: estimated_tokens,
            })
        } else {
            None
        };

        let tx_guard = self.request_tx.read().unwrap();
        if let Some(tx) = tx_guard.as_ref() {
            // A returned stream can outlive the backend (and may remain stored
            // even after it has yielded its final item).  Holding a strong
            // sender in that stream would keep the engine's request channel
            // open forever and prevent `unload` from observing task teardown.
            // Upgrade only while enqueueing the request, then release the
            // strong sender before awaiting response chunks.
            let tx = tx.downgrade();
            drop(tx_guard);

            let stream = stream! {
                // Hold the reservation for the entire lifetime of this stream.
                // Dropped (and tokens released) when the stream completes,
                // errors, or is cancelled.
                let _guard = global_guard;

                let mut emitted = String::new();
                if let Some(token) = cancellation.as_ref() {
                    if token.is_cancelled() {
                        yield Err(EngineError::cancelled("Request cancelled"));
                        return;
                    }
                }

                // Per-model backpressure: reject immediately when this model's
                // queue is full rather than blocking (which would build latency
                // and hold the admission reservation indefinitely).
                let Some(tx) = tx.upgrade() else {
                    yield Err(EngineError::ModelNotLoaded);
                    return;
                };
                match tx.try_send(seq_group) {
                    Ok(()) => {}
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        yield Err(EngineError::overloaded(
                            "Model queue full: too many pending requests for this model",
                        ));
                        return;
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => {
                        yield Err(EngineError::backend("Failed to send request to engine"));
                        return;
                    }
                }
                drop(tx);

                let mut saw_finish = false;
                let mut cancellation_requested = false;
                loop {
                    if let Some(token) = cancellation.as_ref() {
                        if token.is_cancelled() {
                            cancellation_requested = true;
                        }
                    }

                    let Some(output) = response_rx.recv().await else {
                        break;
                    };

                    if let Some(token) = cancellation.as_ref() {
                        if token.is_cancelled() {
                            cancellation_requested = true;
                        }
                    }

                    // Once a queued request is cancelled, keep draining its
                    // responses until the engine sends a terminal output. This
                    // acknowledges that scheduler/session state is settled
                    // before the synchronous adapter call can return and a
                    // caller can reuse the session.
                    if cancellation_requested {
                        if output.finish_reason.is_some() {
                            saw_finish = true;
                            break;
                        }
                        continue;
                    }

                    // Terminal diagnostics describe a failed operation. Keep
                    // them in the error channel so native adapters cannot
                    // expose provider failures as successful generated text.
                    match output.finish_reason {
                        Some(FinishReason::Error) => {
                            yield Err(EngineError::backend(if output.text.is_empty() {
                                "LLM generation failed".to_string()
                            } else {
                                output.text
                            }));
                            return;
                        }
                        Some(FinishReason::Cancelled) => {
                            yield Err(EngineError::cancelled("Request cancelled"));
                            return;
                        }
                        _ => {}
                    }

                    let output_text = output.text;
                    let chunk = if output_text.starts_with(&emitted) && output_text.len() >= emitted.len() {
                        let delta = output_text[emitted.len()..].to_string();
                        emitted = output_text;
                        delta
                    } else {
                        emitted.push_str(&output_text);
                        output_text
                    };

                    if !chunk.is_empty() {
                        yield Ok(BinaryTensorPacket {
                            shape: vec![1, (chunk.len() as i64)],
                            dtype: TensorDtype::Utf8,
                            data: chunk.into_bytes(),
                        });
                    }
                    if output.finish_reason.is_some() {
                        saw_finish = true;
                        break;
                    }
                }

                if !saw_finish
                    && cancellation
                        .as_ref()
                        .is_some_and(|token| token.is_cancelled())
                {
                    cancellation_requested = true;
                }
                if cancellation_requested {
                    yield Err(EngineError::cancelled("Request cancelled"));
                    return;
                }
                if !saw_finish {
                    yield Err(EngineError::backend("LLM response channel closed"));
                }
            };
            Box::pin(stream)
        } else {
            Box::pin(stream::once(async { Err(EngineError::ModelNotLoaded) }))
        }
    }

    fn unload(&mut self) {
        *self.request_tx.write().unwrap() = None;
        if let Some(done) = self.engine_done_rx.lock().unwrap().take() {
            // The runtime's device-memory lease cannot be released until the
            // engine task has dropped its ORT sessions and CUDA allocations.
            // A disconnected channel also confirms task teardown after panic.
            let _ = done.recv();
        }
        self.loaded_model_bytes.store(0, Ordering::Release);
    }

    fn metrics(&self) -> EngineMetrics {
        let m = self.metrics.lock().unwrap();
        EngineMetrics {
            inference_time: m.total_inference_time,
            kv_cache_bytes_used: m.kv_cache_bytes_used,
            kv_cache_bytes_capacity: m.kv_cache_bytes_capacity,
            kv_cache_blocks_total: m.kv_cache_blocks_total,
            kv_cache_blocks_free: m.kv_cache_blocks_free,
            kv_cache_sequences: m.kv_cache_sequences,
            kv_cache_evicted_blocks: m.kv_cache_evicted_blocks,
            kv_cache_evicted_sequences: m.kv_cache_evicted_sequences,
            kv_cache_packed_layers: m.kv_cache_packed_layers,
            kv_cache_cpu_offloaded_blocks: m.kv_cache_cpu_offloaded_blocks,
            // Paged prefix-cache reuse, reported through the same fields the
            // GGUF path uses so the existing Prometheus gauges cover both.
            kv_partial_reuse_hits_total: m.kv_cache_prefix_reuse_hits,
            kv_partial_reuse_tokens_saved_total: m.kv_cache_prefix_reuse_tokens_saved,
            engine_health: self.engine_health_code(),
            ..EngineMetrics::default()
        }
    }

    fn batching_policy(&self) -> BatchingPolicy {
        // The outer scheduler stamps its resolved queue priority into request
        // metadata; `infer_stream` translates it into the ONNX sequence and KV
        // eviction ordering above.
        BatchingPolicy::continuous(1).with_priority_support()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        let tx_guard = self.request_tx.read().unwrap();
        if tx_guard.is_some() {
            Ok(())
        } else {
            Err(EngineError::ModelNotLoaded)
        }
    }
}
