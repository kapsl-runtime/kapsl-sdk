//! `Engine` for [`GgufBackend`] when llama.cpp is compiled in: load,
//! inference, streaming, and the memory and model reports.

use crate::gguf_backend::{
    allocations_from_placement, gguf_allocation_id, gguf_kv_allocation_id,
    gguf_scratch_allocation_id, max_concurrent, planned_gguf_kv_bytes, planned_gguf_scratch_bytes,
    run_scheduler, shared_gguf_weights, ComputeMemorySlot, ContextMemory, GgufBackend, GgufInner,
    GgufRequest, GgufServingConfig,
};
#[cfg(feature = "gguf-cuda-shared-kv")]
use crate::gguf_backend::{
    gguf_allow_cross_session_prefix_cache, gguf_select_device, gguf_shared_kv_block_count,
    gguf_windowed_kv_config, GgufSharedKvPool,
};
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
use crate::gguf_backend::{
    gguf_env_is_truthy, gguf_external_kv_block_count, gguf_prepare_prompt,
    gguf_shared_kv_disable_reason, planned_gguf_request_kv_bytes, GgufActiveKvPool,
    GgufExternalKvPoolGeometry, GgufKvPath,
};
use crate::gguf_placement::PlacementReport;
use async_trait::async_trait;
#[cfg(feature = "gguf-cuda-shared-kv")]
use cudarc::driver::CudaContext;
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, Engine, EngineError, EngineMetrics, EngineModelInfo,
    EngineStream, ExternalDeviceMemory, ExternalDeviceMemoryReport, InferenceRequest,
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource, MemoryDomain, MemoryReport,
    RequestMemoryAdmission,
};
#[cfg(feature = "gguf-cuda-shared-kv")]
use kapsl_hal::gpu_arena::{GpuBlockPool, GpuPoolHandle};
#[cfg(feature = "gguf-cuda-shared-kv")]
use kapsl_hal::prefix_cache::PrefixBlockCache;
#[cfg(feature = "gguf-cuda-shared-kv")]
use kapsl_kv_abi::KvFeature;
use kapsl_kv_abi::{KvBackendCapabilities, KvTopology};
#[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
use llama_cpp_2::model::AddBos;
use std::path::Path;
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::time::Duration;

#[cfg(feature = "gguf")]
#[async_trait]
impl Engine for GgufBackend {
    fn kv_capabilities(&self) -> KvBackendCapabilities {
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        {
            self.kv_capabilities.clone()
        }
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        KvBackendCapabilities::unmanaged()
    }

    fn kv_topology(&self) -> Option<KvTopology> {
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        {
            self.kv_topology.clone()
        }
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        None
    }

    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        let weights = std::fs::metadata(model_path)
            .map_err(|error| EngineError::backend(format!("stat GGUF model: {error}")))?
            .len() as usize;
        let scratch = planned_gguf_scratch_bytes(model_path, weights);
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        let runtime_kv = self.runtime_owned_kv_configured()
            && !gguf_env_is_truthy("KAPSL_GGUF_DISABLE_SHARED_KV");
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        let runtime_kv = false;
        // A runtime-owned shared pool materializes KV blocks on demand and the
        // request lease accounts for them while the request is alive. Native
        // llama.cpp KV is fixed context backing and must still be admitted at
        // model load.
        let kv_bytes = if runtime_kv {
            0
        } else {
            planned_gguf_kv_bytes(model_path)?
        };
        let placement = self.planned_placement(model_path, weights, kv_bytes, scratch)?;
        let kv_id = gguf_kv_allocation_id(model_path, self.instance_id);
        let mut allocations = allocations_from_placement(
            &placement,
            &gguf_allocation_id(model_path, self.device_id),
            &kv_id,
            &gguf_scratch_allocation_id(model_path, self.instance_id),
        );
        if runtime_kv {
            // The runtime pool owns KV: an explicit zero-byte row keeps the plan
            // and the later report on the same id.
            allocations.retain(|allocation| allocation.class != MemoryAllocationClass::KvCache);
            allocations.push(MemoryAllocation {
                allocation_id: kv_id,
                domain: MemoryDomain::Cuda {
                    device_id: self.device_id,
                },
                class: MemoryAllocationClass::KvCache,
                source: MemoryAllocationSource::RuntimeManaged,
                bytes: 0,
            });
        }
        Ok(MemoryReport { allocations })
    }

    fn planned_external_device_memory(
        &self,
        model_path: &Path,
    ) -> Result<ExternalDeviceMemoryReport, EngineError> {
        let weights = std::fs::metadata(model_path)
            .map_err(|e| EngineError::backend(format!("stat GGUF model: {e}")))?
            .len() as usize;
        let scratch = planned_gguf_scratch_bytes(model_path, weights);
        let placement = self.planned_placement(model_path, weights, 0, scratch)?;
        // The device pool's legacy view: CUDA devices only, weights and scratch.
        let allocations = allocations_from_placement(
            &placement,
            &gguf_allocation_id(model_path, self.device_id),
            &gguf_kv_allocation_id(model_path, self.instance_id),
            &gguf_scratch_allocation_id(model_path, self.instance_id),
        )
        .into_iter()
        .filter_map(|allocation| match allocation.domain {
            MemoryDomain::Cuda { device_id } => Some(ExternalDeviceMemory {
                allocation_id: allocation.allocation_id,
                device_id,
                bytes: allocation.bytes,
            }),
            _ => None,
        })
        .collect();
        Ok(ExternalDeviceMemoryReport { allocations })
    }

    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        let weights = shared_gguf_weights(model_path, self.device_id).await?;

        let config = GgufServingConfig::from_model(&weights.model, weights.n_ctx_train);
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        let shared_kv_pool = if let Some(reason) = gguf_shared_kv_disable_reason(&weights.model) {
            if self.external_kv_factory.is_some() {
                return Err(EngineError::backend(format!(
                    "runtime-owned shared KV is required, but model geometry is unsupported: {reason}"
                )));
            }
            // Architecture/geometry the uniform shared-KV pool cannot represent
            // (or an explicit operator override): skip the pool and let
            // llama.cpp build its native KV cache for this model.
            log::info!(
                "[gguf] kv_path=native shared-KV disabled for {} ({reason}); using llama.cpp native KV path",
                model_path.display()
            );
            self.kv_path.store(
                GgufKvPath::Native.as_u8(),
                std::sync::atomic::Ordering::Relaxed,
            );
            self.kv_capabilities = KvBackendCapabilities::unmanaged();
            self.kv_topology = None;
            self.external_kv_usage = None;
            None
        } else {
            let n_layers = weights.model.n_layer().max(1) as usize;
            let n_head_kv = weights.model.n_head_kv().max(1) as usize;
            let head_dim_k = weights.model.n_embd_head_k().max(1) as usize;
            let head_dim_v = weights.model.n_embd_head_v().max(1) as usize;
            if head_dim_k != head_dim_v {
                return Err(EngineError::backend(format!(
                    "shared KV pool requires equal K/V head dims, got K={head_dim_k} V={head_dim_v}"
                )));
            }
            let head_dim = head_dim_k;
            let block_size = 16usize;
            let external_factory = self.external_kv_factory.clone();
            if external_factory.is_some() && weights.model.n_swa() > 0 {
                return Err(EngineError::backend(
                    "runtime-owned shared KV ABI v1 does not expose per-layer sliding-window geometry"
                        .to_string(),
                ));
            }
            let model_fingerprint = {
                use std::collections::hash_map::DefaultHasher;
                use std::hash::{Hash, Hasher};
                let mut h = DefaultHasher::new();
                weights.allocation_id.hash(&mut h);
                n_layers.hash(&mut h);
                n_head_kv.hash(&mut h);
                head_dim.hash(&mut h);
                head_dim_v.hash(&mut h);
                h.finish()
            };
            self.shared_kv_block_size = block_size;
            if let Some(factory) = external_factory {
                let effective_device_id = self.device_id;
                let requested_blocks = gguf_external_kv_block_count(n_layers, config, block_size);
                let max_blocks_per_sequence =
                    (config.ctx_per_seq as usize).div_ceil(block_size).max(1);
                let geometry = GgufExternalKvPoolGeometry {
                    device_id: effective_device_id,
                    requested_blocks,
                    block_size_tokens: block_size,
                    num_layers: n_layers,
                    num_kv_heads: n_head_kv,
                    key_head_dim: head_dim_k,
                    value_head_dim: head_dim_v,
                    max_sequences: config.max_concurrent.max(1),
                    max_blocks_per_sequence,
                    model_fingerprint,
                };
                let pool = factory(geometry).map_err(|error| {
                    EngineError::backend(format!("attach runtime-owned shared KV: {error}"))
                })?;
                self.external_kv_usage = Some(Arc::clone(&pool.usage_bytes));
                self.kv_path.store(
                    GgufKvPath::SharedKv.as_u8(),
                    std::sync::atomic::Ordering::Relaxed,
                );
                let capabilities = KvBackendCapabilities::in_process_shared_pool();
                capabilities
                    .validate()
                    .map_err(|error| EngineError::backend(error.to_string()))?;
                self.kv_topology = Some(pool.topology.clone());
                self.kv_capabilities = capabilities;
                log::info!(
                    "[gguf] kv_path=shared-kv Kapsl C-ABI runtime-owned KV pool active on device {effective_device_id}"
                );
                Some(GgufActiveKvPool::External(pool))
            } else {
                #[cfg(feature = "gguf-cuda-shared-kv")]
                {
                    // Windowed KV for SWA layers (Phase 2): ring-capped per-layer
                    // allocation, opt-in via KAPSL_GGUF_SWA_WINDOWED_KV. None keeps
                    // the uniform full allocation.
                    let windowed = gguf_windowed_kv_config(&weights.model, config, block_size);
                    // Auto-select the least-loaded registered device when
                    // KAPSL_GGUF_AUTO_DEVICE=1.
                    let effective_device_id = if self.device_pool.is_some() {
                        self.device_id
                    } else {
                        gguf_select_device(self.device_id, n_head_kv, head_dim)
                    };
                    if effective_device_id != self.device_id {
                        log::info!(
                        "[gguf] auto-device: selected device {} over {} (more free {n_head_kv}h×{head_dim}d blocks)",
                        effective_device_id, self.device_id,
                    );
                    }
                    let requested_blocks =
                        gguf_shared_kv_block_count(n_layers, config, block_size, windowed.as_ref());
                    let handle = {
                        let mut slot = self.pool_slot.lock().unwrap();
                        if let Some((device_pool, owner)) = self.device_pool.as_ref() {
                            let bytes_per_block = 2usize
                                .saturating_mul(n_head_kv)
                                .saturating_mul(block_size)
                                .saturating_mul(head_dim)
                                .saturating_mul(std::mem::size_of::<half::f16>());
                            let pool = Arc::new(
                                GpuBlockPool::from_device_pool(
                                    Arc::clone(device_pool),
                                    *owner,
                                    requested_blocks,
                                    block_size,
                                    n_head_kv,
                                    head_dim,
                                )
                                .map_err(|e| {
                                    EngineError::backend(format!("shared KV view: {e}"))
                                })?,
                            );
                            if pool.total_blocks() < n_layers {
                                return Err(EngineError::backend(format!(
                            "shared KV pool has {} blocks, but at least {n_layers} are required to hold one logical token across all layers",
                            pool.total_blocks(),
                        )));
                            }
                            if pool.total_blocks() < requested_blocks {
                                let blocks_per_full_sequence = requested_blocks
                                    .div_ceil(config.max_concurrent.max(1))
                                    .max(n_layers);
                                log::info!(
                            "[gguf] elastic shared-KV view: physical_cap={} blocks ({} MiB), configured_ceiling={} blocks for {}x{} tokens; full-context equivalents={} and request admission controls live usage",
                            pool.total_blocks(),
                            pool.total_blocks().saturating_mul(bytes_per_block) / (1024 * 1024),
                            requested_blocks,
                            config.max_concurrent,
                            config.ctx_per_seq,
                            pool.total_blocks() / blocks_per_full_sequence,
                        );
                            }
                            let handle = GpuPoolHandle::private(pool);
                            *slot = Some(handle.clone());
                            handle
                        } else if let Some(handle) = slot.as_ref() {
                            if handle.pool.is_compatible(n_head_kv, head_dim) {
                                handle.clone()
                            } else {
                                log::warn!(
                            "[gguf] Shared KV pool geometry mismatch ({}h x {}d vs {}h x {}d); creating private pool",
                            handle.pool.num_kv_heads(),
                            handle.pool.head_dim(),
                            n_head_kv,
                            head_dim
                        );
                                let device = CudaContext::new(
                                    crate::cuda_ordinal::to_cuda_ordinal(effective_device_id)
                                        .map_err(|e| EngineError::backend(e.to_string()))?,
                                )
                                .map_err(|e| EngineError::backend(format!("CUDA: {e}")))?
                                .default_stream();
                                let pool = Arc::new(
                                    GpuBlockPool::new(
                                        device,
                                        requested_blocks,
                                        block_size,
                                        n_head_kv,
                                        head_dim,
                                    )
                                    .map_err(|e| {
                                        EngineError::backend(format!("shared KV pool: {e}"))
                                    })?,
                                );
                                let handle = GpuPoolHandle::private(pool);
                                *slot = Some(handle.clone());
                                handle
                            }
                        } else {
                            let device = CudaContext::new(
                                crate::cuda_ordinal::to_cuda_ordinal(effective_device_id)
                                    .map_err(|e| EngineError::backend(e.to_string()))?,
                            )
                            .map_err(|e| EngineError::backend(format!("CUDA: {e}")))?
                            .default_stream();
                            let pool = Arc::new(
                                GpuBlockPool::new(
                                    device,
                                    requested_blocks,
                                    block_size,
                                    n_head_kv,
                                    head_dim,
                                )
                                .map_err(|e| {
                                    EngineError::backend(format!("shared KV pool: {e}"))
                                })?,
                            );
                            let handle = GpuPoolHandle::private(pool);
                            *slot = Some(handle.clone());
                            handle
                        }
                    };
                    {
                        // Prefix entries hold live GPU blocks and are keyed only by
                        // model/token hashes. Until an authenticated security domain is
                        // propagated into that key, cross-session reuse is disabled by
                        // default. Trusted single-tenant deployments can opt in.
                        let prefix_cache = if gguf_allow_cross_session_prefix_cache() {
                            let pool_blocks = handle.pool.total_blocks();
                            let env_cap = std::env::var("KAPSL_GGUF_PREFIX_CACHE_BLOCKS")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .filter(|&v| v > 0);
                            let capacity =
                                env_cap.unwrap_or_else(|| (pool_blocks / n_layers / 4).max(1));
                            log::warn!(
                        "[gguf] Cross-session prefix KV reuse explicitly enabled: capacity={} logical positions; use only within one trusted security domain",
                        capacity
                    );
                            Some(Arc::new(Mutex::new(PrefixBlockCache::new(capacity))))
                        } else {
                            if std::env::var_os("KAPSL_GGUF_PREFIX_CACHE_BLOCKS").is_some() {
                                log::warn!(
                            "[gguf] KAPSL_GGUF_PREFIX_CACHE_BLOCKS ignored because cross-session prefix reuse is disabled; set KAPSL_GGUF_ALLOW_CROSS_SESSION_PREFIX_CACHE=1 only for a trusted single-tenant deployment"
                        );
                            }
                            log::info!(
                            "[gguf] Cross-session prefix KV reuse disabled for session isolation"
                        );
                            None
                        };
                        self.kv_path.store(
                            GgufKvPath::SharedKv.as_u8(),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        log::info!(
                    "[gguf] kv_path=shared-kv Kapsl paged external KV pool active on device {effective_device_id}"
                );
                        let pool = GgufSharedKvPool::new(
                            handle,
                            self.metrics.clone(),
                            effective_device_id,
                            crate::cuda_ordinal::to_cuda_ordinal(effective_device_id)
                                .map_err(|e| EngineError::backend(e.to_string()))?,
                            n_layers,
                            config.ctx_per_seq as usize,
                            config.max_concurrent,
                            prefix_cache,
                            model_fingerprint,
                            windowed,
                        );
                        let mut capabilities = KvBackendCapabilities::in_process_shared_pool()
                            .with_feature(KvFeature::Eviction)
                            .with_feature(KvFeature::Restore);
                        if pool.state.prefix_cache.is_some() {
                            capabilities = capabilities.with_feature(KvFeature::PrefixLookup);
                        }
                        if pool.topology.cache_groups.len() > 1 {
                            capabilities =
                                capabilities.with_feature(KvFeature::MultipleCacheGroups);
                        }
                        debug_assert!(capabilities.validate().is_ok());
                        self.kv_capabilities = capabilities;
                        self.kv_topology = Some(pool.topology.clone());
                        Some(GgufActiveKvPool::Runtime(pool))
                    }
                }
                #[cfg(not(feature = "gguf-cuda-shared-kv"))]
                {
                    return Err(EngineError::backend(
                        "runtime-owned shared KV factory is missing".to_string(),
                    ));
                }
            }
        };
        if let Ok(mut snapshot) = self.metrics.lock() {
            snapshot.kv_cache_blocks_total = config.total_ctx();
            snapshot.kv_cache_blocks_free = config.total_ctx();
            snapshot.kv_cache_bytes_capacity =
                config.total_ctx().saturating_mul(config.kv_bytes_per_cell);
            snapshot.kv_cache_bytes_used = 0;
            snapshot.refresh_timestamp();
        }

        let (tx, rx) = std_mpsc::channel::<GgufRequest>();
        let model_clone = Arc::clone(&weights.model);
        let backend_clone = Arc::clone(&weights.backend);
        let metrics = Arc::clone(&self.metrics);
        let compute_memory: ComputeMemorySlot = Arc::new(Mutex::new(ContextMemory::default()));
        let compute_memory_clone = Arc::clone(&compute_memory);
        let (ready_tx, ready_rx) = std_mpsc::sync_channel(1);
        let scheduler_thread = std::thread::spawn(move || {
            run_scheduler(
                model_clone,
                backend_clone,
                rx,
                config,
                metrics,
                ready_tx,
                compute_memory_clone,
                #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
                shared_kv_pool,
            );
        });

        match ready_rx.recv_timeout(Duration::from_secs(300)) {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                let _ = scheduler_thread.join();
                #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
                {
                    self.kv_path.store(
                        GgufKvPath::Unloaded.as_u8(),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    self.kv_capabilities = KvBackendCapabilities::unmanaged();
                    self.kv_topology = None;
                    self.external_kv_usage = None;
                }
                return Err(EngineError::backend(error));
            }
            Err(error) => {
                #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
                {
                    self.kv_path.store(
                        GgufKvPath::Unloaded.as_u8(),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    self.kv_capabilities = KvBackendCapabilities::unmanaged();
                    self.kv_topology = None;
                    self.external_kv_usage = None;
                }
                return Err(EngineError::backend(format!(
                    "GGUF scheduler did not become ready: {error}"
                )));
            }
        }

        log::info!(
            "[gguf] Scheduler started: max_concurrent={}, ctx_per_seq={}",
            config.max_concurrent,
            config.ctx_per_seq
        );

        self.inner = Some(GgufInner {
            weights,
            compute_memory,
            scratch_allocation_id: gguf_scratch_allocation_id(model_path, self.instance_id),
            kv_allocation_id: gguf_kv_allocation_id(model_path, self.instance_id),
            request_tx: tx,
            scheduler_thread: Some(scheduler_thread),
            max_concurrent: config.max_concurrent,
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            ctx_per_seq: config.ctx_per_seq as usize,
            #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
            kv_bytes_per_cell: config.kv_bytes_per_cell,
        });
        Ok(())
    }

    fn actual_external_device_memory(&self) -> ExternalDeviceMemoryReport {
        // The device pool's legacy view: CUDA devices only, weights and compute.
        let Some(inner) = self.inner.as_ref() else {
            return ExternalDeviceMemoryReport::default();
        };
        let report = self.actual_placement();
        ExternalDeviceMemoryReport {
            allocations: allocations_from_placement(
                &report,
                &inner.weights.allocation_id,
                &inner.kv_allocation_id,
                &inner.scratch_allocation_id,
            )
            .into_iter()
            .filter(|allocation| allocation.class != MemoryAllocationClass::KvCache)
            .filter_map(|allocation| match allocation.domain {
                MemoryDomain::Cuda { device_id } => Some(ExternalDeviceMemory {
                    allocation_id: allocation.allocation_id,
                    device_id,
                    bytes: allocation.bytes,
                }),
                _ => None,
            })
            .collect(),
        }
    }

    fn actual_memory(&self) -> MemoryReport {
        let Some(inner) = self.inner.as_ref() else {
            return MemoryReport::default();
        };
        let placement = self.actual_placement();
        let metrics = self.metrics_snapshot();
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        let runtime_kv =
            self.kv_path.load(std::sync::atomic::Ordering::Acquire) == GgufKvPath::SharedKv.as_u8();
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        let runtime_kv = false;
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        let runtime_kv_bytes = self
            .runtime_kv_usage_bytes()
            .unwrap_or(metrics.kv_cache_bytes_used);
        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        let runtime_kv_bytes = metrics.kv_cache_bytes_used;

        // The native KV rows must carry the same id as the planned ones, so the
        // engine reconciles the plan to them instead of charging both, and so
        // replicas of one model are each charged for their own cache. A
        // runtime-owned pool row is a label only (added below).
        let mut report = MemoryReport {
            allocations: allocations_from_placement(
                &PlacementReport {
                    rows: placement
                        .rows
                        .iter()
                        .filter(|row| !(runtime_kv && row.class == MemoryAllocationClass::KvCache))
                        .cloned()
                        .collect(),
                    warnings: Vec::new(),
                },
                &inner.weights.allocation_id,
                &inner.kv_allocation_id,
                &inner.scratch_allocation_id,
            ),
        };

        if runtime_kv {
            report.push(MemoryAllocation {
                allocation_id: "gguf:active-kv".to_string(),
                domain: MemoryDomain::Cuda {
                    device_id: self.device_id,
                },
                class: MemoryAllocationClass::KvCache,
                source: MemoryAllocationSource::RuntimeManaged,
                // The runtime shared pool allocates blocks elastically, so report
                // its exact owner usage and let the load lease reconcile to zero.
                bytes: runtime_kv_bytes,
            });
        } else if !placement
            .rows
            .iter()
            .any(|row| row.class == MemoryAllocationClass::KvCache)
        {
            // llama.cpp reported no KV bytes (accessor not ready): fall back to the
            // backend's own capacity figure, in the domain of the first row or
            // the host, never in a CUDA domain by default.
            let domain = placement
                .rows
                .first()
                .map(|row| row.domain.clone())
                .unwrap_or(MemoryDomain::Host);
            report.push(MemoryAllocation {
                allocation_id: inner.kv_allocation_id.clone(),
                domain,
                class: MemoryAllocationClass::KvCache,
                source: MemoryAllocationSource::BackendManaged,
                bytes: metrics.kv_cache_bytes_capacity,
            });
        }
        report
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        {
            if self.kv_path.load(std::sync::atomic::Ordering::Acquire)
                != GgufKvPath::SharedKv.as_u8()
            {
                return MemoryReport::default();
            }
            let Some(inner) = self.inner.as_ref() else {
                return MemoryReport::default();
            };
            // Use the actual tokenizer because a chat template can add tokens
            // that are absent from the request bytes. If estimation fails, use
            // a full per-sequence context so admission remains conservative.
            let prompt_tokens = Self::extract_prompt(request)
                .and_then(|prompt| gguf_prepare_prompt(&inner.weights.model, prompt))
                .and_then(|prompt| {
                    inner
                        .weights
                        .model
                        .str_to_token(&prompt, AddBos::Always)
                        .map(|tokens| tokens.len())
                        .map_err(|error| {
                            EngineError::backend(format!("tokenization failed: {error}"))
                        })
                })
                .unwrap_or(inner.ctx_per_seq);
            let bytes = planned_gguf_request_kv_bytes(
                prompt_tokens,
                request
                    .metadata
                    .as_ref()
                    .and_then(|metadata| metadata.max_new_tokens)
                    .unwrap_or(512) as usize,
                inner.ctx_per_seq,
                self.shared_kv_block_size,
                inner.kv_bytes_per_cell,
            );
            MemoryReport {
                allocations: vec![MemoryAllocation {
                    allocation_id: "gguf:request-kv".to_string(),
                    domain: MemoryDomain::Cuda {
                        device_id: self.device_id,
                    },
                    class: MemoryAllocationClass::KvCache,
                    source: MemoryAllocationSource::RuntimeManaged,
                    bytes,
                }],
            }
        }

        #[cfg(not(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv")))]
        {
            let _ = request;
            MemoryReport::default()
        }
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        self.infer_with_optional_memory_admission(request, None, None)
    }

    fn infer_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.infer_with_optional_memory_admission(request, Some(admission), None)
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        self.infer_stream_with_optional_memory_admission(request, None, None)
    }

    fn infer_stream_with_memory_admission(
        &self,
        request: &InferenceRequest,
        admission: RequestMemoryAdmission,
    ) -> EngineStream {
        self.infer_stream_with_optional_memory_admission(request, Some(admission), None)
    }

    fn unload(&mut self) {
        if let Some(inner) = self.inner.take() {
            let GgufInner {
                weights,
                request_tx,
                mut scheduler_thread,
                ..
            } = inner;
            drop(request_tx);
            if let Some(thread) = scheduler_thread.take() {
                if thread.join().is_err() {
                    log::warn!("[gguf] Scheduler thread panicked during unload");
                }
            }
            drop(weights);
        }
        if let Ok(mut metrics) = self.metrics.lock() {
            *metrics = EngineMetrics::new();
        }
        #[cfg(any(feature = "gguf-cuda-shared-kv", feature = "gguf-external-kv"))]
        {
            self.kv_path.store(
                GgufKvPath::Unloaded.as_u8(),
                std::sync::atomic::Ordering::Relaxed,
            );
            self.kv_capabilities = KvBackendCapabilities::unmanaged();
            self.kv_topology = None;
            self.external_kv_usage = None;
        }
        log::info!("[gguf] Backend unloaded");
    }

    fn metrics(&self) -> EngineMetrics {
        self.metrics_snapshot()
    }

    /// The GGUF backend runs its own continuous batcher (`run_scheduler`) that
    /// multiplexes concurrent requests across `max_concurrent` sequence slots.
    /// The scheduler must dispatch requests individually rather than coalesce
    /// them via `infer_batch`, so it advertises self-batching (and keeps
    /// `max_batch()` at the default 1).
    fn self_batches(&self) -> bool {
        true
    }

    fn batching_policy(&self) -> BatchingPolicy {
        let max_requests = self
            .inner
            .as_ref()
            .map(|inner| inner.max_concurrent)
            .unwrap_or_else(max_concurrent);
        BatchingPolicy::continuous(max_requests).with_priority_support()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        if self.inner.is_some() {
            Ok(())
        } else {
            Err(EngineError::ModelNotLoaded)
        }
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        let inner = self.inner.as_ref()?;
        Some(EngineModelInfo {
            input_names: vec!["text".to_string()],
            output_names: vec!["text".to_string()],
            input_shapes: vec![vec![-1]],
            output_shapes: vec![vec![-1]],
            input_dtypes: vec!["uint8".to_string()],
            output_dtypes: vec!["uint8".to_string()],
            framework: Some("gguf".to_string()),
            model_version: None,
            peak_concurrency: Some(inner.max_concurrent as u32),
        })
    }
}
