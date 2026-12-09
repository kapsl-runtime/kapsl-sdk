//! `Engine` for [`NativeBackend`]: memory reports, load, inference and
//! streaming through the scheduler, unload, metrics and hot swap.

use crate::native::inner::{
    native_batching_policy, planned_kv_bytes, planned_weight_bytes, run_scheduler, upload_weights,
    BackendInner, BackendState, BatchDecodeScratch, NativeBackend, PrefillScratch, SchedulerCmd,
    SchedulerRequest, MAX_BATCH,
};
use async_trait::async_trait;
use cudarc::cublas::CudaBlas;
use cudarc::driver::CudaContext;
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, EngineError, EngineMetrics, EngineModelInfo, EngineStream,
    ExternalDeviceMemory, ExternalDeviceMemoryReport, InferenceRequest,
    MemoryAllocation as EngineMemoryAllocation,
    MemoryAllocationClass as EngineMemoryAllocationClass,
    MemoryAllocationSource as EngineMemoryAllocationSource, MemoryDomain as EngineMemoryDomain,
    MemoryReport, TensorDtype,
};
use kapsl_hal::gpu_arena::{
    GpuBlockPool, GpuBuffer, GpuPoolHandle, PoolAllocationClass, PoolOwner,
};
use kapsl_loader::load_safetensors;
use rand::SeedableRng;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

#[async_trait]
impl kapsl_engine_api::Engine for NativeBackend {
    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        let bytes = planned_weight_bytes(model_path)?;
        let kv_bytes = planned_kv_bytes(model_path)?;
        let source = if self.device_pool.is_some() {
            EngineMemoryAllocationSource::RuntimeManaged
        } else {
            EngineMemoryAllocationSource::BackendManaged
        };
        Ok(MemoryReport {
            allocations: vec![
                EngineMemoryAllocation {
                    allocation_id: self.external_allocation_id.clone(),
                    domain: EngineMemoryDomain::Cuda {
                        device_id: self.device_id as usize,
                    },
                    class: EngineMemoryAllocationClass::PersistentWeights,
                    source,
                    bytes,
                },
                EngineMemoryAllocation {
                    allocation_id: format!("{}:scratch", self.external_allocation_id),
                    domain: EngineMemoryDomain::Cuda {
                        device_id: self.device_id as usize,
                    },
                    class: EngineMemoryAllocationClass::TransientWorkspace,
                    source,
                    bytes: (bytes / 8).max(256 * 1024 * 1024),
                },
                EngineMemoryAllocation {
                    allocation_id: format!("{}:kv", self.external_allocation_id),
                    domain: EngineMemoryDomain::Cuda {
                        device_id: self.device_id as usize,
                    },
                    class: EngineMemoryAllocationClass::KvCache,
                    source,
                    bytes: if self.device_pool.is_some() {
                        0
                    } else {
                        kv_bytes
                    },
                },
                EngineMemoryAllocation {
                    allocation_id: format!("{}:block-table", self.external_allocation_id),
                    domain: EngineMemoryDomain::Cuda {
                        device_id: self.device_id as usize,
                    },
                    class: EngineMemoryAllocationClass::BlockTable,
                    source,
                    bytes: 0,
                },
            ],
        })
    }

    fn planned_external_device_memory(
        &self,
        model_path: &Path,
    ) -> Result<ExternalDeviceMemoryReport, EngineError> {
        if self.device_pool.is_some() {
            return Ok(ExternalDeviceMemoryReport::default());
        }
        let bytes = planned_weight_bytes(model_path)?;
        Ok(ExternalDeviceMemoryReport {
            allocations: vec![
                ExternalDeviceMemory {
                    allocation_id: self.external_allocation_id.clone(),
                    device_id: self.device_id as usize,
                    bytes,
                },
                ExternalDeviceMemory {
                    allocation_id: format!("{}:scratch", self.external_allocation_id),
                    device_id: self.device_id as usize,
                    bytes: (bytes / 8).max(256 * 1024 * 1024),
                },
            ],
        })
    }

    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        let dir = if model_path.is_dir() {
            model_path.to_path_buf()
        } else {
            model_path.parent().unwrap_or(model_path).to_path_buf()
        };

        let cpu = load_safetensors(&dir)
            .map_err(|e| EngineError::backend(format!("safetensors: {e}")))?;
        let config = cpu.config.clone();
        self.kv_layers
            .store(config.num_hidden_layers, Ordering::Release);
        log::info!(
            "NativeBackend: {} layers, {}Q/{}KV heads, h={}, vocab={}",
            config.num_hidden_layers,
            config.num_attention_heads,
            config.num_kv_heads(),
            config.hidden_size,
            config.vocab_size,
        );

        let device = if let Some((pool, _)) = self.device_pool.as_ref() {
            Arc::clone(pool.device())
        } else {
            CudaContext::new(
                kapsl_llm::cuda_ordinal::to_cuda_ordinal(self.device_id as usize)
                    .map_err(|e| EngineError::backend(e.to_string()))?,
            )
            .map_err(|e| EngineError::backend(format!("CUDA: {e}")))?
            .default_stream()
        };
        let blas = Arc::new(
            CudaBlas::new(device.clone())
                .map_err(|e| EngineError::backend(format!("cuBLAS: {e}")))?,
        );

        let pool_owner = self
            .device_pool
            .as_ref()
            .map(|(_, owner)| *owner)
            .unwrap_or(PoolOwner::native(0, 0, PoolAllocationClass::KvCache));
        let device_pool = self.device_pool.as_ref().map(|(pool, _)| pool);
        let weights = upload_weights(
            &device,
            device_pool,
            pool_owner.with_class(PoolAllocationClass::PersistentWeights),
            &cpu,
        )?;
        let weight_bytes = weights.byte_len();
        drop(cpu);

        let block_size = 16usize;
        let pool_slot = Arc::clone(&self.pool_slot);
        let (block_pool, pool_cap): (Arc<GpuBlockPool>, Arc<AtomicUsize>) = {
            let mut slot = pool_slot.lock().unwrap();
            if let Some((device_pool, owner)) = self.device_pool.as_ref() {
                let bps = (config.max_position_embeddings + block_size - 1) / block_size;
                let requested_blocks = config.num_hidden_layers * MAX_BATCH * bps;
                let p = Arc::new(
                    GpuBlockPool::from_device_pool(
                        Arc::clone(device_pool),
                        *owner,
                        requested_blocks,
                        block_size,
                        config.num_kv_heads(),
                        config.head_dim(),
                    )
                    .map_err(|e| EngineError::backend(format!("block pool view: {e}")))?,
                );
                let h = GpuPoolHandle::private(p.clone());
                let cap = h.blocks_per_engine.clone();
                *slot = Some(h);
                (p, cap)
            } else if let Some(ref handle) = *slot {
                if handle
                    .pool
                    .is_compatible(config.num_kv_heads(), config.head_dim())
                {
                    log::info!(
                        "[native] Attaching to shared GpuBlockPool ({} free, cap {})",
                        handle.pool.free_count(),
                        handle.cap()
                    );
                    (handle.pool.clone(), handle.blocks_per_engine.clone())
                } else {
                    log::warn!("[native] Pool geometry mismatch ({}h×{}d vs {}h×{}d), creating private pool",
                        handle.pool.num_kv_heads(), handle.pool.head_dim(),
                        config.num_kv_heads(), config.head_dim());
                    let bps = (config.max_position_embeddings + block_size - 1) / block_size;
                    let num_blocks = config.num_hidden_layers * MAX_BATCH * bps;
                    let p = Arc::new(
                        GpuBlockPool::new(
                            device.clone(),
                            num_blocks,
                            block_size,
                            config.num_kv_heads(),
                            config.head_dim(),
                        )
                        .map_err(|e| EngineError::backend(format!("block pool: {e}")))?,
                    );
                    let h = GpuPoolHandle::private(p.clone());
                    let cap = h.blocks_per_engine.clone();
                    *slot = Some(h);
                    (p, cap)
                }
            } else {
                let bps = (config.max_position_embeddings + block_size - 1) / block_size;
                let num_blocks = config.num_hidden_layers * MAX_BATCH * bps;
                let p = Arc::new(
                    GpuBlockPool::new(
                        device.clone(),
                        num_blocks,
                        block_size,
                        config.num_kv_heads(),
                        config.head_dim(),
                    )
                    .map_err(|e| EngineError::backend(format!("block pool: {e}")))?,
                );
                let h = GpuPoolHandle::private(p.clone());
                let cap = h.blocks_per_engine.clone();
                *slot = Some(h);
                (p, cap)
            }
        };

        let h = config.hidden_size;
        let nq = config.num_attention_heads;
        let nkv = config.num_kv_heads();
        let hd = config.head_dim();
        let inter = config.intermediate_size;
        let vocab = config.vocab_size;

        let workspace_owner = pool_owner.with_class(PoolAllocationClass::TransientWorkspace);
        let alloc1 = |n: usize| {
            GpuBuffer::zeros(&device, device_pool, workspace_owner, n)
                .map_err(|e| EngineError::backend(format!("alloc: {e}")))
        };

        let prefill = PrefillScratch::new(
            &device,
            device_pool,
            workspace_owner,
            h,
            nq * hd,
            nkv * hd,
            inter,
        )?;
        let batch = BatchDecodeScratch::new(
            &device,
            device_pool,
            workspace_owner,
            MAX_BATCH,
            h,
            nq * hd,
            nkv * hd,
            inter,
            vocab,
        )?;

        let inner = BackendInner {
            device: device.clone(),
            device_pool: device_pool.cloned(),
            pool_owner,
            blas,
            weights,
            external_weight_bytes: Arc::clone(&self.external_weight_bytes),
            block_pool,
            pool_cap,
            allocated_blocks: 0,
            config,
            norm_buf: alloc1(h)?,
            logits_buf: alloc1(vocab)?,
            argmax_buf: GpuBuffer::zeros(&device, device_pool, workspace_owner, 1)
                .map_err(|e| EngineError::backend(format!("argmax buf: {e}")))?,
            batch,
            sessions: HashMap::new(),
            rng: rand::rngs::SmallRng::from_entropy(),
            prefill,
            staged: None,
        };

        let (tx, rx) = std::sync::mpsc::sync_channel::<SchedulerCmd>(256);
        let handle = std::thread::spawn(move || run_scheduler(inner, rx));

        let mut guard = self.state.lock().unwrap();
        *guard = Some(BackendState {
            tx,
            thread: Some(handle),
            is_staged: Arc::new(AtomicBool::new(false)),
        });
        self.external_weight_bytes
            .store(weight_bytes, Ordering::Release);
        log::info!("NativeBackend: scheduler started (MAX_BATCH={})", MAX_BATCH);
        Ok(())
    }

    fn actual_external_device_memory(&self) -> ExternalDeviceMemoryReport {
        if self.device_pool.is_some() {
            return ExternalDeviceMemoryReport::default();
        }
        let bytes = self.external_weight_bytes.load(Ordering::Acquire);
        if bytes == 0 {
            ExternalDeviceMemoryReport::default()
        } else {
            ExternalDeviceMemoryReport::single(
                self.external_allocation_id.clone(),
                self.device_id as usize,
                bytes,
            )
        }
    }

    fn actual_memory(&self) -> MemoryReport {
        let bytes = self.external_weight_bytes.load(Ordering::Acquire);
        if bytes == 0 {
            return MemoryReport::default();
        }
        let domain = EngineMemoryDomain::Cuda {
            device_id: self.device_id as usize,
        };
        let Some((pool, owner)) = self.device_pool.as_ref() else {
            let kv_bytes = self
                .pool_slot
                .lock()
                .unwrap()
                .as_ref()
                .map(|handle| handle.pool.capacity_bytes())
                .unwrap_or(0);
            return MemoryReport {
                allocations: vec![
                    EngineMemoryAllocation {
                        allocation_id: self.external_allocation_id.clone(),
                        domain: domain.clone(),
                        class: EngineMemoryAllocationClass::PersistentWeights,
                        source: EngineMemoryAllocationSource::BackendManaged,
                        bytes,
                    },
                    EngineMemoryAllocation {
                        allocation_id: format!("{}:scratch", self.external_allocation_id),
                        domain: domain.clone(),
                        class: EngineMemoryAllocationClass::TransientWorkspace,
                        source: EngineMemoryAllocationSource::BackendManaged,
                        bytes: (bytes / 8).max(256 * 1024 * 1024),
                    },
                    EngineMemoryAllocation {
                        allocation_id: format!("{}:kv", self.external_allocation_id),
                        domain,
                        class: EngineMemoryAllocationClass::KvCache,
                        source: EngineMemoryAllocationSource::BackendManaged,
                        bytes: kv_bytes,
                    },
                ],
            };
        };
        let rows = [
            (
                self.external_allocation_id.clone(),
                PoolAllocationClass::PersistentWeights,
                EngineMemoryAllocationClass::PersistentWeights,
            ),
            (
                format!("{}:scratch", self.external_allocation_id),
                PoolAllocationClass::TransientWorkspace,
                EngineMemoryAllocationClass::TransientWorkspace,
            ),
            (
                format!("{}:kv", self.external_allocation_id),
                PoolAllocationClass::KvCache,
                EngineMemoryAllocationClass::KvCache,
            ),
            (
                format!("{}:block-table", self.external_allocation_id),
                PoolAllocationClass::BlockTable,
                EngineMemoryAllocationClass::BlockTable,
            ),
        ];
        MemoryReport {
            allocations: rows
                .into_iter()
                .map(
                    |(allocation_id, pool_class, class)| EngineMemoryAllocation {
                        allocation_id,
                        domain: domain.clone(),
                        class,
                        source: EngineMemoryAllocationSource::RuntimeManaged,
                        bytes: pool.owner_usage_bytes(owner.with_class(pool_class)),
                    },
                )
                .collect(),
        }
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        if self.device_pool.is_none() {
            return MemoryReport::default();
        }
        let Some(handle) = self.pool_slot.lock().unwrap().clone() else {
            return MemoryReport::default();
        };
        let prompt_tokens = request.input.data.len() / std::mem::size_of::<i32>();
        let max_new_tokens = request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.max_new_tokens)
            .unwrap_or(128) as usize;
        let token_blocks = prompt_tokens
            .saturating_add(max_new_tokens)
            .div_ceil(handle.pool.block_size());
        let blocks = self
            .kv_layers
            .load(Ordering::Acquire)
            .saturating_mul(token_blocks)
            .min(handle.cap());
        MemoryReport {
            allocations: vec![EngineMemoryAllocation {
                allocation_id: format!("{}:request-kv", self.external_allocation_id),
                domain: EngineMemoryDomain::Cuda {
                    device_id: self.device_id as usize,
                },
                class: EngineMemoryAllocationClass::KvCache,
                source: EngineMemoryAllocationSource::RuntimeManaged,
                bytes: blocks.saturating_mul(handle.pool.bytes_per_block()),
            }],
        }
    }

    fn infer(&self, req: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        let tx = self.get_tx()?;
        let prompt = Self::extract_token_ids(req)?;
        let (max_new, eos, sp) = Self::decode_params(req);
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();

        tx.send(SchedulerCmd::Request(SchedulerRequest {
            prompt_ids: prompt,
            max_new_tokens: max_new,
            eos,
            sp,
            session_id: req.session_id.clone(),
            cancel: req.cancellation.clone(),
            stream_tx: None,
            result_tx,
        }))
        .map_err(|_| EngineError::backend("scheduler not running"))?;

        let generated = result_rx
            .blocking_recv()
            .map_err(|_| EngineError::backend("scheduler crashed"))??;
        pack_tokens(&generated)
    }

    fn infer_stream(&self, req: &InferenceRequest) -> EngineStream {
        let tx = match self.get_tx() {
            Ok(t) => t,
            Err(e) => return Box::pin(futures::stream::once(async { Err(e) })),
        };

        let prompt = match Self::extract_token_ids(req) {
            Ok(v) => v,
            Err(e) => return Box::pin(futures::stream::once(async { Err(e) })),
        };
        let (max_new, eos, sp) = Self::decode_params(req);
        let (result_tx, result_rx) =
            tokio::sync::oneshot::channel::<Result<Vec<u32>, EngineError>>();
        let (stream_tx, stream_rx) =
            tokio::sync::mpsc::channel::<Result<BinaryTensorPacket, EngineError>>(64);

        let send_result = tx.send(SchedulerCmd::Request(SchedulerRequest {
            prompt_ids: prompt,
            max_new_tokens: max_new,
            eos,
            sp,
            session_id: req.session_id.clone(),
            cancel: req.cancellation.clone(),
            stream_tx: Some(stream_tx),
            result_tx,
        }));

        if let Err(_) = send_result {
            let e = EngineError::backend("scheduler not running");
            return Box::pin(futures::stream::once(async { Err(e) }));
        }

        // Drop result_rx — we only care about the stream of individual tokens.
        drop(result_rx);

        Box::pin(futures::stream::unfold(stream_rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        }))
    }

    fn unload(&mut self) {
        let state = self.state.lock().unwrap().take();
        if let Some(mut bs) = state {
            // Dropping the sender causes the scheduler to see a closed channel and exit.
            drop(bs.tx);
            if let Some(t) = bs.thread.take() {
                let _ = t.join();
            }
        }
        self.external_weight_bytes.store(0, Ordering::Release);
        self.kv_layers.store(0, Ordering::Release);
        log::info!("NativeBackend: unloaded");
    }

    fn metrics(&self) -> EngineMetrics {
        // Metrics are approximate — reading from the scheduler thread would require
        // a round-trip.  Return zeros for now; a future PR can add atomic counters.
        EngineMetrics {
            batch_size: MAX_BATCH,
            ..EngineMetrics::default()
        }
    }

    fn batching_policy(&self) -> BatchingPolicy {
        native_batching_policy()
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        // We can't query the scheduler thread synchronously from a non-blocking fn.
        // Return None when unloaded; when loaded we return static info.
        let loaded = self.state.lock().unwrap().is_some();
        if !loaded {
            return None;
        }
        Some(EngineModelInfo {
            input_names: vec!["input_ids".into()],
            output_names: vec!["output_ids".into()],
            input_shapes: vec![vec![-1]],
            output_shapes: vec![vec![-1]],
            input_dtypes: vec!["int32".into()],
            output_dtypes: vec!["int32".into()],
            framework: Some("native-cuda".into()),
            model_version: Some("native-cuda".into()),
            peak_concurrency: Some(MAX_BATCH as u32),
        })
    }

    fn health_check(&self) -> Result<(), EngineError> {
        if self.state.lock().unwrap().is_some() {
            Ok(())
        } else {
            Err(EngineError::ModelNotLoaded)
        }
    }

    fn supports_swap(&self) -> bool {
        true
    }

    fn is_staged(&self) -> bool {
        self.state
            .lock()
            .unwrap()
            .as_ref()
            .map(|bs| bs.is_staged.load(Ordering::Relaxed))
            .unwrap_or(false)
    }

    async fn stage(&self, path: &Path) -> Result<(), EngineError> {
        let path = path.to_owned();
        let tx = self.get_tx()?;
        let is_staged_flag = self
            .state
            .lock()
            .unwrap()
            .as_ref()
            .map(|bs| Arc::clone(&bs.is_staged))
            .ok_or(EngineError::ModelNotLoaded)?;

        let staged = tokio::task::spawn_blocking(move || {
            let dir = if path.is_dir() {
                path.clone()
            } else {
                path.parent().unwrap_or(&path).to_path_buf()
            };
            log::info!("NativeBackend: staging model from {:?}…", dir);
            let weights = load_safetensors(&dir)
                .map_err(|e| EngineError::backend(format!("stage load: {e}")))?;
            log::info!(
                "NativeBackend: converting {} layers to f16 during staging…",
                weights.layers.len()
            );
            Ok::<_, EngineError>(BackendInner::to_staged(weights))
        })
        .await
        .map_err(|e| EngineError::backend(format!("stage task: {e}")))??;

        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        tx.send(SchedulerCmd::StoreStaged {
            staged,
            reply: reply_tx,
        })
        .map_err(|_| EngineError::backend("scheduler not running"))?;
        reply_rx
            .await
            .map_err(|_| EngineError::backend("scheduler crashed"))?;
        is_staged_flag.store(true, Ordering::Relaxed);
        Ok(())
    }

    async fn swap(&self) -> Result<(), EngineError> {
        let tx = self.get_tx()?;
        let is_staged_flag = self
            .state
            .lock()
            .unwrap()
            .as_ref()
            .map(|bs| Arc::clone(&bs.is_staged))
            .ok_or(EngineError::ModelNotLoaded)?;

        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        tx.send(SchedulerCmd::Swap { reply: reply_tx })
            .map_err(|_| EngineError::backend("scheduler not running"))?;
        let result = reply_rx
            .await
            .map_err(|_| EngineError::backend("scheduler crashed"))?;
        if result.is_ok() {
            is_staged_flag.store(false, Ordering::Relaxed);
        }
        result
    }
}

pub(super) fn token_to_packet(token_id: u32) -> BinaryTensorPacket {
    let data = (token_id as i32).to_le_bytes().to_vec();
    BinaryTensorPacket::new(vec![1], TensorDtype::Int32, data).expect("valid packet")
}

fn pack_tokens(ids: &[u32]) -> Result<BinaryTensorPacket, EngineError> {
    let mut data = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        data.extend_from_slice(&(id as i32).to_le_bytes());
    }
    BinaryTensorPacket::new(vec![ids.len() as i64], TensorDtype::Int32, data)
        .map_err(|e| EngineError::backend(format!("pack: {e}")))
}
