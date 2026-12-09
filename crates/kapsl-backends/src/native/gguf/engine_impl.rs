//! `Engine` for [`GgufNativeBackend`]: memory reports, load, inference
//! and streaming, unload and metrics.

use crate::gguf_native::inner::{
    get_llama_backend, kv_pool_block_count, planned_kv_bytes, upload_weights, BackendInner,
    DecodeState, GgufNativeBackend, PrefillScratch, SessionState,
};
use async_stream::stream;
use async_trait::async_trait;
use cudarc::cublas::CudaBlas;
use cudarc::driver::CudaContext;
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, Engine, EngineError, EngineMetrics, EngineModelInfo,
    EngineStream, ExternalDeviceMemory, ExternalDeviceMemoryReport, InferenceRequest,
    MemoryAllocation as EngineMemoryAllocation,
    MemoryAllocationClass as EngineMemoryAllocationClass,
    MemoryAllocationSource as EngineMemoryAllocationSource, MemoryDomain as EngineMemoryDomain,
    MemoryReport, TensorDtype,
};
use kapsl_hal::gpu_arena::{
    GpuBlockPool, GpuBuffer, GpuPoolHandle, PoolAllocationClass, PoolOwner,
};
use kapsl_loader::load_gguf_weights;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use rand::SeedableRng;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[async_trait]
impl Engine for GgufNativeBackend {
    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        let bytes = std::fs::metadata(model_path)
            .map_err(|e| EngineError::backend(format!("stat GGUF model: {e}")))?
            .len() as usize;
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
        let bytes = std::fs::metadata(model_path)
            .map_err(|e| EngineError::backend(format!("stat GGUF model: {e}")))?
            .len() as usize;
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
        let path = model_path.to_owned();
        let device_id = self.device_id;
        let inner_arc = Arc::clone(&self.inner);
        let pool_slot = Arc::clone(&self.pool_slot);
        let device_pool = self.device_pool.clone();

        tokio::task::spawn_blocking(move || {
            // ── Load GGUF weights → dequantize to f16 ──────────────────
            log::info!("[gguf-native] Loading GGUF weights from {:?}", path);
            let cpu_weights = load_gguf_weights(&path)
                .map_err(|e| EngineError::backend(format!("GGUF load: {e}")))?;
            let config = cpu_weights.config.clone();
            log::info!(
                "[gguf-native] {} layers, {}Q/{}KV heads, h={}, vocab={}",
                config.num_hidden_layers, config.num_attention_heads,
                config.num_kv_heads(), config.hidden_size, config.vocab_size,
            );

            // ── Initialise llama.cpp backend for tokenization only ──────
            log::info!("[gguf-native] Loading llama.cpp model for tokenization");
            let llm_backend = get_llama_backend()?;
            let params = LlamaModelParams::default().with_n_gpu_layers(0); // CPU-only; no inference
            let llm_model = LlamaModel::load_from_file(&llm_backend, &path, &params)
                .map_err(|e| EngineError::backend(format!("llama model (tokenizer): {e}")))?;
            let eos_token = llm_model.token_eos().0;

            // ── Upload weights to GPU ────────────────────────────────────
            let device = CudaContext::new(kapsl_llm::cuda_ordinal::to_cuda_ordinal(device_id as usize).map_err(|e| EngineError::backend(e.to_string()))?)
                .map_err(|e| EngineError::backend(format!("CUDA: {e}")))?
                .default_stream();
            let blas = Arc::new(CudaBlas::new(device.clone())
                .map_err(|e| EngineError::backend(format!("cuBLAS: {e}")))?);
            let pool_owner = device_pool.as_ref().map(|(_, owner)| *owner).unwrap_or(
                PoolOwner::gguf(0, 0, PoolAllocationClass::KvCache),
            );
            let central_pool = device_pool.as_ref().map(|(pool, _)| pool);
            let weights = upload_weights(
                &device,
                central_pool,
                pool_owner.with_class(PoolAllocationClass::PersistentWeights),
                &cpu_weights,
            )?;
            drop(cpu_weights);

            // ── Block pool ───────────────────────────────────────────────
            let block_size = 16usize;
            let (block_pool, pool_cap): (Arc<GpuBlockPool>, Arc<AtomicUsize>) = {
                let mut slot = pool_slot.lock().unwrap();
                if let Some((device_pool, owner)) = device_pool.as_ref() {
                    let requested_blocks = kv_pool_block_count(&config, block_size);
                    let p = Arc::new(GpuBlockPool::from_device_pool(
                        Arc::clone(device_pool), *owner, requested_blocks, block_size,
                        config.num_kv_heads(), config.head_dim())
                        .map_err(|e| EngineError::backend(format!("block pool view: {e}")))?);
                    let h = GpuPoolHandle::private(p.clone());
                    let cap = h.blocks_per_engine.clone();
                    *slot = Some(h);
                    (p, cap)
                } else if let Some(ref handle) = *slot {
                    if handle.pool.is_compatible(config.num_kv_heads(), config.head_dim()) {
                        log::info!("[gguf-native] Attaching to shared GpuBlockPool ({} free, cap {})",
                            handle.pool.free_count(), handle.cap());
                        (handle.pool.clone(), handle.blocks_per_engine.clone())
                    } else {
                        log::warn!("[gguf-native] Pool geometry mismatch ({}h×{}d vs {}h×{}d), creating private pool",
                            handle.pool.num_kv_heads(), handle.pool.head_dim(),
                            config.num_kv_heads(), config.head_dim());
                        let num_blocks = kv_pool_block_count(&config, block_size);
                        let p = Arc::new(GpuBlockPool::new(device.clone(), num_blocks, block_size,
                            config.num_kv_heads(), config.head_dim())
                            .map_err(|e| EngineError::backend(format!("block pool: {e}")))?);
                        let h = GpuPoolHandle::private(p.clone());
                        let cap = h.blocks_per_engine.clone();
                        *slot = Some(h);
                        (p, cap)
                    }
                } else {
                    let num_blocks = kv_pool_block_count(&config, block_size);
                    let p = Arc::new(GpuBlockPool::new(device.clone(), num_blocks, block_size,
                        config.num_kv_heads(), config.head_dim())
                        .map_err(|e| EngineError::backend(format!("block pool: {e}")))?);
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
            let workspace_owner =
                pool_owner.with_class(PoolAllocationClass::TransientWorkspace);
            let ctx_scalar_buf = GpuBuffer::from_host(
                &device,
                central_pool,
                workspace_owner,
                &[0i32],
            )
                .map_err(|e| EngineError::backend(format!("ctx buf: {e}")))?;
            let prefill = PrefillScratch::new(
                &device,
                central_pool,
                workspace_owner,
                h,
                nq * hd,
                nkv * hd,
                inter,
            )?;
            let argmax_buf = GpuBuffer::zeros(&device, central_pool, workspace_owner, 1)
                .map_err(|e| EngineError::backend(format!("argmax buf: {e}")))?;
            // Batch decode GPU buffers — seeded at size 1; grow on first use
            let dae = |tag: &'static str| move |e| EngineError::backend(format!("dec {tag}: {e}"));
            let dec_batch_logits = GpuBuffer::zeros(&device, central_pool, workspace_owner, vocab).map_err(dae("logits"))?;
            let dec_batch_norm   = GpuBuffer::zeros(&device, central_pool, workspace_owner, h).map_err(dae("norm"))?;
            let alloc = |len| GpuBuffer::zeros(&device, central_pool, workspace_owner, len)
                .map_err(|e| EngineError::backend(format!("alloc: {e}")));
            let hidden_buf    = alloc(h)?;
            let norm_buf      = alloc(h)?;
            let residual_buf  = alloc(h)?;
            let q_buf         = alloc(nq * hd)?;
            let k_buf         = alloc(nkv * hd)?;
            let v_buf         = alloc(nkv * hd)?;
            let attn_buf      = alloc(nq * hd)?;
            let gate_buf      = alloc(inter)?;
            let up_buf        = alloc(inter)?;
            let swiglu_buf    = alloc(inter)?;
            let ffn_input_buf = alloc(h)?;
            let ffn_out_buf   = alloc(h)?;
            let o_proj_buf    = alloc(h)?;
            let logits_buf    = alloc(vocab)?;

            let backend = BackendInner {
                device,
                device_pool: central_pool.cloned(),
                pool_owner,
                blas, config, weights, block_pool, pool_cap, allocated_blocks: 0,
                llm_backend,
                llm_model: Arc::new(llm_model),
                eos_token,
                hidden_buf, norm_buf, residual_buf, q_buf, k_buf, v_buf, attn_buf,
                gate_buf, up_buf, swiglu_buf, ffn_input_buf, ffn_out_buf, o_proj_buf, logits_buf,
                ctx_scalar_buf,
                gpu_block_tables:    Vec::new(),
                gpu_block_table_len: 0,
                sessions:       HashMap::new(),
                rng:            rand::rngs::SmallRng::from_entropy(),
                prefill,
                argmax_buf,
                dec_batch_cap: 1, dec_batch_logits, dec_batch_norm,
            };
            *inner_arc.lock().unwrap() = Some(backend);
            log::info!("[gguf-native] Ready");
            Ok(())
        })
        .await
        .map_err(|e| EngineError::backend(format!("load task: {e}")))?
    }

    fn actual_external_device_memory(&self) -> ExternalDeviceMemoryReport {
        if self.device_pool.is_some() {
            return ExternalDeviceMemoryReport::default();
        }
        let bytes = self
            .inner
            .lock()
            .unwrap()
            .as_ref()
            .map(|inner| inner.weights.byte_len())
            .unwrap_or(0);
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
        let bytes = self
            .inner
            .lock()
            .unwrap()
            .as_ref()
            .map(|inner| inner.weights.byte_len())
            .unwrap_or(0);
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
        let guard = self.inner.lock().unwrap();
        let Some(inner) = guard.as_ref() else {
            return MemoryReport::default();
        };
        // UTF-8 bytes plus BOS are a conservative upper bound for the
        // tokenizer's prompt tokens without mutating tokenizer state.
        let prompt_tokens = request.input.data.len().saturating_add(1);
        let max_new_tokens = request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.max_new_tokens)
            .unwrap_or(512) as usize;
        let token_blocks = prompt_tokens
            .saturating_add(max_new_tokens)
            .div_ceil(inner.block_pool.block_size());
        let blocks = inner
            .config
            .num_hidden_layers
            .saturating_mul(token_blocks)
            .min(inner.pool_cap.load(Ordering::Acquire));
        MemoryReport {
            allocations: vec![EngineMemoryAllocation {
                allocation_id: format!("{}:request-kv", self.external_allocation_id),
                domain: EngineMemoryDomain::Cuda {
                    device_id: self.device_id as usize,
                },
                class: EngineMemoryAllocationClass::KvCache,
                source: EngineMemoryAllocationSource::RuntimeManaged,
                bytes: blocks.saturating_mul(inner.block_pool.bytes_per_block()),
            }],
        }
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        let prompt = Self::extract_prompt(request)?;
        let (max_new, sp) = Self::decode_params(request);
        let greedy = sp.temperature < 1e-6;
        let sid = request.session_id.clone();

        // Non-greedy: single-sequence path (holds lock throughout)
        if !greedy {
            let mut guard = self.inner.lock().unwrap();
            let b = guard.as_mut().ok_or(EngineError::ModelNotLoaded)?;
            let prompt_ids = b
                .llm_model
                .str_to_token(&prompt, AddBos::Always)
                .map_err(|e| EngineError::invalid_input(format!("tokenize: {e}")))?
                .into_iter()
                .map(|t| t.0 as u32)
                .collect::<Vec<_>>();
            let text = if let Some(ref sid_str) = sid {
                let mut sess = b.sessions.remove(sid_str.as_str()).unwrap_or(SessionState {
                    block_tables: Vec::new(),
                    context_len: 0,
                });
                let r = b.run_decode(
                    &prompt_ids,
                    &mut sess,
                    max_new,
                    &sp,
                    request.cancellation.as_ref(),
                    None,
                );
                b.sessions.insert(sid_str.clone(), sess);
                r?
            } else {
                let mut tmp = SessionState {
                    block_tables: Vec::new(),
                    context_len: 0,
                };
                let r = b.run_decode(
                    &prompt_ids,
                    &mut tmp,
                    max_new,
                    &sp,
                    request.cancellation.as_ref(),
                    None,
                );
                b.free_block_tables(&tmp.block_tables);
                r?
            };
            return Self::text_to_packet(text);
        }

        // Greedy: prefill under lock, then hand off decode to coordinator
        let (first_token, block_tables, context_len, eos) = {
            let mut guard = self.inner.lock().unwrap();
            let b = guard.as_mut().ok_or(EngineError::ModelNotLoaded)?;
            let prompt_ids = b
                .llm_model
                .str_to_token(&prompt, AddBos::Always)
                .map_err(|e| EngineError::invalid_input(format!("tokenize: {e}")))?
                .into_iter()
                .map(|t| t.0 as u32)
                .collect::<Vec<_>>();
            let (mut block_tables, ctx) = if let Some(ref s) = sid {
                let sess = b.sessions.remove(s.as_str()).unwrap_or(SessionState {
                    block_tables: Vec::new(),
                    context_len: 0,
                });
                (sess.block_tables, sess.context_len)
            } else {
                (Vec::new(), 0usize)
            };
            for i in 0..prompt_ids.len() {
                b.ensure_block(&mut block_tables, ctx + i)?;
            }
            let ft = b.forward_prefill_greedy(&prompt_ids, ctx as u32, &block_tables)?;
            let new_ctx = ctx + prompt_ids.len();
            let eos = b.eos_token as u32;
            (ft, block_tables, new_ctx, eos)
        };

        if max_new == 0 {
            let mut guard = self.inner.lock().unwrap();
            if let Some(b) = guard.as_mut() {
                if let Some(ref s) = sid {
                    b.sessions.insert(
                        s.clone(),
                        SessionState {
                            block_tables,
                            context_len,
                        },
                    );
                } else {
                    b.free_block_tables(&block_tables);
                }
            }
            return Self::text_to_packet(String::new());
        }

        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<String, EngineError>>(128);
        self.batch_dec.submit(DecodeState {
            current_token: first_token,
            block_tables,
            context_len,
            max_remaining: max_new,
            eos,
            session_id: sid,
            tx,
        });

        let mut out = String::new();
        for piece in rx {
            out.push_str(&piece?);
        }
        Self::text_to_packet(out)
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let inner_arc = Arc::clone(&self.inner);
        let batch_dec = Arc::clone(&self.batch_dec);

        let prompt = match Self::extract_prompt(request) {
            Ok(p) => p,
            Err(e) => return Box::pin(stream! { yield Err(e); }),
        };
        let (max_new, sp) = Self::decode_params(request);
        let greedy = sp.temperature < 1e-6;
        let sid = request.session_id.clone();
        let cancel = request.cancellation.clone();

        let (tx, rx) = std::sync::mpsc::channel::<Result<String, EngineError>>();

        std::thread::spawn(move || {
            // Non-greedy: single-sequence path
            if !greedy {
                let mut guard = match inner_arc.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        let _ = tx.send(Err(EngineError::backend("mutex poisoned")));
                        return;
                    }
                };
                let b = match guard.as_mut() {
                    Some(b) => b,
                    None => {
                        let _ = tx.send(Err(EngineError::ModelNotLoaded));
                        return;
                    }
                };
                let prompt_ids = match b.llm_model.str_to_token(&prompt, AddBos::Always) {
                    Ok(ids) => ids.into_iter().map(|t| t.0 as u32).collect::<Vec<_>>(),
                    Err(e) => {
                        let _ = tx.send(Err(EngineError::invalid_input(format!("tokenize: {e}"))));
                        return;
                    }
                };
                let result = if let Some(ref sid_str) = sid {
                    let mut sess = b.sessions.remove(sid_str.as_str()).unwrap_or(SessionState {
                        block_tables: Vec::new(),
                        context_len: 0,
                    });
                    let r = b.run_decode(
                        &prompt_ids,
                        &mut sess,
                        max_new,
                        &sp,
                        cancel.as_ref(),
                        Some(&tx),
                    );
                    b.sessions.insert(sid_str.clone(), sess);
                    r
                } else {
                    let mut tmp = SessionState {
                        block_tables: Vec::new(),
                        context_len: 0,
                    };
                    let r = b.run_decode(
                        &prompt_ids,
                        &mut tmp,
                        max_new,
                        &sp,
                        cancel.as_ref(),
                        Some(&tx),
                    );
                    b.free_block_tables(&tmp.block_tables);
                    r
                };
                if let Err(e) = result {
                    let _ = tx.send(Err(e));
                }
                return;
            }

            // Greedy: prefill under lock, then coordinator
            let result: Result<(), EngineError> = (|| {
                let (first_token, block_tables, context_len, eos) = {
                    let mut guard = inner_arc.lock().unwrap();
                    let b = guard.as_mut().ok_or(EngineError::ModelNotLoaded)?;
                    let prompt_ids = b
                        .llm_model
                        .str_to_token(&prompt, AddBos::Always)
                        .map_err(|e| EngineError::invalid_input(format!("tokenize: {e}")))?
                        .into_iter()
                        .map(|t| t.0 as u32)
                        .collect::<Vec<_>>();
                    let (mut block_tables, ctx) = if let Some(ref s) = sid {
                        let sess = b.sessions.remove(s.as_str()).unwrap_or(SessionState {
                            block_tables: Vec::new(),
                            context_len: 0,
                        });
                        (sess.block_tables, sess.context_len)
                    } else {
                        (Vec::new(), 0usize)
                    };
                    for i in 0..prompt_ids.len() {
                        b.ensure_block(&mut block_tables, ctx + i)?;
                    }
                    let ft = b.forward_prefill_greedy(&prompt_ids, ctx as u32, &block_tables)?;
                    let new_ctx = ctx + prompt_ids.len();
                    let eos = b.eos_token as u32;
                    Ok::<_, EngineError>((ft, block_tables, new_ctx, eos))
                }?;

                if max_new == 0 {
                    let mut guard = inner_arc.lock().unwrap();
                    if let Some(b) = guard.as_mut() {
                        if let Some(ref s) = sid {
                            b.sessions.insert(
                                s.clone(),
                                SessionState {
                                    block_tables,
                                    context_len,
                                },
                            );
                        } else {
                            b.free_block_tables(&block_tables);
                        }
                    }
                    return Ok(());
                }

                let (dec_tx, dec_rx) =
                    std::sync::mpsc::sync_channel::<Result<String, EngineError>>(128);
                batch_dec.submit(DecodeState {
                    current_token: first_token,
                    block_tables,
                    context_len,
                    max_remaining: max_new,
                    eos,
                    session_id: sid,
                    tx: dec_tx,
                });
                for piece in dec_rx {
                    match piece {
                        Ok(p) => {
                            if tx.send(Ok(p)).is_err() {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            break;
                        }
                    }
                }
                Ok(())
            })();
            if let Err(e) = result {
                let _ = tx.send(Err(e));
            }
        });

        // Bridge blocking std::mpsc → async stream.
        let (tok_tx, mut tok_rx) = tokio::sync::mpsc::channel::<Result<String, EngineError>>(64);
        std::thread::spawn(move || {
            for piece in rx {
                if tok_tx.blocking_send(piece).is_err() {
                    break;
                }
            }
        });

        Box::pin(stream! {
            while let Some(result) = tok_rx.recv().await {
                let piece = result?;
                let data = piece.into_bytes();
                let len = data.len() as i64;
                yield BinaryTensorPacket::new(vec![1, len], TensorDtype::Uint8, data)
                    .map_err(|e| EngineError::backend(format!("output packet: {e}")));
            }
        })
    }

    fn unload(&mut self) {
        *self.inner.lock().unwrap() = None;
        log::info!("[gguf-native] Unloaded");
    }

    fn metrics(&self) -> EngineMetrics {
        let active = self.batch_dec.active_count();
        let g = self.inner.lock().unwrap();
        let (total, free, sessions, used_bytes, capacity_bytes) = g
            .as_ref()
            .map(|b| {
                (
                    b.block_pool.total_blocks(),
                    b.block_pool.free_count(),
                    b.sessions.len(),
                    b.block_pool.used_bytes(),
                    b.block_pool.capacity_bytes(),
                )
            })
            .unwrap_or((0, 0, 0, 0, 0));
        EngineMetrics {
            memory_usage: used_bytes,
            batch_size: active.max(1),
            kv_cache_bytes_used: used_bytes,
            kv_cache_bytes_capacity: capacity_bytes,
            kv_cache_blocks_total: total,
            kv_cache_blocks_free: free,
            kv_cache_sequences: sessions + active,
            kv_cache_evicted_blocks: 0,
            kv_cache_evicted_sequences: 0,
            kv_cache_packed_layers: 0,
            ..EngineMetrics::new()
        }
    }

    fn batching_policy(&self) -> BatchingPolicy {
        BatchingPolicy::continuous(self.batch_dec.active_count().max(1))
    }

    fn health_check(&self) -> Result<(), EngineError> {
        if self.inner.lock().unwrap().is_some() {
            Ok(())
        } else {
            Err(EngineError::ModelNotLoaded)
        }
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        let g = self.inner.lock().unwrap();
        let b = g.as_ref()?;
        let arch = b
            .config
            .architectures
            .first()
            .cloned()
            .unwrap_or_else(|| "gguf".into());
        let nl = b.config.num_hidden_layers;
        let bs = b.block_pool.block_size();
        let bps = (b.config.max_position_embeddings + bs - 1) / bs;
        let peak = (b.block_pool.total_blocks() / (nl * bps).max(1)).max(1) as u32;
        Some(EngineModelInfo {
            input_names: vec!["text".into()],
            output_names: vec!["text".into()],
            input_shapes: vec![vec![-1]],
            output_shapes: vec![vec![-1]],
            input_dtypes: vec!["uint8".into()],
            output_dtypes: vec!["uint8".into()],
            framework: Some("gguf-native".into()),
            model_version: Some(arch),
            peak_concurrency: Some(peak),
        })
    }
}
