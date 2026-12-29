//! `Engine` for [`OnnxBackend`], and stacking the requests of one batch
//! into a single session run.

use crate::memory_measure::{measured_report, unattributed_domain};
use crate::onnx::{
    apple_silicon_unified_memory, map_ort_dtype, redact_session_id_for_log,
    run_inference_with_pooled_session, tensor_packet_to_session_input, ExecutionProvider,
    ModelMetadata, OnnxBackend, ONNX_MAX_MICRO_BATCH,
};
use async_trait::async_trait;
use kapsl_core::OnnxModelBytes;
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineModelInfo, ExternalDeviceMemoryReport,
    InferenceRequest, MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource,
    MemoryDomain, MemoryReport, TensorDtype,
};
#[cfg(feature = "onnx-cuda-pool")]
use kapsl_hal::gpu_arena::PoolAllocationClass;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Instant;

impl OnnxBackend {
    /// What one session holds in the host once `model` is loaded.
    fn host_bytes(&self, model: OnnxModelBytes) -> usize {
        match self.provider {
            ExecutionProvider::CPU | ExecutionProvider::CoreML => model.stored(),
            // ONNX Runtime maps the tensors in files beside the graph and
            // copies them to the device.
            _ => model.graph,
        }
    }

    /// The workspace of a model whose runs have not been measured.
    fn workspace_bytes(model: OnnxModelBytes) -> usize {
        (model.stored() / 4).max(64 * 1024 * 1024)
    }

    fn plan(&self, model: OnnxModelBytes) -> MemoryReport {
        let sessions = self.session_pool_size();
        let session_bytes = match self.provider {
            // The first run converts the fp16 weights. In a loaded session that
            // is measured, as growth of its arena.
            ExecutionProvider::CPU => model.on_cpu(),
            _ => self.host_bytes(model),
        };
        let mut report = MemoryReport::single(
            format!("{}:host-session", self.external_allocation_id),
            MemoryDomain::Host,
            MemoryAllocationClass::ModelSession,
            session_bytes.saturating_mul(sessions),
        );

        let (domain, source) = match self.provider {
            ExecutionProvider::CUDA | ExecutionProvider::TensorRT => (
                MemoryDomain::Cuda {
                    device_id: self.device_id as usize,
                },
                if self.uses_external_cuda_memory() {
                    MemoryAllocationSource::BackendManaged
                } else {
                    MemoryAllocationSource::RuntimeManaged
                },
            ),
            ExecutionProvider::CPU => return report,
            ExecutionProvider::CoreML => {
                // CoreML on Apple silicon runs in unified memory: count it
                // where it lives. Elsewhere the placement is unknown.
                let domain = if apple_silicon_unified_memory() {
                    MemoryDomain::Host
                } else {
                    unattributed_domain()
                };
                report.allocations[0].domain = domain.clone();
                report.push(MemoryAllocation {
                    allocation_id: format!("{}:workspace", self.external_allocation_id),
                    domain,
                    class: MemoryAllocationClass::TransientWorkspace,
                    source: MemoryAllocationSource::BackendManaged,
                    bytes: Self::workspace_bytes(model),
                });
                return report;
            }
            provider => (
                MemoryDomain::Provider {
                    provider: format!("{provider:?}").to_ascii_lowercase(),
                    device_id: Some(self.device_id as usize),
                },
                MemoryAllocationSource::BackendManaged,
            ),
        };
        report.push(MemoryAllocation {
            allocation_id: self.external_allocation_id.clone(),
            domain: domain.clone(),
            class: MemoryAllocationClass::PersistentWeights,
            source,
            bytes: model.stored().saturating_mul(sessions),
        });
        report.push(MemoryAllocation {
            allocation_id: format!("{}:workspace", self.external_allocation_id),
            domain,
            class: MemoryAllocationClass::TransientWorkspace,
            source,
            bytes: Self::workspace_bytes(model),
        });
        report
    }
}

#[async_trait]
impl Engine for OnnxBackend {
    fn planned_memory(&self, model_path: &Path) -> Result<MemoryReport, EngineError> {
        Ok(self.plan(OnnxModelBytes::read(model_path)?))
    }

    fn planned_external_device_memory(
        &self,
        model_path: &Path,
    ) -> Result<ExternalDeviceMemoryReport, EngineError> {
        if !self.uses_external_cuda_memory() {
            return Ok(ExternalDeviceMemoryReport::default());
        }
        let model = OnnxModelBytes::read(model_path)?;
        Ok(ExternalDeviceMemoryReport::single(
            self.external_allocation_id.clone(),
            self.device_id as usize,
            model.stored().saturating_mul(self.session_pool_size()),
        ))
    }

    // TODO: Extract session creation to a helper method to reduce duplication
    // TODO: Add better error messages with execution provider fallback information
    // TODO: Add capability checking before attempting to use hardware accelerators
    // TODO: Consider async loading for large models
    // TODO: Add progress callback for large model loads
    async fn load(&mut self, model_path: &Path) -> Result<(), EngineError> {
        let opt_level = self.get_opt_level();
        log::info!(
            "Loading ONNX model with optimization level: {:?} on provider {:?}",
            opt_level,
            self.provider
        );
        log::info!(
            "ORT memory config: memory_pattern={} disable_cpu_mem_arena={} session_buckets={} bucket_dim_granularity={} bucket_max_dims={} peak_concurrency_hint={:?} session_pool_size={}",
            self.memory_pattern,
            self.disable_cpu_mem_arena,
            self.max_bucket_sessions,
            self.bucket_dim_granularity,
            self.bucket_max_dims,
            self.peak_concurrency_hint,
            self.session_pool_size()
        );

        let model = OnnxModelBytes::read(model_path)?;
        let session = self.create_session(model_path, opt_level)?;

        log::info!("Model Inputs:");
        for (i, input) in session.inputs().iter().enumerate() {
            log::info!("  Input {}: {} ({:?})", i, input.name(), input.dtype());
        }

        // Extract metadata
        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();

        let mut input_shapes = Vec::new();
        let mut input_dtypes = Vec::new();
        for input in session.inputs() {
            let (shape, dtype) = match input.dtype() {
                ort::value::ValueType::Tensor { ty, shape, .. } => {
                    (shape.iter().copied().collect(), map_ort_dtype(*ty))
                }
                _ => (vec![], None),
            };
            input_shapes.push(shape);
            input_dtypes.push(dtype);
        }

        let mut output_shapes = Vec::new();
        let mut output_dtypes = Vec::new();
        for output in session.outputs() {
            let (shape, dtype) = match output.dtype() {
                ort::value::ValueType::Tensor { ty, shape, .. } => {
                    (shape.iter().copied().collect(), map_ort_dtype(*ty))
                }
                _ => (vec![], None),
            };
            output_shapes.push(shape);
            output_dtypes.push(dtype);
        }

        let metadata = ModelMetadata {
            input_names,
            output_names,
            input_shapes,
            output_shapes,
            input_dtypes,
            output_dtypes,
        };

        // Store metadata
        if let Ok(mut meta_guard) = self.metadata.write() {
            *meta_guard = Some(metadata);
        }

        let pool = self.create_session_pool(session);
        if self.session_pool_size() > 1 {
            log::info!(
                "Prewarming ONNX primary session pool to {} sessions",
                self.session_pool_size()
            );
            self.prewarm_session_pool(&pool, model_path, opt_level)?;
        }

        let mut session_guard = self.session.write().map_err(|_| EngineError::Backend {
            message: "Lock poisoned".to_string(),
            source: None,
        })?;
        *session_guard = Some(pool);
        drop(session_guard);

        if let Ok(mut model_path_guard) = self.model_path.write() {
            *model_path_guard = Some(model_path.to_path_buf());
        }
        if let Ok(mut loaded_model) = self.loaded_model.write() {
            *loaded_model = Some(model);
        }
        if let Ok(mut bucket_guard) = self.bucket_sessions.write() {
            bucket_guard.primary_bucket_key = None;
            bucket_guard.sessions.clear();
            bucket_guard.lru.clear();
        }

        // Reset warmup state
        self.warmed_up.store(false, Ordering::SeqCst);
        self.log_memory_stage("load");

        Ok(())
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        #[cfg(feature = "onnx-cuda-pool")]
        let _pool_scope = self.enter_pool_scope(PoolAllocationClass::TransientWorkspace);
        let start_time = Instant::now();
        if let Some(session_id) = &request.session_id {
            log::debug!(
                "Processing request for session: {}",
                redact_session_id_for_log(session_id)
            );
        }

        let metadata = self.metadata.read().map_err(|_| EngineError::Backend {
            message: "Lock poisoned".to_string(),
            source: None,
        })?;
        let metadata = metadata
            .as_ref()
            .cloned()
            .ok_or(EngineError::ModelNotLoaded)?;

        // Validate and convert primary input.
        let (shape_usize, main_input_tensor) = tensor_packet_to_session_input(&request.input)?;
        let mut prepared_input = Some((shape_usize, main_input_tensor));

        let output_packet = if let Some(bucket_key) = self.bucket_key_for_request(request) {
            let use_primary = {
                let mut bucket_guard =
                    self.bucket_sessions
                        .write()
                        .map_err(|_| EngineError::Backend {
                            message: "Lock poisoned".to_string(),
                            source: None,
                        })?;
                let primary_key = bucket_guard
                    .primary_bucket_key
                    .get_or_insert_with(|| bucket_key.clone());
                *primary_key == bucket_key
            };

            if use_primary {
                let pool = {
                    let session_guard = self.session.read().map_err(|_| EngineError::Backend {
                        message: "Lock poisoned".to_string(),
                        source: None,
                    })?;
                    session_guard
                        .as_ref()
                        .cloned()
                        .ok_or(EngineError::ModelNotLoaded)?
                };
                let mut session = self.acquire_session(&pool)?;
                let (shape_usize, main_input_tensor) = prepared_input
                    .take()
                    .ok_or_else(|| EngineError::backend("input already consumed".to_string()))?;
                run_inference_with_pooled_session(
                    &mut session,
                    request,
                    &metadata,
                    shape_usize,
                    main_input_tensor,
                )?
            } else {
                let pool = {
                    let mut bucket_guard =
                        self.bucket_sessions
                            .write()
                            .map_err(|_| EngineError::Backend {
                                message: "Lock poisoned".to_string(),
                                source: None,
                            })?;
                    self.get_or_create_bucket_session_pool(&mut bucket_guard, &bucket_key)?
                };
                let mut session = self.acquire_session(&pool)?;
                let (shape_usize, main_input_tensor) = prepared_input
                    .take()
                    .ok_or_else(|| EngineError::backend("input already consumed".to_string()))?;
                run_inference_with_pooled_session(
                    &mut session,
                    request,
                    &metadata,
                    shape_usize,
                    main_input_tensor,
                )?
            }
        } else {
            let pool = {
                let session_guard = self.session.read().map_err(|_| EngineError::Backend {
                    message: "Lock poisoned".to_string(),
                    source: None,
                })?;
                session_guard
                    .as_ref()
                    .cloned()
                    .ok_or(EngineError::ModelNotLoaded)?
            };
            let mut session = self.acquire_session(&pool)?;
            let (shape_usize, main_input_tensor) = prepared_input
                .take()
                .ok_or_else(|| EngineError::backend("input already consumed".to_string()))?;
            run_inference_with_pooled_session(
                &mut session,
                request,
                &metadata,
                shape_usize,
                main_input_tensor,
            )?
        };

        // Update metrics
        let duration = start_time.elapsed().as_secs_f64();
        if let Ok(mut metrics) = self.metrics.write() {
            metrics.inference_time = duration;
            // We can't easily get exact memory usage per inference from ONNX Runtime easily here without allocator hooks,
            // so we leave it as is or update if we had a way.
        }

        // Mark as warmed up; the first successful inference is the warm-up.
        if !self.warmed_up.swap(true, Ordering::SeqCst) {
            self.log_memory_stage("warmup");
        }

        Ok(output_packet)
    }

    fn actual_memory(&self) -> MemoryReport {
        let Some(model) = self.loaded_model.read().ok().and_then(|model| *model) else {
            return MemoryReport::default();
        };
        self.refresh_idle_sessions();
        measured_report(
            &self.external_allocation_id,
            &self.memory_placement(),
            &self
                .meter
                .totals(self.host_bytes(model), Self::workspace_bytes(model)),
            self.pool_usage(),
            &self.plan(model),
        )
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
        if matches!(
            self.provider,
            ExecutionProvider::CUDA | ExecutionProvider::TensorRT
        ) {
            report.push(MemoryAllocation {
                allocation_id: "request:cuda-staging".to_string(),
                domain: MemoryDomain::HostPinned {
                    provider: "cuda".to_string(),
                    device_id: Some(self.device_id as usize),
                },
                class: MemoryAllocationClass::RequestTransient,
                source: MemoryAllocationSource::BackendManaged,
                bytes,
            });
            report.push(MemoryAllocation {
                allocation_id: "request:cuda-input-output".to_string(),
                domain: MemoryDomain::Cuda {
                    device_id: self.device_id as usize,
                },
                class: MemoryAllocationClass::RequestTransient,
                source: if self.uses_external_cuda_memory() {
                    MemoryAllocationSource::BackendManaged
                } else {
                    MemoryAllocationSource::RuntimeManaged
                },
                bytes,
            });
        }
        report
    }

    /// Batched inference: stack shape-compatible requests into a single
    /// `session.run` to amortize per-call GPU/dispatch overhead, which dominates
    /// wall time for small models. Requests that cannot be safely stacked
    /// (multi-input models, requests with additional inputs or top-k logit
    /// reduction, or a group of one) fall back to sequential single inference,
    /// so this is always correctness-equivalent to calling `infer` per request.
    fn infer_batch(
        &self,
        requests: &[InferenceRequest],
    ) -> Result<Vec<BinaryTensorPacket>, EngineError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if requests.len() == 1 {
            return Ok(vec![self.infer(&requests[0])?]);
        }

        // Only single-input models are eligible for tensor stacking. Multi-input
        // graphs (LLM-style with auto-filled masks / KV) keep the existing
        // per-request path.
        let single_input_model = {
            let metadata = self.metadata.read().map_err(|_| EngineError::Backend {
                message: "Lock poisoned".to_string(),
                source: None,
            })?;
            metadata
                .as_ref()
                .map(|meta| meta.input_names.len() == 1)
                .unwrap_or(false)
        };

        let mut results: Vec<Option<BinaryTensorPacket>> =
            (0..requests.len()).map(|_| None).collect();

        if !single_input_model {
            for (idx, req) in requests.iter().enumerate() {
                results[idx] = Some(self.infer(req)?);
            }
            return Ok(results
                .into_iter()
                .map(|r| r.expect("all results filled"))
                .collect());
        }

        // Group stack-eligible requests by (dtype, trailing dims). A request is
        // eligible when it has a real batch axis (rank >= 2), carries no
        // additional inputs, and requests no top-k logit reduction (whose
        // last-token semantics don't split trivially across a stacked batch).
        let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, req) in requests.iter().enumerate() {
            if req.input.shape.len() < 2
                || !req.additional_inputs.is_empty()
                || request_wants_top_k(req)
            {
                results[idx] = Some(self.infer(req)?);
                continue;
            }
            let mut key = String::from(req.input.dtype.as_str());
            for dim in &req.input.shape[1..] {
                key.push(':');
                key.push_str(&dim.to_string());
            }
            groups.entry(key).or_default().push(idx);
        }

        for indices in groups.into_values() {
            if indices.len() == 1 {
                let idx = indices[0];
                results[idx] = Some(self.infer(&requests[idx])?);
                continue;
            }
            match self.infer_stacked_group(requests, &indices) {
                Ok(outputs) => {
                    for (idx, output) in indices.iter().zip(outputs) {
                        results[*idx] = Some(output);
                    }
                }
                Err(err) => {
                    // A stacked run can fail if the model rejects batch > 1
                    // (e.g. a fixed batch dim we couldn't detect). Fall back to
                    // per-request inference so the group still gets answers.
                    log::warn!(
                        "ONNX batched group of {} failed ({}); falling back to sequential",
                        indices.len(),
                        err
                    );
                    for idx in indices {
                        results[idx] = Some(self.infer(&requests[idx])?);
                    }
                }
            }
        }

        Ok(results
            .into_iter()
            .map(|r| r.expect("all results filled"))
            .collect())
    }

    // Single-shot models (classifiers, vision, embeddings) produce one result,
    // so a one-item stream is the correct semantics here. Token-by-token LLM
    // streaming lives in kapsl_llm::LLMBackend, which the factory selects for
    // manifests with framework == "llm".
    fn infer_stream(
        &self,
        request: &InferenceRequest,
    ) -> std::pin::Pin<
        Box<dyn futures::stream::Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>,
    > {
        // Call infer immediately to avoid lifetime issues
        let result = self.infer(request);
        // Wrap the single result in a stream using futures::stream::once
        Box::pin(futures::stream::once(async move { result }))
    }

    // TODO: Add proper cleanup (free GPU memory, release resources)
    // TODO: Log unload operations for debugging
    fn unload(&mut self) {
        if let Ok(mut session_guard) = self.session.write() {
            *session_guard = None;
        }
        if let Ok(mut bucket_guard) = self.bucket_sessions.write() {
            bucket_guard.primary_bucket_key = None;
            bucket_guard.sessions.clear();
            bucket_guard.lru.clear();
        }
        if let Ok(mut model_path_guard) = self.model_path.write() {
            *model_path_guard = None;
        }
        if let Ok(mut loaded_model) = self.loaded_model.write() {
            *loaded_model = None;
        }
        if let Ok(mut meta_guard) = self.metadata.write() {
            *meta_guard = None;
        }
    }

    fn metrics(&self) -> kapsl_engine_api::EngineMetrics {
        if let Ok(metrics) = self.metrics.read() {
            let mut snapshot = metrics.clone();
            let pool_stats = self.collect_session_pool_stats();
            snapshot.onnx_session_pool_total = pool_stats.total_sessions;
            snapshot.onnx_session_pool_idle = pool_stats.idle_sessions;
            snapshot.onnx_session_pool_waits_total = pool_stats.waits_total;
            snapshot.onnx_session_pool_wait_seconds_total = pool_stats.wait_seconds_total;
            snapshot
        } else {
            kapsl_engine_api::EngineMetrics::default()
        }
    }

    fn health_check(&self) -> Result<(), EngineError> {
        // Check if session is loaded and lock is not poisoned
        let session_guard = self.session.read().map_err(|_| EngineError::Backend {
            message: "Session lock poisoned".to_string(),
            source: None,
        })?;
        let bucket_guard = self
            .bucket_sessions
            .read()
            .map_err(|_| EngineError::Backend {
                message: "Session cache lock poisoned".to_string(),
                source: None,
            })?;

        if session_guard.is_some() || !bucket_guard.sessions.is_empty() {
            Ok(())
        } else {
            Err(EngineError::ModelNotLoaded)
        }
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        let metadata_guard = self.metadata.read().ok()?;
        let metadata = metadata_guard.as_ref()?;
        Some(EngineModelInfo {
            input_names: metadata.input_names.clone(),
            output_names: metadata.output_names.clone(),
            input_shapes: metadata.input_shapes.clone(),
            output_shapes: metadata.output_shapes.clone(),
            input_dtypes: metadata
                .input_dtypes
                .iter()
                .map(|dtype| {
                    dtype
                        .as_ref()
                        .map(TensorDtype::as_str)
                        .unwrap_or("unknown")
                        .to_string()
                })
                .collect(),
            output_dtypes: metadata
                .output_dtypes
                .iter()
                .map(|dtype| {
                    dtype
                        .as_ref()
                        .map(TensorDtype::as_str)
                        .unwrap_or("unknown")
                        .to_string()
                })
                .collect(),
            framework: Some("onnx".to_string()),
            model_version: None,
            peak_concurrency: self.peak_concurrency_hint,
        })
    }

    fn max_batch(&self) -> usize {
        let Ok(metadata) = self.metadata.read() else {
            return 1;
        };
        let Some(metadata) = metadata.as_ref() else {
            return 1;
        };
        // Batching is only safe/profitable for single-input models whose primary
        // input has a dynamic batch axis (dim 0 <= 0 in ONNX symbolic shapes).
        // Fixed-batch or scalar-shaped graphs cannot accept stacked inputs.
        if metadata.input_names.len() != 1 {
            return 1;
        }
        match metadata.input_shapes.first() {
            Some(shape) if shape.len() >= 2 && shape[0] <= 0 => ONNX_MAX_MICRO_BATCH,
            _ => 1,
        }
    }
}

pub(super) fn request_wants_top_k(request: &InferenceRequest) -> bool {
    request
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.top_k)
        .and_then(|top_k| usize::try_from(top_k).ok())
        .is_some_and(|top_k| top_k > 0)
}

/// Concatenate a group of shape-compatible input packets along dim 0 into one
/// stacked packet. All inputs must share dtype and trailing dims (`shape[1..]`);
/// dim 0 (the batch axis) may differ per input. Returns the stacked packet and
/// each input's dim-0 size, used to split the batched output back apart.
/// Operates on raw bytes, so it is dtype-agnostic.
pub(super) fn stack_group_inputs(
    inputs: &[&BinaryTensorPacket],
) -> Result<(BinaryTensorPacket, Vec<i64>), EngineError> {
    let first = inputs
        .first()
        .ok_or_else(|| EngineError::backend("empty ONNX batch group".to_string()))?;
    let dtype = first.dtype;
    let trailing: Vec<i64> = first.shape.get(1..).unwrap_or(&[]).to_vec();
    let row_elems: usize = trailing.iter().map(|dim| *dim as usize).product();
    let row_bytes = row_elems * dtype.size_bytes();

    let mut stacked_data: Vec<u8> = Vec::new();
    let mut row_counts: Vec<i64> = Vec::with_capacity(inputs.len());
    let mut total_rows: i64 = 0;

    for input in inputs {
        if input.dtype != dtype || input.shape.get(1..).unwrap_or(&[]) != trailing.as_slice() {
            return Err(EngineError::backend(
                "inconsistent dtype/shape within ONNX batch group".to_string(),
            ));
        }
        let batch_dim = *input.shape.first().unwrap_or(&0);
        if batch_dim <= 0 {
            return Err(EngineError::backend(
                "non-positive batch dimension in ONNX batch group".to_string(),
            ));
        }
        let expected = batch_dim as usize * row_bytes;
        if input.data.len() != expected {
            return Err(EngineError::backend(format!(
                "ONNX input byte length {} != expected {} for shape {:?}",
                input.data.len(),
                expected,
                input.shape
            )));
        }
        stacked_data.extend_from_slice(&input.data);
        row_counts.push(batch_dim);
        total_rows += batch_dim;
    }

    let mut stacked_shape = Vec::with_capacity(1 + trailing.len());
    stacked_shape.push(total_rows);
    stacked_shape.extend_from_slice(&trailing);

    Ok((
        BinaryTensorPacket {
            shape: stacked_shape,
            dtype,
            data: stacked_data,
        },
        row_counts,
    ))
}

/// Split a batched output packet along dim 0 back into per-request packets,
/// giving `row_counts[i]` rows to output `i`. Errors if the output batch dim
/// does not match the total stacked rows (which indicates the model ignored the
/// batch axis), so the caller can fall back to sequential inference.
pub(super) fn split_batched_output(
    output: &BinaryTensorPacket,
    row_counts: &[i64],
) -> Result<Vec<BinaryTensorPacket>, EngineError> {
    let total_rows: i64 = row_counts.iter().sum();
    let out_batch_dim = *output.shape.first().unwrap_or(&0);
    if out_batch_dim != total_rows {
        return Err(EngineError::backend(format!(
            "batched ONNX output batch dim {} != stacked input rows {} (model may not support batching)",
            out_batch_dim, total_rows
        )));
    }
    let out_trailing: Vec<i64> = output.shape.get(1..).unwrap_or(&[]).to_vec();
    let out_row_elems: usize = out_trailing.iter().map(|dim| *dim as usize).product();
    let out_row_bytes = out_row_elems * output.dtype.size_bytes();

    let mut split = Vec::with_capacity(row_counts.len());
    let mut cursor = 0usize;
    for &batch_dim in row_counts {
        let n_bytes = batch_dim as usize * out_row_bytes;
        let end = cursor + n_bytes;
        if end > output.data.len() {
            return Err(EngineError::backend(
                "batched ONNX output shorter than expected while splitting".to_string(),
            ));
        }
        let mut shape = Vec::with_capacity(1 + out_trailing.len());
        shape.push(batch_dim);
        shape.extend_from_slice(&out_trailing);
        split.push(BinaryTensorPacket {
            shape,
            dtype: output.dtype,
            data: output.data[cursor..end].to_vec(),
        });
        cursor = end;
    }
    Ok(split)
}

pub(super) fn get_shape_usize(shape: &[i64]) -> Vec<usize> {
    shape.iter().map(|&v| v as usize).collect()
}
