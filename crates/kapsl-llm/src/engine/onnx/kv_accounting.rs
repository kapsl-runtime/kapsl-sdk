//! KV ownership and admission: the per-sequence KV state in the host
//! cache or on the device, its metrics, the byte limits a new sequence
//! is admitted against, and preemption on behalf of the global
//! scheduler.

use crate::engine::{DeviceKvSequence, EngineHealthReporter, LLMEngine};
use crate::kv_cache::{KvCacheError, KvCacheMode};
use crate::sequence::SequenceGroup;
use half::f16;
use kapsl_engine_api::EngineError;
use ort::tensor::TensorElementType;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

impl LLMEngine {
    pub(super) fn persistent_kv_has_sequence(&self, sequence_id: u64) -> bool {
        if self.device_kv_enabled {
            self.device_kv_cache.contains_key(&sequence_id)
        } else {
            self.kv_cache.has_sequence(sequence_id)
        }
    }

    pub(super) fn allocate_persistent_kv_sequence(
        &mut self,
        sequence_id: u64,
        tokens: &[u32],
        priority: u8,
    ) -> Result<usize, KvCacheError> {
        if self.device_kv_enabled {
            if let Some(sequence) = self.device_kv_cache.get(&sequence_id) {
                return Ok(sequence.length);
            }
            self.device_kv_cache
                .insert(sequence_id, DeviceKvSequence::empty(self.num_layers));
            // Device values are sequence-owned. Prefix reuse remains on the
            // host cache fallback until device-side slicing is available.
            Ok(0)
        } else {
            let cached = self.kv_cache.allocate_sequence(sequence_id, tokens)?;
            self.kv_cache.set_sequence_priority(sequence_id, priority);
            Ok(cached)
        }
    }

    pub(super) fn set_persistent_kv_priority(&mut self, sequence_id: u64, priority: u8) {
        if !self.device_kv_enabled {
            self.kv_cache.set_sequence_priority(sequence_id, priority);
        }
    }

    pub(super) fn remove_persistent_kv_sequence(&mut self, sequence_id: u64) {
        if self.device_kv_enabled {
            self.device_kv_cache.remove(&sequence_id);
        } else {
            self.kv_cache.remove_sequence(sequence_id);
        }
    }

    fn device_kv_bytes_per_token(&self) -> usize {
        let elements = self.num_heads.saturating_mul(self.head_dim);
        let mut bytes = 0usize;
        for layer in 0..self.num_layers {
            for suffix in ["key", "value"] {
                let name = format!("past_key_values.{}.{}", layer, suffix);
                if self.model_input_names.contains(&name) {
                    let dtype = self
                        .model_input_types
                        .get(&name)
                        .copied()
                        .unwrap_or(TensorElementType::Float16);
                    bytes = bytes.saturating_add(dtype.byte_size(elements));
                }
            }
        }
        if bytes == 0 {
            self.kv_bytes_per_token().unwrap_or(0)
        } else {
            bytes
        }
    }

    pub(super) fn device_kv_usage(&self) -> (usize, usize, usize) {
        let used = self
            .device_kv_cache
            .values()
            .map(DeviceKvSequence::logical_bytes)
            .sum();
        let capacity = match self.kv_cache_config.mode {
            // Preserve the configured block budget for admission even though
            // the live values themselves are owned by ORT/GpuDevicePool.
            KvCacheMode::Paged => self
                .kv_cache_config
                .total_blocks
                .saturating_mul(self.kv_cache_config.block_size)
                .saturating_mul(self.device_kv_bytes_per_token()),
            KvCacheMode::Dense => self
                .device_kv_cache
                .len()
                .saturating_mul(self.max_seq_len)
                .saturating_mul(self.device_kv_bytes_per_token()),
        }
        .max(used);
        (used, capacity, self.device_kv_cache.len())
    }

    pub(super) fn update_kv_cache_metrics(&self) {
        let host_stats = self.kv_cache.stats();
        if self.device_kv_enabled {
            let (used, capacity, sequences) = self.device_kv_usage();
            let mut metrics = self.metrics.lock().unwrap();
            metrics.kv_cache_device_resident = true;
            metrics.kv_cache_bytes_used = used;
            metrics.kv_cache_bytes_capacity = capacity.saturating_add(host_stats.bytes_capacity);
            metrics.kv_cache_host_bytes_retained = host_stats.bytes_capacity;
            metrics.kv_cache_device_bytes_retained = used;
            metrics.kv_cache_request_reservation_bytes = self
                .max_seq_len
                .saturating_mul(self.device_kv_bytes_per_token());
            metrics.kv_cache_host_fallback_reservation_bytes =
                if host_stats.mode == KvCacheMode::Dense {
                    self.max_seq_len
                        .saturating_mul(self.kv_bytes_per_token().unwrap_or(0))
                } else {
                    0
                };
            metrics.kv_cache_blocks_total = 0;
            metrics.kv_cache_blocks_free = 0;
            metrics.kv_cache_sequences = sequences;
            metrics.kv_cache_evicted_blocks = 0;
            metrics.kv_cache_evicted_sequences = 0;
            metrics.kv_cache_packed_layers = 0;
            metrics.kv_cache_cpu_offloaded_blocks = 0;
            metrics.kv_cache_prefix_reuse_hits = 0;
            metrics.kv_cache_prefix_reuse_tokens_saved = 0;
            return;
        }
        let stats = host_stats;
        let mut metrics = self.metrics.lock().unwrap();
        metrics.kv_cache_device_resident = false;
        metrics.kv_cache_bytes_used = stats.bytes_used;
        metrics.kv_cache_bytes_capacity = stats.bytes_capacity;
        metrics.kv_cache_host_bytes_retained = stats.bytes_capacity;
        metrics.kv_cache_device_bytes_retained = 0;
        metrics.kv_cache_request_reservation_bytes = if stats.mode == KvCacheMode::Dense {
            self.max_seq_len
                .saturating_mul(self.kv_bytes_per_token().unwrap_or(0))
        } else {
            0
        };
        metrics.kv_cache_host_fallback_reservation_bytes = 0;
        metrics.kv_cache_blocks_total = stats.blocks_total;
        metrics.kv_cache_blocks_free = stats.blocks_free;
        metrics.kv_cache_sequences = stats.sequences;
        metrics.kv_cache_evicted_blocks = stats.evicted_blocks;
        metrics.kv_cache_evicted_sequences = stats.evicted_sequences;
        metrics.kv_cache_packed_layers = stats.packed_layers;
        metrics.kv_cache_cpu_offloaded_blocks = stats.cpu_offloaded_blocks;
        metrics.kv_cache_prefix_reuse_hits = stats.prefix_reuse_hits;
        metrics.kv_cache_prefix_reuse_tokens_saved = stats.prefix_reuse_tokens_saved;
    }

    fn kv_bytes_per_token(&self) -> Option<usize> {
        if self.num_layers == 0 || self.num_heads == 0 || self.head_dim == 0 {
            return None;
        }
        Some(
            self.num_layers
                .saturating_mul(self.num_heads)
                .saturating_mul(self.head_dim)
                .saturating_mul(2)
                .saturating_mul(std::mem::size_of::<f16>()),
        )
    }

    fn kv_admission_limits(&self, current_capacity_bytes: usize) -> (Option<usize>, Option<usize>) {
        let mut hard = self.kv_admission_hard_limit_bytes;
        if hard.is_none()
            && self.kv_cache_config.mode == KvCacheMode::Paged
            && current_capacity_bytes > 0
        {
            hard = Some(current_capacity_bytes);
        }

        let mut soft = self
            .kv_admission_soft_limit_bytes
            .or_else(|| hard.map(|hard_limit| hard_limit.saturating_mul(9) / 10));
        if let (Some(soft_limit), Some(hard_limit)) = (soft, hard) {
            soft = Some(soft_limit.min(hard_limit));
        }
        (soft, hard)
    }

    pub(super) fn projected_kv_reservation_bytes(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
        has_live_sequence: bool,
    ) -> Option<usize> {
        if self.device_kv_enabled {
            let requested_tokens = prompt_tokens.saturating_add(max_new_tokens);
            let reserved_tokens = if has_live_sequence {
                requested_tokens
            } else {
                self.max_seq_len.min(requested_tokens)
            };
            return Some(reserved_tokens.saturating_mul(self.device_kv_bytes_per_token()));
        }
        match self.kv_cache_config.mode {
            KvCacheMode::Dense => {
                if has_live_sequence {
                    return Some(0);
                }
                Some(
                    self.num_layers
                        .saturating_mul(self.num_heads)
                        .saturating_mul(self.max_seq_len)
                        .saturating_mul(self.head_dim)
                        .saturating_mul(2)
                        .saturating_mul(std::mem::size_of::<f16>()),
                )
            }
            KvCacheMode::Paged => {
                let bytes_per_token = self.kv_bytes_per_token()?;
                Some(
                    prompt_tokens
                        .saturating_add(max_new_tokens)
                        .saturating_mul(bytes_per_token),
                )
            }
        }
    }

    /// Refuse a request that cannot fit the TensorRT profile before it runs: TensorRT would reject the call, and a
    /// failed call makes the engine drop device-resident KV. Does nothing without a derived profile.
    pub(super) fn check_trt_profile_fit(
        &self,
        context_tokens: usize,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<(), EngineError> {
        match self.trt_profile_max_seq {
            Some(max_seq) => crate::trt_profile::check_request_fits(
                max_seq,
                context_tokens,
                prompt_tokens,
                max_new_tokens,
            )
            .map_err(EngineError::invalid_input),
            None => Ok(()),
        }
    }

    pub(super) fn enforce_kv_admission(
        &self,
        request_id: &str,
        session_id: Option<&str>,
        prompt_tokens: usize,
        max_new_tokens: usize,
        has_live_sequence: bool,
    ) -> Result<(), EngineError> {
        if !self.use_kv_cache {
            return Ok(());
        }

        let additional_reserved = match self.projected_kv_reservation_bytes(
            prompt_tokens,
            max_new_tokens,
            has_live_sequence,
        ) {
            Some(bytes) if bytes > 0 => bytes,
            _ => return Ok(()),
        };

        let (bytes_used, bytes_capacity) = if self.device_kv_enabled {
            let (used, capacity, _) = self.device_kv_usage();
            (used, capacity)
        } else {
            let stats = self.kv_cache.stats();
            (stats.bytes_used, stats.bytes_capacity)
        };
        let projected = bytes_used.saturating_add(additional_reserved);
        let (soft_limit, hard_limit) = self.kv_admission_limits(bytes_capacity);
        let session_suffix = session_id
            .map(|id| format!(" session='{}'", id))
            .unwrap_or_default();

        if let Some(limit) = hard_limit {
            if projected > limit {
                return Err(EngineError::resource_exhausted(format!(
                    "KV admission rejected for request '{}'{}: projected {} bytes exceeds hard limit {} (current used {}, additional reserved {})",
                    request_id,
                    session_suffix,
                    projected,
                    limit,
                    bytes_used,
                    additional_reserved,
                )));
            }
        }

        if let Some(limit) = soft_limit {
            if projected > limit {
                return Err(EngineError::overloaded(format!(
                    "KV admission deferred for request '{}'{}: projected {} bytes exceeds soft limit {} (current used {}, additional reserved {})",
                    request_id,
                    session_suffix,
                    projected,
                    limit,
                    bytes_used,
                    additional_reserved,
                )));
            }
        }

        Ok(())
    }

    pub(super) fn release_preempted_kv_sequences(&mut self, sequence_ids: &[u64]) {
        if !self.use_kv_cache || sequence_ids.is_empty() {
            return;
        }
        let mut released = HashSet::with_capacity(sequence_ids.len());
        for &sequence_id in sequence_ids {
            if released.insert(sequence_id) {
                self.remove_persistent_kv_sequence(sequence_id);
            }
        }
        self.update_kv_cache_metrics();
    }

    pub(super) fn ensure_scheduled_kv_sequences(
        &mut self,
        groups: &[Arc<Mutex<SequenceGroup>>],
    ) -> Result<(), EngineError> {
        if !self.use_kv_cache {
            return Ok(());
        }

        let mut missing = Vec::new();
        for group_arc in groups {
            let group = group_arc.lock().unwrap();
            let priority = group.priority;
            for (&sequence_id, sequence_arc) in &group.sequences {
                if self.persistent_kv_has_sequence(sequence_id) {
                    self.set_persistent_kv_priority(sequence_id, priority);
                    continue;
                }
                let tokens = {
                    let sequence = sequence_arc.lock().unwrap();
                    let mut tokens = sequence.prompt_token_ids.clone();
                    tokens.extend_from_slice(&sequence.output_token_ids);
                    tokens
                };
                missing.push((sequence_id, sequence_arc.clone(), priority, tokens));
            }
        }

        for (sequence_id, sequence_arc, priority, tokens) in missing {
            let cached = self
                .allocate_persistent_kv_sequence(sequence_id, &tokens, priority)
                .map_err(|error| EngineError::resource_exhausted(error.to_string()))?;
            sequence_arc.lock().unwrap().kv_cached_len = cached;
        }
        Ok(())
    }

    pub(super) fn report_preemption_state(&self) {
        let Some(reporter) = self.health_reporter.as_ref() else {
            return;
        };
        let (priority, blocks) = self.scheduler.preemption_state();
        reporter.report_preemption_state(priority, blocks);
    }

    pub(super) fn service_global_preemptions(&mut self) {
        let Some(reporter) = self
            .health_reporter
            .as_ref()
            .map(EngineHealthReporter::clone_handle)
        else {
            return;
        };
        for request in reporter.take_preemption_requests() {
            let outcome = self
                .scheduler
                .preempt_lower_priority(request.blocks_needed, request.request_priority);
            self.release_preempted_kv_sequences(&outcome.sequence_ids);
            if outcome.blocks_freed > 0 {
                log::info!(
                    "[kv-preemption] engine {} released {} blocks for engine {} (priority {})",
                    reporter.engine_id,
                    outcome.blocks_freed,
                    request.requesting_engine_id,
                    request.request_priority,
                );
            }
            reporter.finish_preemption(&request, outcome.blocks_freed);
        }
        self.report_preemption_state();
    }
}
