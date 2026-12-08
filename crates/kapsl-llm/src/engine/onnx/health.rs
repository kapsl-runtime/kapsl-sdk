//! Engine health: the circuit breaker around execution, the watchdog
//! that reports a stalled loop, and the one-time CPU fallback after a
//! CoreML runtime failure.

use crate::engine::LLMEngine;
use crate::global_scheduler::{
    EngineHealth, GlobalKvScheduler, PreemptionRequest, PreemptionResult,
};
use kapsl_engine_api::EngineError;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

// === Failure isolation ===
/// Trip the circuit breaker after this many consecutive `execute_step` failures.
const CIRCUIT_BREAKER_THRESHOLD: u32 = 5;
/// While the breaker is open, requests fail fast for this long before a single
/// half-open trial batch is allowed through.
const CIRCUIT_BREAKER_COOLDOWN: Duration = Duration::from_secs(30);
/// The watchdog marks the engine `Dead` if its run_loop heartbeat is older than
/// this — i.e. the loop appears stuck (CUDA hang, deadlock).
const WATCHDOG_STALL_TIMEOUT: Duration = Duration::from_secs(60);
/// How often the watchdog samples the heartbeat.
const WATCHDOG_POLL_INTERVAL: Duration = Duration::from_secs(5);

/// Best-effort extraction of a human-readable message from a caught panic
/// payload (`catch_unwind`'s `Err` value).
pub(super) fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// Milliseconds since the Unix epoch, or 0 if the clock is before the epoch.
pub(super) fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Reports an engine's [`EngineHealth`] into the shared cross-model scheduler so
/// the scheduler can stop budgeting work to a failing or hung engine.
pub(super) struct EngineHealthReporter {
    scheduler: Arc<parking_lot::Mutex<GlobalKvScheduler>>,
    pub(super) engine_id: u32,
}

impl EngineHealthReporter {
    pub(super) fn report(&self, health: EngineHealth) {
        self.scheduler.lock().set_health(self.engine_id, health);
    }

    /// Cheap clone of the handle (shares the underlying scheduler `Arc`).
    pub(super) fn clone_handle(&self) -> Self {
        Self {
            scheduler: self.scheduler.clone(),
            engine_id: self.engine_id,
        }
    }

    pub(super) fn report_preemption_state(
        &self,
        lowest_running_priority: Option<u8>,
        freeable_blocks: usize,
    ) {
        self.scheduler.lock().report_preemption_state(
            self.engine_id,
            lowest_running_priority,
            freeable_blocks,
        );
    }

    pub(super) fn route_preemption(
        &self,
        blocks_needed: usize,
        request_priority: u8,
    ) -> Option<u32> {
        self.scheduler.lock().request_preemption(PreemptionRequest {
            requesting_engine_id: self.engine_id,
            blocks_needed,
            request_priority,
        })
    }

    pub(super) fn take_preemption_requests(&self) -> Vec<PreemptionRequest> {
        self.scheduler
            .lock()
            .take_preemption_requests(self.engine_id)
    }

    pub(super) fn finish_preemption(&self, request: &PreemptionRequest, blocks_freed: usize) {
        self.scheduler.lock().finish_preemption(
            PreemptionResult {
                donor_engine_id: self.engine_id,
                blocks_freed,
            },
            request.requesting_engine_id,
        );
    }
}

impl LLMEngine {
    fn is_coreml_runtime_error(err: &EngineError) -> bool {
        let msg = err.to_string().to_ascii_lowercase();
        msg.contains("coremlexecutionprovider")
            || msg.contains("coreml_execution_provider")
            || msg.contains("coreml ep")
    }

    pub(super) async fn try_recover_from_coreml_failure(&mut self, err: &EngineError) -> bool {
        if !Self::is_coreml_runtime_error(err) || self.coreml_cpu_fallback_attempted {
            return false;
        }
        if self
            .provider_override
            .as_deref()
            .map(|provider| provider.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false)
        {
            return false;
        }

        let Some(model_path) = self.model_path.clone() else {
            return false;
        };

        self.coreml_cpu_fallback_attempted = true;
        let prev_provider_override = self.provider_override.clone();
        let prev_device_id_override = self.device_id_override;
        let prev_device_ids_override = self.device_ids_override.clone();

        self.provider_override = Some("cpu".to_string());
        self.device_id_override = Some(0);
        self.device_ids_override = None;

        log::warn!(
            "Detected CoreML runtime failure. Reloading model on CPU for subsequent requests."
        );

        match self.load(&model_path).await {
            Ok(_) => {
                self.coreml_cpu_fallback_attempted = true;
                log::warn!("LLM engine recovered on CPU provider.");
                true
            }
            Err(load_err) => {
                log::error!(
                    "CPU recovery load failed after CoreML runtime error: {}",
                    load_err
                );
                self.provider_override = prev_provider_override;
                self.device_id_override = prev_device_id_override;
                self.device_ids_override = prev_device_ids_override;
                self.coreml_cpu_fallback_attempted = true;
                false
            }
        }
    }

    /// Attach a health reporter so circuit-breaker and watchdog transitions are
    /// pushed into the cross-model scheduler. Call before `run_loop`.
    pub fn with_health_reporter(
        mut self,
        scheduler: Arc<parking_lot::Mutex<GlobalKvScheduler>>,
        engine_id: u32,
    ) -> Self {
        self.health_reporter = Some(EngineHealthReporter {
            scheduler,
            engine_id,
        });
        self
    }

    /// Attach a one-shot callback fired when this engine is dropped (its
    /// `run_loop` task has ended), so the runtime can fully deregister it.
    pub fn with_death_notifier(mut self, notifier: Box<dyn FnOnce() + Send>) -> Self {
        self.death_notifier = Some(notifier);
        self
    }

    /// Spawn a background watchdog that marks this engine `Dead` in the global
    /// scheduler if its run_loop heartbeat goes stale, and `Healthy` again if it
    /// resumes. The task exits on its own once the engine is dropped. No-op when
    /// no health reporter is attached.
    pub fn spawn_watchdog(&self) {
        let Some(reporter) = self.health_reporter.as_ref() else {
            return;
        };
        let reporter = reporter.clone_handle();
        let heartbeat = self.heartbeat.clone();
        let alive = self.watchdog_alive.clone();
        tokio::spawn(async move {
            let mut marked_dead = false;
            loop {
                tokio::time::sleep(WATCHDOG_POLL_INTERVAL).await;
                if !alive.load(Ordering::Relaxed) {
                    break;
                }
                let last = heartbeat.load(Ordering::Relaxed);
                // 0 means run_loop hasn't started ticking yet — nothing to judge.
                if last == 0 {
                    continue;
                }
                let age = now_millis().saturating_sub(last);
                let stale = age > WATCHDOG_STALL_TIMEOUT.as_millis() as u64;
                if stale && !marked_dead {
                    log::error!(
                        "[watchdog] engine {} heartbeat stale ({} ms); marking Dead",
                        reporter.engine_id,
                        age
                    );
                    reporter.report(EngineHealth::Dead);
                    marked_dead = true;
                } else if !stale && marked_dead {
                    log::warn!(
                        "[watchdog] engine {} heartbeat resumed; marking Healthy",
                        reporter.engine_id
                    );
                    reporter.report(EngineHealth::Healthy);
                    marked_dead = false;
                }
            }
        });
    }

    /// Whether the circuit breaker permits an execution attempt this round.
    /// Open + cooled-down allows a single half-open trial batch.
    pub(super) fn circuit_breaker_allows_attempt(&self) -> bool {
        if !self.circuit_open {
            return true;
        }
        match self.circuit_opened_at {
            Some(opened) => opened.elapsed() >= CIRCUIT_BREAKER_COOLDOWN,
            None => true,
        }
    }

    /// Record a successful execution step: reset the error counter and, if the
    /// breaker was open, close it and report the engine healthy again.
    pub(super) fn on_execute_success(&mut self) {
        if self.circuit_open {
            log::info!("Engine circuit breaker recovered after a successful step; closing.");
            self.circuit_open = false;
            self.circuit_opened_at = None;
            if let Some(r) = self.health_reporter.as_ref() {
                r.report(EngineHealth::Healthy);
            }
        }
        self.consecutive_errors = 0;
    }

    /// Record a failed execution step: count it and trip the breaker (reporting
    /// the engine degraded) once the consecutive-failure threshold is reached.
    pub(super) fn on_execute_failure(&mut self) {
        self.consecutive_errors = self.consecutive_errors.saturating_add(1);
        if self.consecutive_errors >= CIRCUIT_BREAKER_THRESHOLD {
            if !self.circuit_open {
                log::warn!(
                    "Engine circuit breaker tripped after {} consecutive failures; failing fast for {}s.",
                    self.consecutive_errors,
                    CIRCUIT_BREAKER_COOLDOWN.as_secs()
                );
            }
            self.circuit_open = true;
            // Re-arm the cooldown on every failure so a failed half-open trial
            // backs off again instead of retrying immediately.
            self.circuit_opened_at = Some(Instant::now());
            if let Some(r) = self.health_reporter.as_ref() {
                r.report(EngineHealth::Degraded);
            }
        }
    }
}
