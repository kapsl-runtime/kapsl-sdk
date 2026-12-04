//! Sending a request to the replica selected for it, and failing over when
//! that replica fails. Also the pool's own `ReplicaScheduler` implementation,
//! which lets a pool stand in wherever a single replica is expected.

use super::routing::{self, Candidates};
use super::ReplicaPool;
use crate::metrics::MetricsAccumulator;
use crate::priority::Priority;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, InferenceRequest, OpenAiWireRequest, OpenAiWireResponse,
    OpenAiWireStreamResponse, ReplicaScheduler,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// The replica selected for a request and, most preferred first, the other
/// healthy replicas to try if it fails.
struct DispatchPlan<T> {
    selected_replica_id: u32,
    selected_scheduler: Arc<T>,
    fallback_schedulers: Vec<(u32, Arc<T>)>,
}

impl<T> ReplicaPool<T>
where
    T: ReplicaScheduler + Send + Sync + 'static,
{
    fn dispatch_plan(&self, session_id: Option<&str>) -> Result<DispatchPlan<T>, EngineError> {
        let replicas = self.replicas.read();
        if replicas.is_empty() {
            return Err(EngineError::overloaded(
                "No replicas available in pool".to_string(),
            ));
        }

        let candidates = Candidates::observe(&replicas);
        // With no healthy replica the first one gets the request and reports
        // why it cannot serve it.
        let selected_index = candidates
            .select(&self.sessions, session_id)
            .map_or(0, |candidate| candidate.index);
        let selected = &replicas[selected_index];
        selected.requests_total.fetch_add(1, Ordering::Relaxed);

        Ok(DispatchPlan {
            selected_replica_id: selected.replica_id,
            selected_scheduler: selected.scheduler.clone(),
            fallback_schedulers: candidates
                .fallbacks(selected_index)
                .into_iter()
                .map(|candidate| {
                    (
                        candidate.replica_id,
                        replicas[candidate.index].scheduler.clone(),
                    )
                })
                .collect(),
        })
    }

    /// Counts a request that a fallback replica served, and moves its session
    /// to that replica.
    fn record_failover(&self, replica_id: u32, session_id: Option<&str>) {
        let replicas = self.replicas.read();
        let Some(replica) = replicas
            .iter()
            .find(|replica| replica.replica_id == replica_id)
        else {
            return;
        };
        replica.requests_total.fetch_add(1, Ordering::Relaxed);
        routing::rehome_session(
            &self.sessions,
            session_id,
            replica_id,
            replica.scheduler.as_ref(),
        );
    }

    /// Execute a request on an appropriate replica
    pub async fn execute(
        &self,
        request: InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        // Selection clones the scheduler handles before awaiting so scaling
        // can add or remove replicas while inference is in flight.
        let DispatchPlan {
            selected_replica_id,
            selected_scheduler,
            fallback_schedulers,
        } = self.dispatch_plan(request.session_id.as_deref())?;

        let result = selected_scheduler
            .infer(&request, priority, force_cpu)
            .await;

        if result.is_err() && !fallback_schedulers.is_empty() {
            log::warn!(
                "Request failed on replica {}, attempting failover",
                selected_replica_id
            );

            for (replica_id, scheduler) in fallback_schedulers {
                if !scheduler.is_healthy() {
                    continue;
                }
                log::info!("Failing over to replica {}", replica_id);
                if let Ok(response) = scheduler.infer(&request, priority, force_cpu).await {
                    self.record_failover(replica_id, request.session_id.as_deref());
                    return Ok(response);
                }
            }
        }

        result
    }

    /// Select one locally healthy replica before dispatching a generation.
    ///
    /// Failover is deliberately limited to this pre-dispatch decision. Once a
    /// wire request has entered an engine, a timeout/reset/backend error is
    /// ambiguous: replaying it could run the same generation twice.
    fn select_openai_scheduler(&self, request: &OpenAiWireRequest) -> Result<Arc<T>, EngineError> {
        let replicas = self.replicas.read();
        if replicas.is_empty() {
            return Err(EngineError::overloaded(
                "No replicas available in pool".to_string(),
            ));
        }

        let chosen = Candidates::observe(&replicas)
            .select(&self.sessions, request.session_id.as_deref())
            .map(|candidate| &replicas[candidate.index])
            .ok_or_else(|| {
                EngineError::overloaded("No healthy replicas available in pool".to_string())
            })?;
        chosen.requests_total.fetch_add(1, Ordering::Relaxed);
        Ok(chosen.scheduler.clone())
    }
}

#[async_trait::async_trait]
impl<T> ReplicaScheduler for ReplicaPool<T>
where
    T: ReplicaScheduler + Send + Sync + 'static,
{
    fn get_queue_depth(&self) -> (usize, usize) {
        let mut total_high = 0usize;
        let mut total_low = 0usize;
        for replica in self.replicas.read().iter() {
            let (high, low) = replica.scheduler.get_queue_depth();
            total_high = total_high.saturating_add(high);
            total_low = total_low.saturating_add(low);
        }
        (total_high, total_low)
    }

    fn is_healthy(&self) -> bool {
        self.replicas
            .read()
            .iter()
            .any(|replica| replica.scheduler.is_healthy())
    }

    fn get_metrics(&self) -> kapsl_engine_api::EngineMetrics {
        let replicas = self.replicas.read();
        let mut aggregate = MetricsAccumulator::default();
        let mut queue_depth = 0usize;
        for replica in replicas.iter() {
            aggregate.add(&replica.scheduler.get_metrics());
            let (cpu, gpu) = replica.scheduler.get_queue_depth();
            queue_depth = queue_depth.saturating_add(cpu).saturating_add(gpu);
        }
        let mut metrics = aggregate.finish();
        metrics.queue_depth = queue_depth;
        metrics
    }

    fn model_info(&self) -> Option<kapsl_engine_api::EngineModelInfo> {
        self.replicas
            .read()
            .iter()
            .find_map(|replica| replica.scheduler.model_info())
    }

    async fn infer(
        &self,
        request: &InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<BinaryTensorPacket, EngineError> {
        self.execute(request.clone(), priority, force_cpu).await
    }

    async fn infer_openai_wire(
        &self,
        request: OpenAiWireRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<OpenAiWireResponse, EngineError> {
        self.select_openai_scheduler(&request)?
            .infer_openai_wire(request, priority, force_cpu)
            .await
    }

    async fn infer_openai_wire_stream(
        &self,
        request: OpenAiWireRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<OpenAiWireStreamResponse, EngineError> {
        self.select_openai_scheduler(&request)?
            .infer_openai_wire_stream(request, priority, force_cpu)
            .await
    }

    async fn infer_stream(
        &self,
        request: InferenceRequest,
        priority: Priority,
        force_cpu: bool,
    ) -> Result<
        std::pin::Pin<
            Box<dyn futures::Stream<Item = Result<BinaryTensorPacket, EngineError>> + Send>,
        >,
        EngineError,
    > {
        let DispatchPlan {
            selected_replica_id,
            selected_scheduler,
            fallback_schedulers,
        } = self.dispatch_plan(request.session_id.as_deref())?;

        if selected_scheduler.is_healthy() {
            match selected_scheduler
                .infer_stream(request.clone(), priority, force_cpu)
                .await
            {
                Ok(stream) => return Ok(stream),
                Err(e) => {
                    log::warn!(
                        "Streaming request failed on replica {}: {}, attempting failover",
                        selected_replica_id,
                        e
                    );
                }
            }
        }

        // Failover to other healthy replicas.
        for (replica_id, scheduler) in fallback_schedulers {
            if !scheduler.is_healthy() {
                continue;
            }
            log::info!("Failing over streaming request to replica {}", replica_id);
            match scheduler
                .infer_stream(request.clone(), priority, force_cpu)
                .await
            {
                Ok(stream) => {
                    self.record_failover(replica_id, request.session_id.as_deref());
                    return Ok(stream);
                }
                Err(_) => continue,
            }
        }

        // If we got here, all attempts failed
        Err(EngineError::overloaded(
            "All replicas failed or overloaded".to_string(),
        ))
    }
}
