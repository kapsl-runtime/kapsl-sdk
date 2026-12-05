//! Replica selection, load balancing, and failover.
//!
//! This file holds the pool and its membership. The rest is split by job:
//!
//! - `routing` decides which replica a request goes to.
//! - `session_affinity` remembers which replica holds each session's KV cache.
//! - `dispatch` sends the request there and fails over when the replica
//!   fails.

use parking_lot::{Mutex, RwLock};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

mod dispatch;
mod routing;
mod session_affinity;

use session_affinity::SessionAffinity;

/// Statistics for a single replica
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaStats {
    pub replica_id: u32,
    pub requests_total: u64,
    pub queue_depth: (usize, usize),
    pub healthy: bool,
}

/// Pool of replicas for load balancing
///
/// A request goes to the healthy replica with the most KV-cache headroom and
/// the shortest queue. Equally loaded replicas take turns: a tie goes to the
/// one that has served the fewest requests. A request that carries a session
/// id goes back to the replica that last served the session, which holds its
/// KV cache, unless that replica is unhealthy, or its KV cache is nearly full
/// while another replica has clear headroom.
pub struct ReplicaPool<T> {
    replicas: RwLock<Vec<PooledReplica<T>>>,
    /// Which replica holds each session's KV cache. Locked after `replicas`,
    /// never before.
    sessions: Mutex<SessionAffinity>,
}

struct PooledReplica<T> {
    replica_id: u32,
    scheduler: Arc<T>,
    requests_total: AtomicUsize,
}

impl<T> ReplicaPool<T>
where
    T: ReplicaScheduler + Send + Sync + 'static,
{
    /// Create an empty replica pool
    pub fn new() -> Self {
        Self {
            replicas: RwLock::new(Vec::new()),
            sessions: Mutex::new(SessionAffinity::default()),
        }
    }

    /// Add a replica to the pool
    pub fn add_replica(&self, replica_id: u32, scheduler: Arc<T>) {
        let mut replicas = self.replicas.write();
        replicas.push(PooledReplica {
            replica_id,
            scheduler,
            requests_total: AtomicUsize::new(0),
        });
    }

    /// Remove a replica from the pool by replica_id
    pub fn remove_replica(&self, replica_id: u32) -> bool {
        let mut replicas = self.replicas.write();
        if let Some(pos) = replicas.iter().position(|r| r.replica_id == replica_id) {
            replicas.remove(pos);
            // The removed replica took its KV caches with it.
            self.sessions.lock().forget_replica(replica_id);
            true
        } else {
            false
        }
    }

    /// Get the number of replicas in the pool
    pub fn size(&self) -> usize {
        self.replicas.read().len()
    }

    /// Get the number of healthy replicas in the pool
    pub fn get_healthy_replica_count(&self) -> usize {
        self.replicas
            .read()
            .iter()
            .filter(|replica| replica.scheduler.is_healthy())
            .count()
    }

    /// Get statistics for all replicas
    pub fn stats(&self) -> Vec<ReplicaStats> {
        self.replicas
            .read()
            .iter()
            .map(|replica| ReplicaStats {
                replica_id: replica.replica_id,
                requests_total: replica.requests_total.load(Ordering::Relaxed) as u64,
                queue_depth: replica.scheduler.get_queue_depth(),
                healthy: replica.scheduler.is_healthy(),
            })
            .collect()
    }
}

impl<T> Default for ReplicaPool<T>
where
    T: ReplicaScheduler + Send + Sync + 'static,
{
    fn default() -> Self {
        Self::new()
    }
}

/// Defined in `kapsl-engine-api` so transports can use it without this crate.
pub use kapsl_engine_api::ReplicaScheduler;

#[cfg(test)]
mod tests;
