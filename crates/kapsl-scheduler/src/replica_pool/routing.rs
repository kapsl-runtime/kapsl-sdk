//! Which replica a request goes to.
//!
//! A request goes to the healthy replica with the most KV-cache headroom and
//! the shortest queue. One that carries a session id prefers the replica
//! holding the session's KV cache; [`Candidates::select`] has the rules.

use super::session_affinity::SessionAffinity;
use super::PooledReplica;
use kapsl_engine_api::{EngineMetrics, ReplicaScheduler};
use parking_lot::Mutex;
use std::cmp::Reverse;
use std::sync::atomic::Ordering;
use std::time::Instant;

/// Pressure tier from which a paged KV cache counts as nearly full: 85% of
/// its blocks are in use.
const KV_NEARLY_FULL_TIER: u8 = 2;

/// A session leaves the replica holding its KV cache only for a replica at
/// least this many pressure tiers lower. Moving costs a full prefill on the
/// new replica, where the session then takes more blocks than the next turn
/// would have taken at home, so a small difference in headroom is not worth
/// it. The gap also keeps a session from bouncing between two replicas.
const KV_RELIEF_TIER_GAP: u8 = 2;

/// Occupancy of a replica's paged KV cache.
#[derive(Clone, Copy)]
struct PagedKv {
    /// 0 below 70% of blocks in use, 1 below 85%, 2 below 95%, 3 from there.
    pressure_tier: u8,
    free_blocks: usize,
    free_bytes: usize,
}

impl PagedKv {
    fn from_metrics(metrics: &EngineMetrics) -> Option<Self> {
        let total_blocks = metrics.kv_cache_blocks_total;
        if total_blocks == 0 {
            return None;
        }

        let free_blocks = metrics.kv_cache_blocks_free.min(total_blocks);
        let used_blocks = total_blocks.saturating_sub(free_blocks);
        let utilization_permille = used_blocks.saturating_mul(1000) / total_blocks.max(1);
        let pressure_tier = match utilization_permille {
            0..=699 => 0,
            700..=849 => 1,
            850..=949 => 2,
            _ => 3,
        };
        let free_bytes = metrics
            .kv_cache_bytes_capacity
            .saturating_sub(metrics.kv_cache_bytes_used);

        Some(Self {
            pressure_tier,
            free_blocks,
            free_bytes,
        })
    }
}

/// Whether the replica keeps a KV cache at all. Without one a session has no
/// state on the replica, and pinning it there would only skew the load.
fn holds_kv_cache(metrics: &EngineMetrics) -> bool {
    metrics.kv_cache_blocks_total > 0 || metrics.kv_cache_bytes_capacity > 0
}

/// Whether a session should leave `home`, the replica holding its KV cache,
/// for `relief`: `home` is nearly full, so the next turn could exhaust it,
/// and `relief` has clearly more room. With no such replica the session
/// stays, because reusing its cache allocates the least new memory.
fn should_leave_home(home: Option<PagedKv>, relief: Option<PagedKv>) -> bool {
    let (Some(home), Some(relief)) = (home, relief) else {
        return false;
    };
    home.pressure_tier >= KV_NEARLY_FULL_TIER
        && relief.pressure_tier.saturating_add(KV_RELIEF_TIER_GAP) <= home.pressure_tier
}

type RoutingKey = (u8, usize, Reverse<usize>, Reverse<usize>, usize);

/// Routing inputs of one healthy replica.
pub(super) struct Candidate {
    /// Position of the replica in the pool's replica list.
    pub(super) index: usize,
    pub(super) replica_id: u32,
    queue_depth: usize,
    requests_total: usize,
    paged_kv: Option<PagedKv>,
    holds_kv: bool,
}

impl Candidate {
    /// Orders replicas from most to least preferred. In a pool where any
    /// replica reports paged KV occupancy, pressure comes first and replicas
    /// without the signal go last. A tie goes to the replica that has served
    /// the fewest requests, so equally loaded replicas take turns.
    fn routing_key(&self, memory_aware: bool) -> RoutingKey {
        let (pressure_tier, free_blocks, free_bytes) = match (memory_aware, self.paged_kv) {
            (false, _) => (0, 0, 0),
            (true, Some(kv)) => (kv.pressure_tier, kv.free_blocks, kv.free_bytes),
            (true, None) => (u8::MAX, 0, 0),
        };
        (
            pressure_tier,
            self.queue_depth,
            Reverse(free_blocks),
            Reverse(free_bytes),
            self.requests_total,
        )
    }
}

/// The healthy replicas of a pool. They are read once per dispatch, so every
/// decision in it sees the same numbers and `get_metrics` runs once per
/// replica.
pub(super) struct Candidates {
    replicas: Vec<Candidate>,
    /// Whether any replica reports paged KV occupancy.
    memory_aware: bool,
}

impl Candidates {
    pub(super) fn observe<T: ReplicaScheduler>(replicas: &[PooledReplica<T>]) -> Self {
        let replicas = replicas
            .iter()
            .enumerate()
            .filter(|(_, replica)| replica.scheduler.is_healthy())
            .map(|(index, replica)| {
                let metrics = replica.scheduler.get_metrics();
                let (high, low) = replica.scheduler.get_queue_depth();
                Candidate {
                    index,
                    replica_id: replica.replica_id,
                    queue_depth: high.saturating_add(low),
                    requests_total: replica.requests_total.load(Ordering::Relaxed),
                    paged_kv: PagedKv::from_metrics(&metrics),
                    holds_kv: holds_kv_cache(&metrics),
                }
            })
            .collect::<Vec<_>>();
        let memory_aware = replicas
            .iter()
            .any(|candidate| candidate.paged_kv.is_some());
        Self {
            replicas,
            memory_aware,
        }
    }

    /// Picks the replica holding the session's KV cache while that is safe,
    /// and otherwise the healthy replica with the most headroom and the
    /// shortest queue. The session is then homed on the replica picked.
    /// Returns `None` when no replica is healthy.
    pub(super) fn select(
        &self,
        sessions: &Mutex<SessionAffinity>,
        session_id: Option<&str>,
    ) -> Option<&Candidate> {
        let least_loaded = self
            .replicas
            .iter()
            .min_by_key(|candidate| candidate.routing_key(self.memory_aware))?;
        let Some(session_id) = session_id.filter(|id| !id.is_empty()) else {
            return Some(least_loaded);
        };

        let now = Instant::now();
        let mut sessions = sessions.lock();
        // An unhealthy home is not among the candidates, so its sessions move
        // to the least-loaded replica like new ones.
        let home = sessions.home(session_id, now).and_then(|replica_id| {
            self.replicas
                .iter()
                .find(|candidate| candidate.replica_id == replica_id && candidate.holds_kv)
        });
        let chosen = match home {
            Some(home) if should_leave_home(home.paged_kv, least_loaded.paged_kv) => {
                log::info!(
                    "KV cache of replica {} is nearly full; moving one of its sessions to replica {}",
                    home.replica_id,
                    least_loaded.replica_id
                );
                least_loaded
            }
            Some(home) => home,
            None => least_loaded,
        };
        if chosen.holds_kv {
            sessions.assign(session_id, chosen.replica_id, now);
        }
        Some(chosen)
    }

    /// The other healthy replicas, most preferred first, to fail over to
    /// when the replica at `selected_index` fails the request.
    pub(super) fn fallbacks(&self, selected_index: usize) -> Vec<&Candidate> {
        let mut fallbacks = self
            .replicas
            .iter()
            .filter(|candidate| candidate.index != selected_index)
            .collect::<Vec<_>>();
        fallbacks.sort_by_key(|candidate| candidate.routing_key(self.memory_aware));
        fallbacks
    }
}

/// Homes a session on the fallback replica that served its request: that
/// replica now holds the newest KV cache for it.
pub(super) fn rehome_session<T: ReplicaScheduler>(
    sessions: &Mutex<SessionAffinity>,
    session_id: Option<&str>,
    replica_id: u32,
    scheduler: &T,
) {
    let Some(session_id) = session_id.filter(|id| !id.is_empty()) else {
        return;
    };
    if holds_kv_cache(&scheduler.get_metrics()) {
        sessions
            .lock()
            .assign(session_id, replica_id, Instant::now());
    }
}
