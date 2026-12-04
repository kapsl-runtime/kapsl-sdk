//! Which replica last served each session, and so holds its KV cache.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Sessions remembered per pool. A replica's KV cache holds far fewer
/// sequences than this, so the entries dropped at the cap belong to sessions
/// whose cache has already been evicted.
const MAX_SESSIONS: usize = 16_384;

/// How long an idle session keeps its replica. This only bounds the table: a
/// backend may evict the session's KV cache sooner, and routing a session
/// back to a replica that no longer has it costs one cold prefill.
const IDLE_TTL: Duration = Duration::from_secs(30 * 60);

struct Entry {
    replica_id: u32,
    last_used: Instant,
}

pub(super) struct SessionAffinity {
    entries: HashMap<String, Entry>,
    max_sessions: usize,
    idle_ttl: Duration,
}

impl Default for SessionAffinity {
    fn default() -> Self {
        Self::new(MAX_SESSIONS, IDLE_TTL)
    }
}

impl SessionAffinity {
    fn new(max_sessions: usize, idle_ttl: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            max_sessions: max_sessions.max(1),
            idle_ttl,
        }
    }

    /// The replica that last served `session_id`, unless the session idled out.
    pub(super) fn home(&self, session_id: &str, now: Instant) -> Option<u32> {
        let entry = self.entries.get(session_id)?;
        (now.saturating_duration_since(entry.last_used) < self.idle_ttl).then_some(entry.replica_id)
    }

    /// Records that `replica_id` is serving `session_id` now.
    pub(super) fn assign(&mut self, session_id: &str, replica_id: u32, now: Instant) {
        if let Some(entry) = self.entries.get_mut(session_id) {
            entry.replica_id = replica_id;
            entry.last_used = now;
            return;
        }
        if self.entries.len() >= self.max_sessions {
            self.make_room(now);
        }
        self.entries.insert(
            session_id.to_string(),
            Entry {
                replica_id,
                last_used: now,
            },
        );
    }

    /// Drops every session homed on `replica_id`. Replica ids are reused, so
    /// a replacement replica must not inherit the sessions of the old one.
    pub(super) fn forget_replica(&mut self, replica_id: u32) {
        self.entries
            .retain(|_, entry| entry.replica_id != replica_id);
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Frees space at the cap: idle sessions first, then the least recently
    /// used eighth. Evicting in batches keeps `assign` amortized O(1) instead
    /// of scanning the table for every new session once it is full.
    fn make_room(&mut self, now: Instant) {
        let idle_ttl = self.idle_ttl;
        self.entries
            .retain(|_, entry| now.saturating_duration_since(entry.last_used) < idle_ttl);
        if self.entries.len() < self.max_sessions {
            return;
        }

        let evict = (self.max_sessions / 8).max(1);
        let mut last_used: Vec<Instant> =
            self.entries.values().map(|entry| entry.last_used).collect();
        let (_, cutoff, _) = last_used.select_nth_unstable(evict - 1);
        let cutoff = *cutoff;
        // Entries that share the cutoff instant go too; that only evicts a
        // few more than planned.
        self.entries.retain(|_, entry| entry.last_used > cutoff);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_keeps_its_replica_until_it_idles_out() {
        let start = Instant::now();
        let mut table = SessionAffinity::new(8, Duration::from_secs(60));
        table.assign("a", 2, start);

        assert_eq!(table.home("a", start + Duration::from_secs(59)), Some(2));
        assert_eq!(table.home("a", start + Duration::from_secs(60)), None);
        assert_eq!(table.home("unknown", start), None);

        // Being served again restarts the idle clock and may move the session.
        table.assign("a", 5, start + Duration::from_secs(59));
        assert_eq!(table.home("a", start + Duration::from_secs(100)), Some(5));
        assert_eq!(table.len(), 1);
    }

    #[test]
    fn full_table_drops_idle_sessions_before_live_ones() {
        let start = Instant::now();
        let mut table = SessionAffinity::new(4, Duration::from_secs(60));
        table.assign("idle", 0, start);
        let later = start + Duration::from_secs(61);
        for session in ["b", "c", "d"] {
            table.assign(session, 1, later);
        }

        table.assign("new", 1, later);

        assert_eq!(table.len(), 4);
        assert_eq!(table.home("idle", later), None);
        for session in ["b", "c", "d", "new"] {
            assert_eq!(table.home(session, later), Some(1));
        }
    }

    #[test]
    fn full_table_drops_the_least_recently_used_sessions() {
        let start = Instant::now();
        let mut table = SessionAffinity::new(16, Duration::from_secs(3600));
        for index in 0..16u64 {
            table.assign(&format!("s{index}"), 0, start + Duration::from_secs(index));
        }
        // Touch the oldest session so it is no longer the eviction candidate.
        let now = start + Duration::from_secs(100);
        table.assign("s0", 0, now);

        table.assign("new", 1, now);

        // An eighth of 16 is two: s1 and s2 are now the least recently used.
        assert_eq!(table.len(), 15);
        assert_eq!(table.home("s1", now), None);
        assert_eq!(table.home("s2", now), None);
        assert_eq!(table.home("s0", now), Some(0));
        assert_eq!(table.home("s3", now), Some(0));
        assert_eq!(table.home("new", now), Some(1));
    }

    #[test]
    fn forgetting_a_replica_drops_only_its_sessions() {
        let now = Instant::now();
        let mut table = SessionAffinity::new(8, Duration::from_secs(60));
        table.assign("a", 0, now);
        table.assign("b", 1, now);

        table.forget_replica(1);

        assert_eq!(table.home("a", now), Some(0));
        assert_eq!(table.home("b", now), None);
    }
}
