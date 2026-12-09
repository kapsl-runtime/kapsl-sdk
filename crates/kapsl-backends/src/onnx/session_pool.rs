//! The pool of ONNX Runtime sessions behind one backend: checkout and
//! return, the per-bucket pools, and their statistics.

use crate::memory_measure::MemoryMeter;
use kapsl_engine_api::EngineError;
use ort::session::Session;
use std::collections::{HashMap, VecDeque};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct BucketSessionState {
    pub(super) primary_bucket_key: Option<String>,
    pub(super) sessions: HashMap<String, Arc<SessionPool>>,
    pub(super) lru: VecDeque<String>,
}

pub(super) struct SessionPool {
    pub(super) sessions: Mutex<Vec<Session>>,
    condvar: Condvar,
    total_sessions: AtomicUsize,
    waits_total: AtomicU64,
    wait_micros_total: AtomicU64,
    max_sessions: usize,
    pub(super) meter: Arc<MemoryMeter>,
}

pub(super) struct PooledSession<'a> {
    session: Option<Session>,
    pub(super) pool: &'a SessionPool,
}

impl SessionPool {
    pub(super) fn new(initial: Session, max_sessions: usize, meter: Arc<MemoryMeter>) -> Self {
        Self {
            sessions: Mutex::new(vec![initial]),
            condvar: Condvar::new(),
            total_sessions: AtomicUsize::new(1),
            waits_total: AtomicU64::new(0),
            wait_micros_total: AtomicU64::new(0),
            max_sessions: max_sessions.max(1),
            meter,
        }
    }

    pub(super) fn acquire<F>(&self, mut create_session: F) -> Result<PooledSession<'_>, EngineError>
    where
        F: FnMut() -> Result<Session, EngineError>,
    {
        loop {
            {
                let mut sessions = self.sessions.lock().map_err(|_| EngineError::Backend {
                    message: "Session pool lock poisoned".to_string(),
                    source: None,
                })?;
                if let Some(session) = sessions.pop() {
                    return Ok(PooledSession {
                        session: Some(session),
                        pool: self,
                    });
                }
            }

            if self.try_reserve_session() {
                match create_session() {
                    Ok(session) => {
                        return Ok(PooledSession {
                            session: Some(session),
                            pool: self,
                        });
                    }
                    Err(err) => {
                        self.release_reserved_session();
                        return Err(err);
                    }
                }
            }

            let mut sessions = self.sessions.lock().map_err(|_| EngineError::Backend {
                message: "Session pool lock poisoned".to_string(),
                source: None,
            })?;
            while sessions.is_empty() {
                self.waits_total.fetch_add(1, Ordering::Relaxed);
                let wait_start = Instant::now();
                sessions = self
                    .condvar
                    .wait(sessions)
                    .map_err(|_| EngineError::Backend {
                        message: "Session pool lock poisoned".to_string(),
                        source: None,
                    })?;
                self.record_wait(wait_start.elapsed());
            }
        }
    }

    pub(super) fn try_reserve_session(&self) -> bool {
        loop {
            let current = self.total_sessions.load(Ordering::Acquire);
            if current >= self.max_sessions {
                return false;
            }
            if self
                .total_sessions
                .compare_exchange(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return true;
            }
        }
    }

    pub(super) fn add_reserved_session(&self, session: Session) -> Result<(), EngineError> {
        let mut sessions = self.sessions.lock().map_err(|_| EngineError::Backend {
            message: "Session pool lock poisoned".to_string(),
            source: None,
        })?;
        sessions.push(session);
        self.condvar.notify_one();
        Ok(())
    }

    pub(super) fn release_reserved_session(&self) {
        self.total_sessions.fetch_sub(1, Ordering::AcqRel);
        self.condvar.notify_one();
    }

    fn record_wait(&self, elapsed: Duration) {
        let micros = elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
        self.wait_micros_total.fetch_add(micros, Ordering::Relaxed);
    }

    pub(super) fn stats(&self) -> SessionPoolStats {
        let idle_sessions = self
            .sessions
            .lock()
            .map(|sessions| sessions.len())
            .unwrap_or(0);
        SessionPoolStats {
            total_sessions: self.total_sessions.load(Ordering::Acquire),
            idle_sessions,
            waits_total: self.waits_total.load(Ordering::Relaxed),
            wait_seconds_total: self.wait_micros_total.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        }
    }
}

#[derive(Default)]
pub(super) struct SessionPoolStats {
    pub(super) total_sessions: usize,
    pub(super) idle_sessions: usize,
    pub(super) waits_total: u64,
    pub(super) wait_seconds_total: f64,
}

impl Drop for SessionPool {
    fn drop(&mut self) {
        // Idle sessions are the only ones a dropping pool can still hold.
        if let Ok(sessions) = self.sessions.get_mut() {
            for session in sessions.iter() {
                self.meter.forget(session);
            }
        }
    }
}

impl PooledSession<'_> {
    pub(super) fn discard(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };
        self.pool.meter.forget(&session);

        self.pool.total_sessions.fetch_sub(1, Ordering::AcqRel);
        self.pool.condvar.notify_one();
    }
}

impl Deref for PooledSession<'_> {
    type Target = Session;

    fn deref(&self) -> &Self::Target {
        self.session
            .as_ref()
            .expect("pooled ONNX session missing before drop")
    }
}

impl DerefMut for PooledSession<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.session
            .as_mut()
            .expect("pooled ONNX session missing before drop")
    }
}

impl Drop for PooledSession<'_> {
    fn drop(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };

        match self.pool.sessions.lock() {
            Ok(mut sessions) => {
                sessions.push(session);
                self.pool.condvar.notify_one();
            }
            Err(_) => {
                self.pool.total_sessions.fetch_sub(1, Ordering::AcqRel);
                self.pool.condvar.notify_one();
            }
        }
    }
}
