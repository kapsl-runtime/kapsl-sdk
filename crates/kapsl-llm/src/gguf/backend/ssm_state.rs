//! Host-RAM cache of recurrent-state snapshots for state-space models, and
//! the snapshot and restore steps the scheduler loop calls.

use crate::gguf_backend::{gguf_env_is_truthy, GgufServingConfig};
use llama_cpp_2::token::LlamaToken;

/// Host-RAM cache of per-sequence recurrent-state snapshots, taken at prefill
/// chunk boundaries and keyed by the chained hash of the token prefix they
/// cover. The SSM analog of the attention prefix cache: recurrent models
/// collapse their whole context into a fixed-size state, so a snapshot at
/// position N lets a later request that shares the first N prompt tokens skip
/// prefilling them — `llama_state_seq_set_data` restores the state and prefill
/// resumes at N.
///
/// Two properties make this safe:
/// - the state at N depends only on tokens 0..N (never on sampling params), so
///   the chained token hash fully identifies it;
/// - a checkpoint is only reused when N <= prompt_len - 1, so at least one
///   prompt token is always decoded afterwards — that decode produces the
///   logits for sampling the first output token (restoring a state gives no
///   logits, and re-decoding an already-absorbed token would corrupt the
///   state).
///
/// Entries hold whatever `llama_state_seq_get_data` serializes: a small
/// constant-size state for pure-recurrent models (Mamba/RWKV ~tens of MB), but
/// state + per-token attention KV for hybrids — `max_entry_bytes` keeps
/// oversized hybrid snapshots out of the cache.
#[cfg(feature = "gguf")]
pub(super) struct SsmStateCache {
    /// chain-hash of the covered token prefix -> snapshot.
    pub(super) entries: std::collections::HashMap<u64, SsmStateEntry>,
    /// session_id -> resume snapshots. Unlike chunk checkpoints these sit at
    /// arbitrary positions, so they are keyed by session and matched by exact
    /// token-prefix comparison instead of chunk-boundary hashes. Each session
    /// keeps up to [`SSM_SESSION_SLOTS`] entries — the post-prompt state and
    /// the post-retirement state (prompt + generated reply). The retirement
    /// entry skips the most, but only matches when the client's resent history
    /// retokenizes to exactly the tokens the model produced; the reply seam
    /// often drifts, and the post-prompt entry survives that (the next turn
    /// begins with the previous prompt text verbatim).
    sessions: std::collections::HashMap<String, Vec<SsmSessionEntry>>,
    pub(super) total_bytes: usize,
    max_bytes: usize,
    max_entry_bytes: usize,
    /// Checkpoint stride in tokens (= the prefill chunk size, so snapshots
    /// align with the positions prefill naturally pauses at).
    chunk: usize,
    /// Monotonic tick for LRU accounting.
    pub(super) tick: u64,
}

#[cfg(feature = "gguf")]
pub(super) struct SsmStateEntry {
    /// Number of prompt tokens the snapshot has absorbed.
    pub(super) n_tokens: usize,
    pub(super) data: Vec<u8>,
    pub(super) last_used: u64,
}

/// Resume snapshots retained per session: the post-prompt state and the
/// post-retirement state.
#[cfg(feature = "gguf")]
const SSM_SESSION_SLOTS: usize = 2;

#[cfg(feature = "gguf")]
struct SsmSessionEntry {
    /// The exact tokens the state has absorbed (prompt, or prompt + decoded
    /// generation). Token-compare beats hashing here: retokenized history can
    /// diverge from generation-time tokens at the seam, and an exact compare
    /// degrades that to a clean miss instead of a wrong-state restore.
    tokens: Vec<LlamaToken>,
    data: Vec<u8>,
    last_used: u64,
}

#[cfg(feature = "gguf")]
impl SsmStateCache {
    pub(super) fn new(chunk: usize, max_bytes: usize, max_entry_bytes: usize) -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            sessions: std::collections::HashMap::new(),
            total_bytes: 0,
            max_bytes,
            max_entry_bytes,
            chunk: chunk.max(1),
            tick: 0,
        }
    }

    /// Chained hashes at every chunk boundary of `tokens`; `hashes[i]` covers
    /// tokens `0..(i+1)*chunk`, and each hash folds in its predecessor so a
    /// hash identifies the entire prefix, not just its own chunk. Local
    /// implementation (rather than `PrefixBlockCache`'s) because kapsl-hal's
    /// prefix cache is CUDA-gated while this cache also serves CPU/Metal
    /// builds; no fingerprint is needed since the cache is scheduler-local and
    /// only ever holds one model's states.
    pub(super) fn prefix_hashes(&self, tokens: &[LlamaToken]) -> Vec<u64> {
        use std::hash::{Hash, Hasher};
        let n_chunks = tokens.len() / self.chunk;
        let mut hashes = Vec::with_capacity(n_chunks);
        let mut prev: u64 = 0;
        for c in 0..n_chunks {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            prev.hash(&mut h);
            for t in &tokens[c * self.chunk..(c + 1) * self.chunk] {
                t.0.hash(&mut h);
            }
            prev = h.finish();
            hashes.push(prev);
        }
        hashes
    }

    /// Longest cached checkpoint covering a strict prefix of a `prompt_len`
    /// prompt (`n_tokens <= prompt_len - 1`), as `(hash, n_tokens)`. Bumps the
    /// entry's LRU tick.
    pub(super) fn lookup_longest(
        &mut self,
        hashes: &[u64],
        prompt_len: usize,
    ) -> Option<(u64, usize)> {
        for (i, &hash) in hashes.iter().enumerate().rev() {
            let n_tokens = (i + 1) * self.chunk;
            if n_tokens >= prompt_len {
                continue;
            }
            if let Some(entry) = self.entries.get_mut(&hash) {
                debug_assert_eq!(entry.n_tokens, n_tokens);
                self.tick += 1;
                entry.last_used = self.tick;
                return Some((hash, entry.n_tokens));
            }
        }
        None
    }

    fn data(&self, hash: u64) -> Option<&[u8]> {
        self.entries.get(&hash).map(|e| e.data.as_slice())
    }

    pub(super) fn contains(&self, hash: u64) -> bool {
        self.entries.contains_key(&hash)
    }

    /// Insert a snapshot, evicting least-recently-used entries until it fits.
    /// Oversized or unfittable snapshots are dropped.
    pub(super) fn insert(&mut self, hash: u64, n_tokens: usize, data: Vec<u8>) {
        if data.is_empty() || data.len() > self.max_entry_bytes || data.len() > self.max_bytes {
            return;
        }
        self.tick += 1;
        if let Some(existing) = self.entries.get_mut(&hash) {
            existing.last_used = self.tick;
            return;
        }
        if !self.make_room(data.len()) {
            return;
        }
        self.total_bytes += data.len();
        self.entries.insert(
            hash,
            SsmStateEntry {
                n_tokens,
                data,
                last_used: self.tick,
            },
        );
    }

    pub(super) fn remove(&mut self, hash: u64) {
        if let Some(entry) = self.entries.remove(&hash) {
            self.total_bytes -= entry.data.len();
        }
    }

    /// The session whose stored token stream is a strict prefix of `prompt`,
    /// as its absorbed-token count. Exact comparison — a divergent history is
    /// a clean miss. Bumps the entry's LRU tick.
    /// The longest of the session's snapshots whose stored token stream is a
    /// strict prefix of `prompt`, as `(entry_index, absorbed_len)`. Exact
    /// comparison — a divergent history is a clean miss. Bumps the winner's
    /// LRU tick.
    pub(super) fn session_match(
        &mut self,
        session_id: &str,
        prompt: &[LlamaToken],
    ) -> Option<(usize, usize)> {
        let entries = self.sessions.get_mut(session_id)?;
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in entries.iter().enumerate() {
            let n = entry.tokens.len();
            if n == 0 || n >= prompt.len() {
                continue;
            }
            if prompt[..n] != entry.tokens[..] {
                // Usually retokenization drift: the client-side history text
                // tokenizes differently from the tokens the model actually
                // produced, most often right at the reply seam. The divergence
                // index tells that apart from a real mismatch when debugging.
                let divergence = prompt
                    .iter()
                    .zip(&entry.tokens)
                    .position(|(a, b)| a != b)
                    .unwrap_or(n);
                log::debug!(
                    "[gguf] SSM session miss: session={session_id} stored={n} \
                     prompt={} first_divergence={divergence}",
                    prompt.len(),
                );
                continue;
            }
            if best.is_none_or(|(_, best_n)| n > best_n) {
                best = Some((idx, n));
            }
        }
        let (idx, n) = best?;
        self.tick += 1;
        entries[idx].last_used = self.tick;
        Some((idx, n))
    }

    fn session_data(&self, session_id: &str, idx: usize) -> Option<&[u8]> {
        self.sessions
            .get(session_id)
            .and_then(|entries| entries.get(idx))
            .map(|e| e.data.as_slice())
    }

    /// True when the session already stores a snapshot for exactly `tokens` —
    /// lets the caller skip the device→host copy for an identical re-insert.
    pub(super) fn session_is_current(&self, session_id: &str, tokens: &[LlamaToken]) -> bool {
        self.sessions
            .get(session_id)
            .is_some_and(|entries| entries.iter().any(|e| e.tokens == tokens))
    }

    /// Insert a session resume snapshot, keeping at most [`SSM_SESSION_SLOTS`]
    /// per session (the oldest is dropped once full).
    pub(super) fn insert_session(
        &mut self,
        session_id: &str,
        tokens: Vec<LlamaToken>,
        data: Vec<u8>,
    ) {
        if data.is_empty()
            || tokens.is_empty()
            || data.len() > self.max_entry_bytes
            || data.len() > self.max_bytes
        {
            return;
        }
        self.tick += 1;
        let tick = self.tick;
        if let Some(entries) = self.sessions.get_mut(session_id) {
            if let Some(existing) = entries.iter_mut().find(|e| e.tokens == tokens) {
                existing.last_used = tick;
                return;
            }
            while entries.len() >= SSM_SESSION_SLOTS {
                let oldest = entries
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| e.last_used)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                self.total_bytes -= entries.remove(oldest).data.len();
            }
        }
        if !self.make_room(data.len()) {
            return;
        }
        self.total_bytes += data.len();
        self.sessions
            .entry(session_id.to_string())
            .or_default()
            .push(SsmSessionEntry {
                tokens,
                data,
                last_used: tick,
            });
    }

    /// Drop one snapshot of a session (after a failed restore), or the whole
    /// session when it was the last one.
    fn remove_session_entry(&mut self, session_id: &str, idx: usize) {
        if let Some(entries) = self.sessions.get_mut(session_id) {
            if idx < entries.len() {
                self.total_bytes -= entries.remove(idx).data.len();
            }
            if entries.is_empty() {
                self.sessions.remove(session_id);
            }
        }
    }

    /// Evict least-recently-used snapshots (chunk checkpoints and session
    /// states share one byte budget) until `incoming` fits. False when it
    /// cannot fit even with everything evicted.
    fn make_room(&mut self, incoming: usize) -> bool {
        while self.total_bytes + incoming > self.max_bytes {
            let chunk_lru = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&h, e)| (e.last_used, h));
            let session_lru = self
                .sessions
                .iter()
                .flat_map(|(k, entries)| {
                    entries
                        .iter()
                        .enumerate()
                        .map(move |(i, e)| (e.last_used, k.clone(), i))
                })
                .min_by_key(|(t, _, _)| *t);
            match (chunk_lru, session_lru) {
                (Some((ct, hash)), Some((st, _, _))) if ct <= st => self.remove(hash),
                (_, Some((_, sid, idx))) => self.remove_session_entry(&sid, idx),
                (Some((_, hash)), None) => self.remove(hash),
                (None, None) => return false,
            }
        }
        true
    }
}

#[cfg(feature = "gguf")]
pub(super) fn gguf_ssm_state_cache_config(config: GgufServingConfig) -> Option<SsmStateCache> {
    if !config.uses_state_space_memory || !gguf_env_is_truthy("KAPSL_GGUF_SSM_STATE_CACHE") {
        return None;
    }
    let mb = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(default)
            .saturating_mul(1024 * 1024)
    };
    let max_bytes = mb("KAPSL_GGUF_SSM_STATE_CACHE_MB", 512);
    let max_entry_bytes = mb("KAPSL_GGUF_SSM_STATE_MAX_ENTRY_MB", 128);
    log::info!(
        "[gguf] SSM state cache enabled: stride={} tokens, cap={} MiB, max-entry={} MiB",
        config.prefill_chunk_size,
        max_bytes / (1024 * 1024),
        max_entry_bytes / (1024 * 1024),
    );
    Some(SsmStateCache::new(
        config.prefill_chunk_size,
        max_bytes,
        max_entry_bytes,
    ))
}

/// Serialize `seq_id`'s per-sequence state to host RAM, or `None` when it is
/// empty or exceeds `max_entry_bytes`.
#[cfg(feature = "gguf")]
fn read_seq_state(
    ctx: &llama_cpp_2::context::LlamaContext,
    seq_id: i32,
    max_entry_bytes: usize,
) -> Option<Vec<u8>> {
    let size = ctx.state_seq_get_size_ext(seq_id, llama_cpp_2::LlamaStateSeqFlags::empty());
    if size == 0 || size > max_entry_bytes {
        return None;
    }
    let mut data: Vec<u8> = Vec::with_capacity(size);
    let copied = unsafe {
        let n = ctx.state_seq_get_data_ext(
            data.as_mut_ptr(),
            seq_id,
            llama_cpp_2::LlamaStateSeqFlags::empty(),
        );
        data.set_len(n.min(size));
        n
    };
    if copied == 0 || copied > size {
        return None;
    }
    Some(data)
}

/// Snapshot `seq_id`'s recurrent state if the prefill just paused exactly on a
/// chunk boundary that is not cached yet. Called after a successful decode, so
/// the live state has absorbed exactly `tokens[..n_decoded]`.
#[cfg(feature = "gguf")]
pub(super) fn maybe_snapshot_ssm_state(
    ctx: &llama_cpp_2::context::LlamaContext,
    cache: &mut SsmStateCache,
    tokens: &[LlamaToken],
    n_decoded: usize,
    seq_id: i32,
) {
    if n_decoded == 0 || !n_decoded.is_multiple_of(cache.chunk) || n_decoded > tokens.len() {
        return;
    }
    let hashes = cache.prefix_hashes(&tokens[..n_decoded]);
    let Some(&hash) = hashes.last() else {
        return;
    };
    if cache.contains(hash) {
        return;
    }
    let Some(data) = read_seq_state(ctx, seq_id, cache.max_entry_bytes) else {
        return;
    };
    log::debug!(
        "[gguf] SSM state checkpoint: seq={seq_id} pos={n_decoded} bytes={} (cache {} MiB)",
        data.len(),
        (cache.total_bytes + data.len()) / (1024 * 1024)
    );
    cache.insert(hash, n_decoded, data);
}

/// Snapshot a retiring sequence's state as its session's resume point. The
/// state covers exactly `absorbed` (prompt + decoded generation), so the next
/// turn of the same session — whose prompt begins with that history — resumes
/// past it instead of re-prefilling the whole conversation.
#[cfg(feature = "gguf")]
pub(super) fn snapshot_ssm_session_state(
    ctx: &llama_cpp_2::context::LlamaContext,
    cache: &mut SsmStateCache,
    session_id: &str,
    absorbed: &[LlamaToken],
    seq_id: i32,
) {
    if absorbed.is_empty() || cache.session_is_current(session_id, absorbed) {
        return;
    }
    let Some(data) = read_seq_state(ctx, seq_id, cache.max_entry_bytes) else {
        return;
    };
    log::debug!(
        "[gguf] SSM session state saved: session={session_id} seq={seq_id} pos={} bytes={}",
        absorbed.len(),
        data.len(),
    );
    cache.insert_session(session_id, absorbed.to_vec(), data);
}

/// Restore the best cached state for `tokens` into `seq_id`: the session's
/// resume snapshot when its history is a strict prefix of the prompt (skips
/// prompt + previous generation), else the longest chunk-boundary checkpoint.
/// Returns the number of prompt tokens the restored state already covers
/// (0 = no hit, start prefill from scratch).
#[cfg(feature = "gguf")]
pub(super) fn restore_ssm_state(
    ctx: &mut llama_cpp_2::context::LlamaContext,
    cache: &mut SsmStateCache,
    session_id: Option<&str>,
    tokens: &[LlamaToken],
    seq_id: i32,
) -> usize {
    if let Some(sid) = session_id {
        if let Some((entry_idx, n_tokens)) = cache.session_match(sid, tokens) {
            let ok = cache
                .session_data(sid, entry_idx)
                .is_some_and(|data| unsafe {
                    ctx.state_seq_set_data_ext(
                        data,
                        seq_id,
                        llama_cpp_2::LlamaStateSeqFlags::empty(),
                    )
                });
            if ok {
                log::debug!(
                    "[gguf] SSM session state restored: session={sid} seq={seq_id} pos={n_tokens}"
                );
                return n_tokens;
            }
            log::warn!(
                "[gguf] SSM session restore failed: session={sid} seq={seq_id}; dropping entry"
            );
            cache.remove_session_entry(sid, entry_idx);
            let _ = ctx.clear_kv_cache_seq(u32::try_from(seq_id).ok(), None, None);
        }
    }

    if tokens.len() <= cache.chunk {
        return 0;
    }
    let hashes = cache.prefix_hashes(tokens);
    let Some((hash, n_tokens)) = cache.lookup_longest(&hashes, tokens.len()) else {
        return 0;
    };
    let ok = cache.data(hash).is_some_and(|data| unsafe {
        ctx.state_seq_set_data_ext(data, seq_id, llama_cpp_2::LlamaStateSeqFlags::empty())
    });
    if !ok {
        // A failed restore may leave the sequence's memory partially written;
        // clear it and fall back to a full prefill. Drop the entry — it is
        // no longer trusted.
        log::warn!(
            "[gguf] SSM state restore failed for seq={seq_id} pos={n_tokens}; dropping entry"
        );
        cache.remove(hash);
        let _ = ctx.clear_kv_cache_seq(u32::try_from(seq_id).ok(), None, None);
        return 0;
    }
    log::debug!(
        "[gguf] SSM state restored: seq={seq_id} pos={n_tokens} (prefill skips {n_tokens} tokens)"
    );
    n_tokens
}
