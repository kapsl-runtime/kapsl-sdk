//! Provisional KV grants: memory the host sets aside for a participant's KV
//! backing before the participant registers.

use super::*;

/// First version in which a participant may ask for a provisional grant.
pub const KV_PROVISIONAL_GRANT_ABI_VERSION: KvAbiVersion = KvAbiVersion::new(1, 7);

/// Shortest and longest time a provisional grant may wait for its
/// registration, in milliseconds.
pub const KV_PROVISIONAL_GRANT_TTL_MS: std::ops::RangeInclusive<u64> = 1_000..=3_600_000;

/// One exact sizing of a KV backing, in whole blocks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvProvisionalCandidate {
    pub block_count: u64,
    pub bytes_per_block: u64,
    /// Requests the backend serves at once with this many blocks.
    pub effective_target_concurrency: u64,
}

/// What a backend asks the host to set aside for its KV backing before it
/// starts the process that registers as a participant.
///
/// `candidates` run from the preferred sizing to the hard minimum: one block
/// size, strictly fewer blocks each time. The host charges the first one that
/// fits and answers with its index, so the backend can start with exactly
/// that sizing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvProvisionalGrantRequest {
    /// The participant registers as this id, or as this id followed by `:`
    /// and a suffix of its own. It cannot contain `:`.
    pub participant_base: String,
    /// Backend name the participant registers with.
    pub backend: String,
    pub model_fingerprint: String,
    /// `sha256:` and 64 lowercase hex digits over the geometry the backend
    /// will register. The grant carries it back.
    pub geometry_digest: String,
    pub adapter_profile: KvAdapterProfile,
    pub capacity_pool_id: String,
    pub group_ids: BTreeSet<String>,
    pub memory_domains: BTreeSet<KvMemoryDomain>,
    pub candidates: Vec<KvProvisionalCandidate>,
    /// Largest block count of a pool that resizes live. The chosen candidate
    /// is still what the host charges at first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum_block_count: Option<u64>,
    /// Stripes of a striped elastic pool; omitted for one contiguous range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stripe_count: Option<u32>,
    /// How long the host holds the grant for the registration.
    pub ttl_ms: u64,
}

impl KvProvisionalGrantRequest {
    pub fn validate(&self) -> Result<(), KvContractError> {
        let invalid = |message: &str| Err(KvContractError::invalid_request(message));
        if self.participant_base.trim().is_empty() || self.participant_base.contains(':') {
            return invalid("provisional grant participant_base must be non-empty without ':'");
        }
        if self.backend.trim().is_empty()
            || self.model_fingerprint.trim().is_empty()
            || self.capacity_pool_id.trim().is_empty()
            || self.group_ids.is_empty()
            || self.group_ids.iter().any(|group| group.trim().is_empty())
            || self.memory_domains.is_empty()
        {
            return invalid(
                "provisional grant requires backend, model, pool, group, and memory-domain identity",
            );
        }
        self.adapter_profile.validate()?;
        if !is_canonical_sha256_digest(&self.geometry_digest) {
            return invalid("provisional grant requires a canonical sha256 geometry digest");
        }
        if !KV_PROVISIONAL_GRANT_TTL_MS.contains(&self.ttl_ms) {
            return invalid("provisional grant ttl_ms must be between 1000 and 3600000");
        }
        let Some(preferred) = self.candidates.first() else {
            return invalid("provisional grant requires at least one sizing candidate");
        };
        let mut previous: Option<&KvProvisionalCandidate> = None;
        for candidate in &self.candidates {
            if candidate.block_count == 0
                || candidate.bytes_per_block == 0
                || candidate.effective_target_concurrency == 0
                || candidate.bytes_per_block != preferred.bytes_per_block
                || candidate
                    .block_count
                    .checked_mul(candidate.bytes_per_block)
                    .is_none()
                || previous.is_some_and(|previous| {
                    candidate.block_count >= previous.block_count
                        || candidate.effective_target_concurrency
                            > previous.effective_target_concurrency
                })
            {
                return invalid(
                    "provisional grant candidates must be positive, overflow-safe, share one block size, and strictly decrease in block count",
                );
            }
            previous = Some(candidate);
        }
        if self.maximum_block_count.is_some_and(|maximum| {
            maximum < preferred.block_count
                || maximum.checked_mul(preferred.bytes_per_block).is_none()
        }) {
            return invalid(
                "provisional grant maximum_block_count must be overflow-safe and no smaller than the preferred candidate",
            );
        }
        if let Some(stripes) = self.stripe_count {
            if !(2..=KV_MAX_POOL_STRIPES).contains(&stripes)
                || self.maximum_block_count.is_none()
                || preferred.bytes_per_block % u64::from(stripes) != 0
            {
                return invalid(
                    "a striped provisional grant needs a valid stripe count that divides the block size, and maximum_block_count",
                );
            }
        }
        Ok(())
    }
}

/// The host's answer to a [`KvProvisionalGrantRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvProvisionalGrant {
    /// What the participant presents as its registration's
    /// `provisioning_grant`.
    pub proof: KvProvisioningGrant,
    /// Index into the request's `candidates` of the sizing the host charged.
    pub selected_candidate_index: u32,
}

impl KvProvisionalGrant {
    pub fn validate(&self) -> Result<(), KvContractError> {
        self.proof.validate()
    }
}
