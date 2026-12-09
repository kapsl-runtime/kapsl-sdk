//! `PoolPolicy`: quotas and admission of an allocation for an owner.

use crate::gpu_arena::{ArenaError, OwnerQuota, PoolOwner, PoolWorkload};
use std::collections::{HashMap, HashSet};

/// Reservation policy for a device pool.
///
/// Guarantees are protected only for admitted owners. This permits elastic
/// borrowing before a workload is admitted while ensuring that, after
/// admission, other owners cannot consume the bytes needed to reach its
/// guarantee.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub struct PoolPolicy {
    capacity_bytes: usize,
    pub(super) quotas: HashMap<PoolWorkload, OwnerQuota>,
    pub(super) usage: HashMap<PoolOwner, usize>,
    pub(super) admitted: HashSet<PoolWorkload>,
    /// Representative owner used to surface an admitted workload before its
    /// first physical allocation. Once allocations exist, snapshots also emit
    /// their exact allocation-class owners.
    pub(super) admission_owners: HashMap<PoolWorkload, PoolOwner>,
}

#[cfg(feature = "cuda")]
impl PoolPolicy {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            quotas: HashMap::new(),
            usage: HashMap::new(),
            admitted: HashSet::new(),
            admission_owners: HashMap::new(),
        }
    }

    pub fn set_quota(
        &mut self,
        owner: PoolOwner,
        guaranteed_bytes: usize,
        max_bytes: usize,
    ) -> Result<(), ArenaError> {
        if guaranteed_bytes > max_bytes || max_bytes > self.capacity_bytes {
            return Err(ArenaError::InvalidAllocationRequest);
        }
        let workload = owner.workload();
        let usage = self.workload_usage_bytes(workload);
        if usage > max_bytes {
            return Err(ArenaError::QuotaExceeded {
                owner,
                requested: 0,
                available: max_bytes,
            });
        }
        self.quotas.insert(
            workload,
            OwnerQuota {
                guaranteed_bytes,
                max_bytes,
            },
        );
        Ok(())
    }

    pub(super) fn set_admitted(&mut self, owner: PoolOwner, admitted: bool) {
        let workload = owner.workload();
        if admitted {
            self.admitted.insert(workload);
            self.admission_owners.insert(workload, owner);
        } else if self.workload_usage_bytes(workload) == 0 {
            self.admitted.remove(&workload);
            self.admission_owners.remove(&workload);
        }
    }

    pub fn quota(&self, owner: PoolOwner) -> OwnerQuota {
        self.quota_for_workload(owner.workload())
    }

    /// Whether this owner's workload is admitted, across allocation classes.
    /// Quotas and outstanding borrowed allocations do not imply admission.
    pub fn is_admitted(&self, owner: PoolOwner) -> bool {
        self.admitted.contains(&owner.workload())
    }

    fn quota_for_workload(&self, workload: PoolWorkload) -> OwnerQuota {
        self.quotas.get(&workload).copied().unwrap_or(OwnerQuota {
            guaranteed_bytes: 0,
            max_bytes: self.capacity_bytes,
        })
    }

    pub fn usage_bytes(&self, owner: PoolOwner) -> usize {
        self.usage.get(&owner).copied().unwrap_or(0)
    }

    pub fn workload_usage_bytes(&self, workload: PoolWorkload) -> usize {
        self.usage
            .iter()
            .filter(|(owner, _)| owner.workload() == workload)
            .map(|(_, bytes)| *bytes)
            .fold(0usize, usize::saturating_add)
    }

    fn unmet_other_reservations(&self, owner: PoolOwner) -> usize {
        let workload = owner.workload();
        self.admitted
            .iter()
            .filter(|&&other| other != workload)
            .map(|&other| {
                self.quota_for_workload(other)
                    .guaranteed_bytes
                    .saturating_sub(self.workload_usage_bytes(other))
            })
            .fold(0usize, usize::saturating_add)
    }

    pub(super) fn unmet_reservations(&self) -> usize {
        self.admitted
            .iter()
            .map(|&workload| {
                self.quota_for_workload(workload)
                    .guaranteed_bytes
                    .saturating_sub(self.workload_usage_bytes(workload))
            })
            .fold(0usize, usize::saturating_add)
    }

    pub(super) fn available_for(&self, owner: PoolOwner, free_bytes: usize) -> usize {
        let owner_remaining = self
            .quota(owner)
            .max_bytes
            .saturating_sub(self.workload_usage_bytes(owner.workload()));
        let reservation_safe = free_bytes.saturating_sub(self.unmet_other_reservations(owner));
        owner_remaining.min(reservation_safe)
    }

    pub(super) fn account_alloc(&mut self, owner: PoolOwner, bytes: usize) {
        *self.usage.entry(owner).or_default() += bytes;
    }

    pub(super) fn account_free(&mut self, owner: PoolOwner, bytes: usize) {
        let usage = self.usage.entry(owner).or_default();
        *usage = usage.saturating_sub(bytes);
    }
}
