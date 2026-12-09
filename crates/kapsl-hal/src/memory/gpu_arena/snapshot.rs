//! Owner quotas and the snapshot of a device pool, per owner and in
//! total.

use crate::gpu_arena::{
    AlignedRangeAllocator, GpuAllocation, PoolAllocationClass, PoolBackend, PoolOwner, PoolPolicy,
};
use std::collections::HashSet;

/// Per-owner protected reservation and hard maximum.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnerQuota {
    pub guaranteed_bytes: usize,
    pub max_bytes: usize,
}

/// Point-in-time usage and admission state for one known pool owner.
///
/// `allocatable_bytes` is the largest alignment-1 allocation the owner can
/// make immediately. It accounts for the owner's maximum, other admitted
/// owners' protected guarantees, and the largest currently-free range.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolOwnerSnapshot {
    pub owner: PoolOwner,
    pub usage_bytes: usize,
    pub guaranteed_bytes: usize,
    pub max_bytes: usize,
    pub admitted: bool,
    pub allocatable_bytes: usize,
}

/// Consistent point-in-time view of a [`GpuDevicePool`].
///
/// Fragmentation is the fraction of free bytes that are not in the largest
/// free range: `1 - largest_free_range_bytes / free_bytes`. It is defined as
/// zero when the pool has no free bytes.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, PartialEq)]
pub struct GpuDevicePoolSnapshot {
    pub capacity_bytes: usize,
    pub allocated_bytes: usize,
    pub live_allocation_count: usize,
    pub free_bytes: usize,
    pub free_range_count: usize,
    pub largest_free_range_bytes: usize,
    pub fragmentation_ratio: f64,
    pub owners: Vec<PoolOwnerSnapshot>,
}

#[cfg(feature = "cuda")]
fn pool_owner_sort_key(owner: PoolOwner) -> (u8, Option<u32>, Option<u32>, u8) {
    let backend = match owner.backend() {
        PoolBackend::Onnx => 0,
        PoolBackend::Gguf => 1,
        PoolBackend::Native => 2,
    };
    let class = match owner.class() {
        PoolAllocationClass::PersistentWeights => 0,
        PoolAllocationClass::KvCache => 1,
        PoolAllocationClass::TransientWorkspace => 2,
        PoolAllocationClass::BlockTable => 3,
        PoolAllocationClass::RequestTransient => 4,
        PoolAllocationClass::ExternallyOwned => 5,
    };
    (backend, owner.model_id(), owner.replica_id(), class)
}

#[cfg(feature = "cuda")]
pub(super) fn build_device_pool_snapshot(
    policy: &PoolPolicy,
    allocator: &AlignedRangeAllocator,
) -> GpuDevicePoolSnapshot {
    let free_bytes = allocator.free_bytes();
    let largest_free_range_bytes = allocator.largest_free_range_bytes();
    let fragmentation_ratio = if free_bytes == 0 {
        0.0
    } else {
        1.0 - largest_free_range_bytes as f64 / free_bytes as f64
    };

    // Quota entries may intentionally outlive a model unload. Only surface
    // owners that are currently admitted, using bytes, or holding a live
    // range so stale per-model metric series can be retired.
    let mut owners: HashSet<PoolOwner> = policy
        .admitted
        .iter()
        .filter_map(|workload| policy.admission_owners.get(workload).copied())
        .collect();
    owners.extend(
        policy
            .usage
            .iter()
            .filter_map(|(&owner, &usage)| (usage != 0).then_some(owner)),
    );
    owners.extend(allocator.live.values().map(GpuAllocation::owner));
    let mut owners: Vec<_> = owners.into_iter().collect();
    owners.sort_unstable_by_key(|owner| pool_owner_sort_key(*owner));
    let owners = owners
        .into_iter()
        .map(|owner| {
            let quota = policy.quota(owner);
            PoolOwnerSnapshot {
                owner,
                usage_bytes: policy.usage_bytes(owner),
                guaranteed_bytes: quota.guaranteed_bytes,
                max_bytes: quota.max_bytes,
                admitted: policy.admitted.contains(&owner.workload()),
                // With byte alignment, the largest range is the physical
                // upper bound for one allocation. Policy may lower it further.
                allocatable_bytes: policy
                    .available_for(owner, free_bytes)
                    .min(largest_free_range_bytes),
            }
        })
        .collect();

    GpuDevicePoolSnapshot {
        capacity_bytes: allocator.capacity,
        allocated_bytes: allocator.capacity.saturating_sub(free_bytes),
        live_allocation_count: allocator.live.len(),
        free_bytes,
        free_range_count: allocator.free.len(),
        largest_free_range_bytes,
        fragmentation_ratio,
        owners,
    }
}
