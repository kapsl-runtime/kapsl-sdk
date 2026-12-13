use crate::gpu_arena::{
    build_device_pool_snapshot, scoped_pool_owner_or, AlignedRangeAllocator, ArenaError,
    GpuAllocation, GpuBlockPool, GpuDevicePool, GpuKvPoolView, PoolAllocationClass, PoolBackend,
    PoolOwner, PoolOwnerScope, PoolOwnerSnapshot, PoolPolicy,
};
use std::collections::BTreeMap;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use half::f16;

#[test]
fn aligned_ranges_support_arbitrary_alignment_and_coalesce() {
    let owner = PoolOwner::of("onnx", 1, 0, PoolAllocationClass::TransientWorkspace);
    let mut allocator = AlignedRangeAllocator::new(1024);
    let first = allocator.alloc(1, owner, 100, 256).unwrap();
    let second = allocator.alloc(1, owner, 100, 300).unwrap();
    assert_eq!(first.offset(), 0);
    assert_eq!(second.offset(), 300);
    assert_eq!(allocator.free_bytes(), 824);
    assert_eq!(allocator.max_allocatable_units(100, 256), 2);

    allocator.free(&first).unwrap();
    allocator.free(&second).unwrap();
    assert_eq!(allocator.free_bytes(), 1024);
    assert_eq!(allocator.max_allocatable_units(100, 256), 4);
    assert_eq!(allocator.free, BTreeMap::from([(0, 1024)]));
}

#[test]
fn range_free_verifies_owner_and_live_extent() {
    let owner = PoolOwner::of("gguf", 7, 0, PoolAllocationClass::KvCache);
    let mut allocator = AlignedRangeAllocator::new(1024);
    let allocation = allocator.alloc(1, owner, 128, 64).unwrap();
    let wrong_owner = GpuAllocation {
        owner: PoolOwner::of("onnx", 7, 0, PoolAllocationClass::KvCache),
        ..allocation.clone()
    };
    assert!(matches!(
        allocator.free(&wrong_owner),
        Err(ArenaError::InvalidFree { .. })
    ));
    allocator.free(&allocation).unwrap();
    assert!(matches!(
        allocator.free(&allocation),
        Err(ArenaError::InvalidFree { .. })
    ));
}

#[test]
fn quota_policy_protects_other_admitted_owner() {
    let gguf = PoolOwner::of("gguf", 1, 0, PoolAllocationClass::KvCache);
    let onnx = PoolOwner::of("onnx", 2, 0, PoolAllocationClass::TransientWorkspace);
    let mut policy = PoolPolicy::new(120);
    policy.set_quota(gguf, 60, 90).unwrap();
    policy.set_quota(onnx, 30, 60).unwrap();
    policy.set_admitted(gguf, true);
    policy.set_admitted(onnx, true);

    assert_eq!(policy.available_for(gguf, 120), 90);
    policy.account_alloc(gguf, 80);
    // Ten elastic bytes remain available; ONNX's unmet 30-byte guarantee
    // remains protected.
    assert_eq!(policy.available_for(gguf, 40), 10);
    assert_eq!(policy.available_for(onnx, 40), 40);
}

#[test]
fn quota_policy_allows_borrowing_from_unadmitted_owner() {
    let gguf = PoolOwner::of("gguf", 1, 0, PoolAllocationClass::KvCache);
    let onnx = PoolOwner::of("onnx", 2, 0, PoolAllocationClass::TransientWorkspace);
    let mut policy = PoolPolicy::new(120);
    policy.set_quota(gguf, 60, 120).unwrap();
    policy.set_quota(onnx, 30, 60).unwrap();
    policy.set_admitted(gguf, true);

    assert_eq!(policy.available_for(gguf, 120), 120);
    policy.set_admitted(onnx, true);
    assert_eq!(policy.available_for(gguf, 120), 90);
}

#[test]
fn quota_policy_aggregates_all_classes_for_one_replica() {
    let weights = PoolOwner::of("native", 4, 2, PoolAllocationClass::PersistentWeights);
    let kv = PoolOwner::of("native", 4, 2, PoolAllocationClass::KvCache);
    let workspace = PoolOwner::of("native", 4, 2, PoolAllocationClass::TransientWorkspace);
    let other = PoolOwner::of("onnx", 9, 0, PoolAllocationClass::PersistentWeights);
    let mut policy = PoolPolicy::new(200);
    policy.set_quota(weights, 80, 140).unwrap();
    policy.set_quota(other, 40, 100).unwrap();
    policy.set_admitted(weights, true);
    policy.set_admitted(other, true);

    policy.account_alloc(weights, 70);
    policy.account_alloc(kv, 50);
    assert_eq!(policy.usage_bytes(weights), 70);
    assert_eq!(policy.usage_bytes(kv), 50);
    assert_eq!(policy.workload_usage_bytes(weights.workload()), 120);
    // Only 20 bytes remain beneath the replica's aggregate hard maximum.
    assert_eq!(policy.available_for(workspace, 80), 20);
    assert_eq!(policy.quota(kv), policy.quota(weights));
}

#[test]
fn pool_owner_scope_restores_nested_attribution() {
    let fallback = PoolOwner::unattributed(
        PoolBackend::named("onnx"),
        PoolAllocationClass::ExternallyOwned,
    );
    let outer = PoolOwner::of("onnx", 1, 2, PoolAllocationClass::PersistentWeights);
    let inner = PoolOwner::of("onnx", 1, 2, PoolAllocationClass::KvCache);

    assert_eq!(scoped_pool_owner_or(fallback), fallback);
    let outer_scope = PoolOwnerScope::enter(outer);
    assert_eq!(scoped_pool_owner_or(fallback), outer);
    {
        let _inner_scope = PoolOwnerScope::enter(inner);
        assert_eq!(scoped_pool_owner_or(fallback), inner);
    }
    assert_eq!(scoped_pool_owner_or(fallback), outer);
    drop(outer_scope);
    assert_eq!(scoped_pool_owner_or(fallback), fallback);
}

#[test]
fn device_pool_snapshot_reports_fragmentation_and_owner_state() {
    let onnx = PoolOwner::of("onnx", 2, 0, PoolAllocationClass::TransientWorkspace);
    let gguf = PoolOwner::of("gguf", 7, 0, PoolAllocationClass::KvCache);
    let mut allocator = AlignedRangeAllocator::new(1_000);
    let first = allocator.alloc(1, onnx, 200, 1).unwrap();
    let middle = allocator.alloc(1, gguf, 200, 1).unwrap();
    let third = allocator.alloc(1, onnx, 200, 1).unwrap();

    let mut policy = PoolPolicy::new(1_000);
    policy.set_quota(onnx, 300, 700).unwrap();
    policy.set_quota(gguf, 200, 600).unwrap();
    policy.set_admitted(onnx, true);
    policy.set_admitted(gguf, true);
    policy.account_alloc(onnx, first.bytes() + third.bytes());
    policy.account_alloc(gguf, middle.bytes());

    allocator.free(&middle).unwrap();
    policy.account_free(gguf, middle.bytes());

    let snapshot = build_device_pool_snapshot(&policy, &allocator);
    assert_eq!(snapshot.capacity_bytes, 1_000);
    assert_eq!(snapshot.allocated_bytes, 400);
    assert_eq!(snapshot.live_allocation_count, 2);
    assert_eq!(snapshot.free_bytes, 600);
    assert_eq!(snapshot.free_range_count, 2);
    assert_eq!(snapshot.largest_free_range_bytes, 400);
    assert!((snapshot.fragmentation_ratio - (1.0 / 3.0)).abs() < f64::EPSILON);
    // Owners are listed by the name of their backend.
    assert_eq!(
        snapshot.owners,
        vec![
            PoolOwnerSnapshot {
                owner: gguf,
                usage_bytes: 0,
                guaranteed_bytes: 200,
                max_bytes: 600,
                admitted: true,
                allocatable_bytes: 400,
            },
            PoolOwnerSnapshot {
                owner: onnx,
                usage_bytes: 400,
                guaranteed_bytes: 300,
                max_bytes: 700,
                admitted: true,
                allocatable_bytes: 300,
            },
        ]
    );
}

#[test]
fn device_pool_snapshot_defines_full_pool_fragmentation_as_zero() {
    let owner = PoolOwner::of("native", 11, 0, PoolAllocationClass::KvCache);
    let mut allocator = AlignedRangeAllocator::new(64);
    let allocation = allocator.alloc(1, owner, 64, 1).unwrap();
    let mut policy = PoolPolicy::new(64);
    policy.account_alloc(owner, allocation.bytes());

    let snapshot = build_device_pool_snapshot(&policy, &allocator);
    assert_eq!(snapshot.allocated_bytes, 64);
    assert_eq!(snapshot.live_allocation_count, 1);
    assert_eq!(snapshot.free_bytes, 0);
    assert_eq!(snapshot.free_range_count, 0);
    assert_eq!(snapshot.largest_free_range_bytes, 0);
    assert_eq!(snapshot.fragmentation_ratio, 0.0);
    assert_eq!(snapshot.owners.len(), 1);
    assert_eq!(snapshot.owners[0].owner, owner);
    assert_eq!(snapshot.owners[0].allocatable_bytes, 0);
}

#[test]
fn device_pool_snapshot_omits_inactive_quota_only_owner() {
    let owner = PoolOwner::of("gguf", 23, 0, PoolAllocationClass::KvCache);
    let allocator = AlignedRangeAllocator::new(256);
    let mut policy = PoolPolicy::new(256);
    policy.set_quota(owner, 64, 128).unwrap();
    policy.set_admitted(owner, true);
    assert_eq!(
        build_device_pool_snapshot(&policy, &allocator).owners[0].owner,
        owner
    );

    policy.set_admitted(owner, false);
    assert!(build_device_pool_snapshot(&policy, &allocator)
        .owners
        .is_empty());
}

// A tiny pool: 8 blocks, 4 tokens/block, 2 KV heads, 8-dim.
// Requires CUDA device 0.
fn small_pool() -> Arc<GpuBlockPool> {
    let device = CudaContext::new(0)
        .expect("CUDA device 0 required for these tests")
        .default_stream();
    Arc::new(GpuBlockPool::new(device, 8, 4, 2, 8).unwrap())
}

#[test]
fn new_pool_all_blocks_free() {
    let pool = small_pool();
    assert_eq!(pool.total_blocks(), 8);
    assert_eq!(pool.free_count(), 8);
    assert_eq!(pool.used_count(), 0);
}

#[test]
fn alloc_reduces_free_count() {
    let pool = small_pool();
    let b = pool.alloc_block().unwrap();
    assert_eq!(pool.free_count(), 7);
    assert_eq!(pool.used_count(), 1);
    pool.free_block(b);
}

#[test]
fn free_increments_free_count() {
    let pool = small_pool();
    let b = pool.alloc_block().unwrap();
    assert_eq!(pool.free_count(), 7);
    pool.free_block(b);
    assert_eq!(pool.free_count(), 8);
}

#[test]
fn stale_block_helpers_are_rejected() {
    let pool = small_pool();
    let block = pool.alloc_block().unwrap();
    pool.free_block(block);
    assert!(matches!(
        pool.block_device_ptr(block),
        Err(ArenaError::InvalidFree { .. })
    ));
    assert!(matches!(
        pool.download_block(block),
        Err(ArenaError::InvalidFree { .. })
    ));
    let half_block = pool.num_kv_heads() * pool.block_size() * pool.head_dim();
    let zeros = vec![f16::ZERO; half_block];
    assert!(matches!(
        pool.upload_block(block, &zeros, &zeros),
        Err(ArenaError::InvalidFree { .. })
    ));
}

#[test]
fn alloc_exhausted_returns_error() {
    let pool = small_pool();
    let blocks: Vec<u32> = (0..8).map(|_| pool.alloc_block().unwrap()).collect();
    assert_eq!(pool.free_count(), 0);
    let err = pool.alloc_block().unwrap_err();
    assert!(matches!(err, ArenaError::NoFreeBlocks));
    for b in blocks {
        pool.free_block(b);
    }
}

#[test]
fn contiguous_alloc_and_free() {
    let pool = small_pool();
    let first = pool.alloc_blocks_contiguous(3).unwrap();
    assert_eq!(pool.free_count(), 5);
    // The run is contiguous, so block pointers advance by bytes_per_block.
    let bpb = pool.bytes_per_block();
    let base = pool.block_device_ptr(first).unwrap() as usize;
    assert_eq!(
        pool.block_device_ptr(first + 1).unwrap() as usize,
        base + bpb
    );
    assert_eq!(
        pool.block_device_ptr(first + 2).unwrap() as usize,
        base + 2 * bpb
    );
    pool.free_blocks_contiguous(first, 3);
    assert_eq!(pool.free_count(), 8);
}

#[test]
fn contiguous_alloc_fragmented_fails() {
    let pool = small_pool();
    // Hold every other block so no 2-run exists.
    let all: Vec<u32> = (0..8).map(|_| pool.alloc_block().unwrap()).collect();
    for b in all.iter().filter(|b| *b % 2 == 0) {
        pool.free_block(*b);
    }
    let err = pool.alloc_blocks_contiguous(2).unwrap_err();
    assert!(matches!(
        err,
        ArenaError::NoContiguousRun { requested: 2, .. }
    ));
    for b in all.iter().filter(|b| *b % 2 == 1) {
        pool.free_block(*b);
    }
}

#[test]
fn upload_download_roundtrip() {
    let pool = small_pool();
    let half_block = pool.num_kv_heads() * pool.block_size() * pool.head_dim(); // 2*4*8 = 64
    let key: Vec<f16> = (0..half_block).map(|i| f16::from_f32(i as f32)).collect();
    let val: Vec<f16> = (0..half_block)
        .map(|i| f16::from_f32(i as f32 + 100.0))
        .collect();

    let b = pool.alloc_block().unwrap();
    pool.upload_block(b, &key, &val).unwrap();

    let downloaded = pool.download_block(b).unwrap();
    assert_eq!(&downloaded[..half_block], key.as_slice());
    assert_eq!(&downloaded[half_block..], val.as_slice());
    pool.free_block(b);
}

#[test]
fn uploaded_zeros_overwritten() {
    let pool = small_pool();
    let half_block = pool.num_kv_heads() * pool.block_size() * pool.head_dim();
    let zeros = vec![f16::ZERO; half_block];
    let ones = vec![f16::ONE; half_block];

    let b = pool.alloc_block().unwrap();
    // First write: all ones
    pool.upload_block(b, &ones, &ones).unwrap();
    // Overwrite with zeros
    pool.upload_block(b, &zeros, &zeros).unwrap();
    let downloaded = pool.download_block(b).unwrap();
    assert!(downloaded.iter().all(|&x| x == f16::ZERO));
    pool.free_block(b);
}

#[test]
fn recycled_block_is_zeroed_before_new_owner_can_read_it() {
    let device = CudaContext::new(0)
        .expect("CUDA device 0 required for these tests")
        .default_stream();
    let block_bytes = 2 * 2 * 4 * 8 * std::mem::size_of::<f16>();
    let device_pool = Arc::new(GpuDevicePool::new(device, block_bytes).unwrap());
    let first_owner = PoolOwner::of("native", 1, 0, PoolAllocationClass::KvCache);
    let second_owner = PoolOwner::of("native", 2, 0, PoolAllocationClass::KvCache);
    let first =
        GpuKvPoolView::from_device_pool(Arc::clone(&device_pool), first_owner, 1, 4, 2, 8).unwrap();
    let second = GpuKvPoolView::from_device_pool(device_pool, second_owner, 1, 4, 2, 8).unwrap();
    let half_block = first.num_kv_heads() * first.block_size() * first.head_dim();
    let secrets = vec![f16::ONE; half_block];

    let old_block = first.alloc_block().unwrap();
    first.upload_block(old_block, &secrets, &secrets).unwrap();
    first.free_block(old_block);

    let recycled_block = second.alloc_block().unwrap();
    assert_eq!(recycled_block, old_block);
    assert!(second
        .download_block(recycled_block)
        .unwrap()
        .iter()
        .all(|&value| value == f16::ZERO));
    second.free_block(recycled_block);
}

#[test]
fn is_compatible_correct_geometry() {
    let pool = small_pool(); // 2h × 8d
    assert!(pool.is_compatible(2, 8));
    assert!(!pool.is_compatible(2, 16));
    assert!(!pool.is_compatible(4, 8));
}

#[test]
fn copy_block_to_pool_preserves_data() {
    let pool_a = small_pool();
    let pool_b = small_pool();
    let half_block = pool_a.num_kv_heads() * pool_a.block_size() * pool_a.head_dim();
    let key: Vec<f16> = (0..half_block).map(|i| f16::from_f32(i as f32)).collect();
    let val: Vec<f16> = (0..half_block)
        .map(|i| f16::from_f32(-(i as f32)))
        .collect();

    let src = pool_a.alloc_block().unwrap();
    let dst = pool_b.alloc_block().unwrap();
    pool_a.upload_block(src, &key, &val).unwrap();
    pool_a.copy_block_to_pool(src, &pool_b, dst).unwrap();

    let result = pool_b.download_block(dst).unwrap();
    assert_eq!(&result[..half_block], key.as_slice());
    assert_eq!(&result[half_block..], val.as_slice());
    pool_a.free_block(src);
    pool_b.free_block(dst);
}

#[test]
fn capacity_bytes_matches_geometry() {
    let pool = small_pool(); // 8 blocks, 4 tokens, 2 heads, 8 dim
                             // elems_per_block = 2 * 2 * 4 * 8 = 128; bytes = 128 * 2 = 256; total = 8 * 256
    assert_eq!(pool.elems_per_block(), 128);
    assert_eq!(pool.bytes_per_block(), 256);
    assert_eq!(pool.capacity_bytes(), 8 * 256);
}
