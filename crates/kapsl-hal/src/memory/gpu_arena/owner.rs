//! Who a pool allocation belongs to: the backend, allocation class,
//! owner and workload, and the owner a thread allocates for inside a
//! scope.

use std::cell::Cell;

/// Backend family responsible for a device-pool allocation.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoolBackend {
    Onnx,
    Gguf,
    Native,
}

/// Backend-neutral purpose of a device-pool allocation.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoolAllocationClass {
    PersistentWeights,
    KvCache,
    TransientWorkspace,
    BlockTable,
    RequestTransient,
    ExternallyOwned,
}

/// Logical consumer of a range in [`GpuDevicePool`].
///
/// `None` model/replica IDs are reserved for allocations made by a provider on
/// a worker thread where no scoped owner propagated. They remain visibly
/// unattributed instead of being charged to an arbitrary model.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolOwner {
    backend: PoolBackend,
    model_id: Option<u32>,
    replica_id: Option<u32>,
    class: PoolAllocationClass,
}

/// Quota/admission identity shared by every allocation class belonging to one
/// model replica. Allocation accounting remains keyed by [`PoolOwner`], while
/// guarantees and hard limits apply to the aggregate workload.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolWorkload {
    backend: PoolBackend,
    model_id: Option<u32>,
    replica_id: Option<u32>,
}

#[cfg(feature = "cuda")]
impl PoolWorkload {
    pub const fn backend(self) -> PoolBackend {
        self.backend
    }

    pub const fn model_id(self) -> Option<u32> {
        self.model_id
    }

    pub const fn replica_id(self) -> Option<u32> {
        self.replica_id
    }
}

#[cfg(feature = "cuda")]
impl PoolOwner {
    pub const fn new(
        backend: PoolBackend,
        model_id: u32,
        replica_id: u32,
        class: PoolAllocationClass,
    ) -> Self {
        Self {
            backend,
            model_id: Some(model_id),
            replica_id: Some(replica_id),
            class,
        }
    }

    pub const fn unattributed(backend: PoolBackend, class: PoolAllocationClass) -> Self {
        Self {
            backend,
            model_id: None,
            replica_id: None,
            class,
        }
    }

    pub const fn onnx(model_id: u32, replica_id: u32, class: PoolAllocationClass) -> Self {
        Self::new(PoolBackend::Onnx, model_id, replica_id, class)
    }

    pub const fn gguf(model_id: u32, replica_id: u32, class: PoolAllocationClass) -> Self {
        Self::new(PoolBackend::Gguf, model_id, replica_id, class)
    }

    pub const fn native(model_id: u32, replica_id: u32, class: PoolAllocationClass) -> Self {
        Self::new(PoolBackend::Native, model_id, replica_id, class)
    }

    pub const fn backend(self) -> PoolBackend {
        self.backend
    }

    pub const fn model_id(self) -> Option<u32> {
        self.model_id
    }

    pub const fn replica_id(self) -> Option<u32> {
        self.replica_id
    }

    pub const fn class(self) -> PoolAllocationClass {
        self.class
    }

    pub const fn workload(self) -> PoolWorkload {
        PoolWorkload {
            backend: self.backend,
            model_id: self.model_id,
            replica_id: self.replica_id,
        }
    }

    pub const fn with_class(self, class: PoolAllocationClass) -> Self {
        Self { class, ..self }
    }
}

#[cfg(feature = "cuda")]
thread_local! {
    static SCOPED_POOL_OWNER: Cell<Option<PoolOwner>> = const { Cell::new(None) };
}

/// RAII attribution for allocator callbacks made synchronously on this thread.
#[cfg(feature = "cuda")]
pub struct PoolOwnerScope {
    previous: Option<PoolOwner>,
}

#[cfg(feature = "cuda")]
impl PoolOwnerScope {
    pub fn enter(owner: PoolOwner) -> Self {
        let previous = SCOPED_POOL_OWNER.with(|active| active.replace(Some(owner)));
        Self { previous }
    }
}

#[cfg(feature = "cuda")]
impl Drop for PoolOwnerScope {
    fn drop(&mut self) {
        SCOPED_POOL_OWNER.with(|active| active.set(self.previous));
    }
}

/// Return the owner propagated to the current provider call, or `fallback`
/// when an allocator callback runs on an unscoped provider worker thread.
#[cfg(feature = "cuda")]
pub fn scoped_pool_owner_or(fallback: PoolOwner) -> PoolOwner {
    SCOPED_POOL_OWNER
        .with(|active| active.get())
        .unwrap_or(fallback)
}
