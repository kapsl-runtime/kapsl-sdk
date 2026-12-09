//! Typed device buffers: one drawn from the device pool, and the enum
//! that lets kernels take a pool buffer or a plain CUDA slice.

use crate::gpu_arena::{
    AlignedRangeAllocator, ArenaError, GpuAllocation, GpuDevicePool, PoolAllocationClass,
    PoolOwner, PoolPolicy,
};
use cudarc::driver::{
    sys, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, DeviceSlice, LaunchArgs,
    PushKernelArg, SyncOnDrop, ValidAsZeroBits,
};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

#[cfg(feature = "cuda")]
pub(super) fn allocate_initialized(
    pool_id: u64,
    policy: &mut PoolPolicy,
    allocator: &mut AlignedRangeAllocator,
    owner: PoolOwner,
    bytes: usize,
    alignment: usize,
    initialize: impl FnOnce(&GpuAllocation) -> Result<(), ArenaError>,
) -> Result<GpuAllocation, ArenaError> {
    if bytes == 0 || alignment == 0 {
        return Err(ArenaError::InvalidAllocationRequest);
    }
    let available = policy.available_for(owner, allocator.free_bytes());
    if bytes > available {
        return Err(ArenaError::QuotaExceeded {
            owner,
            requested: bytes,
            available,
        });
    }
    let allocation = allocator
        .alloc(pool_id, owner, bytes, alignment)
        .ok_or(ArenaError::Oom {
            requested: bytes,
            available: allocator.free_bytes(),
        })?;
    policy.account_alloc(owner, bytes);
    if owner.class() == PoolAllocationClass::KvCache {
        // Initialization may have submitted writes before reporting failure.
        // Keep the range and charge on failure so another owner cannot reuse
        // memory while those writes may still be pending. Pool destruction
        // releases the backing allocation.
        initialize(&allocation)?;
    }
    Ok(allocation)
}

/// A typed CUDA slice whose physical bytes belong to [`GpuDevicePool`].
///
/// `cudarc::CudaSlice` normally calls `cudaFree` when dropped. This wrapper
/// instead leaks that temporary typed handle and returns the exact extent to
/// the central pool. The device is synchronized before reuse so no in-flight
/// kernel can retain access to an extent after ownership changes.
#[cfg(feature = "cuda")]
pub struct GpuPoolBuffer<T> {
    pool: Arc<GpuDevicePool>,
    allocation: Option<GpuAllocation>,
    slice: Option<CudaSlice<T>>,
}

#[cfg(feature = "cuda")]
impl<T> std::fmt::Debug for GpuPoolBuffer<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuPoolBuffer")
            .field("allocation", &self.allocation)
            .field("len", &self.slice.as_ref().map(CudaSlice::len).unwrap_or(0))
            .finish()
    }
}

#[cfg(feature = "cuda")]
impl<T: DeviceRepr> GpuPoolBuffer<T> {
    /// Create an uninitialized typed view over a newly-owned pool extent.
    /// Callers should normally use [`zeros`](Self::zeros) or
    /// [`from_host`](Self::from_host).
    ///
    /// # Safety
    /// The caller must initialize every element before it is read.
    pub unsafe fn uninitialized(
        pool: Arc<GpuDevicePool>,
        owner: PoolOwner,
        len: usize,
    ) -> Result<Self, ArenaError> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(ArenaError::InvalidAllocationRequest)?;
        if bytes == 0 {
            return Err(ArenaError::InvalidAllocationRequest);
        }
        let alignment = 256usize.max(std::mem::align_of::<T>());
        // cudarc 0.19's `upgrade_device_ptr` creates stream events and panics
        // if the context reports an error; report a pending one here instead.
        pool.device().context().bind_to_thread()?;
        let allocation = pool.alloc(owner, bytes, alignment)?;
        let ptr = pool.allocation_ptr(&allocation) as usize as u64;
        // SAFETY: the allocation owns `bytes == len * size_of::<T>()` live
        // bytes for this wrapper's exclusive lifetime. Drop prevents the
        // temporary CudaSlice from calling cudaFree on the suballocation.
        let slice = unsafe { pool.device().upgrade_device_ptr::<T>(ptr, len) };
        Ok(Self {
            pool,
            allocation: Some(allocation),
            slice: Some(slice),
        })
    }

    pub fn from_host(
        pool: Arc<GpuDevicePool>,
        owner: PoolOwner,
        data: &[T],
    ) -> Result<Self, ArenaError> {
        // SAFETY: the synchronous host-to-device copy below initializes the
        // complete allocation before it is returned.
        let mut buffer = unsafe { Self::uninitialized(pool, owner, data.len())? };
        let device = buffer.pool.device();
        device.memcpy_htod(data, buffer.slice.as_mut().expect("pool buffer slice"))?;
        device.synchronize()?;
        Ok(buffer)
    }

    pub fn allocation(&self) -> &GpuAllocation {
        self.allocation
            .as_ref()
            .expect("live pool buffer allocation")
    }

    pub fn pool(&self) -> &Arc<GpuDevicePool> {
        &self.pool
    }
}

#[cfg(feature = "cuda")]
impl<T: ValidAsZeroBits + DeviceRepr> GpuPoolBuffer<T> {
    pub fn zeros(
        pool: Arc<GpuDevicePool>,
        owner: PoolOwner,
        len: usize,
    ) -> Result<Self, ArenaError> {
        // SAFETY: memset_zeros initializes every element, and T explicitly
        // declares the all-zero bit pattern valid.
        let mut buffer = unsafe { Self::uninitialized(pool, owner, len)? };
        buffer
            .pool
            .device()
            .memset_zeros(buffer.slice.as_mut().expect("pool buffer slice"))?;
        Ok(buffer)
    }
}

#[cfg(feature = "cuda")]
impl<T> Deref for GpuPoolBuffer<T> {
    type Target = CudaSlice<T>;

    fn deref(&self) -> &Self::Target {
        self.slice.as_ref().expect("live pool buffer slice")
    }
}

#[cfg(feature = "cuda")]
impl<T> DerefMut for GpuPoolBuffer<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.slice.as_mut().expect("live pool buffer slice")
    }
}

#[cfg(feature = "cuda")]
impl<T> Drop for GpuPoolBuffer<T> {
    fn drop(&mut self) {
        if let Some(slice) = self.slice.take() {
            let _ = slice.leak();
        }
        let Some(allocation) = self.allocation.take() else {
            return;
        };
        if let Err(error) = self.pool.device().synchronize() {
            // Keep the extent live rather than making potentially in-flight
            // memory available to another owner.
            log::error!("failed to synchronize pool buffer before release: {error}");
            return;
        }
        if let Err(error) = self.pool.free(allocation) {
            log::error!("failed to release typed pool buffer: {error}");
        }
    }
}

/// CUDA buffer that can use the central pool when one is materialized and
/// falls back to an ordinary `CudaSlice` when pool mode is off.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub enum GpuBuffer<T> {
    Device(CudaSlice<T>),
    Pool(GpuPoolBuffer<T>),
}

#[cfg(feature = "cuda")]
impl<T: DeviceRepr> GpuBuffer<T> {
    pub fn from_host(
        device: &Arc<CudaStream>,
        pool: Option<&Arc<GpuDevicePool>>,
        owner: PoolOwner,
        data: &[T],
    ) -> Result<Self, ArenaError> {
        if data.is_empty() || pool.is_none() {
            let slice = device.clone_htod(data)?;
            device.synchronize()?;
            return Ok(Self::Device(slice));
        }
        let pool = Arc::clone(pool.expect("pool checked above"));
        if !Arc::ptr_eq(pool.device(), device) {
            return Err(ArenaError::InvalidAllocationRequest);
        }
        Ok(Self::Pool(GpuPoolBuffer::from_host(pool, owner, data)?))
    }

    pub fn is_pool_backed(&self) -> bool {
        matches!(self, Self::Pool(_))
    }
}

#[cfg(feature = "cuda")]
impl<T: ValidAsZeroBits + DeviceRepr> GpuBuffer<T> {
    pub fn zeros(
        device: &Arc<CudaStream>,
        pool: Option<&Arc<GpuDevicePool>>,
        owner: PoolOwner,
        len: usize,
    ) -> Result<Self, ArenaError> {
        if len == 0 || pool.is_none() {
            return Ok(Self::Device(device.alloc_zeros(len)?));
        }
        let pool = Arc::clone(pool.expect("pool checked above"));
        if !Arc::ptr_eq(pool.device(), device) {
            return Err(ArenaError::InvalidAllocationRequest);
        }
        Ok(Self::Pool(GpuPoolBuffer::zeros(pool, owner, len)?))
    }
}

#[cfg(feature = "cuda")]
impl<T> Deref for GpuBuffer<T> {
    type Target = CudaSlice<T>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Device(slice) => slice,
            Self::Pool(slice) => slice,
        }
    }
}

#[cfg(feature = "cuda")]
impl<T> DerefMut for GpuBuffer<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Device(slice) => slice,
            Self::Pool(slice) => slice,
        }
    }
}

#[cfg(feature = "cuda")]
impl<T> DeviceSlice<T> for GpuBuffer<T> {
    fn len(&self) -> usize {
        self.deref().len()
    }

    fn stream(&self) -> &Arc<CudaStream> {
        self.deref().stream()
    }
}

#[cfg(feature = "cuda")]
impl<T> DevicePtr<T> for GpuBuffer<T> {
    fn device_ptr<'a>(&'a self, stream: &'a CudaStream) -> (sys::CUdeviceptr, SyncOnDrop<'a>) {
        self.deref().device_ptr(stream)
    }
}

#[cfg(feature = "cuda")]
impl<T> DevicePtrMut<T> for GpuBuffer<T> {
    fn device_ptr_mut<'a>(
        &'a mut self,
        stream: &'a CudaStream,
    ) -> (sys::CUdeviceptr, SyncOnDrop<'a>) {
        self.deref_mut().device_ptr_mut(stream)
    }
}

// cudarc 0.19 replaced `DeviceRepr::as_kernel_param` with `PushKernelArg`: a
// buffer is passed to a kernel exactly like the slice it wraps.
#[cfg(feature = "cuda")]
unsafe impl<'a, 'b: 'a, T: DeviceRepr> PushKernelArg<&'b GpuBuffer<T>> for LaunchArgs<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b GpuBuffer<T>) -> &mut Self {
        self.arg(arg.deref())
    }
}

#[cfg(feature = "cuda")]
unsafe impl<'a, 'b: 'a, T: DeviceRepr> PushKernelArg<&'b mut GpuBuffer<T>> for LaunchArgs<'a> {
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut GpuBuffer<T>) -> &mut Self {
        self.arg(arg.deref_mut())
    }
}
