//! A stable CUDA virtual range mapped onto segments another process owns.
//!
//! The owner creates every physical segment in its own context and exports
//! it as a file descriptor ([`GpuVmmRegion::export_segment`]). This module
//! reserves the range in the importing process, maps the segments it is
//! handed and unmaps them again. It allocates nothing: budget grants, the
//! order of growth and retirement, and the acknowledgments the owner waits
//! for belong to the caller.
//!
//! [`GpuVmmRegion::export_segment`]: crate::gpu_vmm_region::GpuVmmRegion::export_segment

use crate::gpu_region::{driver_error, GpuRegionError};
use crate::gpu_vmm_region::GpuVmmRegion;
use cudarc::driver::{sys, CudaStream};
use std::os::fd::{AsRawFd, BorrowedFd, RawFd};
use std::sync::{Arc, Mutex};

/// One mapped segment, in bytes from the base of the range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuVmmImportedSegment {
    pub offset_bytes: usize,
    pub length_bytes: usize,
}

/// A reserved virtual range that maps a prefix of segments another process
/// owns. Keep this object until fenced release succeeds: while it maps a
/// segment, the owner cannot give that memory back to the device.
pub struct GpuVmmImport {
    inner: VmmImport<CudaImportDriver>,
}

impl GpuVmmImport {
    /// Reserve addresses only. Nothing is mapped until [`Self::map_segment`].
    /// `virtual_bytes` is the most the owner's range can grow to.
    pub fn reserve(device: Arc<CudaStream>, virtual_bytes: usize) -> Result<Self, GpuRegionError> {
        Ok(Self {
            inner: VmmImport::reserve(CudaImportDriver(device), virtual_bytes)?,
        })
    }

    pub fn granularity(&self) -> usize {
        self.inner.granularity
    }

    /// Address of byte 0. It stays the same until the range is released.
    pub fn base_ptr(&self) -> Result<*mut std::ffi::c_void, GpuRegionError> {
        self.inner
            .pointer()
            .map(|pointer| pointer as *mut std::ffi::c_void)
    }

    /// Bytes mapped from the base. A segment whose mapping could not be
    /// undone counts until [`Self::unmap_tail_after_fence`] removes it.
    pub fn mapped_bytes(&self) -> usize {
        self.inner.state.lock().unwrap().end()
    }

    pub fn segments(&self) -> Vec<GpuVmmImportedSegment> {
        self.inner.state.lock().unwrap().segments.clone()
    }

    /// Map the allocation the owner exported as `handle` at
    /// `offset_bytes`, which must be the end of the mapped prefix. The
    /// caller keeps `handle` and may close it once this returns: the mapping
    /// keeps the owner's allocation alive.
    ///
    /// On an error nothing new is mapped, unless the error is
    /// [`GpuRegionError::Rollback`]. Then the driver could not undo its
    /// work: retry [`Self::unmap_tail_after_fence`] at `offset_bytes`, or
    /// treat this process as still holding the owner's memory until it
    /// exits.
    pub fn map_segment(
        &self,
        handle: BorrowedFd<'_>,
        offset_bytes: usize,
        length_bytes: usize,
    ) -> Result<(), GpuRegionError> {
        self.inner
            .map_segment(handle.as_raw_fd(), offset_bytes, length_bytes)
    }

    /// Unmap every segment from `target_bytes` up. `target_bytes` is the end
    /// of a mapped segment, or zero. A failed call is retried with the same
    /// target; until it succeeds nothing else can be mapped.
    ///
    /// # Safety
    /// Nothing in this process may use the tail any more: no scheduler may
    /// hand out its blocks and every stream that could touch it must be
    /// fenced. The owner must not be told the tail is unmapped before this
    /// returns `Ok`.
    pub unsafe fn unmap_tail_after_fence(&self, target_bytes: usize) -> Result<(), GpuRegionError> {
        self.inner.unmap_tail(target_bytes)
    }

    /// Unmap everything and give the address range back.
    ///
    /// # Safety
    /// Nothing in this process may use the range any more.
    pub unsafe fn release_after_fence(&self) -> Result<(), GpuRegionError> {
        self.inner.release()
    }
}

#[derive(Default)]
struct ImportState {
    /// Ascending and dense from offset zero.
    segments: Vec<GpuVmmImportedSegment>,
    /// The boundary of a tail unmap that did not finish.
    cleanup_target: Option<usize>,
    release_requested: bool,
    released: bool,
}

impl ImportState {
    fn end(&self) -> usize {
        self.segments
            .last()
            .map(|segment| segment.offset_bytes + segment.length_bytes)
            .unwrap_or(0)
    }

    fn check_live(&self) -> Result<(), GpuRegionError> {
        if self.released {
            Err(GpuRegionError::Released)
        } else {
            Ok(())
        }
    }

    fn check_ready(&self) -> Result<(), GpuRegionError> {
        self.check_live()?;
        if self.release_requested || self.cleanup_target.is_some() {
            Err(GpuRegionError::NotReady)
        } else {
            Ok(())
        }
    }

    fn validate_boundary(&self, target: usize) -> Result<(), GpuRegionError> {
        let is_boundary = target == 0
            || self
                .segments
                .iter()
                .any(|segment| segment.offset_bytes + segment.length_bytes == target);
        if is_boundary {
            Ok(())
        } else {
            Err(GpuRegionError::InvalidRequest(
                "tail target must be the end of a mapped segment",
            ))
        }
    }
}

trait ImportDriver: Send + Sync {
    fn bind(&self) -> Result<(), GpuRegionError>;
    fn granularity(&self) -> Result<usize, GpuRegionError>;
    fn reserve(&self, bytes: usize, alignment: usize) -> Result<u64, GpuRegionError>;
    /// A handle to the allocation its owner exported as `descriptor`.
    fn import(&self, descriptor: RawFd) -> Result<u64, GpuRegionError>;
    fn map(&self, pointer: u64, bytes: usize, handle: u64) -> Result<(), GpuRegionError>;
    fn allow_access(&self, pointer: u64, bytes: usize) -> Result<(), GpuRegionError>;
    fn synchronize(&self) -> Result<(), GpuRegionError>;
    fn unmap(&self, pointer: u64, bytes: usize) -> Result<(), GpuRegionError>;
    fn release_handle(&self, handle: u64) -> Result<(), GpuRegionError>;
    fn free_address(&self, pointer: u64, bytes: usize) -> Result<(), GpuRegionError>;
    fn retain_context_on_leak(&self);
}

fn rollback(operation: GpuRegionError, cleanup: GpuRegionError) -> GpuRegionError {
    GpuRegionError::Rollback {
        operation: Box::new(operation),
        cleanup: Box::new(cleanup),
    }
}

struct VmmImport<D: ImportDriver> {
    driver: D,
    pointer: u64,
    virtual_bytes: usize,
    granularity: usize,
    state: Mutex<ImportState>,
}

impl<D: ImportDriver> VmmImport<D> {
    fn reserve(driver: D, virtual_bytes: usize) -> Result<Self, GpuRegionError> {
        if virtual_bytes == 0 {
            return Err(GpuRegionError::InvalidRequest(
                "virtual capacity must be nonzero",
            ));
        }
        driver.bind()?;
        let granularity = driver.granularity()?;
        if granularity == 0 || !virtual_bytes.is_multiple_of(granularity) {
            return Err(GpuRegionError::InvalidRequest(
                "virtual capacity must align to device granularity",
            ));
        }
        let pointer = driver.reserve(virtual_bytes, granularity)?;
        Ok(Self {
            driver,
            pointer,
            virtual_bytes,
            granularity,
            state: Mutex::new(ImportState::default()),
        })
    }

    fn pointer(&self) -> Result<u64, GpuRegionError> {
        self.state.lock().unwrap().check_live()?;
        Ok(self.pointer)
    }

    fn map_segment(
        &self,
        descriptor: RawFd,
        offset: usize,
        length: usize,
    ) -> Result<(), GpuRegionError> {
        let mut state = self.state.lock().unwrap();
        state.check_ready()?;
        let inside = offset
            .checked_add(length)
            .is_some_and(|end| end <= self.virtual_bytes);
        if length == 0
            || offset != state.end()
            || !inside
            || !length.is_multiple_of(self.granularity)
        {
            return Err(GpuRegionError::InvalidRequest(
                "an imported segment must extend the mapped prefix inside the range, in whole \
                 granules",
            ));
        }
        let address = self
            .pointer
            .checked_add(offset as u64)
            .ok_or(GpuRegionError::InvalidRequest("VMM address overflow"))?;
        self.driver.bind()?;
        let handle = self.driver.import(descriptor)?;
        if let Err(error) = self.driver.map(address, length, handle) {
            return Err(match self.driver.release_handle(handle) {
                Ok(()) => error,
                Err(cleanup) => rollback(error, cleanup),
            });
        }
        let access = self.driver.allow_access(address, length);
        // The mapping keeps the owner's allocation alive, so the handle goes
        // whether or not the segment can be used.
        let released = self.driver.release_handle(handle);
        let segment = GpuVmmImportedSegment {
            offset_bytes: offset,
            length_bytes: length,
        };
        let Err(error) = access.and(released) else {
            state.segments.push(segment);
            return Ok(());
        };
        match self.driver.unmap(address, length) {
            Ok(()) => Err(error),
            Err(cleanup) => {
                // Still mapped. It stays on record, and nothing else is
                // mapped, until a tail unmap at `offset` removes it.
                state.segments.push(segment);
                state.cleanup_target = Some(offset);
                Err(rollback(error, cleanup))
            }
        }
    }

    // On error, keep what is still mapped on record, so a retry never unmaps
    // a segment twice.
    fn cleanup_to(&self, state: &mut ImportState, target: usize) -> Result<(), GpuRegionError> {
        state.cleanup_target = Some(target);
        self.driver.synchronize()?;
        while let Some(segment) = state
            .segments
            .last()
            .copied()
            .filter(|segment| segment.offset_bytes >= target)
        {
            self.driver.unmap(
                self.pointer + segment.offset_bytes as u64,
                segment.length_bytes,
            )?;
            state.segments.pop();
        }
        state.cleanup_target = None;
        Ok(())
    }

    fn unmap_tail(&self, target: usize) -> Result<(), GpuRegionError> {
        let mut state = self.state.lock().unwrap();
        state.check_live()?;
        if state.release_requested {
            return Err(GpuRegionError::NotReady);
        }
        state.validate_boundary(target)?;
        if state
            .cleanup_target
            .is_some_and(|pending| pending != target)
        {
            return Err(GpuRegionError::InvalidRequest(
                "retry cleanup at its original boundary",
            ));
        }
        self.driver.bind()?;
        self.cleanup_to(&mut state, target)
    }

    fn release(&self) -> Result<(), GpuRegionError> {
        let mut state = self.state.lock().unwrap();
        if state.released {
            return Ok(());
        }
        state.release_requested = true;
        self.driver.bind()?;
        self.cleanup_to(&mut state, 0)?;
        self.driver.free_address(self.pointer, self.virtual_bytes)?;
        state.released = true;
        Ok(())
    }
}

impl<D: ImportDriver> Drop for VmmImport<D> {
    fn drop(&mut self) {
        if self.state.lock().unwrap().released {
            return;
        }
        if let Err(error) = self.release() {
            self.driver.retain_context_on_leak();
            log::error!("imported CUDA VMM range cleanup failed; mappings retained: {error}");
        }
    }
}

struct CudaImportDriver(Arc<CudaStream>);

impl ImportDriver for CudaImportDriver {
    fn bind(&self) -> Result<(), GpuRegionError> {
        self.0
            .context()
            .bind_to_thread()
            .map_err(driver_error("bind VMM context"))
    }
    fn granularity(&self) -> Result<usize, GpuRegionError> {
        // The owner sizes its segments with the same query.
        GpuVmmRegion::allocation_granularity(&self.0)
    }
    fn reserve(&self, bytes: usize, alignment: usize) -> Result<u64, GpuRegionError> {
        let mut pointer = 0;
        unsafe { sys::cuMemAddressReserve(&mut pointer, bytes, alignment, 0, 0).result() }
            .map_err(driver_error("reserve VMM addresses"))?;
        if pointer == 0 {
            return Err(GpuRegionError::InvalidRequest(
                "CUDA reserved a null address",
            ));
        }
        Ok(pointer)
    }
    fn import(&self, descriptor: RawFd) -> Result<u64, GpuRegionError> {
        if descriptor < 0 {
            return Err(GpuRegionError::InvalidRequest(
                "an exported segment needs an open file descriptor",
            ));
        }
        let mut handle = 0;
        // CUDA takes the descriptor's number in place of a pointer.
        let descriptor = descriptor as usize as *mut std::ffi::c_void;
        unsafe {
            sys::cuMemImportFromShareableHandle(
                &mut handle,
                descriptor,
                sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            )
            .result()
        }
        .map_err(driver_error("import VMM handle"))?;
        Ok(handle)
    }
    fn map(&self, pointer: u64, bytes: usize, handle: u64) -> Result<(), GpuRegionError> {
        unsafe { sys::cuMemMap(pointer, bytes, 0, handle, 0).result() }
            .map_err(driver_error("map imported VMM segment"))
    }
    fn allow_access(&self, pointer: u64, bytes: usize) -> Result<(), GpuRegionError> {
        let id = i32::try_from(self.0.context().ordinal())
            .map_err(|_| GpuRegionError::InvalidRequest("device ordinal exceeds CUDA range"))?;
        let access = sys::CUmemAccessDesc {
            location: sys::CUmemLocation {
                type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                id,
            },
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        unsafe { sys::cuMemSetAccess(pointer, bytes, &access, 1).result() }
            .map_err(driver_error("set imported VMM segment access"))
    }
    fn synchronize(&self) -> Result<(), GpuRegionError> {
        self.0
            .synchronize()
            .map_err(driver_error("synchronize before VMM unmap"))
    }
    fn unmap(&self, pointer: u64, bytes: usize) -> Result<(), GpuRegionError> {
        unsafe { sys::cuMemUnmap(pointer, bytes).result() }
            .map_err(driver_error("unmap imported VMM segment"))
    }
    fn release_handle(&self, handle: u64) -> Result<(), GpuRegionError> {
        unsafe { sys::cuMemRelease(handle).result() }
            .map_err(driver_error("release imported VMM handle"))
    }
    fn free_address(&self, pointer: u64, bytes: usize) -> Result<(), GpuRegionError> {
        unsafe { sys::cuMemAddressFree(pointer, bytes).result() }
            .map_err(driver_error("free VMM addresses"))
    }
    fn retain_context_on_leak(&self) {
        std::mem::forget(self.0.clone());
    }
}

#[cfg(test)]
#[path = "gpu_vmm_import_tests.rs"]
mod tests;
