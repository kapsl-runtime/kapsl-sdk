//! The shared-memory side of the hybrid opcode: where a tensor sits in
//! shared memory, the interface the server reads and writes it through,
//! and that interface over Kapsl's own shared-memory manager.

// @explicit-imports@
#[cfg(feature = "hybrid")]
use crate::shm::allocator::{SharedShmAllocator, SharedShmLease};
#[cfg(feature = "hybrid")]
use crate::shm::memory::{ShmManager, TensorHeader};
use kapsl_engine_api::BinaryTensorPacket;
#[cfg(feature = "hybrid")]
use kapsl_engine_api::TensorDtype;
#[cfg(feature = "hybrid")]
use std::sync::Arc;

/// Location of an encoded tensor in a hybrid transport's shared memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridTensorLocation {
    /// Byte offset of the tensor header from the start of shared memory.
    pub offset: u64,
    /// Total encoded size of the tensor header and payload in bytes.
    pub size: u64,
    /// Process-shared lease token protecting this region.
    pub lease: u64,
}

/// Shared-memory operations required by the IPC hybrid opcode.
///
/// Keeping this interface transport-neutral lets socket/TCP-only builds avoid
/// linking a shared-memory implementation. Hybrid adapters must implement
/// lease validation and release explicitly.
pub trait HybridMemory: Send + Sync {
    /// Decode a tensor protected by a process-shared lease.
    fn read_leased_tensor(
        &self,
        location: HybridTensorLocation,
    ) -> Result<BinaryTensorPacket, String>;

    /// Encode an inference result and return the region advertised to the client.
    fn write_tensor(&self, tensor: &BinaryTensorPacket) -> Result<HybridTensorLocation, String>;

    /// Release an encoded tensor when its control-plane response could not be
    /// delivered.
    fn release_tensor(&self, location: HybridTensorLocation) -> bool;
}

#[cfg(feature = "hybrid")]
pub(super) struct ShmHybridMemory {
    shm: Arc<ShmManager>,
    pub(super) allocator: SharedShmAllocator,
}

#[cfg(feature = "hybrid")]
impl ShmHybridMemory {
    pub(super) fn new(shm: Arc<ShmManager>) -> Self {
        let allocator =
            SharedShmAllocator::connect(shm.clone(), std::time::Duration::from_secs(30));
        Self { shm, allocator }
    }

    fn decode_tensor(
        &self,
        lease: SharedShmLease,
        encoded_size: usize,
    ) -> Result<BinaryTensorPacket, String> {
        let offset = lease.offset();
        let header_size = std::mem::size_of::<TensorHeader>();
        if encoded_size < header_size {
            return Err(format!(
                "Hybrid tensor region is too small: {encoded_size} bytes"
            ));
        }
        let header = unsafe {
            std::ptr::read_unaligned(self.shm.as_ptr().add(offset).cast::<TensorHeader>())
        };
        let rank = usize::try_from(header.ndim)
            .map_err(|_| "Hybrid tensor rank exceeds platform limits".to_string())?;
        if rank > header.shape.len() {
            return Err(format!(
                "Hybrid tensor rank {} exceeds maximum {}",
                rank,
                header.shape.len()
            ));
        }
        let data_size = usize::try_from(header.data_size)
            .map_err(|_| "Hybrid tensor data size exceeds platform limits".to_string())?;
        let total_size = header_size
            .checked_add(data_size)
            .ok_or_else(|| "Hybrid tensor encoded size overflow".to_string())?;
        if total_size > encoded_size || total_size > lease.capacity() {
            return Err(format!(
                "Hybrid tensor payload exceeds its lease: required={total_size}, declared={encoded_size}, capacity={}",
                lease.capacity()
            ));
        }
        let dtype = match header.dtype {
            0 => TensorDtype::Float32,
            1 => TensorDtype::Float64,
            2 => TensorDtype::Int32,
            3 => TensorDtype::Int64,
            value => return Err(format!("Unsupported hybrid tensor dtype code {value}")),
        };
        let data = unsafe {
            std::slice::from_raw_parts(self.shm.as_ptr().add(offset + header_size), data_size)
                .to_vec()
        };
        Ok(BinaryTensorPacket {
            shape: header.shape[..rank].to_vec(),
            dtype,
            data,
        })
    }
}

#[cfg(feature = "hybrid")]
impl HybridMemory for ShmHybridMemory {
    fn read_leased_tensor(
        &self,
        location: HybridTensorLocation,
    ) -> Result<BinaryTensorPacket, String> {
        let offset = usize::try_from(location.offset)
            .map_err(|_| "Hybrid tensor offset exceeds platform limits".to_string())?;
        let encoded_size = usize::try_from(location.size)
            .map_err(|_| "Hybrid tensor size exceeds platform limits".to_string())?;
        let lease = self
            .allocator
            .acquire(offset, encoded_size, location.lease)
            .ok_or_else(|| "Hybrid request carries an invalid or expired SHM lease".to_string())?;
        let result = self.decode_tensor(lease, encoded_size);
        let _ = self.allocator.release(lease);
        result
    }

    fn write_tensor(&self, tensor: &BinaryTensorPacket) -> Result<HybridTensorLocation, String> {
        if tensor.shape.len() > 8 {
            return Err(format!(
                "Hybrid tensor rank {} exceeds maximum 8",
                tensor.shape.len()
            ));
        }
        let header_size = std::mem::size_of::<TensorHeader>();
        let total_size = header_size
            .checked_add(tensor.data.len())
            .ok_or_else(|| "Hybrid output tensor size overflow".to_string())?;
        let dtype = match tensor.dtype {
            TensorDtype::Float32 => 0,
            TensorDtype::Float64 => 1,
            TensorDtype::Int32 => 2,
            TensorDtype::Int64 => 3,
            other => return Err(format!("Unsupported hybrid output dtype {other}")),
        };
        let lease = self.allocator.try_allocate(total_size).ok_or_else(|| {
            format!(
                "Hybrid SHM pool exhausted: required={total_size}, largest_slot={}",
                self.allocator.largest_slot_size()
            )
        })?;
        let mut shape = [0i64; 8];
        shape[..tensor.shape.len()].copy_from_slice(&tensor.shape);
        let header = TensorHeader {
            ndim: tensor.shape.len() as u32,
            dtype,
            _padding: [0; 3],
            shape,
            data_size: tensor.data.len() as u64,
        };

        unsafe {
            std::ptr::write_unaligned(
                self.shm.as_ptr().add(lease.offset()).cast::<TensorHeader>(),
                header,
            );
            std::ptr::copy_nonoverlapping(
                tensor.data.as_ptr(),
                self.shm.as_ptr().add(lease.offset() + header_size),
                tensor.data.len(),
            );
        }

        Ok(HybridTensorLocation {
            offset: lease.offset() as u64,
            size: total_size as u64,
            lease: lease.token(),
        })
    }

    fn release_tensor(&self, location: HybridTensorLocation) -> bool {
        let Ok(offset) = usize::try_from(location.offset) else {
            return false;
        };
        self.allocator.release_wire(offset, location.lease)
    }
}
