//! The hybrid opcode: tensors read and written through shared memory,
//! and requests of an older shared-memory protocol.

// @explicit-imports@
use crate::ipc::access::Access;
use crate::ipc::protocol::{
    HybridRequest, HybridResponse, HYBRID_SHM_PROTOCOL_VERSION, OP_HYBRID_INFER, STATUS_ERR,
    STATUS_OK,
};
use crate::ipc::server::tests::{
    lookup_for, read_response, PriorityRecordingScheduler, RecordingHybridMemory,
};
use crate::ipc::server::{handle_connection, HybridMemory};
#[cfg(feature = "hybrid")]
use crate::ipc::server::{HybridTensorLocation, ShmHybridMemory};
#[cfg(feature = "hybrid")]
use crate::shm::allocator::SharedShmAllocator;
#[cfg(feature = "hybrid")]
use crate::shm::memory::{ShmManager, TensorHeader};
use crate::transport::protocol::asynchronous as wire;
use kapsl_engine_api::{BinaryTensorPacket, ReplicaScheduler, TensorDtype};
use std::sync::{Arc, Mutex};
use tokio::io::duplex;

#[cfg(feature = "hybrid")]
#[test]
fn shm_hybrid_memory_reads_validated_tensor_regions() {
    let name = format!("/kapsl-ipc-hybrid-memory-{}", std::process::id());
    let manager = match ShmManager::create(&name, 1024 * 1024) {
        Ok(manager) => Arc::new(manager),
        Err(error) => {
            eprintln!("Skipping shared memory test (mapping creation failed: {error})");
            return;
        }
    };
    let allocator =
        SharedShmAllocator::connect(manager.clone(), std::time::Duration::from_secs(30));
    let data = 3.0f32.to_ne_bytes();
    let header = TensorHeader {
        ndim: 2,
        dtype: 0,
        _padding: [0; 3],
        shape: [1, 1, 0, 0, 0, 0, 0, 0],
        data_size: data.len() as u64,
    };
    let header_size = std::mem::size_of::<TensorHeader>();
    let encoded_size = header_size + data.len();
    let lease = allocator
        .try_allocate(encoded_size)
        .expect("allocate input slot");
    unsafe {
        std::ptr::write_unaligned(
            manager.as_ptr().add(lease.offset()).cast::<TensorHeader>(),
            header,
        );
        std::ptr::copy_nonoverlapping(
            data.as_ptr(),
            manager.as_ptr().add(lease.offset() + header_size),
            data.len(),
        );
    }

    let adapter = ShmHybridMemory::new(manager);
    let packet = adapter
        .read_leased_tensor(HybridTensorLocation {
            offset: lease.offset() as u64,
            size: encoded_size as u64,
            lease: lease.token(),
        })
        .expect("read hybrid tensor");
    assert_eq!(packet.shape, vec![1, 1]);
    assert_eq!(packet.dtype, TensorDtype::Float32);
    assert_eq!(packet.data, data);

    let output = adapter.write_tensor(&packet).expect("write hybrid tensor");
    assert!(adapter
        .allocator
        .validate(output.offset as usize, output.size as usize, output.lease)
        .is_some());
    assert!(adapter
        .allocator
        .release_wire(output.offset as usize, output.lease));

    let before = adapter.allocator.snapshot().in_use_slots;
    let unsupported = BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Uint8,
        data: vec![1],
    };
    assert!(adapter.write_tensor(&unsupported).is_err());
    assert_eq!(adapter.allocator.snapshot().in_use_slots, before);
}

#[tokio::test]
async fn hybrid_opcode_uses_injected_memory_adapter() {
    let input = BinaryTensorPacket {
        shape: vec![1],
        dtype: TensorDtype::Float32,
        data: 2.0f32.to_ne_bytes().to_vec(),
    };
    let memory = Arc::new(RecordingHybridMemory {
        input: input.clone(),
        reads: Mutex::new(Vec::new()),
        writes: Mutex::new(Vec::new()),
    });
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> = Arc::new(PriorityRecordingScheduler {
        seen: Arc::new(Mutex::new(Vec::new())),
    });
    let (mut client, server) = duplex(4096);
    let hybrid_memory: Arc<dyn HybridMemory> = memory.clone();
    let task = tokio::spawn(handle_connection(
        server,
        Access::fixed(lookup_for(scheduler)),
        Some(hybrid_memory),
    ));
    let request = HybridRequest {
        metadata: crate::transport::RequestMetadata::new(44, 7, 1, false),
        shm_offset: 100,
        shm_size: 80,
        shm_lease: 55,
        protocol_version: HYBRID_SHM_PROTOCOL_VERSION,
    };

    wire::write_request_value(&mut client, 7, OP_HYBRID_INFER, &request)
        .await
        .expect("write hybrid request");
    let response = read_response(&mut client).await;
    assert_eq!(response.header.status, STATUS_OK);
    let response = response
        .deserialize::<HybridResponse>()
        .expect("decode hybrid response");
    assert_eq!(response.metadata.request_id, 44);
    assert_eq!(response.shm_offset, 900);
    assert_eq!(response.shm_size, 120);
    assert_eq!(response.shm_lease, 91);
    assert_eq!(response.protocol_version, HYBRID_SHM_PROTOCOL_VERSION);
    assert_eq!(*memory.reads.lock().unwrap(), vec![(100, 80)]);
    {
        let writes = memory.writes.lock().unwrap();
        assert_eq!(writes.len(), 1);
        assert_eq!(writes[0].shape, input.shape);
        assert_eq!(writes[0].dtype, input.dtype);
        assert_eq!(writes[0].data, input.data);
    }
    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
}

#[tokio::test]
async fn hybrid_opcode_rejects_stale_shared_memory_protocols() {
    let scheduler: Arc<dyn ReplicaScheduler + Send + Sync> = Arc::new(PriorityRecordingScheduler {
        seen: Arc::new(Mutex::new(Vec::new())),
    });
    let (mut client, server) = duplex(4096);
    let task = tokio::spawn(handle_connection(
        server,
        Access::fixed(lookup_for(scheduler)),
        None,
    ));
    let request = HybridRequest {
        metadata: crate::transport::RequestMetadata::new(45, 7, 1, false),
        shm_offset: 100,
        shm_size: 80,
        shm_lease: 55,
        protocol_version: HYBRID_SHM_PROTOCOL_VERSION - 1,
    };

    wire::write_request_value(&mut client, 7, OP_HYBRID_INFER, &request)
        .await
        .expect("write stale hybrid request");
    let response = read_response(&mut client).await;
    assert_eq!(response.header.status, STATUS_ERR);
    assert!(response
        .remote_error()
        .to_string()
        .contains("protocol version"));
    drop(client);
    task.await
        .expect("server task")
        .expect("connection handler");
}
