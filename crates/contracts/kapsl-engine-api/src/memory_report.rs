//! What an engine reports about the memory it holds: domains, allocation
//! classes and sources, and the report that carries them.

use serde::{Deserialize, Serialize};

/// A backend allocation that lives outside the runtime-owned device pool.
///
/// `allocation_id` identifies the physical allocation, rather than an engine
/// instance. Backends that share immutable weights between replicas must return
/// the same ID so the runtime charges those bytes once and reference-counts the
/// owners.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalDeviceMemory {
    pub allocation_id: String,
    pub device_id: usize,
    pub bytes: usize,
}

/// Planned or actual backend-owned device memory outside the shared pool.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalDeviceMemoryReport {
    #[serde(default)]
    pub allocations: Vec<ExternalDeviceMemory>,
}

impl ExternalDeviceMemoryReport {
    pub fn single(allocation_id: impl Into<String>, device_id: usize, bytes: usize) -> Self {
        Self {
            allocations: vec![ExternalDeviceMemory {
                allocation_id: allocation_id.into(),
                device_id,
                bytes,
            }],
        }
    }
}

/// Physical/accounting domain for backend-owned memory.
///
/// Unlike [`ExternalDeviceMemoryReport`], this represents host, page-locked,
/// mapped, CUDA, and other provider allocations without flattening them into a
/// CUDA device ID.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum MemoryDomain {
    Host,
    HostPinned {
        provider: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        device_id: Option<usize>,
    },
    HostMapped {
        provider: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        device_id: Option<usize>,
    },
    Cuda {
        device_id: usize,
    },
    Provider {
        provider: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        device_id: Option<usize>,
    },
}

/// Backend-neutral purpose of an allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryAllocationClass {
    PersistentWeights,
    ModelSession,
    KvCache,
    TransientWorkspace,
    BlockTable,
    RequestTransient,
    ExternallyOwned,
}

/// Which component owns the physical allocation represented by a report row.
/// Runtime-managed rows are suballocated from a memory authority/pool; backend
/// rows must be admitted and reconciled as external allocations.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MemoryAllocationSource {
    RuntimeManaged,
    #[default]
    BackendManaged,
}

/// One stable physical allocation or one accounting reservation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryAllocation {
    pub allocation_id: String,
    pub domain: MemoryDomain,
    pub class: MemoryAllocationClass,
    #[serde(default)]
    pub source: MemoryAllocationSource,
    pub bytes: usize,
}

/// Planned or actual memory held by a backend.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryReport {
    #[serde(default)]
    pub allocations: Vec<MemoryAllocation>,
}

impl MemoryReport {
    pub fn single(
        allocation_id: impl Into<String>,
        domain: MemoryDomain,
        class: MemoryAllocationClass,
        bytes: usize,
    ) -> Self {
        Self {
            allocations: vec![MemoryAllocation {
                allocation_id: allocation_id.into(),
                domain,
                class,
                source: MemoryAllocationSource::BackendManaged,
                bytes,
            }],
        }
    }

    pub fn push(&mut self, allocation: MemoryAllocation) -> &mut Self {
        self.allocations.push(allocation);
        self
    }

    pub fn bytes_for_domain(&self, domain: &MemoryDomain) -> usize {
        self.allocations
            .iter()
            .filter(|allocation| &allocation.domain == domain)
            .map(|allocation| allocation.bytes)
            .sum()
    }
}

impl From<ExternalDeviceMemoryReport> for MemoryReport {
    fn from(report: ExternalDeviceMemoryReport) -> Self {
        Self {
            allocations: report
                .allocations
                .into_iter()
                .map(|allocation| MemoryAllocation {
                    allocation_id: allocation.allocation_id,
                    domain: MemoryDomain::Cuda {
                        device_id: allocation.device_id,
                    },
                    class: MemoryAllocationClass::ExternallyOwned,
                    source: MemoryAllocationSource::BackendManaged,
                    bytes: allocation.bytes,
                })
                .collect(),
        }
    }
}
