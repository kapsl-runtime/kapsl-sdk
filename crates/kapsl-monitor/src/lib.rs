//! Prometheus metrics and an engine middleware for Kapsl inference workloads.

mod legacy_names;
pub mod metrics;
pub mod middleware;

pub use metrics::{GpuDevicePoolMetrics, GpuDevicePoolOwnerMetrics, KapslMetrics};
