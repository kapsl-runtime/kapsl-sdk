//! Replica-owned ggml device selection for native GGUF packs.

use llama_cpp_sys_2::ggml_backend_device;
use std::ptr::NonNull;
use std::sync::Arc;

/// A ggml device together with the owner of its native state and callbacks.
pub struct GgufExternalDevice {
    pub(super) device: NonNull<ggml_backend_device>,
    _owner: Box<dyn Send + Sync>,
}

impl GgufExternalDevice {
    /// Attach a native device to its lifetime guard.
    ///
    /// # Safety
    /// The pointer must be a valid device from the linked ggml build, usable on
    /// the requested engine device. Its operations and callback data must be
    /// safe to use from model-loading and inference threads. The guard must keep
    /// the device, its buffer types, and all callback data valid until dropped.
    pub unsafe fn from_raw(
        device: NonNull<ggml_backend_device>,
        owner: Box<dyn Send + Sync>,
    ) -> Self {
        Self {
            device,
            _owner: owner,
        }
    }
}

// The native provider guarantees thread safety at construction.
unsafe impl Send for GgufExternalDevice {}
unsafe impl Sync for GgufExternalDevice {}

/// Called after ggml initialization, before loading weights. The argument is
/// the engine device ID. Capture the replica's allocator owner in the closure.
pub type GgufExternalDeviceFactory =
    Arc<dyn Fn(usize) -> Result<GgufExternalDevice, String> + Send + Sync>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_backend::pooled::{
        GgufPooledBackend, GgufPooledConfig, GgufPooledTask, GgufPooling,
    };
    use crate::gguf_backend::{GgufBackend, GgufWeightSource};
    use kapsl_engine_api::Engine;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/one-layer.gguf");

    struct Owner(Arc<AtomicUsize>);

    impl Drop for Owner {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn cpu_factory(drops: Arc<AtomicUsize>) -> GgufExternalDeviceFactory {
        Arc::new(move |id| {
            assert_eq!(id, 3);
            // ggml was initialized by the loader. Its CPU device has process lifetime.
            let ptr = unsafe {
                llama_cpp_sys_2::ggml_backend_dev_by_type(
                    llama_cpp_sys_2::GGML_BACKEND_DEVICE_TYPE_CPU,
                )
            };
            let guard = Owner(Arc::clone(&drops));
            Ok(
                unsafe {
                    GgufExternalDevice::from_raw(NonNull::new(ptr).unwrap(), Box::new(guard))
                },
            )
        })
    }

    #[tokio::test]
    async fn external_weights_are_private_and_retain_the_device() {
        let path = Path::new(MODEL);
        let drops = Arc::new(AtomicUsize::new(0));
        let first = GgufWeightSource::External {
            owner: 9,
            factory: cpu_factory(Arc::clone(&drops)),
        };
        let second = GgufWeightSource::External {
            owner: 10,
            factory: cpu_factory(Arc::clone(&drops)),
        };
        let shared = GgufWeightSource::Shared.load(path, 0).await.unwrap();
        let first_weights = first.load(path, 3).await.unwrap();
        let second_weights = second.load(path, 3).await.unwrap();
        let selected = first_weights.model.device_memory();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].0, "CPU");
        assert_eq!(first_weights.allocation_id, first.allocation_id(path, 3));
        assert_ne!(first_weights.allocation_id, second_weights.allocation_id);
        assert_ne!(first_weights.allocation_id, shared.allocation_id);
        assert!(Arc::ptr_eq(
            &shared,
            &GgufWeightSource::Shared.load(path, 0).await.unwrap()
        ));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(first_weights);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        drop(second_weights);
        assert_eq!(drops.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn provider_error_fails_load_even_when_shared_weights_are_cached() {
        let path = Path::new(MODEL);
        let _shared = GgufWeightSource::Shared.load(path, 0).await.unwrap();
        let factory: GgufExternalDeviceFactory = Arc::new(|id| {
            assert_eq!(id, 0);
            Err("device lease denied".to_string())
        });
        let mut backend = GgufBackend::new_on_device(0)
            .with_external_device_factory(Arc::clone(&factory))
            .unwrap();
        let mut pooled = GgufPooledBackend::new(0, GgufPooledConfig::new(GgufPooledTask::Embed))
            .with_external_device_factory(factory)
            .unwrap();
        let err = pooled.load(path).await.unwrap_err();
        assert!(err.to_string().contains("device lease denied"), "{err}");
        let err = backend.load(path).await.unwrap_err();
        assert!(err.to_string().contains("device lease denied"), "{err}");
    }

    #[tokio::test]
    async fn pooled_worker_retains_the_device_until_unload() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut config = GgufPooledConfig::new(GgufPooledTask::Embed);
        config.pooling = Some(GgufPooling::Mean);
        let mut backend = GgufPooledBackend::new(3, config)
            .with_external_device_factory(cpu_factory(Arc::clone(&drops)))
            .unwrap();
        backend.load(Path::new(MODEL)).await.unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        backend.unload();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn device_is_released_if_native_model_loading_fails() {
        let drops = Arc::new(AtomicUsize::new(0));
        let source = GgufWeightSource::External {
            owner: 1,
            factory: cpu_factory(Arc::clone(&drops)),
        };
        let invalid = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        assert!(source.load(&invalid, 3).await.is_err());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
