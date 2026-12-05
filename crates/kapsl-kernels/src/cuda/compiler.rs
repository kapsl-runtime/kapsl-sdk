//! NVRTC compilation and module loading for the runtime-compiled CUDA
//! kernels in `cuda/kernels/*.cu`.

use cudarc::driver::{CudaFunction, CudaStream, DriverError};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

/// NVRTC options pointing at the local CUDA headers.
///
/// Honours `CUDA_PATH` then `CUDA_HOME`, falling back to the default
/// `/usr/local/cuda` install prefix.
fn cuda_compile_opts() -> CompileOptions {
    let cuda_include = std::env::var("CUDA_PATH")
        .or_else(|_| std::env::var("CUDA_HOME"))
        .map(|p| format!("{p}/include"))
        .unwrap_or_else(|_| "/usr/local/cuda/include".to_string());
    CompileOptions {
        include_paths: vec![cuda_include],
        ..Default::default()
    }
}

// cudarc 0.12 cached loaded modules on the device; 0.19 hands the module back
// to the caller. The kernels are looked up on every launch, so the loaded
// functions are kept here, per device handle. A `CudaFunction` keeps its
// module loaded, and an entry goes away with its device handle.
struct DeviceModules {
    device: Weak<CudaStream>,
    /// Keyed by (module name, kernel name).
    functions: HashMap<(&'static str, &'static str), CudaFunction>,
}

static MODULES: Mutex<Vec<DeviceModules>> = Mutex::new(Vec::new());

fn is_device(entry: &DeviceModules, device: &Arc<CudaStream>) -> bool {
    // The `Weak` keeps the allocation alive, so its address cannot be reused
    // by another device handle while the entry exists.
    std::ptr::eq(entry.device.as_ptr(), Arc::as_ptr(device))
}

/// The already loaded `kernel` of module `module` on `device`, if any.
pub(crate) fn get_func(
    device: &Arc<CudaStream>,
    module: &'static str,
    kernel: &'static str,
) -> Option<CudaFunction> {
    let modules = MODULES.lock().unwrap();
    modules
        .iter()
        .find(|entry| is_device(entry, device))
        .and_then(|entry| entry.functions.get(&(module, kernel)).cloned())
}

/// Loads `ptx` into the context of `device` and caches `kernels` under
/// `module` for [`get_func`].
pub(crate) fn load_ptx(
    device: &Arc<CudaStream>,
    ptx: Ptx,
    module: &'static str,
    kernels: &[&'static str],
) -> Result<(), DriverError> {
    let loaded_module = device.context().load_module(ptx)?;
    let mut loaded = Vec::with_capacity(kernels.len());
    for &kernel in kernels {
        loaded.push(((module, kernel), loaded_module.load_function(kernel)?));
    }

    let stale: Vec<DeviceModules>;
    {
        let mut modules = MODULES.lock().unwrap();
        stale = modules
            .extract_if(.., |entry| entry.device.strong_count() == 0)
            .collect();
        let index = match modules.iter().position(|entry| is_device(entry, device)) {
            Some(index) => index,
            None => {
                modules.push(DeviceModules {
                    device: Arc::downgrade(device),
                    functions: HashMap::new(),
                });
                modules.len() - 1
            }
        };
        modules[index].functions.extend(loaded);
    }
    // Unloading a module binds its CUDA context; do it outside the lock.
    drop(stale);
    Ok(())
}

/// One `.cu` source file, compiled by NVRTC into a single CUDA module.
pub(crate) struct KernelModule {
    /// Name the loaded module is cached under for each device handle.
    pub name: &'static str,
    /// CUDA C++ source, `include_str!`-ed from `cuda/kernels/`.
    pub src: &'static str,
    /// Every `extern "C"` kernel that `src` exports.
    pub kernels: &'static [&'static str],
}

impl KernelModule {
    /// Returns `kernel` from this module on `device`, compiling and loading
    /// the module on first use. Later calls hit the per-device cache above.
    pub fn get_func(
        &self,
        device: &Arc<CudaStream>,
        kernel: &'static str,
    ) -> Result<CudaFunction, String> {
        if let Some(func) = get_func(device, self.name, kernel) {
            return Ok(func);
        }
        let ptx = compile_ptx_with_opts(self.src, cuda_compile_opts())
            .map_err(|e| format!("NVRTC compile of {} failed: {e}", self.name))?;
        load_ptx(device, ptx, self.name, self.kernels)
            .map_err(|e| format!("PTX load of {} failed: {e}", self.name))?;
        get_func(device, self.name, kernel)
            .ok_or_else(|| format!("kernel {kernel} not found in module {}", self.name))
    }
}
