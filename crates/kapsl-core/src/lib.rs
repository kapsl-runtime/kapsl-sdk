#[path = "scaling/auto_scaler.rs"]
pub mod auto_scaler;
#[path = "package/loader.rs"]
pub mod loader;
#[path = "model/contract.rs"]
pub mod model_contract;
#[path = "model/registry.rs"]
pub mod model_registry;
#[path = "model/onnx_bytes.rs"]
pub mod onnx_bytes;
#[path = "provider/pack.rs"]
pub mod provider_pack;
#[path = "provider/policy.rs"]
pub mod provider_policy;
#[path = "model/requirements.rs"]
pub mod requirements;

pub use auto_scaler::{AutoScaler, ScalingPolicy};
pub use loader::{
    package_fingerprint, CronJobDef, CronOverflowPolicyDef, CronPriorityDef, CronScheduleDef,
    Manifest, PackageLoader,
};
pub use model_contract::ModelContract;
pub use model_registry::{ModelInfo, ModelRegistry, ModelStatus};
pub use onnx_bytes::OnnxModelBytes;
pub use provider_pack::{
    accelerator_provider_pack_installed, AcceleratorProviderPack, ALLOW_UNMANAGED_PROVIDERS_ENV,
    PROVIDER_PATH_ENV,
};
pub use provider_policy::{ProviderPolicy, PROVIDER_POLICY_ENV};
pub use requirements::HardwareRequirements;
