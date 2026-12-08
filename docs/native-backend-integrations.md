# Native backend integrations

Kapsl Engine is the memory-governance and orchestration layer. Backend-specific
execution sits behind versioned integration contracts and is released
independently of the engine.

## Repository boundary

```text
kapsl-engine
  routing, scheduling, model lifecycle, memory authority, signed-pack host

kapsl-sdk
  kapsl-backend-abi, kapsl-kv-abi, shared clients and public contract fixtures

kapsl-integrations
  integrations/ort, integrations/vllm, integrations/sglang,
  integrations/llama-cpp, backend packaging and conformance drivers
```

`kapsl-integrations` is one monorepo for all backends. Engine and integration
releases consume published SDK packages; they do not depend on sibling
checkouts, Git submodules or committed Cargo path patches.

## Two independent contracts

`kapsl-backend-abi` is the native inference lifecycle: discovery, planning,
load, inference, cancellation, reporting, unload, and governed
device-allocation callbacks. `kapsl-kv-abi` is the optional KV participant
contract for backends with cache state to govern; see
[Backend-neutral KV integration](./backend-kv-integration.md).

An ORT image classifier implements the backend ABI without claiming a KV tier;
an autoregressive ORT adapter may implement both. Python-native servers such as
vLLM and SGLang use an out-of-process inference boundary and the
transport-neutral KV control client instead of the native C function table.

## ORT runtime topology

ORT's source, build, packaging and releases live in `kapsl-integrations`, but
ORT still runs inside the Kapsl process:

```text
Kapsl GpuDevicePool
        |
        | KapslBackendHostV1 allocation callbacks
        v
in-process ORT adapter -> OrtAllocator -> ORT execution provider
```

Bulk tensors cross the plugin boundary as borrowed views; JSON carries only
configuration and small reports. The governed profile registers the
host-backed allocator before creating any ORT session and enables the
environment allocator on those sessions. The adapter library stays loaded until
every model instance, tensor, session and allocator registration is gone. There
is no out-of-process ORT worker; one would need its own CUDA IPC/VMM design.

Signed ORT packs are the default ONNX route where they are published (today
Linux x86_64). Elsewhere, and with the engine's explicit rollback switch, the
engine's embedded ORT runs instead. See the engine's backend-pack documentation
for the switches.

## LLM provider features

The published `kapsl-llm` crate's `onnx` feature is the portable CPU
generation contract. Integration packs disable default features and select
exactly one reviewed profile: `onnx`, `onnx-cuda`, `onnx-tensorrt`,
`onnx-coreml`, `onnx-directml`, `onnx-openvino` or `onnx-rocm`.
`onnx-cuda-pool` adds the Kapsl allocator hooks to `onnx-cuda`.

The crate's default features (`gguf` plus CUDA, TensorRT, CoreML and OpenVINO
ONNX providers) keep the historical provider set for embedded callers. They are
not a pack profile: an external adapter must never inherit them and then claim
a CPU-only artifact. DirectML is a separate Windows-only feature, because
enabling it by default breaks Linux linking. `scripts/test-llm-ort-feature-contract.sh`
checks that `onnx` alone enables no ORT provider. Releases follow
[RELEASING.md](../RELEASING.md).

## Retiring embedded ORT

Embedded ORT and the engine's direct `ort` dependency are removed only after
the packed adapter passes, with identical model artifacts and configuration:

- outputs equivalent to embedded ORT within existing numerical tolerances;
- no full tensor encoded through JSON or Base64;
- no additional host/device transfer;
- equivalent batching and session counts;
- no statistically meaningful throughput or latency regression;
- the same Kapsl-owned allocator coverage, with bounded provider-private memory;
- correct concurrent pressure alongside another governed backend;
- complete memory reclamation after unload and reload;
- device-resident `past.*` and `present.*` state for ONNX generation;
- every supported CPU task class, plus the CUDA and TensorRT memory-ownership
  and lifecycle suites.

Real GPU conformance runs only in an official stable-release workflow, never on
ordinary pull requests, branch pushes, beta tags or prereleases. Its cleanup
runs unconditionally, and the release verifies that its runner, VM, boot disk
and firewall are gone before it publishes or allowlists a profile.

Do not combine this migration with an ORT, CUDA, TensorRT, model-layout or
performance-tuning upgrade.

## Failure and rollback policy

- An ABI, profile, provider or allocator mismatch fails before model
  activation.
- CUDA and TensorRT profiles never fall back to CPU silently.
- A governed adapter never falls back to an ungoverned allocator silently.
- Embedded and packed ORT are never loaded in the same process.
- Rollback selects the previous signed pack or the previous engine release; it
  never weakens the deployment's memory-governance requirement.
