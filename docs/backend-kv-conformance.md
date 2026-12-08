# Shared-pool backend conformance

`shared_pool` means a backend's real attention implementation consumes memory
that Kapsl owns and accounts for. API compatibility, a successful CUDA IPC
import, or a tensor of the expected shape is not enough evidence.

A result belongs to one exact tuple, and changing any field invalidates it:

```text
(adapter_id, adapter_version, backend_version, profile_id)
```

The profile identifies one allocator seam, KV layout and attention
integration. GPU architecture, driver/CUDA version, element type, block size,
attention backend and parallel topology are recorded as matrix dimensions,
although they are not part of the wire identity.

## Required gates

1. **Contract.** Reject incompatible ABI versions, incomplete topology, wrong
   ownership, missing bindings, stale epochs, duplicate shards and unbounded
   views. An HTTP-only endpoint stays `unmanaged_endpoint`.
2. **Allocator attachment.** Import an isolated Kapsl allocation through the
   advertised transport and build every backend KV tensor through the real
   allocator seam. Prove the registered layer tensors share the imported
   storage and stay inside their negotiated byte ranges. Deny or poison the
   backend's normal KV allocation path so a hidden second cache fails the test.
3. **Backend-native write.** Run the backend's own cache-write kernel with
   deterministic K/V inputs and a chosen block table. The expected bytes must
   appear in the Kapsl allocation, and guard regions around the views must stay
   unchanged.
4. **Backend-native read.** Run the backend's own paged or recurrent attention
   on those blocks against a reference result. Then change a chosen Kapsl-owned
   K or V block, synchronize, and run it again: the result must change to a
   second reference value. This causal mutation separates proof of attention
   from pointer inspection.
5. **Lifecycle.** Exercise prefill, at least two decode steps, block reuse, the
   highest negotiated block index, cancellation and capacity exhaustion.
   Reservations before full attachment or after deactivation must fail. Detach
   must fail while a lease is live and succeed only after the backend's GPU
   work is fenced and all KV views are destroyed.
6. **Parallel coverage.** Repeat attachment and read/write probes for every
   tensor/pipeline shard and cache group. Each physical binding must be used by
   exactly its negotiated rank; one passing rank does not certify the others.

The runtime enforces gates 1 and 2 at every attachment. Gates 3–6 run in a
Linux GPU job against the exact backend build. Only a tuple that passes all
gates belongs in the runtime's `--kv-shared-pool-profile` allowlist. That flag
is operator authorization, not cryptographic attestation; access to the
mode-`0600` local control socket stays part of the deployment's trust boundary.

## CI split

The ordinary SDK tests run without vLLM or CUDA and check serialization,
fail-closed state transitions, topology coverage, and tensor alias/span logic.
A hardware job runs the backend-specific write, read and lifecycle driver under
CUDA error checking for every supported matrix entry, and emits an allowlist
artifact only if every gate passes on every declared rank. Its report keeps the
profile tuple and backend build digest; Kapsl Runtime, GPU, driver, CUDA and
framework versions; dtype, cache geometry, attention implementation and
topology; and each gate's result and logs.

## Profiles

vLLM's profile is `vllm-v1-packed-cuda-ipc/flash-attn`: the out-of-tree hook
owns the allocation seam and the startup attachment checks, and shared mode
requires explicit `FLASH_ATTN` selection. The `kapsl-vllm-flash-attn-probe`
command runs all six gates through the real runtime provisioner and vLLM's
native writer and reader; the engine's opt-in `vllm-shared-pool-conformance`
workflow runs it on GPUs. A profile stays experimental for a matrix entry until
that job emits its report and allowlist artifact.

FlashInfer, Triton attention, MLA, quantized KV and other layouts need their
own profiles and drivers. llama.cpp needs the same tests against an upstream
external-buffer hook before the fork can be retired. TGI stays
`unmanaged_endpoint` until its serving engine offers a safe allocator hook and
passes this matrix.
