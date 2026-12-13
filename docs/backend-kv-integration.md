# Backend-neutral KV integration

A Kapsl backend has two independent parts:

```text
Kapsl backend = inference adapter + versioned KV participant
```

The inference adapter translates requests, streaming output, cancellation and
health checks. The KV participant is what distinguishes a Kapsl backend from a
generic model server: it joins the device-wide memory authority, so Kapsl can
coordinate KV capacity across models, replicas and backend runtimes. An
OpenAI-compatible endpoint provides only the first half; it is a compatibility
path, not deep integration.

## Integration tiers

| Tier | KV owner | What Kapsl controls | Intended use |
|---|---|---|---|
| `unmanaged_endpoint` | none visible | routing only | generic OpenAI-compatible vLLM/TGI endpoints |
| `kv_connected` | backend or runtime | admission, capacity leases, lifecycle, global budgets; optional prefix/offload operations | minimum official backend tier |
| `shared_pool` | Kapsl runtime | all of the above, plus physical blocks that attention reads and writes directly | flagship integration |

The tier reported is runtime state, not a build-time label. A GGUF model that
cannot use the external llama.cpp path falls back to llama.cpp's native cache
and reports `unmanaged_endpoint`, even in a binary compiled with shared-pool
support.

## Opaque mode

Opaque mode is part of `kv_connected`. It does not mean sending prompts to an
opaque HTTP server and guessing memory use from metrics. In opaque mode:

- Kapsl grants a logical capacity lease before the backend allocates;
- Kapsl owns admission and the device-wide budget;
- the backend reports allocation granularity and bytes per allocation for each
  opaque cache group, so logical leases stay byte-accountable;
- every pool names its physical host/CUDA/provider domains, and replicated
  tensor-parallel pools are charged on every listed device;
- cache groups can name a shared physical pool, so hybrid allocators such as
  vLLM HMA are not charged twice;
- the backend reports commit, heartbeat/per-lease touch and release events;
- the backend keeps physical block IDs and tensor layout private;
- unsupported operations, such as restore or prefix lookup, are not advertised.

This lets backends such as vLLM and TGI keep their native allocators while
Kapsl gets real global policy control. `shared_pool` goes further: the
backend's attention reads and writes Kapsl-owned blocks.

## The contract

The `kapsl-kv-abi` crate (ABI 1.7) defines:

- major/minor version negotiation;
- tier, ownership, metadata, feature and transport capabilities;
- structured cache topology with multiple cache groups;
- full-attention, sliding-window, recurrent and backend-defined policies;
- logical reservation requests and revocable leases;
- prefix, commit, eviction, restore, touch and release operations;
- transport-neutral block handles;
- newline-delimited JSON control envelopes for out-of-process connectors;
- provisional grants, which reserve a pool before its participant registers.

A host accepts a participant with the same major version and a minor version
no newer than its own, and answers each request in the version the request
carried (`KvAbiVersion::negotiate`). Every construct newer than a participant's
minor version is gated by a feature that participant cannot advertise.

Structured topology is not modeled on llama.cpp's C descriptor: a model can
advertise several cache groups with different geometries, so hybrid
attention/SSM backends do not inherit llama.cpp's uniform K/V limit.

### Shared-pool ownership

- Registration returns an epoch-bound receipt with one isolated physical
  binding for every logical pool and memory domain.
- Leases name runtime pool bindings, block indices and generations; they never
  carry process-local pointers. In-process adapters map a validated pool ID and
  block index to local storage.
- A shared-pool release must prove the backend has synchronized access before
  blocks are recycled. A lease that expires without that proof is quarantined,
  not returned to the allocator.
- Provisioners keep the actual allocation and zero each assigned block before
  publishing its handle.

Each pool also declares who selects blocks. `runtime_leased` pools receive
generation-checked physical indices from Kapsl and require a synchronized
release fence. `participant_managed` pools let a backend such as vLLM keep its
native block allocator: Kapsl owns and exports the backing and grants
aggregate capacity, but lease block arrays stay empty because the backend's
block tables pick the indices. Two independent allocators never choose IDs in
the same pool.

### Attachment gate

Registration means provisioned, not usable. It declares an exact
adapter/backend profile, which the runtime checks against its deployment
allowlist before allocating or exporting memory. Each worker then imports its
binding, builds backend-native cache tensors, and reports the profile with
exact layer views as bounded offsets inside the binding; the runtime checks
epoch, byte size, topology coverage and parallel shard. The scheduler activates
the participant only once every binding is attached, and reservations fail
before that. Detach is a separate synchronized action and cannot race a live
lease.

Attachment does not prove that the backend's attention kernel uses those
tensors, so a profile goes on an allowlist only after the
[conformance](backend-kv-conformance.md) write and attention-read probes pass.

The runtime never exports its process-wide CUDA allocator backing, which would
let one external worker reach other models' allocations. It provisions an
isolated binding per participant instead: a fixed CUDA IPC allocation, or an
elastic CUDA VMM allocation for live resizing. These need a Linux CUDA build;
without one, external `shared_pool` registration fails closed.

## Striped elastic pools

An elastic `cuda_vmm` binding normally backs one contiguous virtual range whose
segments cover its mapped prefix. Because a CUDA allocation maps only from
offset zero and unmaps only whole, a backend that keeps its cache in several
buffers indexed by the same slot (SGLang has one K and one V tensor per layer)
would have to rebuild them as views of one range. A striped binding backs each
buffer with its own range (stripe) instead:

- `elastic.stripe_count` is 2 to `KV_MAX_POOL_STRIPES` (253). A single range
  omits it; an explicit 1 is refused.
- Stripes share the block geometry. `bytes_per_block` is the total over all
  stripes and must divide by the stripe count; block `j` sits at the same
  offset in every stripe. The minimum, mapped and maximum block counts apply to
  every stripe, and each stripe's sizes must be multiples of the allocation
  granularity.
- Each segment names its `stripe` (omitted for stripe 0), with an offset
  relative to that stripe. Every stripe's segments densely cover the same
  mapped prefix. Segment IDs and handle indices are unique across the binding.
- A resize carries the `stripe_count` and changes every stripe by the same
  tail.
- Attachment views name their stripe and are unique per group, layer and
  stripe; `imported_bytes` and `mapped_bytes` are totals over all stripes.
- A participant opts in with the `striped_elastic_pool` feature (needs ABI 1.6
  and `live_pool_resize`) and then receives only striped bindings; other
  participants never receive one.

Prefer one range when the backend can take strided views of a single
allocation, since each growth step then maps one segment instead of one per
stripe. All handles of a response travel in one `SCM_RIGHTS` message, and Linux
accepts at most 253 descriptors per message: that sets the stripe limit, and a
response covering several tensor-parallel bindings must stay within it too.

## Participant configuration

A runtime that launches a backend chooses the participant's identity before the
process exists. `KvParticipantConfig` in `kapsl-kv-abi` is that handoff: one
JSON object whose field names every adapter shares.

| Field | Required | Meaning |
|---|---|---|
| `kapsl_control_endpoint` | yes | the runtime's control endpoint, for example `unix:///run/kapsl/kv-control.sock` |
| `kapsl_participant_id` | yes | base identity; the participant registers as this value or `<base>:<suffix>` |
| `kapsl_model_fingerprint` | yes | model identity repeated in the registration |
| `kapsl_kv_mode` | yes | `opaque` or `shared_pool` |
| `kapsl_memory_domains` | yes | the pool's physical domains, in the runtime's device namespace |
| `kapsl_lease_ttl_ms` | yes | lease TTL to request; never above the runtime maximum |
| `kapsl_rank_device_map` | no | runtime device ID of each parallel rank, keyed by decimal rank |
| `kapsl_timeout_ms` | no | control round-trip timeout; the adapter's default applies if absent |
| `kapsl_live_resize`, `kapsl_vmm_conformance` | no | shared-pool options, default `false`; `kapsl_vmm_conformance` requires `kapsl_live_resize` |
| `kapsl_provisioning_grant` | no | pre-start reservation proof for a runtime-owned pool |

The document reaches the adapter through the backend's own configuration
channel; vLLM carries it as `kv_connector_extra_config`. A backend without such
a channel reads it from the `KAPSL_KV_PARTICIPANT_CONFIG` environment variable
(`KV_PARTICIPANT_CONFIG_ENV`). Adapters ignore fields they do not know and
refuse a mode they do not implement. The crate's
`tests/fixtures/participant_config_opaque.json` and
`participant_config_shared_pool.json` are the reference documents; adapters in
other languages test their parsers against verbatim copies.

## Provisional grants

A runtime charges a backend's KV pool before the backend process starts, so
the process cannot come up with a pool the device has no room for. The proof
of that charge is `kapsl_provisioning_grant`, which the participant presents
when it registers.

A runtime that launches the backend itself reserves the grant in process. A
launcher outside the runtime, such as a managed backend adapter, asks for it
over the control endpoint (ABI 1.7):

| Operation | Request | Answer |
|---|---|---|
| `reserve_provisional` | `request`: a `KvProvisionalGrantRequest` | `provisional_grant` with `grant.proof` and `grant.selected_candidate_index` |
| `cancel_provisional` | `participant_base` | `ack` |
| `live_resize_alignment` | `memory_domains`, `bytes_per_block` | `live_resize_alignment` with `block_count` |

The request names the participant base, the backend, the model fingerprint,
the geometry digest, the adapter profile, the pool, its groups and memory
domains, and a list of `candidates`: exact sizings in whole blocks of one
size, from the preferred one down to the hard minimum. The runtime charges the
first candidate that fits and answers with its index, so the launcher starts
the backend with exactly that sizing. `maximum_block_count` and `stripe_count`
describe a pool that resizes live. The runtime maps such a pool in granules of
its own, so every block count of an elastic request must be a multiple of the
`block_count` that `live_resize_alignment` answers for the pool's domains and
block size. `ttl_ms` (1 second to 1 hour) is how long
the grant waits for the registration; `cancel_provisional` gives back what no
registration consumed, for example when the launch fails.

A host that does not offer the operations answers `unsupported`, and a request
stamped with a version older than 1.7 is refused as invalid.

## Backend paths

### llama.cpp

The Kapsl llama.cpp fork is the in-process `shared_pool` data plane; see
[llama.cpp shared KV](./llama-cpp-shared-kv-fork.md). Its Rust bridge
translates the live descriptor geometry into the neutral topology and
advertises shared-pool capabilities only while that path is active.

The fork is transitional. Removing it does not mean zero backend-specific code:
the exit is a small external-KV hook upstream in llama.cpp with the Kapsl
adapter kept out of tree. Until such a hook can bind Kapsl blocks and run the
reserve, commit, touch and release lifecycle safely, removing the fork would
remove the main product advantage.

### vLLM

[`kapsl-integrations/integrations/vllm`](https://github.com/kapsl-runtime/kapsl-integrations/tree/main/integrations/vllm)
is an out-of-tree `KVConnectorBase_V1` package. By default it registers as
`kv_connected` with opaque metadata and takes a Kapsl capacity lease in vLLM's
one-shot `on_new_request` hook. It reports no external prefix hits and copies
no KV, so it never skips compute for data it did not restore. The runtime
serves the control protocol on its `--kv-control-socket` Unix listener;
reservations enter the same memory authority as built-in backends, and leases
expire when the connector's heartbeat stops.

In the opt-in `shared_pool` mode each worker imports its device binding and
substitutes it at vLLM's packed raw-allocation seam before attention tensors
are created, then reports the exact aliases. vLLM keeps its native block IDs
(`participant_managed`); Kapsl owns physical capacity and request admission.
The hook is narrow and signature-checked because it tracks an experimental
upstream API. Prefix restore/offload and pipeline-parallel partitions are not
implemented.

### SGLang

The managed SGLang adapter (`kapsl-sglang-adapter`, in `kapsl-integrations`)
registers its shared-pool tier at ABI 1.6 with the striped elastic profile
`sglang-v1-striped-cuda-vmm/mha-nhd-token`: one stripe for each layer's K
buffer and one for its V buffer.

### TGI and other engines

Reuse the contract and implement two small surfaces:

1. request, stream and cancellation translation for inference;
2. a KV participant or coordinator client at the backend's allocator hooks.

Without allocator hooks the backend stays `unmanaged_endpoint`; an HTTP adapter
alone is never promoted to an official KV backend.

## Failure policy

- Registration and ABI negotiation fail closed for a backend configured as
  KV-connected.
- Admission is denied before backend KV allocation whenever the backend exposes
  a one-shot request hook.
- A capability is advertised only while its data path is live.
- Unknown major versions, malformed topology, stale block generations and
  missing leases are hard errors.
- Fallback to the backend's native cache is allowed only when deployment policy
  permits unmanaged operation. A setting that requires `kv_connected` or
  `shared_pool` is not yet part of the runtime configuration.

This keeps backend compatibility broad while the product promise stays narrow
and testable: Kapsl is the GPU-wide KV memory authority.
