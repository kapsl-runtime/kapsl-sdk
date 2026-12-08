# GGUF memory accounting

How `kapsl-llm`'s GGUF backend plans a model's device memory before loading it,
and reports what the loaded model really holds to the runtime's memory
authority.

## What a loaded GGUF model holds

| Part | Planned from | Reported as (after load) |
| --- | --- | --- |
| Weights | GGUF file size | `PersistentWeights` per device (`llama_model_device_memory`) |
| KV cache | layers × KV heads × head dim × 2 × f16 × total context | `KvCache` |
| Compute buffer | `estimate_compute_buffer_bytes` (below) | `TransientWorkspace` per device (`LlamaContext::device_compute_memory()`) |

The compute buffer is llama.cpp's scheduler graph buffer, allocated per context
on top of weights and KV. It is not small: about 0.6 GiB for a Qwen2.5 model
with the default settings.

Its size is final only once the scheduler is reserved. llama.cpp reserves in
the context constructor and again on the first decode whenever the sampler set
changed, and the backend installs one sampler per sequence slot. So after
installing the samplers, the scheduler thread calls
`LlamaContext::reserve_compute_buffers()` (`llama_context_sched_reserve`) and
publishes the result before the model reports ready; the first report is the
steady state. Both C functions, `llama_context_device_compute_memory` and
`llama_context_sched_reserve`, are in the Kapsl llama.cpp fork. The reported
row reuses the planning allocation ID, `gguf-scratch:<model path>`, so the
engine reconciles the planned row with the measured one.

## Planning formula

```
ctx_per_seq = min(configured context per sequence, max_position_embeddings)
n_ubatch    = min(prefill_chunk, ctx_per_seq) + max_concurrent    (GgufServingConfig::n_batch)
n_ctx       = max_concurrent * ctx_per_seq

raw     = 8 * n_vocab * n_ubatch
        + 4 * (n_embd + n_ff) * n_ubatch
        + 256 * n_ctx
planned = max(raw * 17/16, 64 MiB)
```

- `8 * n_vocab * n_ubatch`: with backend sampling, the reserve graph holds the
  f32 logits of every micro-batch row plus the sampler's working copy. This is
  over 98% of the buffer for the Qwen2.5 family (151,936-token vocabulary).
- `4 * (n_embd + n_ff) * n_ubatch`: an upper bound for one hidden and one FFN
  activation row per token.
- `256 * n_ctx`: attention mask and position bookkeeping, fitted (about
  230 bytes per cell).
- `17/16`: 6.25% headroom, so the estimate stays an upper bound across
  backends.

`n_vocab`, `n_embd` and `n_ff` come from the GGUF header (`vocab_size`,
`hidden_size`, `intermediate_size`). If the header cannot be read, planning
falls back to `max(file_size / 8, 256 MiB)` instead of failing. The inputs are
set by `KAPSL_GGUF_MAX_CONCURRENT`, `KAPSL_GGUF_CTX_PER_SEQ` and
`KAPSL_GGUF_PREFILL_CHUNK_SIZE`.

## Error against measurements

The reference data is `COMPUTE_BUFFER_MEASUREMENTS` in the tests of
`src/gguf/backend.rs`: Qwen2.5-0.5B and 3B Q4_K_M on Metal with the Kapsl fork,
`n_ubatch` 136 to 1032 and `n_ctx` 4096 to 65536 (measured 160 to 1213 MiB).
Across those rows the raw formula is 1.0% to 5.3% above the measured buffer and
the planned value 7.3% to 11.9% above. The two models differ by under 1%
because they share a vocabulary; the 3B overshoot comes from the activation
upper bound.

One CUDA point exists: an RTX 3090 with the 0.5B model measured 616.26 MiB.
That run's `KAPSL_GGUF_*` settings were not recorded; with the defaults the
raw formula would be 6.9% above and the planned value 13.5% above. The 3B model
has not been measured on CUDA.

## Re-measuring

`crates/kapsl-llm/tests/gguf_memory_probe.rs` loads a GGUF through the real
backend, prints planned and actual rows, and asserts that planned scratch
covers the actual compute buffer:

```bash
KAPSL_PROBE_GGUF=/path/model.gguf cargo test -p kapsl-llm --features gguf \
  --test gguf_memory_probe -- --ignored --nocapture
```

On a CUDA build, also check that the reported `CUDA0` value equals llama.cpp's
own `CUDA0 compute buffer size` log line, which rules out pinned host buffers
counted as device memory. Add new data to `COMPUTE_BUFFER_MEASUREMENTS`.

## Logging

When the backend initializes, llama.cpp/ggml output is routed through `tracing`
(`llama_cpp_2::send_logs_to_tracing`), so the host subscriber's filter
(`RUST_LOG`) applies. `KAPSL_GGUF_NATIVE_LLAMA_LOGS=1` keeps llama.cpp's own
unfiltered stderr logging, for example in a host with no `tracing` subscriber.

## Placement

`gguf/placement.rs` counts each row where the memory physically lives:

| llama.cpp device | Domain |
| --- | --- |
| CPU, accelerator, integrated GPU, or any device reporting `unified_memory` (Apple Silicon Metal, Jetson-class CUDA) | `Host` |
| CUDA GPU matching exactly one engine CUDA device by **PCI bus id** | `Cuda{engine id}` |
| ROCm/HIP, Vulkan discrete, SYCL, OpenCL, MUSA | `Provider{<backend>, ordinal within the backend}` (accounting only) |
| Anything that cannot be mapped (no PCI match, two engine devices with one PCI id, unknown type) | `Provider{"unattributed"}` plus a warning, never `cuda:0` |

Per device the backend reports weights (`llama_model_device_memory`), KV cache
(`llama_context_device_context_memory`) and compute buffers
(`llama_context_device_compute_memory`). Buffers on no listed device (CPU
weights, KV of layers left on the CPU by partial offload, host compute buffers)
come from `llama_context_host_memory`. Rows with the same domain and class are
merged; a class split over several domains uses the base allocation ID for the
first domain (by name) and `base@domain` for the others.

Planning uses the same rule: the offloaded fraction `n_gpu_layers / n_layers`
of weights, KV and scratch goes to the primary device's domain, the rest to
`Host`. The host share of the scratch carries 25% headroom, because the
estimate is fitted to device compute buffers and CPU compute buffers measured
1.10× to 1.18× larger (Qwen2.5-0.5B, `KAPSL_GGUF_N_GPU_LAYERS=0`).

The backend factory registers the engine's device inventory with
`register_engine_devices`; without it only a lone CUDA device is mapped.

Known limits: the fork reports SYCL and OpenCL devices as discrete `GPU` with
no PCI id and no `unified_memory`, so an Intel integrated GPU used through SYCL
is counted as `Provider{sycl, n}` instead of `Host`. The CUDA, HIP, MUSA and
Vulkan changes that feed `unified_memory` have only been compiled for CPU and
Metal.
