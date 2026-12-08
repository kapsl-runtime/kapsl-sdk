# llama.cpp shared KV

With the `gguf-cuda-shared-kv` feature, `kapsl-llm`'s GGUF backend runs
llama.cpp with its KV cache in Kapsl-owned paged blocks instead of a private,
fixed-size cache per context. llama.cpp keeps its decode path, CUDA kernels,
tokenizer, sampler and quantized weights. The gain is fleet-level: many GGUF
models and sessions share one GPU KV budget with admission, eviction, restore
and prefix reuse. The backend-neutral contract and the plan to retire the fork
are in [Backend-neutral KV integration](./backend-kv-integration.md#llamacpp).

## Where the code lives

- **The fork:** the `third_party/llama.cpp-kapsl` submodule
  ([kapsl-runtime/llama.cpp](https://github.com/kapsl-runtime/llama.cpp)),
  published as the `kapsl-llama-cpp-2` and `kapsl-llama-cpp-sys-2` crates that
  `kapsl-llm` uses as `llama-cpp-2` and `llama-cpp-sys-2`.
- **Kapsl pool** (`kapsl-hal`): `GpuBlockPool` owns f16 device storage laid out
  as `[num_blocks, 2, num_kv_heads, block_size, head_dim]` and exposes
  `device_base_ptr()`. `CrossDevicePoolScheduler` handles GPU-wide admission,
  migration and CPU offload, `PrefixBlockCache` refcounts reusable prompt
  blocks, and `CpuBlockStore` holds evicted blocks.
- **Bridge** (`kapsl-llm`, `src/gguf/backend/`): builds the pool descriptor
  (`shared_pool.rs`), implements its callbacks (`kv_reserve.rs`,
  `kv_prefix_reserve.rs`), and decides per model whether the shared path can
  be used (`kv_support.rs`).

## What the fork adds

- `struct llama_kapsl_kv_pool_desc`, passed through the new
  `llama_context_params` fields `kapsl_kv_pool` and `kapsl_session_id`. With
  `kapsl_kv_pool == NULL`, llama.cpp behaves as upstream.
- The descriptor carries the device, block geometry, dtype (f16 only), the
  device base pointer, a device block table (`[n_layers, max_blocks_per_seq]`,
  or `[n_seq_slots, n_layers, max_blocks_per_seq]` for multi-sequence batches),
  and a model fingerprint that namespaces prefix-cache lookups.
- Callbacks: `reserve`, `release` and `touch`; `reserve_seq` and `commit_seq`
  for multi-sequence batches (one table upload per batch); and the optional
  prefix-cache callbacks `reserve_prefix` and `promote_prefix`, plus
  `needs_restore` for blocks evicted to the CPU.
- `llama_kv_cache_kapsl`, a `llama_memory_i` implementation that
  `llama_model::create_memory` selects when a pool is attached.
- CUDA ggml ops: `GGML_OP_KAPSL_KV_WRITE` writes each layer's K/V into the
  paged blocks through the block table, and `GGML_OP_KAPSL_PAGED_ATTN` (tiled,
  online softmax) reads K/V directly from those blocks.
- `ggml_backend_cuda_buffer_from_device_ptr`, which wraps Kapsl-owned memory
  without transferring ownership to ggml.
- Per-device memory reports used by [GGUF memory accounting](./gguf-memory-accounting.md).

The fork only reads and writes the blocks it is given. Kapsl does reservation,
release, migration, prefix-cache policy and CPU offload.

## Build features

| Feature (`kapsl-llm`, `kapsl-backends`) | Backend |
|---|---|
| `gguf-cuda` | llama.cpp on CUDA with its native static KV cache; the rollback path |
| `gguf-cuda-shared-kv` | llama.cpp on CUDA with the Kapsl KV pool |
| `gguf-external-kv` (`kapsl-llm`) | Raw-descriptor provider for native packs; allocation stays outside the crate, pair it with `gguf-cuda` |
| `gguf-native` (`kapsl-backends`) | A separate backend: Kapsl's own CUDA kernels and Kapsl-owned KV |

In the engine, the `kapsl` crate's `cuda` feature selects
`gguf-cuda-shared-kv`; `gguf-cuda` stays available as the native-KV rollback.

## When a model uses llama.cpp's own cache

The bridge checks each loaded model and falls back to the native cache (and
reports `unmanaged_endpoint`) for:

- an unknown architecture;
- sliding-window or chunked attention, unless `KAPSL_GGUF_ENABLE_SWA_SHARED_KV=1`
  is set and the architecture is verified (`gemma2`, `gemma3`, `gemma3n`,
  `gemma4`); `KAPSL_GGUF_SWA_WINDOWED_KV=1` then also sizes those layers to
  their window;
- multi-head latent attention (`attention.kv_lora_rank` metadata);
- recurrent or hybrid state-space memory (SSM or WKV metadata);
- `KAPSL_GGUF_DISABLE_SHARED_KV=1`.

`KAPSL_GGUF_FORCE_SHARED_KV=1` bypasses these checks; an unsupported model may
then abort or produce wrong output.

## Session isolation

A recycled physical block is zeroed before a new owner can read it.
Cross-session prefix reuse is off by default, because its blocks are keyed by
model and token hashes, not by an authenticated security domain. A trusted
single-tenant deployment can enable it with
`KAPSL_GGUF_ALLOW_CROSS_SESSION_PREFIX_CACHE=1` and size it with
`KAPSL_GGUF_PREFIX_CACHE_BLOCKS` (default: pool blocks / layers / 4).
