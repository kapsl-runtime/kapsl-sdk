# kapsl-sdk documentation

`kapsl-sdk` is the Python client library for [kapsl-runtime](https://kapsl.ai),
published on PyPI under that name. It is a client only: it needs a running
`kapsl-runtime`. This repository also holds the Rust crates that the engine and
the backend integrations build on.

## Python SDK

| Page | Contents |
|------|----------|
| [Installation](./installation.md) | Install, platforms, building from source |
| [Quick Start](./quickstart.md) | First inference |
| [Client Types](./client-types.md) | Native, gRPC, HTTP, shared-memory and hybrid clients, and the engine settings each needs |
| [Inference](./inference.md) | `infer()`, `infer_tensor()`, `additional_inputs`, sessions |
| [Streaming](./streaming.md) | `infer_stream()` and `infer_stream_tensors()` |
| [Authentication](./authentication.md) | Tokens and roles for each transport |
| [Python SDK guide](./python-sdk-0.2.md) | Compatibility, request options, gRPC and async clients, testing |
| [TTS & Voices](./tts-voices.md) | Kokoro TTS inputs and voice embeddings |
| [API Reference](./api-reference.md) | Every class and method |

## Rust crates and backend contracts

| Page | Contents |
|------|----------|
| [gRPC transport](./grpc.md) | `kapsl-grpc` service contract, request parameters, client generation |
| [Backend-neutral KV integration](./backend-kv-integration.md) | `kapsl-kv-abi`: tiers, opaque mode, shared pools, participant configuration |
| [Shared-pool conformance](./backend-kv-conformance.md) | Tests a backend must pass before it may claim `shared_pool` |
| [llama.cpp shared KV](./llama-cpp-shared-kv-fork.md) | The llama.cpp fork that runs attention on Kapsl-owned KV blocks |
| [GGUF memory accounting](./gguf-memory-accounting.md) | How the GGUF backend plans and reports device memory |
| [Native backend integrations](./native-backend-integrations.md) | `kapsl-backend-abi`, repository boundary, ORT packs |
