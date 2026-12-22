# Contracts

The crates in this folder are the agreements between Kapsl and the programs
around it. Packs, backend adapters and the engine build against them:

| Crate | What it agrees on |
|---|---|
| `kapsl-engine-api` | The `Engine` trait every backend implements, its requests, tensors and memory reports |
| `kapsl-backend-abi` | The C function table a native backend pack's library exports |
| `kapsl-managed-abi` | The protocol of a backend adapter that runs in its own process |
| `kapsl-kv-abi` | How a backend's KV cache takes part in the engine's KV memory |
| `kapsl-pack-manifest` | The signed manifest of a backend pack and the signed index of packs |
| `kapsl-rag-sdk` | The protocol and manifests of RAG connectors |

The crates in `crates/` are building blocks: code the engine and other
programs reuse. They may depend on contracts.

## The rule

A contract depends only on other contracts. A contract that depended on a
building block would tie every pack and adapter to that block's version as
well. CI checks this with `scripts/check_contracts.py`; dev-dependencies do
not count.

A crate belongs here when programs outside this repository build against it
to talk to Kapsl, and it holds the agreement, not an implementation of it.
