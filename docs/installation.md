# Installation

Requirements: CPython 3.10 or later, and a running `kapsl-runtime` that is local
or reachable over the network. The native, shared-memory, hybrid and gRPC
clients need engine 0.2.8 or later; see
[Compatibility](./python-sdk-0.2.md#compatibility).

```bash
pip install kapsl-sdk           # native, shared-memory, hybrid and HTTP clients
pip install 'kapsl-sdk[grpc]'   # adds the gRPC clients (grpcio, protobuf)
```

PyPI has abi3 wheels for Linux x86_64, macOS arm64 (Apple Silicon) and Windows
x86_64. One wheel serves every CPython from 3.10 on. Elsewhere pip builds the
source distribution, which needs a Rust toolchain (1.92 or later).

## From source

From a checkout of this repository, in an active virtual environment:

```bash
pip install maturin
maturin develop --release
pip install 'grpcio>=1.71.2,<2' 'protobuf>=5.29,<7'   # only for the gRPC clients
```

## Verify

```python
import kapsl_sdk
from kapsl_sdk import KapslClient, KapslHttpClient

print(kapsl_sdk.__version__)
```

Importing `KapslGrpcClient` works without the `grpc` extra; constructing one
raises `ImportError` until `grpcio` and `protobuf` are installed.

The engine is installed separately; see the
[kapsl-runtime deployment guide](https://kapsl.ai/docs/engine/deployment).
