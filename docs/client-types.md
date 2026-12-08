# Client Types

| Client | Transport | Engine setting | Use it for |
|--------|-----------|----------------|------------|
| `KapslClient` | Unix socket, Windows named pipe, or TCP | `--transport socket` (default) or `--transport tcp` | General inference and streaming, local or remote |
| `KapslGrpcClient`, `AsyncKapslGrpcClient` | gRPC | `--grpc-port PORT` (engine built with `grpc-server`) | Typed services, discovery, `asyncio` |
| `KapslHttpClient` | HTTP | `--metrics-port` (default 9095) | Model lifecycle, statistics, access management, OpenAI-compatible chat and embeddings |
| `KapslShmClient` | Shared memory | `--transport shm` | Large tensors to a local engine |
| `KapslHybridClient` | Local socket (named pipe on Windows) plus shared memory | `--transport hybrid` | Large tensors to a local engine, socket signaling |

The engine serves one native transport at a time, chosen by `--transport`
(`socket`, `tcp`, `shm`, `hybrid` or `auto`). gRPC and HTTP listen in addition
to it.

## KapslClient

```python
from kapsl_sdk import KapslClient

client = KapslClient()                                # /tmp/kapsl.sock, or \\.\pipe\kapsl on Windows
client = KapslClient("/var/run/kapsl.sock")           # Unix socket path
client = KapslClient("unix:///var/run/kapsl.sock")
client = KapslClient("tcp://127.0.0.1:9096")          # TCP
client = KapslClient(host="127.0.0.1", port=9096)
client = KapslClient(r"\\.\pipe\kapsl")               # Windows named pipe
client = KapslClient("pipe://kapsl")
```

These match the engine's `--socket`, `--bind` and `--port` options. The full
endpoint rules are in the [API reference](./api-reference.md#kapslclient).

Unary calls borrow a connection from a pool (8 by default, `max_pool_size=0`
disables it), so one client can serve several threads. A broken connection is
dropped and its error returned; the request is never replayed. Each stream
opens its own connection.

## KapslGrpcClient and AsyncKapslGrpcClient

Install `kapsl-sdk[grpc]`. The clients add model discovery and health checks,
select models by name, support TLS through a terminating proxy, and the async
client uses `grpc.aio`. See the [Python SDK guide](./python-sdk-0.2.md#grpc-clients).

## KapslHttpClient

Uses only the standard library. It covers health, hardware and memory
statistics, `/metrics`, model start/stop/remove, autoscaling policy, users and
API keys, and the `/v1` models, chat completion and embeddings routes. It does
not send tensors. See the [API reference](./api-reference.md#kapslhttpclient).

## KapslShmClient and KapslHybridClient

Both exchange tensor data through a shared-memory region on the same machine.
The engine names that region per process and logs it at startup as
`Shared memory: /kapsl_shm_<pid>`; pass that name.

```python
from kapsl_sdk import KapslShmClient, KapslHybridClient

shm = KapslShmClient("/kapsl_shm_12345")
hybrid = KapslHybridClient("/kapsl_shm_12345", "/tmp/kapsl.sock")

result = shm.infer([1, 3, 224, 224], "float32", image_bytes, model_id=0)
```

Limits compared with `KapslClient`:

- unary `infer(shape, dtype, data, *, model_id=0)` only, returning bytes: no
  streaming, `additional_inputs`, `session_id` or request options;
- dtypes `float32`, `float64`, `int32` and `int64` only;
- no `api_token`: the operating system's permissions on the region and socket
  decide who can connect;
- `KapslShmClient` waits at most 5 seconds for a response, then raises
  `TimeoutError`.

Concurrent calls are safe: each request holds its own allocation lease and
response mailbox.

## Choosing a client

| Scenario | Client |
|----------|--------|
| Remote engine | `KapslClient` over TCP, or a gRPC client |
| `asyncio` application | `AsyncKapslGrpcClient`; native streams also support `async for` |
| Local engine, general use | `KapslClient` over the socket |
| Local engine, large float or integer tensors | `KapslShmClient` or `KapslHybridClient` |
| Managing models, keys or chat over HTTP | `KapslHttpClient` |
