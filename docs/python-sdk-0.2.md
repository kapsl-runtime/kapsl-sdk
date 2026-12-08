# Python SDK guide

This page covers `kapsl-sdk` 0.2.0 and later; its file name dates from the
0.2.0 release.

## Compatibility

| Item | Requirement |
| --- | --- |
| Engine | 0.2.8 or later for the native, shared-memory, hybrid and gRPC clients; `KapslHttpClient` routes are listed in the [API reference](./api-reference.md#kapslhttpclient) |
| Native tensor request envelope | `KIRQ` + little-endian uint16 version 1 |
| Shared-memory and hybrid wire/region version | 3 |
| Optional gRPC dependencies | `grpcio>=1.71.2,<2`, `protobuf>=5.29,<7` (the `grpc` extra) |

The wire protocols have not changed since 0.2.0. Python and Rust package
versions are independent; the native transport code comes from the
`kapsl-communication` crate.

Coming from 0.1.x: upgrade and restart the engine and the Python processes
together, which also recreates the shared-memory regions. A 0.1.x client's
requests are rejected; there is no legacy decoder or downgrade negotiation.
Native `OP_INFER` and `OP_INFER_STREAM` bodies start with `KIRQ` and the
version, followed by the bincode request; `write_request_value` and
`encode_inference_request` add this envelope and `decode_inference_request`
checks it. Rust clients implementing `TransportClient` must implement
`infer_request` and keep its metadata.

## Request options

`KapslClient` and both gRPC clients accept these keyword options on `infer`,
`infer_tensor`, `infer_stream` and `infer_stream_tensors`:

| Option | Meaning |
| --- | --- |
| `timeout_ms` | Positive deadline covering connecting, inference and the whole stream |
| `request_id` | Caller-supplied correlation ID |
| `priority` | `0` asks for the latency-critical queue; `1`–`255` for the throughput queue |
| `force_cpu` | Request CPU execution, subject to backend support |
| `model_version` | Model version; gRPC resolves it before dispatch |
| `max_new_tokens`, `min_new_tokens` | Generation length bounds (`min` must not exceed `max`) |
| `temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed` | Generation overrides the backend supports. `temperature` ≥ 0, `top_p` in [0, 1], `repetition_penalty` > 0 |
| `stop_token_ids` | List of unsigned 32-bit token IDs; native transport only, the gRPC clients raise `ValueError` |

The client checks options before sending: an unknown option raises
`TypeError`, and an invalid value `TypeError` or `ValueError`. Credentials
come from the constructor's `api_token`, never from options.

Engines after 0.3.1 honor `priority=0` only for an admin credential, an API key
with the `priority:latency` scope, or a loopback client while API
authentication is disabled; for anyone else the engine chooses the queue as if
no priority had been sent. See the
[kapsl-runtime authentication guide](https://kapsl.ai/docs/engine/authentication).

The constructor's `timeout_ms` is the default deadline. Passing
`timeout_ms=None` to an inference call removes it for that call. Health and
discovery methods use the constructor default when their `timeout_ms` is
omitted or `None`.

Native requests are never replayed after an I/O error, because the engine may
already have run them. Retry in the application, with the model's and
session's side effects in mind.

## gRPC clients

```python
from kapsl_sdk import KapslGrpcClient

with KapslGrpcClient("127.0.0.1:9097", api_token="YOUR_TOKEN") as client:
    assert client.server_live() and client.server_ready()
    print(client.server_metadata())
    print(client.list_models())
    print(client.model_metadata("my-model"))
    result, shape, dtype = client.infer_tensor(
        "my-model", [1], "string", b"Hello",
        timeout_ms=30_000, max_new_tokens=128, min_new_tokens=1,
    )
```

- **Port.** Connect to the engine's `--grpc-port` (9097 in these examples), not
  its native TCP port. The engine needs the `grpc-server` build feature. The
  constructor's default target, `127.0.0.1:9096`, is the native TCP default,
  so always pass the target.
- **Models and inputs.** `model_id` is a model name or numeric ID. The primary
  input is named `input` unless you pass `input_name` to match the model
  metadata. The service returns one output tensor.
- **Tensors.** Numeric bytes must be little endian and match the shape. A
  `string` tensor holds one UTF-8 value with shape `[1]`; the client adds the
  BYTES length prefix.
- **Discovery.** `server_live`, `server_ready` and `model_ready` return
  booleans, `list_models` a list of model messages, and `server_metadata` and
  `model_metadata` the generated protobuf messages. `client.inference_stub`,
  `client.streaming_stub` and the `kapsl_sdk.grpc_protocol` module give direct
  access to the generated stubs and messages.
- **Authentication.** The token travels as `authorization: Bearer` metadata;
  the engine needs reader access and scopes session IDs to the credential.
  See [Authentication](./authentication.md).
- **TLS.** Set `tls=True`. `root_certificates` takes CA PEM bytes; mutual TLS
  also takes `private_key` and `certificate_chain` PEM bytes. The engine's gRPC
  listener is plaintext, so TLS needs a terminating proxy in front of it.
- **Message size.** `max_message_bytes` (default 16 MiB) limits both sending
  and receiving; the engine enforces its own limit too.

## Stream ownership and async use

`infer_stream` yields `bytes`; `infer_stream_tensors` yields immutable `Tensor`
objects with `data`, `shape` and `dtype`. gRPC tensors also carry the output
name, model name and version, and request ID.

Use a context manager when stopping early. `close()` and `cancel()` interrupt a
blocked read, and closing a client cancels its active requests and streams. A
deadline expires even while the caller is not reading. A server error is
raised once and ends iteration.

```python
from kapsl_sdk import KapslClient

with KapslClient(api_token="YOUR_TOKEN") as client:
    with client.infer_stream(0, [1], "string", b"Hello", timeout_ms=30_000) as stream:
        for chunk in stream:
            if should_stop(chunk):
                break
            consume(chunk)
```

Native streams also support `async for` and `async with`: reads run on a
worker thread, and cancelling the task closes the connection.
`AsyncKapslGrpcClient` uses `grpc.aio` for unary calls and streams:

```python
from kapsl_sdk import AsyncKapslGrpcClient

async def generate():
    async with AsyncKapslGrpcClient("127.0.0.1:9097", api_token="YOUR_TOKEN") as client:
        assert await client.server_ready()
        async with client.infer_stream_tensors(
            "my-model", [1], "string", b"Hello", timeout_ms=30_000,
        ) as stream:
            async for tensor in stream:
                consume(tensor.data)
```

Await the async client's and its streams' `close()`; a stream's `cancel()` is
synchronous. Native failures raise `ConnectionError`, `RuntimeError` or
`TimeoutError`; gRPC failures keep their status code in `grpc.RpcError` or
`grpc.aio.AioRpcError`.

The shared-memory and hybrid clients are unary only; see
[Client Types](./client-types.md#kapslshmclient-and-kapslhybridclient).

## Not covered by the SDK

WebSocket and bidirectional generation controls, TLS on native TCP, HTTP tensor
and media inference (`/api/models/{id}/infer`), the Responses API, hot swap,
RAG, extension management, and models with several output tensors.

## Development and tests

Build and install a wheel before testing, so packaging mistakes are caught:

```bash
pip install maturin pytest
maturin build --locked --out dist
cargo build -p kapsl-communication --example python_test_server --locked
python scripts/test-python-wheel.py
```

The fixture runs TCP, local IPC, shared-memory, hybrid and gRPC servers with an
echo scheduler. The tests cover metadata and authentication, cancellation and
deadlines, Unicode, typed output, concurrent shared-memory calls, and rejection
of a captured 0.1.23 request. They do not exercise a model backend or a GPU.
The release workflow runs them on every platform before publishing.

The generated gRPC modules are checked in. To regenerate them, install
`grpcio-tools==1.71.2` in a separate environment and run
`python scripts/generate-python-grpc.py`; `--check` verifies that they match the
protos in `crates/kapsl-grpc/proto`. The modules use a private protobuf
descriptor pool, so Triton's client and `kapsl_sdk` can be imported in the same
process.
