# API Reference

All names below are importable from `kapsl_sdk`.

## KapslClient

Native client over a Unix socket, a Windows named pipe, or TCP.

```python
KapslClient(
    endpoint: str | None = None,
    *,
    protocol: str | None = None,
    host: str | None = None,
    port: int | None = None,
    socket_path: str | None = None,
    pipe_name: str | None = None,
    max_pool_size: int = 8,
    api_token: str | None = None,
    timeout_ms: int | None = None,
)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `endpoint` | `None` | `tcp://host:port`, `unix://path`, `pipe://name`, or a bare socket path or pipe name |
| `protocol` | `None` | `"socket"` (also `"unix"`, `"local"`), `"tcp"`, or `"pipe"` |
| `host`, `port` | `"127.0.0.1"`, `9096` | TCP address |
| `socket_path` | `/tmp/kapsl.sock` | Unix socket path |
| `pipe_name` | `\\.\pipe\kapsl` | Windows named pipe |
| `max_pool_size` | `8` | Pooled connections for unary calls; `0` disables pooling |
| `api_token` | `None` | Token sent with every request |
| `timeout_ms` | `None` | Default deadline for a whole request or stream |

The endpoint is resolved in this order:

1. With `protocol`, that transport is used; `endpoint` (or `socket_path`,
   `pipe_name`, `host`/`port`) is read as its address, and options for another
   transport raise `ValueError`.
2. Otherwise `endpoint`: `tcp://` selects TCP, anything else is a socket path
   (`unix://` optional) on Unix or a pipe name (`pipe://` optional) on Windows.
3. Otherwise `host` and/or `port` select TCP.
4. Otherwise `socket_path`, then `pipe_name` (Windows only).
5. Otherwise `/tmp/kapsl.sock` on Unix, `\\.\pipe\kapsl` on Windows.

Invalid or conflicting options raise `ValueError`.

| Member | Description |
|--------|-------------|
| `protocol()` | `"socket"`, `"tcp"` or `"pipe"` |
| `endpoint()` | Resolved endpoint, for example `"tcp://127.0.0.1:9096"` or `"unix:///tmp/kapsl.sock"` |
| `close()`, `with` | Cancel active requests and streams and drop pooled connections |
| `closed` | Whether the client is closed |

### Inference methods

```python
client.infer(model_id, shape, dtype, data, additional_inputs=None, session_id=None, **options) -> bytes
client.infer_tensor(...same arguments...) -> tuple[bytes, list[int], str]
client.infer_stream(...same arguments...) -> stream of bytes
client.infer_stream_tensors(...same arguments...) -> stream of Tensor
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `model_id` | `int` | Numeric ID of the loaded model |
| `shape` | `list[int]` | Input tensor shape |
| `dtype` | `str` | Input dtype; see [Supported dtypes](#supported-dtypes) |
| `data` | `bytes` | Input tensor bytes |
| `additional_inputs` | `dict[str, tuple[list[int], str, bytes]]` | Extra named tensors: `{name: (shape, dtype, data)}` |
| `session_id` | `str` | Session ID for stateful inference |
| `**options` | | [Request options](./python-sdk-0.2.md#request-options) |

`infer_tensor` returns the output data, shape and dtype. The streams yield one
item per output packet and support `close()`, `cancel()`, `closed`, `with`,
`async with` and `async for`; each stream uses its own connection. See
[Streaming](./streaming.md).

Errors: `ConnectionError` for transport failures, `RuntimeError` for engine
errors (including mid-stream) and a closed client, `TimeoutError` when the
deadline expires, `ValueError`/`TypeError` for invalid arguments.

## KapslGrpcClient / AsyncKapslGrpcClient

Needs `pip install 'kapsl-sdk[grpc]'`.

```python
KapslGrpcClient(
    target: str = "127.0.0.1:9096",
    *,
    api_token: str | None = None,
    tls: bool = False,
    root_certificates: bytes | None = None,
    private_key: bytes | None = None,
    certificate_chain: bytes | None = None,
    timeout_ms: int | None = None,
    max_message_bytes: int = 16 * 1024 * 1024,
)
```

`AsyncKapslGrpcClient` takes the same arguments. Pass the engine's
`--grpc-port` as `target`; the default port is the native TCP default. PEM
values are bytes, `private_key` and `certificate_chain` go together, and
certificates require `tls=True`.

| Method | Returns |
|--------|---------|
| `server_live(*, timeout_ms=None)` | `bool` |
| `server_ready(*, timeout_ms=None)` | `bool` |
| `server_metadata(*, timeout_ms=None)` | `ServerMetadataResponse` message |
| `model_ready(model_id, *, model_version="", timeout_ms=None)` | `bool` |
| `model_metadata(model_id, *, model_version="", timeout_ms=None)` | `ModelMetadataResponse` message |
| `list_models(*, timeout_ms=None)` | list of model messages |
| `infer`, `infer_tensor`, `infer_stream`, `infer_stream_tensors` | as on `KapslClient` |

The inference methods take the same arguments as `KapslClient`'s plus a
keyword `input_name="input"` (the primary tensor's name). `model_id` may be a
model name or a numeric ID. `stop_token_ids` is not supported.

Other members: `protocol()` returns `"grpc"`, `endpoint()` the target,
`closed`, `close()`, and the generated stubs `inference_stub` and
`streaming_stub`. `kapsl_sdk.grpc_protocol` exposes the generated message
modules.

The async client is used with `async with`; await its unary methods and
`close()`, and iterate streams with `async for`. Errors keep their gRPC status
codes. See the [Python SDK guide](./python-sdk-0.2.md#grpc-clients).

## KapslShmClient

```python
KapslShmClient(shm_name: str)
client.infer(shape, dtype, data, *, model_id=0) -> bytes
```

Shared-memory client. `shm_name` is the region the engine logs at startup
(`/kapsl_shm_<pid>` with `--transport shm`). Supports `float32`, `float64`,
`int32` and `int64` only, and raises `TimeoutError` after waiting 5 seconds
for a response.

## KapslHybridClient

```python
KapslHybridClient(shm_name: str, socket_path: str)
client.infer(shape, dtype, data, *, model_id=0) -> bytes
```

Signals over the engine's socket (`--transport hybrid`) and moves tensor data
through shared memory. Same dtype limits as `KapslShmClient`.

Neither client sends a token or supports streaming, named extra inputs,
sessions or request options; use `KapslClient` for those.

## KapslHttpClient

Client for the engine's HTTP API (`--metrics-port`, default 9095). It uses only
the standard library.

```python
KapslHttpClient(
    base_url: str = "http://127.0.0.1:9095",
    *,
    api_token: str | None = None,
    timeout_ms: int | None = None,
    ssl_context: ssl.SSLContext | None = None,
)
```

`base_url` may end in `/api` or `/v1`. `api_token` is sent as
`Authorization: Bearer TOKEN`. `timeout_ms` bounds connecting and each socket
read, not a whole request; every method also takes a `timeout_ms` keyword.
Connection failures raise `urllib.error.URLError`. Error responses raise
`KapslHttpError` with `status`, `message`, `reason`, `error_type`,
`retry_after_seconds` and the decoded `body`. `protocol()` returns `"http"`,
`endpoint()` the base URL; the client also has `close()`, `closed` and `with`.

Every result is a frozen dataclass. Fields an older engine omits are `None` or
`False`; response fields the SDK does not model are kept in `extra`.

| Method | Route | Role | Result |
|--------|-------|------|--------|
| `health()` | `GET /api/health` | reader | `HealthStatus` |
| `hardware()` | `GET /api/hardware` | reader | `dict` |
| `system_stats()` | `GET /api/system/stats` | reader | `SystemStats` |
| `metrics()` | `GET /metrics` | admin | Prometheus text |
| `list_models()` | `GET /api/models` | reader | `list[ModelStatus]` |
| `get_model(model_id)` | `GET /api/models/{id}` | reader | `ModelStatus` |
| `start_model(model_path, *, model_id, topology, tp_degree, idle_unload_seconds, wait=False)` | `POST /api/models/start` | admin | `ModelLoadResult` |
| `stop_model(model_id)` | `POST /api/models/{id}/stop` | admin | message |
| `remove_model(model_id)` | `POST /api/models/{id}/remove` | admin | message |
| `get_scaling_policy(model_id)` | `GET /api/models/{id}/scaling` | reader | `ScalingPolicy` |
| `set_scaling_policy(model_id, policy)` | `POST /api/models/{id}/scaling` | admin | `None` |
| `login(token=None)` | `POST /api/auth/login` | public | `AuthLogin` |
| `auth_status()` | `GET /api/auth/access/status` | admin | `AuthStatus` |
| `role_summaries()` | `GET /api/auth/access/roles` | admin | `list[RoleSummary]` |
| `role_token_status()` | `GET /api/auth/roles` | admin | `RoleTokenStatus` |
| `set_role_tokens(*, reader_token, writer_token, admin_token)` | `POST /api/auth/roles` | admin | `RoleTokenStatus` |
| `list_users()` | `GET /api/auth/access/users` | admin | `list[AuthUser]` |
| `create_user(username, role, *, display_name, status)` | `POST /api/auth/access/users` | admin | `AuthUser` |
| `update_user(user_id, *, display_name, role, status)` | `PATCH /api/auth/access/users/{id}` | admin | `AuthUser` |
| `list_api_keys(user_id=None)` | `GET /api/auth/access/keys` | admin | `list[ApiKey]` |
| `create_api_key(user_id, name, *, scopes, expires_in_days)` | `POST /api/auth/access/users/{id}/keys` | admin | `CreatedApiKey` |
| `revoke_api_key(key_id)` | `POST /api/auth/access/keys/{id}/revoke` | admin | `ApiKey` |
| `list_openai_models()` | `GET /v1/models` | reader | `list[OpenAIModel]` |
| `get_openai_model(model)` | `GET /v1/models/{model}` | reader | `OpenAIModel` |
| `chat_completion(model, messages, ...)` | `POST /v1/chat/completions` | reader | `ChatCompletion` |
| `chat_completion_stream(model, messages, ..., include_usage=False)` | `POST /v1/chat/completions` | reader | stream of `ChatCompletionChunk` |
| `embeddings(model, input, *, encoding_format, dimensions, user, session_id, extra_body)` | `POST /v1/embeddings` | reader | `EmbeddingList` |

Every route works with engine 0.2.8 and later. These need engine 0.3.0:
`start_model`'s `wait` and `idle_unload_seconds`; the idle-unload fields of
`ModelStatus`; `SystemStats.cuda`, `gpu_sampling` and `gpu_sampling_age_secs`,
and `MemoryDomainUsage.authority_available_bytes`. Older engines return
role-token values from `role_token_status()`; the SDK keeps only whether each
token is set.

### Model lifecycle

`start_model` loads a package from a path on the engine host. Without `wait`
it returns `ModelLoadResult(status="started")` once the load is queued. With
`wait=True` it returns when the load is `active`, or `denied` by the engine
(HTTP 409): `reason="memory_admission"` with the `requested` bytes per memory
domain, or `reason="device_unavailable"` with `device_id`. A denial is
returned, not raised; other failures raise `KapslHttpError`. Use a
`timeout_ms` that covers the load. `idle_unload_seconds` sets this model's
idle timeout; `0` keeps it loaded.

`ModelStatus.idle_unloaded` means the idle unloader stopped the model, and
`reloads_on_request` means the next request loads it again (`--idle-reload`).
Stopping an idle-unloaded model keeps it down. If a reload is denied memory,
HTTP requests fail with status 503 and `retry_after_seconds == 10`.

`set_scaling_policy` replaces every field; change one with
`dataclasses.replace(client.get_scaling_policy(0), max_replicas=2)`.
`ScalingPolicy.validate()` applies the engine's rules before sending.

### Chat completions and embeddings

`messages` are `{"role": ..., "content": ...}` mappings or earlier
`ChatCompletionMessage` results. Generation keywords are `max_tokens`,
`max_completion_tokens`, `temperature`, `top_p`, `top_k`,
`repetition_penalty`, `seed`, `stop` and `user`. `session_id` is sent as the
`X-Kapsl-Session` header for KV-cache affinity; without it `user` serves as
the session key. `extra_body` adds fields the method does not name; managed
vLLM models receive them unchanged. `embeddings` takes a string, a list of
strings, a list of token IDs, or a list of token-ID lists.

`chat_completion_stream` returns a stream that supports `for`, `async for`,
`with`, `cancel()` and `close()`. Closing it disconnects, which cancels
generation. A failure reported inside the stream raises `KapslHttpError`
with `status == 200`; a connection that ends before `[DONE]` raises
`ConnectionError`. `ChatCompletion.finish_reason` and
`ChatCompletionChunk.finish_reason` are reported as the engine sends them:
engine 0.3.0 returns `"stop"` for truncated replies except on managed vLLM
models.

### Access management

`create_api_key` returns `CreatedApiKey(api_key, raw_key)`. The secret is only
returned here and is left out of `repr`. A key has its user's role; `scopes`
such as `api:read` narrow it. `set_role_tokens` replaces all three role tokens
(a role passed as `None` loses its token; passing none disables role-token
authentication) and requires `admin_token` whenever another token is set.

## Tensor

Frozen dataclass yielded by `infer_stream_tensors`: `data: bytes`,
`shape: tuple[int, ...]`, `dtype: str`, and from gRPC also `name`,
`model_name`, `model_version` and `request_id`.

## list_voices() / load_voice()

```python
list_voices() -> list[str]
load_voice(name: str) -> bytes
```

`list_voices()` returns the sorted names (without `.bin`) of the voice files in
the package directory; `load_voice` returns one file's raw `float32` bytes and
raises `FileNotFoundError` for an unknown name. The published wheels ship no
voice files; see [TTS & Voices](./tts-voices.md).

## Supported dtypes

| String | Aliases | NumPy type | Bytes per element |
|--------|---------|------------|-------------------|
| `float32` | `fp32` | `np.float32` | 4 |
| `float64` | `fp64` | `np.float64` | 8 |
| `float16` | `fp16` | `np.float16` | 2 |
| `int32` | `i32` | `np.int32` | 4 |
| `int64` | `i64` | `np.int64` | 8 |
| `uint8` | `u8` | `np.uint8` | 1 |
| `string` | `utf8` | UTF-8 bytes | variable |

The shared-memory and hybrid clients accept only `float32`, `float64`, `int32`
and `int64`.
