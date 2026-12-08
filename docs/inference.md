# Inference

`KapslClient` and the gRPC clients share the inference methods below. The
shared-memory and hybrid clients have a reduced `infer()`; see
[Client Types](./client-types.md#kapslshmclient-and-kapslhybridclient).

## infer()

Sends one input tensor and returns the raw output bytes.

```python
import numpy as np
from kapsl_sdk import KapslClient

client = KapslClient()
x = np.random.rand(1, 3, 224, 224).astype(np.float32)

result = client.infer(model_id=0, shape=list(x.shape), dtype="float32", data=x.tobytes())
logits = np.frombuffer(result, dtype=np.float32)   # you must know the output layout
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `model_id` | `int` | Numeric model ID; the gRPC clients also accept a model name |
| `shape` | `list[int]` | Input tensor dimensions |
| `dtype` | `str` | Input dtype; see [Supported dtypes](./api-reference.md#supported-dtypes) |
| `data` | `bytes` | Tensor bytes, row-major, little endian |
| `additional_inputs` | `dict` | Extra named tensors (optional) |
| `session_id` | `str` | Session identifier (optional) |
| `**options` | | [Request options](./python-sdk-0.2.md#request-options) such as `timeout_ms`, `priority`, `max_new_tokens` |

## infer_tensor()

Takes the same arguments and returns `(data, shape, dtype)`, so the output can
be decoded without knowing its layout in advance. Use it for models with
variable output shapes (TTS, diffusion, video).

```python
data, shape, dtype = client.infer_tensor(0, [1, 3, 224, 224], "float32", x.tobytes())
output = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)
```

## Multi-input models

`additional_inputs` maps each extra input name to `(shape, dtype, data)`:

```python
image = np.random.rand(1, 3, 512, 512).astype(np.float32)
mask = np.ones((1, 1, 512, 512), dtype=np.float32)

result = client.infer(
    model_id=0,
    shape=[1, 3, 512, 512],
    dtype="float32",
    data=image.tobytes(),
    additional_inputs={"mask": ([1, 1, 512, 512], "float32", mask.tobytes())},
)
```

For a complete multi-input example, see [Kokoro TTS](./tts-voices.md).

## Sessions

`session_id` groups requests that belong together, for example the turns of a
conversation or the steps of an iterative model:

```python
import uuid

session = str(uuid.uuid4())
for step in range(num_steps):
    latent_bytes = client.infer(0, [1, latent_dim], "float32", latent_bytes, session_id=session)
```

The engine scopes session IDs to the caller's credential (on the native
transports from engines after 0.3.1), so two tokens that send the same ID do
not share a session. How a session is used (replica
affinity, cached state) depends on the model and the engine's scheduler.

## Errors

| Exception | Cause |
|-----------|-------|
| `ConnectionError` | Transport failure |
| `RuntimeError` | Error reported by the engine, or the client is closed |
| `TimeoutError` | The request's `timeout_ms` deadline expired |
| `ValueError` | Invalid endpoint, dtype or option value |
| `TypeError` | Unknown request option, or an option of the wrong type |

For transport, engine and deadline errors the gRPC clients raise
`grpc.RpcError` (`grpc.aio.AioRpcError` when async) with the gRPC status code
instead.
