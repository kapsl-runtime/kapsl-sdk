# Quick Start

This assumes `pip install kapsl-sdk` and a local `kapsl-runtime` on its default
native transport: the Unix socket `/tmp/kapsl.sock`, or the named pipe
`\\.\pipe\kapsl` on Windows. `KapslClient()` connects there.

## Tensor inference

```python
import numpy as np
from kapsl_sdk import KapslClient

with KapslClient() as client:
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)

    # Output bytes with their shape and dtype
    data, shape, dtype = client.infer_tensor(
        model_id=0, shape=[1, 4], dtype="float32", data=x.tobytes(),
    )
    print(np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape))
```

`client.infer(...)` takes the same arguments and returns only the output bytes.

## Streaming an LLM

```python
prompt = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"

with KapslClient() as client:
    for chunk in client.infer_stream(
        model_id=0, shape=[1], dtype="string", data=prompt.encode(),
        max_new_tokens=128, timeout_ms=60_000,
    ):
        print(chunk.decode("utf-8"), end="", flush=True)
```

## Remote engine with a token

For an engine started with `--transport tcp` (port 9096 by default):

```python
client = KapslClient("tcp://192.168.1.10:9096", api_token="YOUR_TOKEN")
```

The token is sent with every request.

## Next steps

- [Client Types](./client-types.md): gRPC, HTTP, shared-memory and hybrid clients
- [Inference](./inference.md): multi-input models, sessions, request options
- [Streaming](./streaming.md): cancellation, deadlines, async iteration
- [Authentication](./authentication.md): which token each transport accepts
