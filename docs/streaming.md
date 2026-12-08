# Streaming Inference

`infer_stream` sends one request and yields the output as it is produced, for
example one LLM token per chunk. It takes the same arguments as
[`infer`](./inference.md#infer) and yields `bytes`. `infer_stream_tensors`
yields `Tensor` objects (`data`, `shape`, `dtype`) instead. Both exist on
`KapslClient` and the gRPC clients.

## Text in, text out

For LLMs that take a text prompt, such as GGUF models:

```python
from kapsl_sdk import KapslClient

client = KapslClient()
prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"

with client.infer_stream(
    model_id=0, shape=[1], dtype="string", data=prompt.encode("utf-8"),
    max_new_tokens=256, timeout_ms=60_000,
) as stream:
    for chunk in stream:
        print(chunk.decode("utf-8"), end="", flush=True)
```

`b"".join(stream)` collects the whole reply instead.

## Token IDs in, token IDs out

For ONNX LLMs that work on integer token arrays:

```python
import numpy as np

tokens = np.array([tokenizer.encode("What is the capital of France?")], dtype=np.int64)

for chunk in client.infer_stream(0, list(tokens.shape), "int64", tokens.tobytes()):
    token_id = int(np.frombuffer(chunk, dtype=np.int64)[0])
    print(tokenizer.decode([token_id]), end="", flush=True)
```

## Stopping, deadlines and errors

- Use the stream as a context manager, or call `close()` or `cancel()`, when
  you stop before the end; this cancels the request and interrupts a blocked
  read. Closing the client also cancels its streams.
- `timeout_ms` covers the whole stream, including time the caller spends not
  reading. Native clients raise `TimeoutError`; gRPC clients raise
  `grpc.RpcError` with `DEADLINE_EXCEEDED`.
- An error during the stream is raised once (`RuntimeError` from native
  clients) and ends iteration.
- Streams support `async for` and `async with`; see
  [Stream ownership and async use](./python-sdk-0.2.md#stream-ownership-and-async-use).

`KapslClient` opens a dedicated connection for each stream (wire operation
`OP_INFER_STREAM`) instead of using its connection pool; the gRPC clients call
`KapslInference.InferStream`.
