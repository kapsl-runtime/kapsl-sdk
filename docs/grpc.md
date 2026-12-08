# gRPC transport

The `kapsl-grpc` crate holds the protobuf contract, the generated Rust clients,
tensor conversion, and a reusable gRPC server. `kapsl-communication` re-exports
it as `kapsl_communication::grpc` with
`default-features = false, features = ["grpc"]`. The crate has no scheduler,
memory-admission or credential policy: the embedding runtime supplies an
`EngineFacade` and a `RequestAuthorizer` to `start_server`, together with a
`GrpcServerConfig` (bind address, message-size limit, server version). Access
events go to the process's `log` subscriber. The crate does not implement the
native framed `TransportClient` protocol.

## Protocol surface

| Service | RPCs |
| --- | --- |
| `inference.GRPCInferenceService` | `ServerLive`, `ServerReady`, `ServerMetadata`, `ModelReady`, `ModelMetadata`, `ModelInfer` |
| `kapsl.v1.KapslInference` | `ListModels`, `InferStream` |

The first service follows the
[Open Inference Protocol / KServe V2 schema](https://github.com/kserve/open-inference-protocol/blob/d49cc23f89d709d87b210ef9449e273ae243984e/specification/protocol/open_inference_grpc.proto).
`InferStream` takes one `ModelInferRequest` and sends one `ModelInferResponse`
per output packet. A successful stream ends with OK trailers; a failed stream
ends at once with a non-OK status, with no sentinel or success packet after the
error.

Kapsl implements a subset:

- **Datatypes:** `FP16`, `FP32`, `FP64`, `INT32`, `INT64`, `UINT8` and `BYTES`.
  Raw numeric contents are contiguous little-endian bytes. Typed contents are
  accepted for every numeric type except FP16, which needs raw contents.
- **BYTES** is exactly one UTF-8 string (shape `[1]`, or another one-element
  shape on input). Raw BYTES contents carry a four-byte little-endian length
  prefix. Responses normalize string shapes to `[1]`, including generated text
  chunks. Use `UINT8` for binary data.
- **One output tensor.** String arrays and multiple outputs are unsupported
  because the engine boundary returns one packet. Model metadata requires the
  backend to report names, shapes and datatypes.
- **Rejected before dispatch:** invalid shapes, wrong byte counts, mixed raw
  and typed contents, unknown inputs, unsupported datatypes, and tensor-level
  parameters.

Models are selected by name or numeric ID. A name shared by several models
needs a version or the numeric ID. Unknown versions are rejected; an empty
version selects the current one.

Triton's standard unary clients can call the supported KServe RPCs. Triton's
bidirectional `ModelStreamInfer`, shared-memory registration, repository
management, statistics and other extensions are not implemented; use
`KapslInference.InferStream` for streaming.

## Request parameters and lifecycle

Accepted request parameters: `session_id` (string), `timeout_ms` (positive
integer), `priority` (integer 0–255), `force_cpu` (bool), `max_new_tokens`,
`min_new_tokens`, `top_k`, `seed` (non-negative integers), and `temperature`,
`top_p`, `repetition_penalty` (double). Other parameters are rejected.
Credentials go in `authorization` metadata.

Every RPC, health and discovery included, calls the authorizer once with the
`authorization` metadata and the connection's real peer address. It returns a
`Principal`, an opaque wrapper around the runtime's own identity type, which
the server passes unchanged to `EngineFacade::infer` and `infer_stream` along
with the client's `session_id`. The runtime scopes the session to the
principal there, so two credentials sending the same `session_id` do not share
a session. The crate reads credentials for nothing else.

The earlier of `grpc-timeout` and `timeout_ms` covers inference start-up and
the whole response stream. Deadline expiry, client cancellation and server
shutdown cancel the engine request; whether a backend stops promptly depends
on its cancellation support. The deadline runs independently of client reads,
and responses are polled on demand, without an unbounded queue. Without either
timeout there is no total time limit.

The runtime sets one message-size limit for both directions. HTTP/2 allows at
most 64 concurrent streams per connection. The listener is plaintext; put a
TLS-terminating HTTP/2 proxy in front for external clients.

## Clients

**Python:** `kapsl-sdk[grpc]` bundles generated modules and typed clients; see
the [Python SDK guide](./python-sdk-0.2.md#grpc-clients).

**Other languages:** generate clients from the two files in
`crates/kapsl-grpc/proto`. For a plain Python example, from the SDK root:

```sh
python -m venv .venv-grpc
.venv-grpc/bin/python -m pip install grpcio grpcio-tools
mkdir -p /tmp/kapsl-grpc-python
.venv-grpc/bin/python -m grpc_tools.protoc \
  -I crates/kapsl-grpc/proto \
  --python_out=/tmp/kapsl-grpc-python \
  --grpc_python_out=/tmp/kapsl-grpc-python \
  crates/kapsl-grpc/proto/open_inference_grpc.proto \
  crates/kapsl-grpc/proto/kapsl_inference.proto
PYTHONPATH=/tmp/kapsl-grpc-python .venv-grpc/bin/python \
  crates/kapsl-grpc/examples/stream.py 127.0.0.1:9097 MODEL "Hello"
```

Point the example at the engine's `--grpc-port`. It reads the token from
`KAPSL_API_TOKEN`, takes `--input-name` for a model whose primary input is not
`input` and `--tls` for a TLS endpoint, applies a 60-second deadline, and
cancels the RPC if interrupted. Go generation needs
`Mopen_inference_grpc.proto=...` and `Mkapsl_inference.proto=...` mappings,
because the upstream schema declares no Go package.

**Rust:** use
`kapsl_grpc::inference::grpc_inference_service_client::GrpcInferenceServiceClient`
for the standard API and
`kapsl_grpc::kapsl::v1::kapsl_inference_client::KapslInferenceClient` for
streaming. Tonic reports its own client-side timeout before response headers
as `CANCELLED`; deadlines the server enforces arrive as `DEADLINE_EXCEEDED`.

**Demo without model files:** `cargo run -p kapsl-grpc --example echo_server`
prints a loopback address with an assigned port. Model `text` returns the
input twice (use it with `stream.py`); model `tensor` is a UINT8 echo for
standard KServe/Triton unary clients.
