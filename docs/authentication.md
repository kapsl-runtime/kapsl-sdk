# Authentication

Pass the token to the client constructor. The SDK reads no environment
variables, so load the token yourself (for example from `os.environ`).

```python
from kapsl_sdk import KapslClient, KapslGrpcClient, KapslHttpClient

native = KapslClient("tcp://192.168.1.10:9096", api_token="YOUR_TOKEN")
grpc_client = KapslGrpcClient("192.168.1.10:9097", api_token="YOUR_TOKEN")
http = KapslHttpClient("http://192.168.1.10:9095", api_token="YOUR_TOKEN")
```

`KapslClient` attaches the token to every native request. The gRPC clients send
it as `authorization: Bearer TOKEN` metadata, and `KapslHttpClient` as an
`Authorization: Bearer TOKEN` header; these two remove a leading `Bearer `
from the value you pass.

## What each transport accepts

The engine has one authorization module for HTTP, gRPC and the native
transports. Public API tokens are role tokens and API keys.

| Transport | Accepted credential |
|-----------|---------------------|
| HTTP, gRPC | A public API token with the role the route needs (reader for inference). While API authentication is disabled, only loopback clients are admitted. |
| Native TCP, engine 0.3.1 and earlier | Only the separately configured `KAPSL_TCP_AUTH_TOKEN`; loopback is open when it is not set. |
| Native TCP, later engines | A public API token with reader access, or `KAPSL_TCP_AUTH_TOKEN` when the operator set one. Loopback is open only while API authentication is disabled. |
| Unix socket, named pipe, shared memory, hybrid | No token needed; the operating system's permissions decide who can connect. |

On later engines a token sent over a native transport also selects the session
namespace: the client sees the same sessions as over HTTP and gRPC with that
token. `KapslShmClient` and `KapslHybridClient` send no token.

## Roles

| Role | Can use |
|------|---------|
| `reader` | Inference, model listings, statistics |
| `writer` | Reader access plus extension management and RAG sync |
| `admin` | Everything, including model start/stop/remove, scaling updates, `/metrics` and access management |

An API key has the role of the user it belongs to; `scopes` such as `api:read`
narrow it further. `login` needs no role. The
[API reference](./api-reference.md#kapslhttpclient) lists the role each HTTP
method needs.

## Getting a token

Role tokens are configured when the engine starts. API keys are managed by an
admin through the web dashboard, the HTTP API, or `KapslHttpClient`. The first
API key must belong to an admin user.

```python
from kapsl_sdk import KapslHttpClient

with KapslHttpClient("http://127.0.0.1:9095", api_token="ADMIN_TOKEN") as admin:
    user = admin.create_user("my-service", "reader")
    created = admin.create_api_key(user.id, "my-service-key", expires_in_days=90)
    service_token = created.raw_key   # returned only here
    print(admin.login(service_token).access)
```

The same request with curl:

```bash
curl -X POST http://127.0.0.1:9095/api/auth/access/users/{user_id}/keys \
  -H "Authorization: Bearer <admin-token>" \
  -H "Content-Type: application/json" \
  -d '{"name": "my-service-key", "scopes": ["api:read"]}'
```

See the [kapsl-runtime authentication guide](https://kapsl.ai/docs/engine/authentication)
for engine-side token management.

## Errors

| Client | Missing or invalid token | Token without the required access |
|--------|--------------------------|-----------------------------------|
| `KapslClient` (native TCP) | `RuntimeError("Unauthorized")` | `RuntimeError("Forbidden")` (later engines) |
| gRPC clients | `grpc.RpcError`, `UNAUTHENTICATED` | `grpc.RpcError`, `PERMISSION_DENIED` |
| `KapslHttpClient` | `KapslHttpError`, `status == 401` | `KapslHttpError`, `status == 403` |

A non-loopback client of an engine without API authentication gets
`PERMISSION_DENIED` over gRPC and status 403 over HTTP.
