//! What the connection loop does for one request: the OpenAI wire policy
//! of a listener, the tensor request handler with its cancellation on
//! disconnect, request priorities and credentials, and codec errors.

// @explicit-imports@
use crate::ipc::protocol::{
    OP_OPENAI_WIRE, OP_OPENAI_WIRE_STREAM, STATUS_OK, STATUS_STREAM_CHUNK, STATUS_STREAM_END,
};
use crate::ipc::server::write_error_response;
use crate::transport::protocol::{
    asynchronous as wire, CodecError, MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES,
};
use kapsl_engine_api::{
    CancellationToken, InferenceRequest, OpenAiWireRequest, Priority, ReplicaScheduler,
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite};

// OpenAI ingress bodies are JSON/SSE control payloads, not arbitrary tensor
// storage. Keep their pre-auth allocation ceiling substantially below the
// tensor-frame maximum so an unauthenticated peer cannot force a 1 GiB
// allocation before the transport envelope's credential is checked.
const OPENAI_WIRE_OPERATION_LIMITS: &[(u32, usize)] = &[
    (OP_OPENAI_WIRE, MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES),
    (OP_OPENAI_WIRE_STREAM, MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES),
];
// A zero operation limit rejects every valid OpenAI wire envelope directly
// from its fixed header. This is used for plaintext TCP listeners exposed
// beyond loopback, before bearer credentials or prompt bytes are allocated or
// read from the socket.
const DISABLED_OPENAI_WIRE_OPERATION_LIMITS: &[(u32, usize)] =
    &[(OP_OPENAI_WIRE, 0), (OP_OPENAI_WIRE_STREAM, 0)];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpenAiWireTransportPolicy {
    Local,
    PlaintextRemote,
}

impl OpenAiWireTransportPolicy {
    pub(super) fn operation_limits(self) -> &'static [(u32, usize)] {
        match self {
            Self::Local => OPENAI_WIRE_OPERATION_LIMITS,
            Self::PlaintextRemote => DISABLED_OPENAI_WIRE_OPERATION_LIMITS,
        }
    }

    pub(super) fn rejects(self, operation: u32) -> bool {
        self == Self::PlaintextRemote && matches!(operation, OP_OPENAI_WIRE | OP_OPENAI_WIRE_STREAM)
    }
}

pub(super) struct WireCancellationGuard(pub(super) CancellationToken);

impl Drop for WireCancellationGuard {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub(super) async fn wait_for_peer_disconnect<T>(connection: &mut T) -> std::io::Result<()>
where
    T: AsyncRead + Unpin + ?Sized,
{
    let mut byte = [0u8; 1];
    match connection.read(&mut byte).await? {
        0 => Ok(()),
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "IPC clients must not pipeline a request while a wire response is active",
        )),
    }
}

/// The credential a tensor inference request carried, if any.
pub(super) fn inference_credential(request: &InferenceRequest) -> Option<&str> {
    request
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.auth_token.as_deref())
}

fn request_priority(request: &InferenceRequest, default: Priority) -> Priority {
    priority_value(
        request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.priority),
        default,
    )
}

pub(super) async fn handle_tensor_request<T>(
    connection: &mut T,
    scheduler: &(dyn ReplicaScheduler + Send + Sync),
    mut request: InferenceRequest,
    streaming: bool,
) -> std::io::Result<()>
where
    T: AsyncRead + AsyncWrite + Unpin,
{
    use futures::StreamExt;
    let priority = request_priority(
        &request,
        if streaming {
            Priority::LatencyCritical
        } else {
            Priority::Throughput
        },
    );
    let force_cpu = request
        .metadata
        .as_ref()
        .and_then(|m| m.force_cpu)
        .unwrap_or(false);
    let timeout_ms = request.metadata.as_ref().and_then(|m| m.timeout_ms);
    let deadline = match timeout_ms {
        Some(0) => {
            write_error_response(connection, "timeout_ms must be positive").await?;
            return Ok(());
        }
        Some(ms) => {
            match tokio::time::Instant::now().checked_add(std::time::Duration::from_millis(ms)) {
                Some(at) => Some(at),
                None => {
                    write_error_response(connection, "timeout_ms is too large").await?;
                    return Ok(());
                }
            }
        }
        None => None,
    };
    let cancellation = CancellationToken::new();
    request.cancellation = Some(cancellation.clone());
    let _cancel_on_drop = WireCancellationGuard(cancellation);
    let (mut reader, mut writer) = tokio::io::split(connection);
    let operation = async {
        if streaming {
            match scheduler.infer_stream(request, priority, force_cpu).await {
                Ok(mut stream) => {
                    while let Some(result) = stream.next().await {
                        match result {
                            Ok(packet) => wire::write_response_value(
                                &mut writer,
                                STATUS_STREAM_CHUNK,
                                &packet,
                            )
                            .await
                            .map_err(codec_io)?,
                            Err(error) => {
                                write_error_response(&mut writer, &error.to_string()).await?;
                                return Ok(());
                            }
                        }
                    }
                    wire::write_response_bytes(&mut writer, STATUS_STREAM_END, &[])
                        .await
                        .map_err(codec_io)?;
                }
                Err(error) => write_error_response(&mut writer, &error.to_string()).await?,
            }
        } else {
            match scheduler.infer(&request, priority, force_cpu).await {
                Ok(packet) => wire::write_response_value(&mut writer, STATUS_OK, &packet)
                    .await
                    .map_err(codec_io)?,
                Err(error) => write_error_response(&mut writer, &error.to_string()).await?,
            }
        }
        Ok(())
    };
    tokio::select! {
        biased;
        _ = async {
            match deadline {
                Some(at) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        } => Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut, "Inference deadline exceeded",
        )),
        result = operation => result,
        result = wait_for_peer_disconnect(&mut reader) => result,
    }
}

pub(super) fn openai_wire_priority(request: &OpenAiWireRequest, default: Priority) -> Priority {
    priority_value(
        request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.priority),
        default,
    )
}

fn priority_value(priority: Option<u8>, default: Priority) -> Priority {
    match priority {
        Some(0) => Priority::LatencyCritical,
        Some(_) => Priority::Throughput,
        None => default,
    }
}

pub(super) fn codec_io(error: CodecError) -> std::io::Error {
    error.into_io_error()
}

pub(super) fn inference_decode_message(error: CodecError) -> String {
    match error {
        CodecError::Deserialize(message) => format!("Deserialization error: {message}"),
        other => other.to_string(),
    }
}
