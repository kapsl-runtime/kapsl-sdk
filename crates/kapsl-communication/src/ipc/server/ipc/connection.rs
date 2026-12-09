//! Serving one connection: the frame loop that admits each request
//! through the server's access rules and dispatches it by opcode.

// @explicit-imports@
use crate::ipc::access::{Access, Peer};
use crate::ipc::protocol::{
    HybridRequest, HybridResponse, HYBRID_SHM_PROTOCOL_VERSION, OP_HYBRID_INFER, OP_INFER,
    OP_INFER_STREAM, OP_OPENAI_WIRE, OP_OPENAI_WIRE_STREAM, STATUS_ERR, STATUS_OK,
    STATUS_OPENAI_WIRE_CHUNK, STATUS_OPENAI_WIRE_HEAD, STATUS_STREAM_END,
};
use crate::ipc::server::{
    codec_io, handle_tensor_request, inference_credential, inference_decode_message,
    openai_wire_priority, wait_for_peer_disconnect, HybridMemory, HybridTensorLocation,
    OpenAiWireTransportPolicy, WireCancellationGuard,
};
use crate::transport::protocol::{
    asynchronous as wire, decode_inference_request, DEFAULT_MAX_FRAME_PAYLOAD_BYTES,
};
use crate::transport::ResponseMetadata;
use kapsl_engine_api::{CancellationToken, InferenceRequest, OpenAiWireFormat, Priority};
use std::sync::Arc;
use tokio::io::{AsyncRead, AsyncWrite};

/// Serve one local socket or pipe connection.
pub(crate) async fn handle_connection<T>(
    connection: T,
    access: Access,
    hybrid_memory: Option<Arc<dyn HybridMemory>>,
) -> std::io::Result<()>
where
    T: AsyncRead + AsyncWrite + Unpin,
{
    handle_connection_with_wire_policy(
        connection,
        access,
        Peer::Local,
        hybrid_memory,
        OpenAiWireTransportPolicy::Local,
    )
    .await
}

/// Serve one connection. Each request is admitted through `access` before a
/// scheduler is looked up for it.
pub(crate) async fn handle_connection_with_wire_policy<T>(
    mut connection: T,
    access: Access,
    peer: Peer,
    hybrid_memory: Option<Arc<dyn HybridMemory>>,
    wire_policy: OpenAiWireTransportPolicy,
) -> std::io::Result<()>
where
    T: AsyncRead + AsyncWrite + Unpin,
{
    loop {
        let Some(frame) = wire::read_request_frame_or_eof_with_operation_limits(
            &mut connection,
            DEFAULT_MAX_FRAME_PAYLOAD_BYTES,
            wire_policy.operation_limits(),
        )
        .await
        .map_err(codec_io)?
        else {
            return Ok(());
        };

        // The zero-sized limit above rejects every real envelope before its
        // payload is read. Keep this explicit check so even a malformed
        // zero-payload wire operation cannot enter dispatch on remote plaintext
        // TCP.
        if wire_policy.rejects(frame.header.op_code) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "protocol-native OpenAI operations require local IPC, loopback TCP, or a certified secure transport",
            ));
        }

        let model_id = frame.header.model_id;
        match frame.header.op_code {
            OP_OPENAI_WIRE_STREAM => {
                let envelope = match frame.decode_openai_wire_envelope() {
                    Ok(envelope)
                        if envelope.request.format == OpenAiWireFormat::ServerSentEvents =>
                    {
                        envelope
                    }
                    Ok(_) => {
                        write_error_response(
                            &mut connection,
                            "streaming OpenAI wire operation requires SSE format",
                        )
                        .await?;
                        continue;
                    }
                    Err(error) => {
                        write_error_response(&mut connection, &error.to_string()).await?;
                        continue;
                    }
                };
                let caller = match access.authorize(envelope.auth_token.as_deref(), peer) {
                    Ok(caller) => caller,
                    Err(message) => {
                        write_error_response(&mut connection, message).await?;
                        continue;
                    }
                };
                let mut request = envelope.request;
                let scheduler = match caller.scheduler(model_id) {
                    Some(scheduler) => scheduler,
                    None => {
                        write_error_response(
                            &mut connection,
                            &format!("Model {model_id} not found"),
                        )
                        .await?;
                        continue;
                    }
                };

                let cancellation = CancellationToken::new();
                request.cancellation = Some(cancellation.clone());
                let _cancel_on_drop = WireCancellationGuard(cancellation);
                let priority = openai_wire_priority(&request, Priority::LatencyCritical);
                let operation = scheduler.infer_openai_wire_stream(request, priority, false);
                tokio::pin!(operation);
                let stream_result = tokio::select! {
                    result = &mut operation => result,
                    disconnected = wait_for_peer_disconnect(&mut connection) => {
                        return disconnected;
                    }
                };
                match stream_result {
                    Ok(mut response) => {
                        if let Err(error) = response.head.validate() {
                            write_error_response(&mut connection, &error.to_string()).await?;
                            continue;
                        }
                        wire::write_response_value(
                            &mut connection,
                            STATUS_OPENAI_WIRE_HEAD,
                            &response.head,
                        )
                        .await
                        .map_err(codec_io)?;

                        use futures::StreamExt;
                        let mut completed = true;
                        loop {
                            let next = response.body.next();
                            tokio::pin!(next);
                            let Some(chunk) = (tokio::select! {
                                chunk = &mut next => chunk,
                                disconnected = wait_for_peer_disconnect(&mut connection) => {
                                    return disconnected;
                                }
                            }) else {
                                break;
                            };
                            match chunk {
                                Ok(chunk) => wire::write_response_bytes(
                                    &mut connection,
                                    STATUS_OPENAI_WIRE_CHUNK,
                                    &chunk,
                                )
                                .await
                                .map_err(codec_io)?,
                                Err(error) => {
                                    write_error_response(&mut connection, &error.to_string())
                                        .await?;
                                    completed = false;
                                    break;
                                }
                            }
                        }
                        // Do not append End after an error frame: doing so
                        // leaves an unread frame that poisons connection reuse.
                        if completed {
                            wire::write_response_bytes(&mut connection, STATUS_STREAM_END, &[])
                                .await
                                .map_err(codec_io)?;
                        }
                    }
                    Err(error) => {
                        write_error_response(&mut connection, &error.to_string()).await?;
                    }
                }
            }
            OP_OPENAI_WIRE => {
                let envelope = match frame.decode_openai_wire_envelope() {
                    Ok(envelope) if envelope.request.format == OpenAiWireFormat::Json => envelope,
                    Ok(_) => {
                        write_error_response(
                            &mut connection,
                            "non-streaming OpenAI wire operation requires JSON format",
                        )
                        .await?;
                        continue;
                    }
                    Err(error) => {
                        write_error_response(&mut connection, &error.to_string()).await?;
                        continue;
                    }
                };
                let caller = match access.authorize(envelope.auth_token.as_deref(), peer) {
                    Ok(caller) => caller,
                    Err(message) => {
                        write_error_response(&mut connection, message).await?;
                        continue;
                    }
                };
                let mut request = envelope.request;
                let scheduler = match caller.scheduler(model_id) {
                    Some(scheduler) => scheduler,
                    None => {
                        write_error_response(
                            &mut connection,
                            &format!("Model {model_id} not found"),
                        )
                        .await?;
                        continue;
                    }
                };

                let cancellation = CancellationToken::new();
                request.cancellation = Some(cancellation.clone());
                let _cancel_on_drop = WireCancellationGuard(cancellation);
                let priority = openai_wire_priority(&request, Priority::Throughput);
                let operation = scheduler.infer_openai_wire(request, priority, false);
                tokio::pin!(operation);
                let unary_result = tokio::select! {
                    result = &mut operation => result,
                    disconnected = wait_for_peer_disconnect(&mut connection) => {
                        return disconnected;
                    }
                };
                match unary_result {
                    Ok(response) => {
                        if let Err(error) = response.head.validate() {
                            write_error_response(&mut connection, &error.to_string()).await?;
                            continue;
                        }
                        wire::write_response_value(&mut connection, STATUS_OK, &response)
                            .await
                            .map_err(codec_io)?;
                    }
                    Err(error) => {
                        write_error_response(&mut connection, &error.to_string()).await?;
                    }
                }
            }
            OP_INFER | OP_INFER_STREAM => {
                let request = match decode_inference_request(&frame.payload) {
                    Ok(request) => request,
                    Err(error) => {
                        write_error_response(&mut connection, &inference_decode_message(error))
                            .await?;
                        continue;
                    }
                };
                let caller = match access.authorize(inference_credential(&request), peer) {
                    Ok(caller) => caller,
                    Err(message) => {
                        write_error_response(&mut connection, message).await?;
                        continue;
                    }
                };
                let Some(scheduler) = caller.scheduler(model_id) else {
                    write_error_response(&mut connection, &format!("Model {model_id} not found"))
                        .await?;
                    continue;
                };
                handle_tensor_request(
                    &mut connection,
                    scheduler.as_ref(),
                    request,
                    frame.header.op_code == OP_INFER_STREAM,
                )
                .await?;
            }
            OP_HYBRID_INFER => {
                let hybrid_req: HybridRequest = frame.deserialize().map_err(codec_io)?;
                if hybrid_req.protocol_version != HYBRID_SHM_PROTOCOL_VERSION {
                    write_error_response(
                        &mut connection,
                        &format!(
                            "Unsupported hybrid SHM protocol version {}; expected {}",
                            hybrid_req.protocol_version, HYBRID_SHM_PROTOCOL_VERSION
                        ),
                    )
                    .await?;
                    continue;
                }
                let caller = match access.authorize_without_credential(peer) {
                    Ok(caller) => caller,
                    Err(message) => {
                        write_error_response(&mut connection, message).await?;
                        continue;
                    }
                };
                let Some(hybrid_memory) = hybrid_memory.as_ref() else {
                    write_error_response(&mut connection, "Hybrid memory is not configured")
                        .await?;
                    continue;
                };
                let packet = match hybrid_memory.read_leased_tensor(HybridTensorLocation {
                    offset: hybrid_req.shm_offset,
                    size: hybrid_req.shm_size,
                    lease: hybrid_req.shm_lease,
                }) {
                    Ok(packet) => packet,
                    Err(error) => {
                        write_error_response(&mut connection, &error).await?;
                        continue;
                    }
                };
                let request = InferenceRequest {
                    input: packet,
                    additional_inputs: Vec::new(),
                    session_id: None,
                    metadata: None,
                    cancellation: None,
                };
                let result = if let Some(scheduler) = caller.scheduler(hybrid_req.metadata.model_id)
                {
                    scheduler
                        .infer(
                            &request,
                            Priority::Throughput,
                            hybrid_req.metadata.force_cpu,
                        )
                        .await
                } else {
                    Err(kapsl_engine_api::EngineError::ModelNotLoaded)
                };

                match result {
                    Ok(output) => match hybrid_memory.write_tensor(&output) {
                        Ok(location) => {
                            let response = HybridResponse {
                                metadata: ResponseMetadata {
                                    request_id: hybrid_req.metadata.request_id,
                                    status: STATUS_OK as u8,
                                    _padding: [0; 7],
                                    latency_ns: 0,
                                },
                                shm_offset: location.offset,
                                shm_size: location.size,
                                shm_lease: location.lease,
                                protocol_version: HYBRID_SHM_PROTOCOL_VERSION,
                            };
                            if let Err(error) =
                                wire::write_response_value(&mut connection, STATUS_OK, &response)
                                    .await
                            {
                                let _ = hybrid_memory.release_tensor(location);
                                return Err(codec_io(error));
                            }
                        }
                        Err(error) => {
                            write_error_response(&mut connection, &error).await?;
                        }
                    },
                    Err(error) => {
                        write_error_response(&mut connection, &error.to_string()).await?;
                    }
                }
            }
            _ => {
                wire::write_response_bytes(&mut connection, STATUS_ERR, &[])
                    .await
                    .map_err(codec_io)?;
            }
        }
    }
}

pub(super) async fn write_error_response<T>(
    connection: &mut T,
    message: &str,
) -> std::io::Result<()>
where
    T: AsyncWrite + Unpin + ?Sized,
{
    wire::write_response_bytes(connection, STATUS_ERR, message.as_bytes())
        .await
        .map_err(codec_io)
}
