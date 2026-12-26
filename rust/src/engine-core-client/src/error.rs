// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;
use std::time::Duration;

use thiserror::Error;
use thiserror_ext::{ContextInto, Macro};

use crate::protocol::utility::UtilityCallId;
use crate::transport::EngineId;

pub type Result<T> = std::result::Result<T, Error>;

/// Public error type for the Rust engine-core client.
#[derive(Debug, Error, Macro, ContextInto)]
pub enum Error {
    #[error("messagepack encode failed for {target_type}: {message}")]
    Encode {
        target_type: &'static str,
        message: String,
    },
    #[error("messagepack decode failed for {target_type}: {message}")]
    Decode {
        target_type: &'static str,
        message: String,
    },
    #[error("messagepack value decode failed")]
    ValueDecode(#[from] rmpv::decode::Error),
    #[error("messagepack ext value decode failed: {message}")]
    ExtValueDecode { message: String },
    #[error("invalid structured outputs params: {message}")]
    InvalidStructuredOutputsParams { message: String },
    /// An OS socket operation failed; `context` names the operation and the
    /// socket or address it acted on.
    #[error("{context}")]
    Io {
        context: String,
        source: std::io::Error,
    },
    /// Setting up a ZMQ socket failed; `context` names the operation, the
    /// socket's role and the endpoint.
    #[error("{context}")]
    Socket {
        context: String,
        source: zeromq::ZmqError,
    },
    #[error("transport error")]
    Transport(#[from] zeromq::ZmqError),
    #[error("ZMQ runtime task failed")]
    ZmqRuntimeTask(#[from] tokio::task::JoinError),
    #[error("engine core reported fatal failure")]
    EngineCoreDead,
    #[error("engine core {engine_id:?} disconnected")]
    EngineDisconnected { engine_id: EngineId },
    #[error("engine input send to {engine_id:?} timed out after {timeout:?}")]
    InputSendTimeout {
        engine_id: EngineId,
        timeout: Duration,
    },
    #[error("startup handshake timed out while waiting for {stage} after {timeout:?}")]
    HandshakeTimeout { stage: String, timeout: Duration },
    #[error("engine input registration timed out after {timeout:?}")]
    InputRegistrationTimeout { timeout: Duration },
    #[error("unexpected engine id in startup handshake: expected {expected:?}, got {actual:?}")]
    UnexpectedHandshakeIdentity { expected: Vec<u8>, actual: Vec<u8> },
    #[error("unexpected startup handshake message: {message}")]
    UnexpectedHandshakeMessage { message: String },
    #[error("invalid engine-core client configuration: {message}")]
    InvalidClientConfig { message: String },
    #[error("unexpected non-control output on coordinator path: {message}")]
    UnexpectedCoordinatorOutput { message: String },
    #[error("unexpected output on main dispatcher path: {message}")]
    UnexpectedDispatcherOutput { message: String },
    #[error("unsupported auxiliary frame(s): expected 1 frame, got {frame_count}")]
    UnsupportedAuxFrames { frame_count: usize },
    #[error("external coordinator mode is not implemented yet")]
    UnsupportedExternalCoordinator,
    #[error("unsupported field `{field}` in {context}")]
    UnsupportedField {
        context: &'static str,
        field: &'static str,
    },
    #[error("unexpected KV event message: {message}")]
    UnexpectedKvEventMessage { message: String },
    #[error("request `{request_id}` is already in flight")]
    DuplicateRequestId { request_id: String },
    #[error(
        "data parallel rank {rank} is not connected to this frontend; connected ranks: {connected_ranks:?}"
    )]
    InvalidDataParallelRank {
        rank: u32,
        connected_ranks: Vec<u32>,
    },
    #[error("the engine of data parallel rank {rank} does not publish KV cache events")]
    KvEventsNotPublished { rank: u32 },
    #[error("engine-core output dispatcher closed: {message}")]
    DispatcherClosed { message: String },
    #[error("engine-core client is closed: {message}")]
    ClientClosed { message: String },
    #[error("request output stream for `{request_id}` closed unexpectedly")]
    RequestStreamClosed { request_id: String },
    #[error("profiling session is already active")]
    ProfileAlreadyActive,
    /// `profile_prefix` names part of the trace file path.
    #[error(
        "profile_prefix must be 1-128 ASCII characters, start with a letter or number, and \
         contain only letters, numbers, '.', '_', or '-'"
    )]
    InvalidProfilePrefix,
    /// A worker's `stage_weights` failed; the next weight update must stage
    /// again first.
    #[error(
        "stage_weights failed on {failed_workers} worker(s): {first_error}. \
         Call stage_weights again before the next update."
    )]
    StagingFailed {
        failed_workers: usize,
        first_error: String,
    },
    #[error("utility call `{method}` failed (call_id={call_id}): {message}")]
    UtilityCallFailed {
        method: String,
        call_id: UtilityCallId,
        message: String,
    },
    #[error("utility call `{method}` returned an invalid result (call_id={call_id}): {message}")]
    UtilityResultDecode {
        method: String,
        call_id: UtilityCallId,
        message: String,
    },
    #[error("utility call `{method}` closed unexpectedly (call_id={call_id})")]
    UtilityCallClosed { method: String, call_id: u64 },
    #[error("utility call `{method}` returned inconsistent results across engines: {values}")]
    InconsistentUtilityResults { method: String, values: String },

    /// A special variant to allow cloning the same error.
    #[error(transparent)]
    Shared(Arc<Self>),
}
