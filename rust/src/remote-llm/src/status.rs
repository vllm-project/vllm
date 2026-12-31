// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Generation errors as gRPC statuses, for the worker that sends them and the
//! [`GrpcLlm`](crate::GrpcLlm) that reads them.
//!
//! An error that the engine reports is marked with a `google.rpc.ErrorInfo`, so
//! that it can be told from one of the worker, a gateway or the transport:
//!
//! - `domain`: `vllm.ai`.
//! - `reason`: the engine's error code in upper case, or `ENGINE_ERROR` without
//!   one.
//! - `metadata`: `source` is `engine`, and `code` is the engine's error code,
//!   such as `engine_paused`, absent when the engine gave no detail.
//!   Cache failures carry a JSON array of `reasons` when available.

use std::collections::HashMap;

use thiserror_ext::AsReport as _;
use tonic::{Code, Status};
use tonic_types::{ErrorDetails, StatusExt as _};
use vllm_engine_core_client::protocol::output::RequestError;
use vllm_llm::{Error, FinishReason};

use crate::remote_error;

const DOMAIN: &str = "vllm.ai";
const SOURCE_KEY: &str = "source";
const ENGINE_SOURCE: &str = "engine";
const CODE_KEY: &str = "code";
const REASONS_KEY: &str = "reasons";

/// The status with which a worker ends a request that its engine failed.
pub fn engine_error_to_status(error: Option<&RequestError>) -> Status {
    let (grpc_code, message) = match error {
        Some(error) if error.is_validation_error() => (Code::InvalidArgument, &*error.message),
        Some(error) if error.retryable => (Code::Unavailable, &*error.message),
        Some(error) => (Code::Internal, &*error.message),
        None => (Code::Internal, "engine failed during generation"),
    };
    let mut metadata = HashMap::from([(SOURCE_KEY.to_owned(), ENGINE_SOURCE.to_owned())]);
    metadata.extend(error.map(|error| (CODE_KEY.to_owned(), error.code.clone())));
    if let Some(error) = error
        && error.code == RequestError::CACHE_LOAD_FAILED
        && !error.reasons.is_empty()
    {
        metadata.insert(
            REASONS_KEY.to_owned(),
            serde_json::to_string(&error.reasons).unwrap(),
        );
    }
    let reason = error.map_or("engine_error", |error| &error.code).to_ascii_uppercase();
    let details = ErrorDetails::with_error_info(reason, DOMAIN, metadata);
    Status::with_error_details(grpc_code, message, details)
}

/// The finish of a request that the worker's engine failed, or `None` if the
/// status reports another failure, such as a lost connection.
pub(crate) fn engine_error_from_status(status: &Status) -> Option<FinishReason> {
    let mut info = status.get_details_error_info()?;
    if info.domain != DOMAIN
        || info.metadata.get(SOURCE_KEY).map(String::as_str) != Some(ENGINE_SOURCE)
    {
        return None;
    }
    let error = info.metadata.remove(CODE_KEY).map(|code| {
        let reasons = if code == RequestError::CACHE_LOAD_FAILED {
            info.metadata
                .get(REASONS_KEY)
                .and_then(|value| serde_json::from_str(value).ok())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        Box::new(RequestError {
            reasons,
            code,
            message: status.message().to_owned(),
            retryable: status.code() == Code::Unavailable,
        })
    });
    Some(FinishReason::Error(error))
}

/// Map a worker's gRPC status to an [`Error`] that carries the worker's
/// error chain as is. Redacting it for clients is up to the HTTP layer.
pub(crate) fn status_to_llm_error(status: Status) -> Error {
    let code = status.code();
    let message = StatusChain(&status).to_report_string();
    match code {
        // The worker's own message, as a local request error would read.
        Code::InvalidArgument | Code::OutOfRange | Code::FailedPrecondition => {
            Error::RemoteInvalidRequest { message }
        }
        Code::Unavailable | Code::ResourceExhausted => Error::Unavailable { message },
        // Every other code becomes an internal error; keep it in the text.
        _ => remote_error(format!("{code:?}: {message}")),
    }
}

/// A gRPC status as an error chain: the status message, then the local
/// transport error, if any, that produced the status. Unlike `Status`'s own
/// `Display`, it leaves out tonic's `code: '...', message: "..."` framing.
/// The message is optional on the wire; without one, the code's description
/// stands in.
#[derive(Debug)]
struct StatusChain<'a>(&'a Status);

impl std::fmt::Display for StatusChain<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.message() {
            "" => f.write_str(self.0.code().description()),
            message => f.write_str(message),
        }
    }
}

impl std::error::Error for StatusChain<'_> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        std::error::Error::source(self.0)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn only_engine_errors_are_read_back() {
        let error = |code: &str, retryable| {
            Some(RequestError {
                code: code.to_owned(),
                message: "message".to_owned(),
                retryable,
                reasons: vec![],
            })
        };
        for error in [
            None,
            error(RequestError::VALIDATION_ERROR, false),
            error("engine_paused", true),
            error("engine_bug", false),
        ] {
            let status = engine_error_to_status(error.as_ref());
            assert_eq!(
                engine_error_from_status(&status),
                Some(FinishReason::Error(error.map(Box::new)))
            );
        }

        // The worker's own `ErrorInfo` shares the domain.
        let details = ErrorDetails::with_error_info("PAYLOAD_TOO_LARGE", DOMAIN, HashMap::new());
        for status in [
            Status::with_error_details(Code::ResourceExhausted, "too large", details),
            Status::unavailable("connection reset"),
        ] {
            assert_eq!(engine_error_from_status(&status), None);
        }
    }

    #[test]
    fn only_cache_failures_with_reasons_send_reasons() {
        for (code, reasons) in [
            (
                RequestError::VALIDATION_ERROR,
                vec!["KV_LOAD_FAILED".into()],
            ),
            (RequestError::CACHE_LOAD_FAILED, vec![]),
        ] {
            let error = RequestError {
                code: code.into(),
                message: "request failed".into(),
                retryable: false,
                reasons,
            };
            let status = engine_error_to_status(Some(&error));
            let info = status.get_details_error_info().unwrap();
            assert!(!info.metadata.contains_key(REASONS_KEY));
        }
    }

    /// The worker's message passes through without tonic's framing, after
    /// the gRPC code when the code has no error kind of its own; a status
    /// without a message reads as its code's description, and one made from a
    /// local transport error keeps that error's chain.
    #[test]
    fn status_errors_carry_the_worker_chain() {
        let mut local = Status::unknown("transport error");
        local.set_source(Arc::new(std::io::Error::other("connection reset by peer")));
        let statuses = [
            Status::internal("failed to collect: engine failed during generation"),
            Status::deadline_exceeded("request timed out"),
            Status::invalid_argument("top_p must be in (0, 1]."),
            Status::unavailable("worker stopped"),
            Status::invalid_argument(""),
            local,
        ];
        let rendered = statuses
            .into_iter()
            .map(|status| status_to_llm_error(status).to_report_string())
            .collect::<Vec<_>>();
        assert_eq!(
            rendered,
            [
                "remote error: Internal: failed to collect: engine failed during generation",
                "remote error: DeadlineExceeded: request timed out",
                "top_p must be in (0, 1].",
                "unavailable: worker stopped",
                "Client specified an invalid argument",
                "remote error: Unknown: transport error: connection reset by peer",
            ]
        );
    }
}
