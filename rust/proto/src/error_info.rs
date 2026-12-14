// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `google.rpc.ErrorInfo` on a gRPC status, the standard way to give an error
//! a reason that clients read without parsing its message.

use std::collections::HashMap;

use prost::Message as _;
use tonic::{Code, Status};

const ERROR_INFO_TYPE_URL: &str = "type.googleapis.com/google.rpc.ErrorInfo";

/// Domain of the reasons that vLLM servers report.
pub const ERROR_DOMAIN: &str = "vllm";

/// Metadata key of the caller's render fingerprint on a `vllm.Inference`
/// request, and of the server's own on its response.
pub const RENDER_FINGERPRINT_METADATA_KEY: &str = "x-render-fingerprint";

/// Reason of a request rejected because the caller's render fingerprint does
/// not match the server's.
pub const RENDER_FINGERPRINT_MISMATCH: &str = "RENDER_FINGERPRINT_MISMATCH";

/// Reason of a request rejected because it carries no render fingerprint and
/// the server requires one.
pub const RENDER_FINGERPRINT_REQUIRED: &str = "RENDER_FINGERPRINT_REQUIRED";

/// Reason of a request rejected because its render fingerprint is malformed.
pub const RENDER_FINGERPRINT_INVALID: &str = "RENDER_FINGERPRINT_INVALID";

/// `google.rpc.Status`, the payload of the `grpc-status-details-bin` trailer.
#[derive(Clone, PartialEq, prost::Message)]
struct RpcStatus {
    #[prost(int32, tag = "1")]
    code: i32,
    #[prost(string, tag = "2")]
    message: String,
    #[prost(message, repeated, tag = "3")]
    details: Vec<prost_types::Any>,
}

/// `google.rpc.ErrorInfo`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct ErrorInfo {
    #[prost(string, tag = "1")]
    pub reason: String,
    #[prost(string, tag = "2")]
    pub domain: String,
    #[prost(map = "string, string", tag = "3")]
    pub metadata: HashMap<String, String>,
}

/// A status that carries an [`ErrorInfo`] with `reason` in the vLLM domain.
pub fn status_with_reason(
    code: Code,
    message: impl Into<String>,
    reason: &str,
    metadata: impl IntoIterator<Item = (String, String)>,
) -> Status {
    let message = message.into();
    let info = ErrorInfo {
        reason: reason.to_owned(),
        domain: ERROR_DOMAIN.to_owned(),
        metadata: metadata.into_iter().collect(),
    };
    let details = RpcStatus {
        code: code as i32,
        message: message.clone(),
        details: vec![prost_types::Any {
            type_url: ERROR_INFO_TYPE_URL.to_owned(),
            value: info.encode_to_vec(),
        }],
    };
    Status::with_details(code, message, details.encode_to_vec().into())
}

/// The [`ErrorInfo`] that `status` carries, if any.
pub fn error_info(status: &Status) -> Option<ErrorInfo> {
    let details = RpcStatus::decode(status.details()).ok()?;
    (details.details.iter())
        .find(|detail| detail.type_url == ERROR_INFO_TYPE_URL)
        .and_then(|detail| ErrorInfo::decode(detail.value.as_slice()).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reason_survives_the_status_details() {
        let status = status_with_reason(
            Code::FailedPrecondition,
            "mismatch",
            "RENDER_FINGERPRINT_MISMATCH",
            [("expected".to_owned(), "rf1:aa:x".to_owned())],
        );

        let info = error_info(&status).expect("error info");
        assert_eq!(info.reason, "RENDER_FINGERPRINT_MISMATCH");
        assert_eq!(info.domain, ERROR_DOMAIN);
        assert_eq!(info.metadata["expected"], "rf1:aa:x");
        assert_eq!(error_info(&Status::failed_precondition("plain")), None);
    }
}
