// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The request size limit, shared by the OpenAI frontend and the render server.

use clap::Args;
use serde::Deserialize;
use vllm_server::DEFAULT_REQUEST_BODY_LIMIT_BYTES;

/// The request size limit, shared by the OpenAI frontend and the render server.
#[derive(Clone, Debug, Default, Args, PartialEq, Eq, Deserialize)]
pub struct RequestBodyArgs {
    /// Maximum size in bytes of an HTTP request body and of a gRPC request
    /// message (default 32 MiB); `0` removes the limit, like the Python
    /// frontend, which has none. It is set only through
    /// `VLLM_HTTP_MAX_REQUEST_BODY_SIZE`.
    #[arg(
        long,
        hide = true,
        env = "VLLM_HTTP_MAX_REQUEST_BODY_SIZE",
        value_parser = parse_byte_count
    )]
    #[serde(default)]
    pub http_max_request_body_size: Option<usize>,
}

impl RequestBodyArgs {
    /// The limit in bytes, or `None` for no limit.
    pub fn limit_bytes(&self) -> Option<usize> {
        match self.http_max_request_body_size {
            None => Some(DEFAULT_REQUEST_BODY_LIMIT_BYTES),
            Some(0) => None,
            Some(limit) => Some(limit),
        }
    }
}

/// Parse a byte count environment variable as a non-negative decimal integer.
fn parse_byte_count(value: &str) -> Result<usize, String> {
    value.trim().parse().map_err(|_| format!("`{value}` is not a number of bytes"))
}
