// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Protobuf messages and gRPC clients and servers for vLLM's Inference, Control and KV event APIs.

tonic::include_proto!("vllm");

pub mod error_info;

/// Schema version of this crate, reported by servers as `ServerInfo.proto_version`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
