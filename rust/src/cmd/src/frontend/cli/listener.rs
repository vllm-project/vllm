// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use clap::Args;
use vllm_server::HttpListenerMode;

/// Addresses that a frontend binding its own sockets listens on.
#[derive(Clone, Debug, Args, PartialEq, Eq)]
pub struct ListenerArgs {
    /// HTTP bind host for the OpenAI-compatible server.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// HTTP bind port for the OpenAI-compatible server.
    #[arg(long, default_value_t = 8000)]
    pub port: u16,
    /// Unix domain socket path. If set, host and port arguments are ignored.
    #[arg(long)]
    pub uds: Option<String>,
    /// TCP port for the gRPC Inference service, and Control, KvEvents and
    /// IterationDetails when the server drives engine-core. When not set, no
    /// gRPC server is started.
    #[arg(long)]
    pub grpc_port: Option<u16>,
}

impl ListenerArgs {
    /// Where the HTTP server listens.
    pub fn http_listener_mode(&self) -> HttpListenerMode {
        match &self.uds {
            Some(path) => HttpListenerMode::BindUnix { path: path.clone() },
            None => HttpListenerMode::BindTcp {
                host: self.host.clone(),
                port: self.port,
            },
        }
    }

    /// Where the gRPC server listens, or `None` to start none.
    pub fn grpc_listener_mode(&self) -> Option<HttpListenerMode> {
        // gRPC follows the HTTP TCP host. With a Unix socket it defaults to IPv4
        // loopback rather than all interfaces, so the side-car is never
        // accidentally network-exposed.
        self.grpc_port.map(|port| HttpListenerMode::BindTcp {
            host: match self.uds {
                Some(_) => "127.0.0.1".to_string(),
                None => self.host.clone(),
            },
            port,
        })
    }
}
