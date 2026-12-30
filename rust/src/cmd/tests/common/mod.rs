// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Helpers shared by the `vllm-rs` integration tests.

use anyhow::Result;
use tokio::net::TcpSocket;

/// A loopback port held for a server process that binds it later.
pub struct ReservedPort {
    pub port: u16,
    _socket: Option<TcpSocket>,
}

impl ReservedPort {
    /// Reserve a free port until the returned value is dropped.
    ///
    /// The socket is bound but never listens. Linux then gives the port to no
    /// other socket that asks for any free port, while the server can still bind
    /// it by number because both sides set `SO_REUSEADDR`. Other systems refuse
    /// that second bind, so there the port is released right away and another
    /// process may take it first.
    pub fn new() -> Result<Self> {
        let socket = TcpSocket::new_v4()?;
        socket.set_reuseaddr(true)?;
        socket.bind(([127, 0, 0, 1], 0).into())?;
        Ok(Self {
            port: socket.local_addr()?.port(),
            _socket: cfg!(target_os = "linux").then_some(socket),
        })
    }
}
