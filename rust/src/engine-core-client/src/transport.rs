// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::ops::{Deref, Range};
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixListener as StdUnixListener;
use std::time::Duration;

use bytes::Bytes;
use enum_as_inner::EnumAsInner;
use futures::StreamExt as _;
use thiserror_ext::AsReport;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tracing::{debug, error, info, trace, warn};
use zeromq::prelude::{Socket, SocketRecv, SocketSend};
use zeromq::util::PeerIdentity;
use zeromq::{
    Endpoint, PullSocket, RouterRecvHalf, RouterSendHalf, RouterSocket, SocketEvent, ZmqError,
    ZmqMessage,
};

use crate::coordinator::CoordinatorBootstrap;
use crate::error::{
    Error, IntoIo as _, IntoSocket as _, Result, bail_unexpected_handshake_message,
};
use crate::protocol::handshake::{
    DataParallelRendezvous, EngineCoreReadyResponse, HandshakeAddresses, HandshakeInitMessage,
    HandshakeParallelConfig, ReadyMessage,
};
use crate::protocol::output::EngineCoreOutputs;
use crate::protocol::{decode_msgpack, encode_msgpack};

mod dp_rendezvous;

/// Dedicated single-frame sentinel emitted by Python `EngineCoreProc` when the
/// engine dies.
pub const ENGINE_CORE_DEAD_SENTINEL: &[u8] = b"ENGINE_CORE_DEAD";

/// Opaque routing identity of one engine on the frontend transport.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngineId(Bytes);

impl Debug for EngineId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Display the engine id as a hex string for easier debugging.
        write!(f, "EngineId({})", hex::encode(&self.0))
    }
}

impl EngineId {
    /// Convert the engine id into a ZMQ frame for sending.
    pub fn to_frame(&self) -> Bytes {
        self.0.clone()
    }

    /// Convert the engine id into a ZMQ frame for sending.
    pub fn into_frame(self) -> Bytes {
        self.0
    }

    /// Parse the Python-compatible engine index encoded in the routing
    /// identity.
    ///
    /// Python `EngineCoreProc` currently uses a two-byte little-endian engine
    /// index as its ROUTER/DEALER identity. Coordinator control messages
    /// such as `START_DP_WAVE(exclude_engine_index)` need that engine-side
    /// index rather than any frontend-local ordering.
    pub fn engine_index(&self) -> Option<u32> {
        if self.len() != 2 {
            return None;
        }
        Some(u16::from_le_bytes([self[0], self[1]]) as u32)
    }

    /// Construct an engine id from the Python-compatible engine index encoding
    /// (two-byte little-endian).
    pub fn from_engine_index(value: u16) -> Self {
        Self(Bytes::copy_from_slice(&value.to_le_bytes()))
    }
}

impl Deref for EngineId {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.0.as_ref()
    }
}

impl From<Vec<u8>> for EngineId {
    fn from(value: Vec<u8>) -> Self {
        Self(Bytes::from(value))
    }
}

impl<const N: usize> From<&[u8; N]> for EngineId {
    fn from(value: &[u8; N]) -> Self {
        Self(Bytes::copy_from_slice(value))
    }
}

impl TryFrom<EngineId> for PeerIdentity {
    type Error = ZmqError;

    fn try_from(value: EngineId) -> std::result::Result<Self, Self::Error> {
        PeerIdentity::try_from(value.into_frame())
    }
}

/// Receiver of a socket's monitor events, as returned by `Socket::monitor`.
pub type SocketEventReceiver = futures::channel::mpsc::Receiver<SocketEvent>;

/// Per-engine handshake result collected while bootstrapping one shared
/// transport.
#[derive(Clone, Debug)]
pub struct ConnectedEngine {
    /// The identity of the connected engine.
    pub engine_id: EngineId,
    /// Post-initialization configuration received from the engine on the input
    /// socket registration message.
    pub ready_response: EngineCoreReadyResponse,
}

/// Represents the connected shared transport plus all registered engines after
/// a successful multi-engine startup handshake.
pub struct ConnectedTransport {
    /// The local address of the shared input socket that all engines connect to
    /// for receiving requests.
    pub input_address: String,
    /// The local address of the shared output socket that all engines connect
    /// to for sending responses.
    pub output_address: String,
    /// All engines connected through the startup handshake.
    pub engines: Vec<ConnectedEngine>,
    /// Optional engine-facing coordinator transport used for in-process wave
    /// coordination.
    pub coordinator: Option<CoordinatorBootstrap>,

    /// The sending half of the shared input socket.
    pub input_send: RouterSendHalf,
    /// The receiving half of the shared input socket, polled by
    /// [`run_input_watch_loop`] to notice engines that disconnect.
    pub input_recv: RouterRecvHalf,
    /// Events of the shared input socket, which report disconnected engines.
    pub input_events: SocketEventReceiver,
    /// The shared output socket for receiving responses from all engines.
    pub output_socket: PullSocket,
}

#[derive(Clone, Debug, EnumAsInner)]
enum EngineStartupState {
    HelloReceived,
    ReadyReceived,
}

/// Connect to one or more engines through the startup handshake protocol,
/// returning the shared data-plane transport plus the registered engines.
///
/// The frontend connects to the engines of DP ranks `[engine_start_index,
/// engine_start_index + engine_count)`. The frontend whose range starts at
/// rank 0 handshakes with all `data_parallel_size` engines: in hybrid or external DP LB, engines of other
/// ranks fetch the coordinator addresses and the DP rendezvous here and take
/// their input/output addresses from their own frontend. Other frontends
/// handshake only with their own engines.
pub async fn connect_handshake(
    handshake_address: &str,
    engine_start_index: u32,
    engine_count: usize,
    data_parallel_size: usize,
    local_host: &str,
    local_input_address: Option<&str>,
    local_output_address: Option<&str>,
    enable_inproc_coordinator: bool,
    assign_kv_event_addresses: bool,
    ready_timeout: Option<Duration>,
) -> Result<ConnectedTransport> {
    if engine_count == 0 {
        bail_unexpected_handshake_message!("expected engine_count >= 1");
    }
    let handshake_count = if engine_start_index == 0 {
        data_parallel_size
    } else {
        engine_count
    };

    info!(
        engine_start_index,
        engine_count, handshake_count, handshake_address, "waiting for engines to connect"
    );

    // 1. Bind shared local input/output sockets first so every engine receives the same data-plane
    //    addresses during handshake.
    debug!(
        local_host,
        ?ready_timeout,
        engine_count,
        "binding shared transport sockets"
    );
    let (input_address, mut input_socket, output_address, output_socket) =
        bind_local_sockets(local_host, local_input_address, local_output_address).await?;
    let input_events = input_socket.monitor();
    info!(%input_address, %output_address, "bound local transport sockets");

    let mut coordinator = if enable_inproc_coordinator {
        Some(CoordinatorBootstrap::bind(local_host).await?)
    } else {
        None
    };
    // Coordinated (MoE) DP ranks form cross-rank process groups and need one
    // rendezvous; the in-process coordinator runs exactly in that case.
    let parallel_config = HandshakeParallelConfig {
        data_parallel_rendezvous: enable_inproc_coordinator
            .then(|| DataParallelRendezvous::allocate(local_host, data_parallel_size))
            .transpose()?,
    };

    // 2. Bind the shared handshake socket once. All engines connect to this socket with their own
    //    identities, and startup order does not matter.
    let mut handshake_socket = RouterSocket::new();
    handshake_socket.bind_named("handshake", handshake_address).await?;

    let mut engines = BTreeMap::new();
    // A frontend serving a subset of the DP ranks knows which engines may join:
    // every rank for rank 0, its own ranks otherwise.
    let own_ranks = engine_start_index..engine_start_index + engine_count as u32;
    let handshake_ranks = if engine_start_index == 0 {
        0..data_parallel_size as u32
    } else {
        own_ranks.clone()
    };

    // 3. Receive HELLO from every engine and send a matching INIT. When coordinator mode is
    //    enabled, the engines will not emit READY until the coordinator barrier below completes.
    while engines.len() < handshake_count {
        debug!(
            handshake_address,
            connected = engines.len(),
            waiting_for = handshake_count,
            "waiting for engine HELLO"
        );
        let message = within_ready_timeout(ready_timeout, handshake_socket.recv(), |timeout| {
            Error::HandshakeTimeout {
                stage: "HELLO".into(),
                timeout,
            }
        })
        .await??;
        let (engine_id, handshake_message) = decode_handshake_message(message, None)?;
        match handshake_message.status.as_deref() {
            Some("HELLO") => {
                if engines.contains_key(&engine_id) {
                    bail_unexpected_handshake_message!(
                        "duplicate engine id {engine_id:?} observed during startup handshake"
                    );
                }
                debug!(handshake_address, ?engine_id, "received HELLO from engine");
                if engine_count < data_parallel_size {
                    validate_partitioned_engine(
                        &engine_id,
                        &handshake_message,
                        &handshake_ranks,
                        &own_ranks,
                    )?;
                }

                send_init_message(
                    &mut handshake_socket,
                    &engine_id,
                    &input_address,
                    &output_address,
                    assign_kv_event_addresses
                        .then(|| kv_event_address(local_input_address, engines.len())),
                    coordinator.as_ref(),
                    &parallel_config,
                )
                .await?;
                debug!(handshake_address, ?engine_id, "sent INIT to engine");

                engines.insert(engine_id.clone(), EngineStartupState::HelloReceived);
            }
            Some("READY") => {
                if coordinator.is_some() {
                    bail_unexpected_handshake_message!(
                        "received READY for engine id {engine_id:?} before coordinator startup gate completed"
                    );
                }
                let state = match engines.get_mut(&engine_id) {
                    Some(state) if !state.is_ready_received() => state,
                    _ => {
                        bail_unexpected_handshake_message!(
                            "received READY for unexpected or duplicate engine id {engine_id:?}"
                        );
                    }
                };
                debug!(
                    handshake_address,
                    ?engine_id,
                    ?handshake_message,
                    "received overlapping READY from engine during HELLO phase"
                );
                *state = EngineStartupState::ReadyReceived;
            }
            other => {
                bail_unexpected_handshake_message!("unexpected handshake status {other:?}");
            }
        }
    }

    // 4. Optional coordinator startup gate. Without coordinator there is nothing to do.
    if let Some(coordinator) = coordinator.as_mut() {
        coordinator.wait_for_startup_gate(handshake_count, ready_timeout).await?;
    }

    // 5. After the optional gate has opened, every engine may now send READY. Only coordinated
    //    (MoE) DP ranks share collectives, so only they must agree on the parallel config.
    let mut parallel_config_hash = None;
    while engines.values().any(|state| !state.is_ready_received()) {
        debug!(
            handshake_address,
            connected = engines.len(),
            ready = engines.values().filter(|state| state.is_ready_received()).count(),
            waiting_for = handshake_count,
            "waiting for engine READY"
        );
        let message = within_ready_timeout(ready_timeout, handshake_socket.recv(), |timeout| {
            Error::HandshakeTimeout {
                stage: "READY".into(),
                timeout,
            }
        })
        .await??;
        let (engine_id, handshake_message) = decode_handshake_message(message, None)?;
        match handshake_message.status.as_deref() {
            Some("READY") => {
                let state = match engines.get_mut(&engine_id) {
                    Some(state) if !state.is_ready_received() => state,
                    _ => {
                        bail_unexpected_handshake_message!(
                            "received READY for unexpected or duplicate engine id {engine_id:?}"
                        );
                    }
                };
                debug!(
                    handshake_address,
                    ?engine_id,
                    ?handshake_message,
                    "received READY from engine"
                );
                if enable_inproc_coordinator {
                    check_parallel_config_hash(
                        &mut parallel_config_hash,
                        &engine_id,
                        &handshake_message,
                    )?;
                }
                *state = EngineStartupState::ReadyReceived;
            }
            Some("HELLO") => {
                bail_unexpected_handshake_message!(
                    "received duplicate HELLO for engine id {engine_id:?} after INIT phase completed"
                );
            }
            other => {
                bail_unexpected_handshake_message!("unexpected handshake status {other:?}");
            }
        }
    }

    // 6. Wait for this frontend's engines to connect to the shared input socket and register
    //    themselves. A frontend owning a subset of the DP ranks selects them by engine index.
    let engine_ids: Vec<_> = if engine_count == data_parallel_size {
        engines.into_keys().collect()
    } else {
        let engine_range = engine_start_index..engine_start_index + engine_count as u32;
        let engine_ids: Vec<_> = engines
            .into_keys()
            .filter(|engine_id| engine_id.engine_index().is_some_and(|i| engine_range.contains(&i)))
            .collect();
        if engine_ids.len() != engine_count {
            bail_unexpected_handshake_message!(
                "expected {engine_count} engines of DP ranks {engine_range:?} to handshake, got {}",
                engine_ids.len()
            );
        }
        engine_ids
    };
    let engines =
        wait_for_input_registrations(&mut input_socket, engine_ids, ready_timeout).await?;
    debug!(
        engine_count = engines.len(),
        "all engines registered on shared input socket"
    );

    info!(engine_count = engines.len(), "engines connected");

    let (input_send, input_recv) = input_socket.split();

    Ok(ConnectedTransport {
        input_address,
        output_address,
        input_send,
        input_recv,
        input_events,
        output_socket,
        engines,
        coordinator,
    })
}

/// Bind to Python-supplied frontend transport addresses and wait for
/// already-initialized engines to register themselves on the input socket.
///
/// This path mirrors Python's externally managed `AsyncMPClient` bootstrap
/// model: the addresses are already fixed by the supervisor, and engine
/// identities are synthesized from contiguous rank order instead of being
/// discovered through a Rust-owned handshake.
pub async fn connect_bootstrapped(
    input_listener_fd: RawFd,
    output_listener_fd: RawFd,
    engine_start_index: u32,
    engine_count: usize,
    ready_timeout: Option<Duration>,
) -> Result<ConnectedTransport> {
    if engine_count == 0 {
        bail_unexpected_handshake_message!("expected engine_count >= 1");
    }
    let engine_start_index =
        u16::try_from(engine_start_index).map_err(|_| Error::UnexpectedHandshakeMessage {
            message: "engine_start_index exceeds the two-byte engine identity limit".to_string(),
        })?;
    let engine_end_index =
        usize::from(engine_start_index).checked_add(engine_count).ok_or_else(|| {
            Error::UnexpectedHandshakeMessage {
                message: "engine_start_index + engine_count overflows".to_string(),
            }
        })?;
    if engine_end_index > usize::from(u16::MAX) + 1 {
        return Err(Error::UnexpectedHandshakeMessage {
            message: "engine_start_index + engine_count exceeds the two-byte engine identity limit"
                .to_string(),
        });
    }

    let mut input_socket = RouterSocket::new();
    let input_address = input_socket.bind_inherited("input", input_listener_fd).await?.to_string();
    let input_events = input_socket.monitor();

    let mut output_socket = PullSocket::new();
    let output_address =
        output_socket.bind_inherited("output", output_listener_fd).await?.to_string();

    let engines = wait_for_input_registrations(
        &mut input_socket,
        (0..engine_count).map(|offset| {
            let offset = u16::try_from(offset).expect("validated engine offset fits u16");
            EngineId::from_engine_index(engine_start_index + offset)
        }),
        ready_timeout,
    )
    .await?;
    info!(
        engine_count = engines.len(),
        "bootstrapped engines connected"
    );

    let (input_send, input_recv) = input_socket.split();

    Ok(ConnectedTransport {
        input_address,
        output_address,
        engines,
        coordinator: None,
        input_send,
        input_recv,
        input_events,
        output_socket,
    })
}

/// Socket setup operations whose errors name the socket's role and the endpoint
/// or descriptor it acted on.
#[easy_ext::ext(NamedSocketExt)]
pub(crate) impl<S: Socket> S {
    /// Bind the `role` socket at `endpoint`, returning the bound endpoint.
    async fn bind_named(&mut self, role: &str, endpoint: &str) -> Result<Endpoint> {
        self.bind(endpoint)
            .await
            .into_socket_with(|| format!("failed to bind {role} socket at {endpoint}"))
    }

    /// Bind the `role` socket on the inherited listener `fd`, taking ownership
    /// of the descriptor, and return the bound endpoint.
    async fn bind_inherited(&mut self, role: &str, fd: RawFd) -> Result<Endpoint> {
        let listener = adopt_listener(role, fd)?;
        self.bind_listener(listener).await.into_socket_with(|| {
            format!("failed to bind {role} socket to inherited listener fd {fd}")
        })
    }

    /// Connect the `role` socket to `endpoint`.
    async fn connect_named(&mut self, role: &str, endpoint: &str) -> Result<()> {
        self.connect(endpoint)
            .await
            .into_socket_with(|| format!("failed to connect {role} socket to {endpoint}"))
    }
}

/// Adopt the inherited listener `fd` for the socket of `role`.
fn adopt_listener(role: &str, fd: RawFd) -> Result<zeromq::Listener> {
    if fd < 0 || unsafe { libc::fcntl(fd, libc::F_GETFD) } < 0 {
        return Err(Error::InvalidClientConfig {
            message: format!("inherited {role} ZMQ listener fd {fd} is not open"),
        });
    }

    // SAFETY: Python's Popen(pass_fds) gives the frontend its own descriptor.
    // The bootstrapped startup path calls this function once per descriptor,
    // transferring ownership to the listener constructed below.
    let socket: socket2::Socket = unsafe { OwnedFd::from_raw_fd(fd) }.into();
    // `Socket::domain` (SO_DOMAIN) exists only on Linux, Android, FreeBSD and
    // Fuchsia; the bound address carries the family on every platform.
    let domain = socket
        .local_addr()
        .into_io_with(|| format!("failed to inspect inherited {role} listener fd {fd}"))?
        .domain();

    if domain == socket2::Domain::IPV4 || domain == socket2::Domain::IPV6 {
        let listener: std::net::TcpListener = socket.into();
        return Ok(listener.into());
    }
    if domain == socket2::Domain::UNIX {
        let listener: StdUnixListener = socket.into();
        return Ok(listener.into());
    }

    Err(Error::InvalidClientConfig {
        message: format!("unsupported domain {domain:?} of inherited {role} listener fd {fd}"),
    })
}

/// Await one startup stage, failing with the error `on_timeout` builds if
/// `ready_timeout` is set and elapses first.
pub(crate) async fn within_ready_timeout<T>(
    ready_timeout: Option<Duration>,
    future: impl Future<Output = T>,
    on_timeout: impl FnOnce(Duration) -> Error,
) -> Result<T> {
    let Some(ready_timeout) = ready_timeout else {
        return Ok(future.await);
    };
    timeout(ready_timeout, future).await.map_err(|_| on_timeout(ready_timeout))
}

/// Bind new input and output sockets.
async fn bind_local_sockets(
    local_host: &str,
    local_input_address: Option<&str>,
    local_output_address: Option<&str>,
) -> Result<(String, RouterSocket, String, PullSocket)> {
    let mut input_socket = RouterSocket::new();
    let input_bind_address = local_input_address
        .map(str::to_owned)
        .unwrap_or_else(|| format!("tcp://{local_host}:0"));
    let input_address = input_socket.bind_named("input", &input_bind_address).await?.to_string();

    let mut output_socket = PullSocket::new();
    let output_bind_address = local_output_address
        .map(str::to_owned)
        .unwrap_or_else(|| format!("tcp://{local_host}:0"));
    let output_address =
        output_socket.bind_named("output", &output_bind_address).await?.to_string();

    Ok((input_address, input_socket, output_address, output_socket))
}

/// Decode a handshake message and validate its structure and identity.
fn decode_handshake_message(
    message: ZmqMessage,
    expected_id: Option<&EngineId>,
) -> Result<(EngineId, ReadyMessage)> {
    if message.len() != 2 {
        bail_unexpected_handshake_message!("expected 2 frames, got {}", message.len());
    }

    let frames = message.into_vec();
    let actual_id = EngineId(frames[0].clone());
    if let Some(expected_id) = expected_id
        && actual_id != *expected_id
    {
        return Err(Error::UnexpectedHandshakeIdentity {
            expected: expected_id.to_vec(),
            actual: actual_id.to_vec(),
        });
    }

    let handshake_message: ReadyMessage = decode_msgpack(&frames[1])?;
    Ok((actual_id, handshake_message))
}

/// Check that an engine joining a frontend that serves a subset of the DP ranks
/// is one of the expected ranks, and that an engine of another node's rank
/// joins through its own frontend, not headless, as hybrid and external DP LB
/// require.
fn validate_partitioned_engine(
    engine_id: &EngineId,
    hello: &ReadyMessage,
    handshake_ranks: &Range<u32>,
    own_ranks: &Range<u32>,
) -> Result<()> {
    let Some(rank) = engine_id.engine_index().filter(|rank| handshake_ranks.contains(rank)) else {
        bail_unexpected_handshake_message!(
            "engine {engine_id:?} is not one of the expected DP ranks {handshake_ranks:?}"
        );
    };
    if !own_ranks.contains(&rank) && hello.headless == Some(true) {
        bail_unexpected_handshake_message!(
            "the engine of DP rank {rank} joined headless; in hybrid or external DP LB every node runs its own frontend"
        );
    }
    Ok(())
}

/// Check that every engine reports the same `parallel_config_hash`. Engines
/// from launchers that disagree would otherwise pass startup and hang in a
/// cross-rank collective.
fn check_parallel_config_hash(
    expected: &mut Option<String>,
    engine_id: &EngineId,
    ready: &ReadyMessage,
) -> Result<()> {
    let Some(hash) = &ready.parallel_config_hash else {
        return Ok(());
    };
    match expected {
        None => *expected = Some(hash.clone()),
        Some(expected) if expected != hash => bail_unexpected_handshake_message!(
            "engine {engine_id:?} reports parallel config hash {hash}, but other engines report {expected}; launch every DP rank with the same parallel config"
        ),
        Some(_) => {}
    }
    Ok(())
}

/// Private KV event address for the `index`-th engine to bind: next to the
/// local IPC input socket when the engines share this node, and on the
/// engine's own node otherwise, which it reports back once bound.
fn kv_event_address(local_input_address: Option<&str>, index: usize) -> String {
    match local_input_address.filter(|address| address.starts_with("ipc://")) {
        Some(input) => format!("{input}-kv{index}"),
        None => "tcp://*:0".to_string(),
    }
}

/// Send an INIT message to the engine with the local socket addresses for the
/// engine to connect to, using the handshake socket.
async fn send_init_message(
    handshake_socket: &mut RouterSocket,
    engine_id: &EngineId,
    input_address: &str,
    output_address: &str,
    kv_events: Option<String>,
    coordinator: Option<&CoordinatorBootstrap>,
    parallel_config: &HandshakeParallelConfig,
) -> Result<()> {
    let init_message = HandshakeInitMessage {
        addresses: HandshakeAddresses {
            inputs: vec![input_address.to_string()],
            outputs: vec![output_address.to_string()],
            coordinator_input: coordinator.map(|c| c.input_address.clone()),
            coordinator_output: coordinator.map(|c| c.output_address.clone()),
            frontend_stats_publish_address: coordinator.map(|c| c.frontend_publish_address.clone()),
            kv_events,
        },
        parallel_config: parallel_config.clone(),
    };
    let payload = encode_msgpack(&init_message)?;
    let message = ZmqMessage::try_from(vec![engine_id.to_frame(), Bytes::from(payload)])
        .expect("handshake router messages must contain identity and payload");
    handshake_socket.send(message).await?;
    Ok(())
}

/// Receive the input registration message from each engine and validate its
/// identity.
///
/// Each registration contains 2 frames: `[identity, ready-payload]`.
///
/// Since vLLM commit `c8d98f81f676552c263f35bbde55e6edbe81b4e8` ("[Core]
/// Simplify API server handshake"), the payload is a msgpack-encoded
/// [`EngineCoreReadyResponse`] carrying post-initialization values such as
/// `max_model_len`.
async fn wait_for_input_registrations(
    input_socket: &mut RouterSocket,
    expected_engines: impl IntoIterator<Item = EngineId>,
    ready_timeout: Option<Duration>,
) -> Result<Vec<ConnectedEngine>> {
    let expected_engines = expected_engines.into_iter().collect::<Vec<_>>();
    let mut pending = expected_engines.iter().cloned().collect::<BTreeSet<_>>();
    let mut ready_responses = BTreeMap::new();

    while !pending.is_empty() {
        let registration = within_ready_timeout(ready_timeout, input_socket.recv(), |timeout| {
            Error::InputRegistrationTimeout { timeout }
        })
        .await??;

        if registration.len() != 2 {
            bail_unexpected_handshake_message!(
                "expected 2 frames for engine input registration, got {}",
                registration.len()
            );
        }

        let frames = registration.into_vec();
        let actual_id = EngineId(frames[0].clone());
        if !pending.remove(&actual_id) {
            bail_unexpected_handshake_message!(
                "received input registration for unexpected engine id {actual_id:?}"
            );
        }

        if frames[1].is_empty() {
            bail_unexpected_handshake_message!(
                "expected msgpack EngineCoreReadyResponse for engine input registration, got empty payload from engine id {actual_id:?}"
            );
        }

        // READY can contain sensitive metadata. Never dump its payload on error.
        let ready_response: EngineCoreReadyResponse =
            rmp_serde::from_slice(&frames[1]).map_err(|error| Error::Decode {
                target_type: std::any::type_name::<EngineCoreReadyResponse>(),
                message: error.to_string(),
            })?;
        debug!(
            ?actual_id,
            data_parallel_rank = ready_response.data_parallel_rank,
            "received input registration from engine"
        );
        ready_responses.insert(actual_id, ready_response);
    }

    Ok(expected_engines
        .into_iter()
        .map(|engine_id| {
            let ready_response = ready_responses
                .remove(&engine_id)
                .expect("every expected engine id has a decoded ready response");
            ConnectedEngine {
                engine_id,
                ready_response,
            }
        })
        .collect())
}

/// Send an encoded message to the engine through the input socket.
pub async fn send_message(
    input_send: &mut RouterSendHalf,
    engine_id: &EngineId,
    request_type: Bytes,
    payload: Bytes,
    aux_frames: Vec<Bytes>,
) -> Result<()> {
    let mut frames = Vec::with_capacity(3 + aux_frames.len());
    frames.extend([engine_id.to_frame(), request_type, payload]);
    frames.extend(aux_frames);
    let message =
        ZmqMessage::try_from(frames).expect("router messages must contain identity and payload");

    trace!(
        ?engine_id,
        frame_count = message.len(),
        "sending ZMQ message"
    );
    input_send.send(message).await?;
    Ok(())
}

/// Run the output loop to receive messages from the engine and send them to the
/// provided channel.
pub async fn run_output_loop(
    mut output_socket: PullSocket,
    tx: mpsc::Sender<Result<EngineCoreOutputs>>,
) {
    loop {
        let message = match output_socket.recv().await {
            Ok(message) => message,
            Err(error @ (ZmqError::Codec(_) | ZmqError::Network(_))) => {
                warn!(error = %error.as_report(), "output peer connection failed");
                continue;
            }
            Err(error) => {
                error!(error = %error.as_report(), "failed to receive output message");
                let _ = tx.send(Err(Error::Transport(error))).await;
                return;
            }
        };

        let frame_count = message.len();
        trace!(frame_count, "received output message");
        let frames = message.into_vec();
        let frame = frames.first().expect("output message must have at least one frame");
        let frame_len = frame.len();
        if frame.as_ref() == ENGINE_CORE_DEAD_SENTINEL {
            warn!("received ENGINE_CORE_DEAD sentinel from engine");
            let _ = tx.send(Err(Error::EngineCoreDead)).await;
            return;
        }
        let decoded = match EngineCoreOutputs::from_frames(&frames) {
            Ok(decoded) => {
                trace!(frame_len, outputs = ?decoded, "decoded output message");
                Ok(decoded)
            }
            Err(error) => {
                // If we fail to decode the message from the engine, notify the client but keep
                // the output loop running to continue processing future
                // messages from the engine.
                warn!(frame_len, error = %error.as_report(), "failed to decode output message");
                Err(error)
            }
        };

        if tx.send(decoded).await.is_err() {
            // If we fail to send the decoded message to the client, it's likely that the
            // client has shut down, so we should shut down the output loop as
            // well.
            warn!("output loop rx dropped, shutting down output loop");
            return;
        }
    }
}

/// Watch the shared input socket and report the first connected engine whose
/// connection closes as [`Error::EngineDisconnected`] on the output channel.
///
/// Every engine connects to the input socket under its own identity, and the
/// connection closes when the engine process exits for any reason. A killed
/// engine sends no [`ENGINE_CORE_DEAD_SENTINEL`], and the output socket neither
/// reports closed connections nor knows which engine a connection belongs to,
/// so this is how the client learns that such an engine is gone. The engine set
/// is fixed after startup, so losing any engine is fatal to the client, as the
/// sentinel is.
pub async fn run_input_watch_loop(
    mut input_recv: RouterRecvHalf,
    mut input_events: SocketEventReceiver,
    engine_ids: BTreeSet<EngineId>,
    tx: mpsc::Sender<Result<EngineCoreOutputs>>,
) {
    loop {
        tokio::select! {
            // Engines send nothing on the input socket after registering, but the
            // socket only notices closed connections while it is polled.
            message = input_recv.recv() => match message {
                Ok(message) => {
                    warn!(frame_count = message.len(), "dropping unexpected message on input socket");
                }
                Err(error) => {
                    error!(error = %error.as_report(), "failed to receive on input socket");
                    let _ = tx.send(Err(Error::Transport(error))).await;
                    return;
                }
            },
            event = input_events.next() => match event {
                Some(SocketEvent::Disconnected(peer_id)) => {
                    let engine_id = EngineId(peer_id.into());
                    if engine_ids.contains(&engine_id) {
                        warn!(?engine_id, "engine disconnected from input socket");
                        let _ = tx.send(Err(Error::EngineDisconnected { engine_id })).await;
                        return;
                    }
                }
                Some(_) => {}
                None => return,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::os::fd::IntoRawFd;
    use std::time::Duration;

    use futures::StreamExt as _;
    use tokio::sync::mpsc;
    use tokio::time::timeout;
    use zeromq::prelude::{Socket, SocketSend};
    use zeromq::{PushSocket, RouterSocket, SocketEvent, ZmqMessage};

    use super::{
        ENGINE_CORE_DEAD_SENTINEL, NamedSocketExt as _, bind_local_sockets, run_output_loop,
    };
    use crate::Error;
    use crate::test_utils::{reset_zmtp_stream, zmtp_handshake};

    async fn next_disconnection(events: &mut super::SocketEventReceiver) {
        timeout(Duration::from_secs(5), async {
            while !matches!(events.next().await, Some(SocketEvent::Disconnected(_))) {}
        })
        .await
        .expect("peer disconnection event");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn output_loop_continues_after_peer_connection_error() {
        let mut output = zeromq::PullSocket::new();
        let mut events = output.monitor();
        let address = output.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
        let mut engine = PushSocket::new();
        engine.connect(&address).await.unwrap();

        let (tx, mut rx) = mpsc::channel(1);
        let output_task = tokio::spawn(run_output_loop(output, tx));
        let reset_peer = tokio::task::spawn_blocking(move || {
            let mut stream =
                std::net::TcpStream::connect(address.strip_prefix("tcp://").unwrap()).unwrap();
            zmtp_handshake(&mut stream, b"PUSH");
            reset_zmtp_stream(stream);
        });
        reset_peer.await.unwrap();
        next_disconnection(&mut events).await;

        engine.send(ZmqMessage::from(ENGINE_CORE_DEAD_SENTINEL.to_vec())).await.unwrap();
        let error = timeout(Duration::from_secs(5), rx.recv()).await.unwrap().unwrap().unwrap_err();
        assert_matches!(error, Error::EngineCoreDead, "{error:?}");
        output_task.await.unwrap();
    }

    #[tokio::test]
    async fn bind_local_sockets_resolves_zero_port_bindings() {
        let (input_address, _input_socket, output_address, _output_socket) =
            bind_local_sockets("127.0.0.1", None, None).await.expect("bind local sockets");

        assert!(input_address.starts_with("tcp://127.0.0.1:"));
        assert!(output_address.starts_with("tcp://127.0.0.1:"));
        assert_ne!(input_address, output_address);
    }

    #[tokio::test]
    async fn inherited_tcp_listener_is_adopted_without_rebinding() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind listener");
        let expected = listener.local_addr().expect("listener address");
        let mut router = RouterSocket::new();

        let endpoint = router
            .bind_inherited("input", listener.into_raw_fd())
            .await
            .expect("bind inherited listener");

        assert_eq!(endpoint.to_string(), format!("tcp://{expected}"));
        assert!(router.close().await.is_empty());
    }

    #[tokio::test]
    async fn inherited_unix_listener_is_adopted_without_rebinding() {
        let path = std::env::temp_dir().join(format!(
            "vllm-inherited-listener-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock after epoch")
                .as_nanos()
        ));
        let listener = std::os::unix::net::UnixListener::bind(&path).expect("bind listener");
        let mut router = RouterSocket::new();

        let endpoint = router
            .bind_inherited("input", listener.into_raw_fd())
            .await
            .expect("bind inherited listener");

        assert!(endpoint.to_string().starts_with("ipc://"), "{endpoint}");
        assert!(router.close().await.is_empty());
        let _ = std::fs::remove_file(&path);
    }
}
