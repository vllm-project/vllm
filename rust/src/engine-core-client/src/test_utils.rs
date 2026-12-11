// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::future::Future;
#[cfg(test)]
use std::io::{Read as _, Write as _};
#[cfg(test)]
use std::net::TcpStream;
use std::path::Path;
use std::pin::Pin;
#[cfg(test)]
use std::time::Duration;

use bytes::Bytes;
use tempfile::TempDir;
use tokio::sync::oneshot;
use zeromq::prelude::{Socket, SocketRecv, SocketSend};
use zeromq::{DealerSocket, PubSocket, PushSocket, RouterSocket, ZmqMessage};

use crate::EngineId;
pub use crate::mock_engine::{MockCoordinatorSockets, MockEngineSockets};
use crate::mock_engine::{
    MockEngineConfig, MockEngineDataSockets, connect_to_bootstrapped_frontend, connect_to_frontend,
    connect_to_hybrid_frontends, default_ready_response,
};
use crate::protocol::handshake::{EngineCoreReadyResponse, HandshakeInitMessage, KvEventsConfig};
use crate::protocol::kv_events::KvEventBatch;
use crate::protocol::request::EngineCoreRequest;

#[cfg(test)]
fn zmtp_greeting() -> [u8; 64] {
    let mut greeting = [0_u8; 64];
    greeting[0] = 0xff;
    greeting[9] = 0x7f;
    greeting[10] = 3;
    greeting[12..16].copy_from_slice(b"NULL");
    greeting
}

#[cfg(test)]
fn zmtp_ready(socket_type: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"\x05READY\x0bSocket-Type");
    body.extend_from_slice(&(socket_type.len() as u32).to_be_bytes());
    body.extend_from_slice(socket_type);

    let mut frame = vec![0x04, body.len() as u8];
    frame.extend_from_slice(&body);
    frame
}

#[cfg(test)]
pub(crate) fn read_zmtp_frame(stream: &mut TcpStream) -> Vec<u8> {
    let mut header = [0_u8; 2];
    stream.read_exact(&mut header).unwrap();
    let length = if header[0] & 0x02 == 0 {
        header[1] as usize
    } else {
        let mut length = [0_u8; 8];
        length[0] = header[1];
        stream.read_exact(&mut length[1..]).unwrap();
        u64::from_be_bytes(length) as usize
    };
    let mut body = vec![0_u8; length];
    stream.read_exact(&mut body).unwrap();
    body
}

#[cfg(test)]
pub(crate) fn zmtp_handshake(stream: &mut TcpStream, socket_type: &[u8]) {
    let timeout = Some(Duration::from_secs(5));
    stream.set_read_timeout(timeout).unwrap();
    stream.set_write_timeout(timeout).unwrap();
    stream.write_all(&zmtp_greeting()).unwrap();
    let mut peer_greeting = [0_u8; 64];
    stream.read_exact(&mut peer_greeting).unwrap();
    stream.write_all(&zmtp_ready(socket_type)).unwrap();
    read_zmtp_frame(stream);
}

#[cfg(test)]
pub(crate) fn reset_zmtp_stream(stream: TcpStream) {
    socket2::SockRef::from(&stream).set_linger(Some(Duration::ZERO)).unwrap();
    drop(stream);
}

/// Decode the `[request type, payload, aux frames...]` of an add request,
/// resolving the arrays sent in auxiliary frames.
pub fn decode_add_request(frames: &[Bytes]) -> EngineCoreRequest {
    EngineCoreRequest::from_frames(&frames[1..]).expect("decode add request")
}

/// The prompt token ids of a request, which must be inline or resolved by
/// [`decode_add_request`].
pub fn decode_prompt_token_ids(request: &EngineCoreRequest) -> Option<Vec<u32>> {
    let ids = request.prompt_token_ids.as_ref()?;
    Some(ids.to_u32_vec().expect("prompt token ids are inline 32-bit integers"))
}

/// Per-test IPC endpoint namespace backed by a unique temporary directory.
///
/// Using one directory per test avoids endpoint collisions without requiring
/// ad-hoc unique-name generation at each call site.
#[derive(Debug)]
pub struct IpcNamespace {
    dir: TempDir,
}

impl IpcNamespace {
    /// Create a fresh namespace for one test case.
    pub fn new() -> std::io::Result<Self> {
        Ok(Self {
            dir: TempDir::new()?,
        })
    }

    /// Build one `ipc://...` endpoint under this namespace.
    pub fn endpoint(&self, name: impl AsRef<Path>) -> String {
        let path = self.dir.path().join(name);
        format!("ipc://{}", path.to_string_lossy())
    }

    /// Endpoint used for the initial READY/HELLO handshake.
    pub fn handshake_endpoint(&self) -> String {
        self.endpoint("handshake.sock")
    }

    /// Endpoint used for engine-core request traffic.
    pub fn input_endpoint(&self) -> String {
        self.endpoint("input.sock")
    }

    /// Endpoint used for engine-core output traffic.
    pub fn output_endpoint(&self) -> String {
        self.endpoint("output.sock")
    }
}

fn test_mock_engine_config() -> MockEngineConfig {
    MockEngineConfig {
        local: true,
        headless: true,
        ready_response: default_ready_response(),
        ..Default::default()
    }
}

fn test_mock_engine_config_with_ready(ready_response: EngineCoreReadyResponse) -> MockEngineConfig {
    MockEngineConfig {
        local: true,
        headless: true,
        ready_response,
        ..Default::default()
    }
}

/// Complete the engine-core handshake and connect mock input/output sockets
/// plus optional coordinator sockets.
pub async fn setup_mock_engine_sockets(
    engine_handshake: String,
    engine_id: impl Into<EngineId>,
) -> MockEngineSockets {
    connect_to_frontend(engine_handshake, engine_id, test_mock_engine_config())
        .await
        .expect("connect mock engine")
}

/// Join a rank-0 frontend and the engine's own frontend like an engine on a
/// node in hybrid or external DP LB.
pub async fn setup_hybrid_mock_engine_sockets(
    head_handshake: String,
    client_handshake: String,
    engine_id: impl Into<EngineId>,
) -> MockEngineSockets {
    connect_to_hybrid_frontends(
        head_handshake,
        client_handshake,
        engine_id,
        test_mock_engine_config(),
    )
    .await
    .expect("connect hybrid mock engine")
}

/// Connect one mock engine directly to already-bootstrapped frontend
/// input/output sockets.
pub async fn setup_bootstrapped_mock_engine(
    input_address: String,
    output_address: String,
    engine_id: impl Into<EngineId>,
) -> (DealerSocket, PushSocket) {
    connect_to_bootstrapped_frontend(
        input_address,
        output_address,
        engine_id,
        test_mock_engine_config(),
    )
    .await
    .expect("connect bootstrapped mock engine")
}

/// Complete the engine-core handshake and connect mock input/output sockets.
///
/// This returns the decoded handshake init message plus the `DealerSocket` used
/// to receive client requests and the `PushSocket` used to send engine outputs
/// back to the client.
pub async fn setup_mock_engine_with_init(
    engine_handshake: String,
    engine_id: impl Into<EngineId>,
) -> (HandshakeInitMessage, DealerSocket, PushSocket) {
    let MockEngineSockets {
        init, data_sockets, ..
    } = setup_mock_engine_sockets(engine_handshake, engine_id).await;
    let MockEngineDataSockets { dealer, push } =
        data_sockets.into_iter().next().expect("mock engine data socket");
    (init, dealer, push)
}

/// Complete the engine-core handshake and connect mock input/output sockets.
///
/// This returns the `DealerSocket` used to receive client requests and the
/// `PushSocket` used to send engine outputs back to the client.
pub async fn setup_mock_engine(
    engine_handshake: String,
    engine_id: impl Into<EngineId>,
) -> (DealerSocket, PushSocket) {
    let (_, dealer, push) = setup_mock_engine_with_init(engine_handshake, engine_id).await;
    (dealer, push)
}

/// Spawn a mock engine task and keep its sockets alive until the returned
/// shutdown sender is triggered by the test.
///
/// The script borrows the connected sockets mutably while it runs. After the
/// script completes, this helper keeps the sockets alive until the test
/// explicitly signals shutdown.
pub fn spawn_mock_engine_task<F>(
    engine_handshake: String,
    engine_id: impl Into<EngineId>,
    run: F,
) -> (oneshot::Sender<()>, tokio::task::JoinHandle<()>)
where
    F: for<'a> FnOnce(
            &'a mut DealerSocket,
            &'a mut PushSocket,
        ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>
        + Send
        + 'static,
{
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let engine_id = engine_id.into();
    let engine_task = tokio::spawn(async move {
        let (mut dealer, mut push) = setup_mock_engine(engine_handshake, engine_id).await;
        run(&mut dealer, &mut push).await;
        let _ = shutdown_rx.await;
    });
    (shutdown_tx, engine_task)
}

/// Like [`setup_mock_engine`] but uses a custom ready response for the
/// handshake, allowing tests to control `world_size`, `data_parallel_size`,
/// etc.
async fn setup_mock_engine_with_ready(
    engine_handshake: String,
    engine_id: impl Into<EngineId>,
    ready_response: EngineCoreReadyResponse,
) -> (DealerSocket, PushSocket) {
    let config = test_mock_engine_config_with_ready(ready_response);
    let MockEngineSockets { data_sockets, .. } =
        connect_to_frontend(engine_handshake, engine_id, config)
            .await
            .expect("connect mock engine with custom ready response");
    let MockEngineDataSockets { dealer, push } =
        data_sockets.into_iter().next().expect("mock engine data socket");
    (dealer, push)
}

/// Like [`spawn_mock_engine_task`] but uses a custom ready response for the
/// handshake, allowing tests to set `world_size` and `data_parallel_size` to
/// non-default values.
pub fn spawn_mock_engine_task_with_ready<F>(
    engine_handshake: String,
    engine_id: impl Into<EngineId>,
    ready_response: EngineCoreReadyResponse,
    run: F,
) -> (oneshot::Sender<()>, tokio::task::JoinHandle<()>)
where
    F: for<'a> FnOnce(
            &'a mut DealerSocket,
            &'a mut PushSocket,
        ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>
        + Send
        + 'static,
{
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let engine_id = engine_id.into();
    let engine_task = tokio::spawn(async move {
        let (mut dealer, mut push) =
            setup_mock_engine_with_ready(engine_handshake, engine_id, ready_response).await;
        run(&mut dealer, &mut push).await;
        let _ = shutdown_rx.await;
    });
    (shutdown_tx, engine_task)
}

/// Stand-in for the engine's `ZmqEventPublisher`, publishing whatever
/// sequence numbers a test asks for.
pub struct MockKvEventPublisher {
    events: PubSocket,
    /// The configuration an engine with this publisher reports.
    pub config: KvEventsConfig,
}

impl MockKvEventPublisher {
    pub async fn bind(ipc: &IpcNamespace) -> Self {
        let endpoint = ipc.endpoint("kv-events.sock");
        let mut events = PubSocket::new();
        events.bind(&endpoint).await.expect("bind KV event socket");

        Self {
            events,
            // Bound as an engine binds the address its frontend asked for.
            config: KvEventsConfig {
                enable_kv_cache_events: true,
                publisher: "zmq".to_string(),
                endpoint: "tcp://*:5557".to_string(),
                replay_endpoint: None,
                snapshot_endpoint: None,
                buffer_steps: 10_000,
                hwm: 100_000,
                max_queue_size: 100_000,
                topic: "kv".to_string(),
                frontend_endpoint: Some(endpoint),
            },
        }
    }

    pub async fn publish(&mut self, sequence_number: u64, batch: &KvEventBatch) {
        let payload = rmp_serde::to_vec_named(batch).expect("encode KV event batch");
        let frames = vec![
            Bytes::from_static(b"kv"),
            Bytes::copy_from_slice(&sequence_number.to_be_bytes()),
            Bytes::from(payload),
        ];
        let message = ZmqMessage::try_from(frames).expect("KV event frames");
        self.events.send(message).await.expect("publish KV event batch");
    }
}

/// Stand-in for `KVEventSnapshotRecorder`'s ZMQ ROUTER socket.
pub struct MockKvSnapshotRouter {
    router: RouterSocket,
    pub endpoint: String,
}

impl MockKvSnapshotRouter {
    pub async fn bind(ipc: &IpcNamespace) -> Self {
        let endpoint = ipc.endpoint("kv-snapshot.sock");
        let mut router = RouterSocket::new();
        router.bind(&endpoint).await.expect("bind KV snapshot router");
        Self { router, endpoint }
    }

    /// Receive one REQ snapshot request and reply with `(seq, publisher_id, chunks)`.
    pub async fn serve_once(&mut self, seq: i64, publisher_id: [u8; 16], chunks: &[KvEventBatch]) {
        let request = self.router.recv().await.expect("recv snapshot request").into_vec();
        assert_eq!(request.len(), 3);
        assert!(request[1].is_empty());
        assert_eq!(request[2].as_ref(), b"snapshot");

        let mut reply = vec![
            request[0].clone(),
            Bytes::new(),
            Bytes::copy_from_slice(&seq.to_be_bytes()),
            Bytes::copy_from_slice(&publisher_id),
        ];
        for chunk in chunks {
            let payload = rmp_serde::to_vec_named(chunk).expect("encode snapshot chunk");
            reply.push(Bytes::from(payload));
        }
        let message = ZmqMessage::try_from(reply).expect("snapshot reply frames");
        self.router.send(message).await.expect("send snapshot reply");
    }
}
