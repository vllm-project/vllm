// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::time::Duration;

use tokio::time::{sleep, timeout};
use zeromq::prelude::{Socket, SocketRecv, SocketSend};
use zeromq::util::PeerIdentity;
use zeromq::{DealerSocket, PushSocket, SocketOptions, SubSocket, ZmqMessage};

use crate::EngineId;
use crate::error::{Error, IntoSocket as _, Result, bail_unexpected_handshake_message};
use crate::protocol::dtype::ModelDtype;
use crate::protocol::handshake::{EngineCoreReadyResponse, HandshakeInitMessage, ReadyMessage};
use crate::protocol::task::GenerationTask;
use crate::protocol::{decode_msgpack, encode_msgpack};
use crate::transport::NamedSocketExt as _;

/// Default model length advertised by reusable mock engine helpers.
pub const DEFAULT_MOCK_MAX_MODEL_LEN: u64 = 1024 * 1024;
/// Default KV block count advertised by reusable mock engine helpers.
pub const DEFAULT_MOCK_NUM_GPU_BLOCKS: u64 = 0;
/// Default KV block size (tokens per block)
pub const DEFAULT_MOCK_BLOCK_SIZE: u64 = 16;

/// Startup behavior for one mock engine joining a frontend.
#[derive(Debug, Clone)]
pub struct MockEngineConfig {
    /// Whether the engine should advertise itself as local to the frontend.
    pub local: bool,
    /// Whether the engine should advertise itself as headless.
    pub headless: bool,
    /// `parallel_config_hash` reported in handshake READY.
    pub parallel_config_hash: Option<String>,
    /// Engine-ready payload reported after INIT, including max model length,
    /// KV block count, and dtype.
    pub ready_response: EngineCoreReadyResponse,
    /// Maximum time to wait for endpoints to accept connections.
    pub connect_timeout: Duration,
}

impl Default for MockEngineConfig {
    fn default() -> Self {
        Self {
            local: false,
            headless: true,
            parallel_config_hash: None,
            ready_response: default_ready_response(),
            connect_timeout: Duration::from_secs(5),
        }
    }
}

/// Construct the ready response used by the standalone mock engine CLI.
pub fn default_ready_response() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        max_model_len: DEFAULT_MOCK_MAX_MODEL_LEN,
        num_gpu_blocks: DEFAULT_MOCK_NUM_GPU_BLOCKS,
        block_size: DEFAULT_MOCK_BLOCK_SIZE,
        dp_stats_address: None,
        dtype: ModelDtype::Float32,
        vllm_version: "test-vllm-version".to_string(),
        world_size: 1,
        effective_data_parallel_size: 1,
        tensor_parallel_size: 1,
        pipeline_parallel_size: 1,
        decode_context_parallel_size: 1,
        data_parallel_rank: 0,
        max_num_seqs: 256,
        max_num_batched_tokens: 8192,
        instance_id: "test-instance".to_string(),
        supports_lora: false,
        max_loras: 0,
        kv_cache_size_tokens: None,
        kv_cache_max_concurrency: None,
        kv_events_config: None,
        weight_transfer_backend: None,
        enable_sleep_mode: false,
        supports_draft_weight_updates: false,
        effective_attention_block_size: None,
        vllm_config: None,
        prefix_hash_config: None,
        cache_config_info: None,
        config_hash: None,
        enable_expert_parallel: false,
        supports_prompt_logprobs: true,
        allow_missing_mm_embeddings: false,
        ec_mooncake_control_addr: None,
        ec_mooncake_instance_id: None,
        is_kv_consumer: false,
        writes_aux_objects: false,
        max_mm_embeds_per_request: None,
        device_type: None,
        kv_connectors: Vec::new(),
        kv_cache_metrics: false,
        supported_tasks: vec![GenerationTask::Generate.into()],
        pooling_task: None,
    }
}

/// Coordinator-side sockets used by one mock engine when coordinator mode
/// is enabled.
pub struct MockCoordinatorSockets {
    /// Subscription socket that receives coordinator broadcasts such as
    /// `START_DP_WAVE`.
    pub input_sub: SubSocket,
    /// Push socket used to send coordinator-only `EngineCoreOutputs` back to
    /// the frontend.
    pub output_push: PushSocket,
}

/// One mock engine's connection to one frontend client.
///
/// vLLM launches one engine-client pair per API server process. A remote
/// engine connects to every advertised input/output pair and uses the request's
/// `client_index` to route outputs back to the originating API server.
pub struct MockEngineDataSockets {
    /// Socket used to receive frontend requests.
    pub dealer: DealerSocket,
    /// Socket used to publish normal request outputs back to the frontend.
    pub push: PushSocket,
}

/// Frontend-facing sockets owned by one mock engine.
pub struct MockEngineSockets {
    /// Decoded INIT message sent by the frontend during handshake.
    pub init: HandshakeInitMessage,
    /// Data sockets for all frontend clients in client-index order.
    ///
    /// For Rust frontend this will always be one socket, while for Python frontend
    /// this may be multiple sockets if there are multiple API server processes.
    pub data_sockets: Vec<MockEngineDataSockets>,
    /// Optional coordinator sockets when the client enabled the in-process
    /// coordinator.
    pub coordinator: Option<MockCoordinatorSockets>,
}

/// Build a HELLO or READY handshake status payload.
fn ready_message(status: &str, config: &MockEngineConfig) -> ReadyMessage {
    ReadyMessage {
        status: Some(status.to_string()),
        local: Some(config.local),
        headless: Some(config.headless),
        parallel_config_hash: config.parallel_config_hash.clone(),
    }
}

/// Convert an engine id into a ZMQ DEALER identity.
fn peer_identity(engine_id: impl Into<EngineId>) -> Result<PeerIdentity> {
    let engine_id = engine_id.into();
    PeerIdentity::try_from(engine_id.clone()).map_err(|error| Error::UnexpectedHandshakeMessage {
        message: format!(
            "invalid mock engine identity {:?}: {error}",
            engine_id.to_vec()
        ),
    })
}

/// Wait for an endpoint to accept connections before attempting the ZMQ connect.
pub(crate) async fn wait_for_endpoint(endpoint: &str, connect_timeout: Duration) -> Result<()> {
    if let Some(socket_path) = endpoint.strip_prefix("ipc://") {
        timeout(connect_timeout, async {
            while tokio::net::UnixStream::connect(socket_path).await.is_err() {
                sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .map_err(|_| Error::HandshakeTimeout {
            stage: format!("mock engine IPC endpoint {endpoint}"),
            timeout: connect_timeout,
        })
    } else if let Some(address) = endpoint.strip_prefix("tcp://") {
        timeout(connect_timeout, async {
            while tokio::net::TcpStream::connect(address).await.is_err() {
                sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .map_err(|_| Error::HandshakeTimeout {
            stage: format!("mock engine TCP endpoint {endpoint}"),
            timeout: connect_timeout,
        })
    } else {
        Ok(())
    }
}

/// Encode the engine-ready response sent on input socket registration.
fn ready_response_payload(config: &MockEngineConfig) -> Result<Vec<u8>> {
    encode_msgpack(&config.ready_response)
}

/// Join a frontend-owned handshake endpoint and open mock engine sockets.
pub async fn connect_to_frontend(
    engine_handshake: impl AsRef<str>,
    engine_id: impl Into<EngineId>,
    config: MockEngineConfig,
) -> Result<MockEngineSockets> {
    let peer_identity = peer_identity(engine_id)?;
    let (mut handshake, init) =
        start_handshake(engine_handshake.as_ref(), &peer_identity, &config).await?;
    let data_sockets = connect_data_sockets(&init, &peer_identity, &config).await?;
    let coordinator = connect_coordinator(&init).await?;
    send_handshake_ready(&mut handshake, &config).await?;

    Ok(MockEngineSockets {
        init,
        data_sockets,
        coordinator,
    })
}

/// Join a frontend owning DP rank 0 and this engine's own frontend, as a Python
/// engine does on a node in hybrid or external DP LB: take the coordinator
/// addresses and DP rendezvous from the rank-0 INIT and the input/output
/// addresses from the own frontend's INIT, then send READY to both.
pub async fn connect_to_hybrid_frontends(
    head_handshake: impl AsRef<str>,
    client_handshake: impl AsRef<str>,
    engine_id: impl Into<EngineId>,
    mut config: MockEngineConfig,
) -> Result<MockEngineSockets> {
    let peer_identity = peer_identity(engine_id)?;
    // Neither handshake is headless, and only the own frontend sees the engine
    // as local.
    let head_config = MockEngineConfig {
        local: false,
        headless: false,
        ..config.clone()
    };
    config.local = true;
    config.headless = false;
    let (mut head, mut init) =
        start_handshake(head_handshake.as_ref(), &peer_identity, &head_config).await?;
    let (mut client, client_init) =
        start_handshake(client_handshake.as_ref(), &peer_identity, &config).await?;
    init.addresses.inputs = client_init.addresses.inputs;
    init.addresses.outputs = client_init.addresses.outputs;
    // The engine reports the rank-0 coordinator to its own frontend.
    config.ready_response.dp_stats_address = init.addresses.frontend_stats_publish_address.clone();

    let data_sockets = connect_data_sockets(&init, &peer_identity, &config).await?;
    let coordinator = connect_coordinator(&init).await?;
    // The engine sends READY to its own frontend first.
    send_handshake_ready(&mut client, &config).await?;
    send_handshake_ready(&mut head, &head_config).await?;

    Ok(MockEngineSockets {
        init,
        data_sockets,
        coordinator,
    })
}

/// Send HELLO to one frontend handshake endpoint and receive its INIT.
async fn start_handshake(
    engine_handshake: &str,
    peer_identity: &PeerIdentity,
    config: &MockEngineConfig,
) -> Result<(DealerSocket, HandshakeInitMessage)> {
    wait_for_endpoint(engine_handshake, config.connect_timeout).await?;

    let mut options = SocketOptions::default();
    options.peer_identity(peer_identity.clone());
    let mut handshake = DealerSocket::with_options(options);
    handshake.connect_named("mock engine handshake", engine_handshake).await?;
    handshake
        .send(ZmqMessage::from(encode_msgpack(&ready_message(
            "HELLO", config,
        ))?))
        .await?;

    let init_frames = handshake.recv().await?.into_vec();
    if init_frames.len() != 1 {
        bail_unexpected_handshake_message!(
            "expected one INIT frame from frontend, got {}",
            init_frames.len()
        );
    }
    let init: HandshakeInitMessage = decode_msgpack(init_frames[0].as_ref())?;
    Ok((handshake, init))
}

/// Register on every input/output socket pair named in INIT.
async fn connect_data_sockets(
    init: &HandshakeInitMessage,
    peer_identity: &PeerIdentity,
    config: &MockEngineConfig,
) -> Result<Vec<MockEngineDataSockets>> {
    if init.addresses.inputs.is_empty() {
        return Err(Error::UnexpectedHandshakeMessage {
            message: "frontend INIT did not include an input address".to_string(),
        });
    }
    if init.addresses.inputs.len() != init.addresses.outputs.len() {
        return Err(Error::UnexpectedHandshakeMessage {
            message: format!(
                "frontend INIT input/output address count mismatch: {} inputs, {} outputs",
                init.addresses.inputs.len(),
                init.addresses.outputs.len()
            ),
        });
    }

    let mut data_sockets = Vec::with_capacity(init.addresses.inputs.len());
    for (input_address, output_address) in
        init.addresses.inputs.iter().zip(init.addresses.outputs.iter())
    {
        data_sockets.push(
            MockEngineDataSockets::connect(input_address, output_address, peer_identity, config)
                .await?,
        );
    }
    Ok(data_sockets)
}

impl MockEngineDataSockets {
    /// Connect to one frontend input/output pair once both accept connections,
    /// registering on the input with the engine-ready response.
    async fn connect(
        input_address: &str,
        output_address: &str,
        peer_identity: &PeerIdentity,
        config: &MockEngineConfig,
    ) -> Result<Self> {
        wait_for_endpoint(input_address, config.connect_timeout).await?;
        wait_for_endpoint(output_address, config.connect_timeout).await?;

        let mut input_options = SocketOptions::default();
        input_options.peer_identity(peer_identity.clone());
        let mut dealer = DealerSocket::with_options(input_options);
        dealer.connect_named("mock engine input", input_address).await?;
        dealer.send(ZmqMessage::from(ready_response_payload(config)?)).await?;

        let mut push = PushSocket::new();
        push.connect_named("mock engine output", output_address).await?;

        Ok(Self { dealer, push })
    }
}

/// Join the coordinator named in INIT, if any, and wait for its READY marker.
async fn connect_coordinator(
    init: &HandshakeInitMessage,
) -> Result<Option<MockCoordinatorSockets>> {
    match (
        init.addresses.coordinator_input.as_deref(),
        init.addresses.coordinator_output.as_deref(),
    ) {
        (Some(coordinator_input), Some(coordinator_output)) => {
            let mut input_sub = SubSocket::new();
            input_sub
                .connect_named("mock engine coordinator input", coordinator_input)
                .await?;
            input_sub.subscribe("").await.into_socket_with(|| {
                format!(
                    "failed to subscribe mock engine to coordinator input at {coordinator_input}"
                )
            })?;

            let mut output_push = PushSocket::new();
            output_push
                .connect_named("mock engine coordinator output", coordinator_output)
                .await?;

            let ready = input_sub.recv().await?.into_vec();
            if ready.len() != 1 || ready[0].as_ref() != b"READY" {
                bail_unexpected_handshake_message!(
                    "expected coordinator READY marker, got {:?}",
                    ready
                );
            }

            Ok(Some(MockCoordinatorSockets {
                input_sub,
                output_push,
            }))
        }
        (None, None) => Ok(None),
        _ => bail_unexpected_handshake_message!(
            "coordinator handshake addresses must be both present or both absent"
        ),
    }
}

/// Send the handshake READY status.
async fn send_handshake_ready(
    handshake: &mut DealerSocket,
    config: &MockEngineConfig,
) -> Result<()> {
    handshake
        .send(ZmqMessage::from(encode_msgpack(&ready_message(
            "READY", config,
        ))?))
        .await?;
    Ok(())
}

/// Join already-bootstrapped frontend input/output sockets directly.
pub async fn connect_to_bootstrapped_frontend(
    input_address: impl AsRef<str>,
    output_address: impl AsRef<str>,
    engine_id: impl Into<EngineId>,
    config: MockEngineConfig,
) -> Result<(DealerSocket, PushSocket)> {
    let MockEngineDataSockets { dealer, push } = MockEngineDataSockets::connect(
        input_address.as_ref(),
        output_address.as_ref(),
        &peer_identity(engine_id)?,
        &config,
    )
    .await?;
    Ok((dealer, push))
}
