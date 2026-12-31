// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::assert_matches;
use std::collections::{BTreeMap, BTreeSet};
use std::convert::TryFrom;
use std::io::Cursor;
use std::os::fd::IntoRawFd;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Once;
use std::time::Duration;

use futures::StreamExt;
use rmpv::Value;
use thiserror_ext::AsReport as _;
use tokio::runtime::Builder;
use tokio::sync::{mpsc, oneshot};
use tokio::time::timeout;
use tracing_subscriber::EnvFilter;
use zeromq::prelude::{Socket, SocketRecv, SocketSend};
use zeromq::util::PeerIdentity;
use zeromq::{DealerSocket, PushSocket, SocketOptions, SubSocket, XPubSocket, ZmqMessage};

use crate::metrics::SchedulerStatsRecorder;
use crate::mock_engine::{MockEngineConfig, default_ready_response, wait_for_endpoint};
use crate::protocol::handshake::{
    EngineCoreReadyResponse, HandshakeInitMessage, HandshakeParallelConfig, PrefixHashConfig,
    ReadyMessage,
};
use crate::protocol::kv_hints::{KvHintAction, KvHintsEnvelope};
use crate::protocol::logprobs::{Logprobs, MaybeWireLogprobs, PositionLogprobs, TokenLogprob};
use crate::protocol::lora::LoraRequest;
use crate::protocol::multimodal::{
    MmFeatureSpec, MmField, MmFieldElem, MmFlatField, MmKwargValue, MmModality, MmSlice,
    PlaceholderRange, SliceSpec,
};
use crate::protocol::output::{
    DpControlMessage, DpControlOutput, EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs,
    RequestBatchOutputs, UtilityCallOutput,
};
use crate::protocol::request::{BlockHash, EngineCoreRequest, EngineCoreRequestType};
use crate::protocol::sampling::EngineCoreSamplingParams;
use crate::protocol::stats::{KvConnectorStats, SchedulerStats};
use crate::protocol::task::{EngineTask, GenerationTask, PoolingTask};
use crate::protocol::tensor::{WireArrayData, WireTensor};
use crate::protocol::utility::{PauseMode, SleepLevel, UtilityOutput, UtilityResultEnvelope};
use crate::test_utils::{
    IpcNamespace, decode_prompt_token_ids, setup_bootstrapped_mock_engine,
    setup_hybrid_mock_engine_sockets, setup_mock_engine_sockets, setup_mock_engine_with_init,
    spawn_mock_engine_task, spawn_mock_engine_task_with_ready,
};
use crate::transport::{ConnectedEngine, connect_handshake};
use crate::{
    CoordinatorMode, ENGINE_CORE_DEAD_SENTINEL, EngineCoreClient, EngineCoreClientConfig, EngineId,
    Error, TransportMode,
};

static TRACING: Once = Once::new();

fn expect_sample_logprobs(actual: &MaybeWireLogprobs) {
    expect_test::expect![[r#"
        Logprobs {
            positions: [
                PositionLogprobs {
                    entries: [
                        TokenLogprob {
                            token_id: 1,
                            logprob: 1.0,
                            rank: 1,
                        },
                        TokenLogprob {
                            token_id: 2,
                            logprob: 2.0,
                            rank: 1,
                        },
                        TokenLogprob {
                            token_id: 3,
                            logprob: 3.0,
                            rank: 2,
                        },
                    ],
                },
                PositionLogprobs {
                    entries: [
                        TokenLogprob {
                            token_id: 4,
                            logprob: 4.0,
                            rank: 2,
                        },
                        TokenLogprob {
                            token_id: 5,
                            logprob: 5.0,
                            rank: 1,
                        },
                        TokenLogprob {
                            token_id: 6,
                            logprob: 6.0,
                            rank: 2,
                        },
                    ],
                },
            ],
        }
    "#]]
    .assert_debug_eq(actual.as_direct().expect("logprobs resolved"));
}

fn expect_prompt_logprobs(actual: &MaybeWireLogprobs) {
    expect_test::expect![[r#"
        Logprobs {
            positions: [
                PositionLogprobs {
                    entries: [
                        TokenLogprob {
                            token_id: 10,
                            logprob: 10.0,
                            rank: 3,
                        },
                        TokenLogprob {
                            token_id: 11,
                            logprob: 11.0,
                            rank: 1,
                        },
                        TokenLogprob {
                            token_id: 12,
                            logprob: 12.0,
                            rank: 2,
                        },
                    ],
                },
                PositionLogprobs {
                    entries: [
                        TokenLogprob {
                            token_id: 13,
                            logprob: 13.0,
                            rank: 4,
                        },
                        TokenLogprob {
                            token_id: 14,
                            logprob: 14.0,
                            rank: 1,
                        },
                        TokenLogprob {
                            token_id: 15,
                            logprob: 15.0,
                            rank: 2,
                        },
                    ],
                },
            ],
        }
    "#]]
    .assert_debug_eq(actual.as_direct().expect("prompt logprobs resolved"));
}

fn sample_request() -> EngineCoreRequest {
    sample_request_with_id("req-1")
}

fn sample_request_with_id(request_id: &str) -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: request_id.to_string(),
        prompt_token_ids: Some(vec![11, 22].into()),
        sampling_params: Some(EngineCoreSamplingParams {
            temperature: 0.8,
            watermarking: false,
            top_p: 0.9,
            top_k: 8,
            max_tokens: 32,
            min_tokens: 1,
            thinking_token_budget: Some(256),
            stop_token_ids: vec![151643],
            eos_token_id: Some(151645),
            all_stop_token_ids: BTreeSet::from([151643, 151645]),
            routed_experts_prompt_start: 1,
            ..EngineCoreSamplingParams::for_test()
        }),
        arrival_time: 42.5,
        session_id: Some("session-1".to_string()),
        kv_hints: Some(KvHintsEnvelope {
            protocol_version: "0.1".to_string(),
            message_id: "msg-1".to_string(),
            actions: vec![KvHintAction {
                action_id: "action-1".to_string(),
                action_type: "example.action".to_string(),
                action_version: "1.0".to_string(),
                payload: BTreeMap::from([("key".to_string(), serde_json::json!("value"))]),
            }],
        }),
        block_hashes: Some(vec![BlockHash(vec![1; 32]), BlockHash(vec![2; 32])]),
        ..EngineCoreRequest::default()
    }
}

fn sample_multimodal_request() -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: "req-mm".to_string(),
        prompt_token_ids: Some(vec![101, 102, 103, 104].into()),
        mm_features: Some(vec![MmFeatureSpec {
            data: Some(BTreeMap::from([(
                "pixel_values".to_string(),
                MmFieldElem {
                    data: Some(MmKwargValue::Tensor(
                        WireTensor::from_f32(vec![2, 2], vec![1.0, 2.0, 3.5, 4.25])
                            .expect("valid tensor shape"),
                    )),
                    field: MmField::Flat(MmFlatField {
                        slices: vec![MmSlice::Slice(SliceSpec {
                            start: Some(0),
                            stop: Some(2),
                            step: None,
                        })],
                        dim: 0,
                        keep_on_cpu: false,
                    }),
                },
            )])),
            modality: MmModality::Image,
            identifier: "mm-cache-key".to_string(),
            mm_position: PlaceholderRange {
                offset: 1,
                length: 2,
                is_embed: None,
            },
            mm_hash: Some("processor-hash".to_string()),
            is_metadata_only: false,
        }]),
        sampling_params: None,
        pooling_params: None,
        arrival_time: 43.5,
        ..EngineCoreRequest::default()
    }
}

fn ready_message(status: &str) -> ReadyMessage {
    ReadyMessage {
        status: Some(status.to_string()),
        local: Some(true),
        headless: Some(true),
        parallel_config_hash: None,
    }
}

fn request_output(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
) -> EngineCoreOutput {
    EngineCoreOutput {
        request_id: request_id.to_string(),
        new_token_ids,
        finish_reason,
        ..Default::default()
    }
}

async fn send_outputs(push: &mut PushSocket, outputs: EngineCoreOutputs) {
    push.send(ZmqMessage::from(rmp_serde::to_vec_named(&outputs).unwrap()))
        .await
        .unwrap();
}

async fn send_output_frames(push: &mut PushSocket, frames: Vec<bytes::Bytes>) {
    push.send(ZmqMessage::try_from(frames).unwrap()).await.unwrap();
}

async fn recv_engine_message(dealer: &mut DealerSocket) -> Vec<bytes::Bytes> {
    dealer.recv().await.unwrap().into_vec()
}

async fn recv_start_dp_wave(sub: &mut SubSocket) -> (u32, Option<u32>) {
    let frames = sub.recv().await.unwrap().into_vec();
    assert_eq!(frames.len(), 2);
    assert_eq!(
        frames[0].as_ref(),
        EngineCoreRequestType::StartDpWave.to_frame().as_ref()
    );
    rmp_serde::from_slice(&frames[1]).expect("decode START_DP_WAVE payload")
}

/// Receive one coordinator state publish and return its msgpack bytes as hex.
async fn recv_coordinator_publish(sub: &mut SubSocket) -> String {
    let frames = timeout(Duration::from_secs(2), sub.recv())
        .await
        .expect("coordinator state publish should arrive")
        .unwrap()
        .into_vec();
    assert_eq!(frames.len(), 1);
    hex::encode(&frames[0])
}

async fn send_start_wave(push: &mut PushSocket, engine_index: u32, wave: u32) {
    send_outputs(
        push,
        DpControlOutput {
            engine_index,
            timestamp: 0.0,
            control: DpControlMessage::StartWave(wave),
        }
        .into(),
    )
    .await;
}

async fn connect_client_with_ipc(
    config: EngineCoreClientConfig,
    ipc: &IpcNamespace,
) -> EngineCoreClient {
    EngineCoreClient::connect(
        config.with_local_input_output_addresses(
            Some(ipc.input_endpoint()),
            Some(ipc.output_endpoint()),
        ),
    )
    .await
    .unwrap()
}

fn handshake_test_config(
    handshake_address: String,
    engine_count: usize,
    model_name: &str,
    ready_timeout: Duration,
    client_index: u32,
    coordinator_mode: Option<CoordinatorMode>,
) -> EngineCoreClientConfig {
    EngineCoreClientConfig {
        transport_mode: TransportMode::HandshakeOwner {
            handshake_address,
            advertised_host: "127.0.0.1".to_string(),
            engine_start_index: 0,
            engine_count,
            data_parallel_size: engine_count,
            ready_timeout: Some(ready_timeout),
            local_input_address: None,
            local_output_address: None,
        },
        coordinator_mode,
        model_name: model_name.to_string(),
        client_index,
        engine_stats_enabled: true,
        enable_fault_tolerance: false,
        assign_kv_event_addresses: false,
    }
}

fn bootstrapped_test_config(
    input_address: String,
    output_address: String,
    engine_count: usize,
    ready_timeout: Duration,
    client_index: u32,
    coordinator_mode: Option<CoordinatorMode>,
) -> EngineCoreClientConfig {
    fn listener(address: &str) -> i32 {
        let path = address.strip_prefix("ipc://").expect("bootstrapped tests use IPC listeners");
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path).expect("bind inherited test listener");
        listener.into_raw_fd()
    }

    EngineCoreClientConfig {
        transport_mode: TransportMode::Bootstrapped {
            input_listener_fd: listener(&input_address),
            output_listener_fd: listener(&output_address),
            engine_start_index: 0,
            engine_count,
            data_parallel_size: engine_count,
            ready_timeout: Some(ready_timeout),
        },
        coordinator_mode,
        model_name: "test-model".to_string(),
        client_index,
        engine_stats_enabled: true,
        enable_fault_tolerance: false,
        assign_kv_event_addresses: false,
    }
}

fn bootstrapped_test_config_with_start_index(
    input_address: String,
    output_address: String,
    engine_start_index: u32,
    engine_count: usize,
    ready_timeout: Duration,
    client_index: u32,
    coordinator_mode: Option<CoordinatorMode>,
) -> EngineCoreClientConfig {
    let mut config = bootstrapped_test_config(
        input_address,
        output_address,
        engine_count,
        ready_timeout,
        client_index,
        coordinator_mode,
    );
    let TransportMode::Bootstrapped {
        engine_start_index: start,
        data_parallel_size,
        ..
    } = &mut config.transport_mode
    else {
        unreachable!("bootstrapped_test_config returns bootstrapped transport")
    };
    *start = engine_start_index;
    *data_parallel_size = usize::try_from(engine_start_index)
        .expect("test start index fits usize")
        .checked_add(engine_count)
        .expect("test engine range fits usize");
    config
}

#[test]
fn client_config_validates_bootstrapped_dp_range() {
    // Validation never consumes the descriptors, so placeholders avoid opening
    // listeners that nothing would close.
    let mut config = EngineCoreClientConfig {
        transport_mode: TransportMode::Bootstrapped {
            input_listener_fd: -1,
            output_listener_fd: -1,
            engine_start_index: 1,
            engine_count: 2,
            data_parallel_size: 3,
            ready_timeout: Some(Duration::from_secs(1)),
        },
        coordinator_mode: None,
        model_name: "test-model".to_string(),
        client_index: 0,
        engine_stats_enabled: true,
        enable_fault_tolerance: false,
        assign_kv_event_addresses: false,
    };
    config.validate().expect("frontend may own a subset of global DP ranks");

    let TransportMode::Bootstrapped {
        data_parallel_size, ..
    } = &mut config.transport_mode
    else {
        unreachable!("expected bootstrapped transport")
    };
    *data_parallel_size = 2;
    let error = config.validate().expect_err("engine range above DP size must fail");
    expect_test::expect![[
        "invalid engine-core client configuration: connected engine range [1, 3) exceeds data parallel size (2)"
    ]]
    .assert_eq(&error.to_string());
}

#[test]
fn client_transport_outlives_connecting_runtime() {
    init_tracing();
    let caller = Builder::new_current_thread().enable_all().build().unwrap();
    let independent = Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (shutdown_tx, engine_task) = independent.block_on(async {
        spawn_mock_engine_task(
            handshake_address.clone(),
            vec![0x00, 0x00],
            |dealer, push| {
                Box::pin(async move {
                    let _request = recv_engine_message(dealer).await;
                    send_outputs(
                        push,
                        RequestBatchOutputs {
                            outputs: vec![request_output(
                                "req-1",
                                vec![42],
                                Some(EngineCoreFinishReason::Length),
                            )],
                            ..Default::default()
                        }
                        .into(),
                    )
                    .await;
                })
            },
        )
    });
    let client = caller.block_on(connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    ));

    caller.shutdown_timeout(Duration::from_secs(1));

    let mut stream = independent
        .block_on(client.call(sample_request()))
        .expect("the client owns its transport runtime")
        .into_outputs();
    let output = independent
        .block_on(async { timeout(Duration::from_secs(2), stream.next()).await })
        .expect("engine output timed out")
        .expect("engine output stream ended")
        .expect("engine output failed");
    assert_eq!(output.new_token_ids, [42]);

    let _ = shutdown_tx.send(());
    independent.block_on(engine_task).unwrap();
    independent.block_on(client.shutdown()).unwrap();
}

async fn recv_xpub_message(xpub: &mut XPubSocket) -> Vec<bytes::Bytes> {
    xpub.recv().await.unwrap().into_vec()
}

async fn recv_xpub_subscription(xpub: &mut XPubSocket) {
    let frames = recv_xpub_message(xpub).await;
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].as_ref(), b"\x01");
}

async fn send_external_coordinator_publish<T: serde::Serialize>(
    xpub: &mut XPubSocket,
    payload: &T,
) {
    xpub.send(ZmqMessage::from(rmp_serde::to_vec_named(payload).unwrap()))
        .await
        .unwrap();
}

fn spawn_mock_engine_task_with_init<F>(
    engine_handshake: String,
    engine_id: impl Into<EngineId>,
    run: F,
) -> (
    oneshot::Receiver<HandshakeInitMessage>,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
)
where
    F: for<'a> FnOnce(
            &'a mut DealerSocket,
            &'a mut PushSocket,
        )
            -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>>
        + Send
        + 'static,
{
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let (init_tx, init_rx) = oneshot::channel();
    let engine_id = engine_id.into();
    let engine_task = tokio::spawn(async move {
        let (init, mut dealer, mut push) =
            setup_mock_engine_with_init(engine_handshake, engine_id).await;
        let _ = init_tx.send(init);
        run(&mut dealer, &mut push).await;
        let _ = shutdown_rx.await;
    });
    (init_rx, shutdown_tx, engine_task)
}

fn init_tracing() {
    TRACING.call_once(|| {
        let filter = EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new("vllm_engine_core_client=debug"));
        let _ = tracing_subscriber::fmt().with_test_writer().with_env_filter(filter).try_init();
    });
}

fn is_dispatcher_closed(error: &Error) -> bool {
    match error {
        Error::DispatcherClosed { .. } => true,
        Error::Shared(error) => is_dispatcher_closed(error),
        _ => false,
    }
}

fn is_engine_core_dead(error: &Error) -> bool {
    match error {
        Error::EngineCoreDead => true,
        Error::Shared(error) => is_engine_core_dead(error),
        _ => false,
    }
}

fn is_engine_disconnected(error: &Error) -> bool {
    match error {
        Error::EngineDisconnected { .. } => true,
        Error::Shared(error) => is_engine_disconnected(error),
        _ => false,
    }
}

fn is_decode_error(error: &Error) -> bool {
    match error {
        Error::Decode { .. } | Error::ExtValueDecode { .. } => true,
        Error::Shared(error) => is_decode_error(error),
        _ => false,
    }
}

fn is_unexpected_dispatcher_output(error: &Error) -> bool {
    match error {
        Error::UnexpectedDispatcherOutput { .. } => true,
        Error::Shared(error) => is_unexpected_dispatcher_output(error),
        _ => false,
    }
}

fn decode_value(bytes: &[u8]) -> Value {
    rmpv::decode::read_value(&mut Cursor::new(bytes)).unwrap()
}

fn encode_value(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, value).unwrap();
    out
}

fn ndarray_value(dtype: &str, shape: &[usize], data: Value) -> Value {
    Value::Array(vec![
        Value::from(dtype),
        Value::Array(shape.iter().copied().map(Value::from).collect()),
        data,
    ])
}

fn multipart_logprob_output_frames(request_id: &str) -> Vec<bytes::Bytes> {
    // The sample logprobs travel batched in `packed_logprobs`.
    let main = Value::Array(vec![
        Value::from(0),
        Value::Array(vec![Value::Array(vec![
            Value::from(request_id),
            Value::Array(vec![Value::from(7), Value::from(8)]),
            Value::Nil,
            Value::Nil,
            Value::from(EngineCoreFinishReason::Length as u8),
        ])]),
        Value::Nil,
        Value::from(0.0),
        Value::Nil,
        Value::Array(vec![Value::from(request_id)]),
        Value::Nil,
        Value::Nil,
        Value::Nil,
        Value::Array(vec![
            ndarray_value("<i4", &[2, 3], Value::from(1)),
            ndarray_value("<f4", &[2, 3], Value::from(2)),
            ndarray_value("<i4", &[2], Value::from(3)),
            Value::Array(vec![Value::from(0)]),
        ]),
    ]);

    vec![
        bytes::Bytes::from(encode_value(&main)),
        bytes::Bytes::from_static(&[
            1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0,
        ]),
        bytes::Bytes::from_static(&[
            0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64, 0, 0, 160, 64, 0, 0, 192, 64,
        ]),
        bytes::Bytes::from_static(&[1, 0, 0, 0, 2, 0, 0, 0]),
    ]
}

fn utility_result_value<T>(value: T) -> UtilityResultEnvelope
where
    T: serde::Serialize,
{
    UtilityResultEnvelope::without_type_info(rmpv::ext::to_value(value).unwrap())
}

/// A request may reach any engine, so prompt logprobs are supported only when
/// every engine reports them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_logprobs_support_requires_every_engine() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let mut engines = Vec::new();
    for (engine_id, supports_prompt_logprobs) in [([0x00, 0x00], true), ([0x01, 0x00], false)] {
        engines.push(spawn_mock_engine_task_with_ready(
            ipc.handshake_endpoint(),
            engine_id.to_vec(),
            EngineCoreReadyResponse {
                supports_prompt_logprobs,
                ..default_ready_response()
            },
            |_, _| Box::pin(async {}),
        ));
    }

    let client = connect_client_with_ipc(
        handshake_test_config(
            ipc.handshake_endpoint(),
            2,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;
    assert!(client.ready_response().supports_prompt_logprobs);
    assert!(!client.supports_prompt_logprobs());

    for (shutdown_tx, engine_task) in engines {
        let _ = shutdown_tx.send(());
        engine_task.await.unwrap();
    }
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coordinator_handshake_includes_engine_control_addresses() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let mut engines = Vec::new();
    for engine_id in [[0x00, 0x00], [0x01, 0x00]] {
        let handshake_address = ipc.handshake_endpoint();
        let (init_tx, init_rx) = oneshot::channel();
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let engine_task = tokio::spawn(async move {
            let sockets = setup_mock_engine_sockets(handshake_address, &engine_id).await;
            let _ = init_tx.send(sockets.init.clone());
            let _ = shutdown_rx.await;
        });
        engines.push((init_rx, shutdown_tx, engine_task));
    }

    let client = connect_client_with_ipc(
        handshake_test_config(
            ipc.handshake_endpoint(),
            2,
            "test-model",
            Duration::from_secs(2),
            0,
            Some(CoordinatorMode::InProc),
        ),
        &ipc,
    )
    .await;

    let mut inits = Vec::new();
    for (init_rx, shutdown_tx, engine_task) in engines {
        inits.push(init_rx.await.unwrap());
        let _ = shutdown_tx.send(());
        engine_task.await.unwrap();
    }
    let init = &inits[0];
    assert_eq!(init.parallel_config, inits[1].parallel_config);
    assert!(init.addresses.coordinator_input.is_some());
    assert!(init.addresses.coordinator_output.is_some());
    assert!(init.addresses.frontend_stats_publish_address.is_some());

    // Coordinated DP sends one DP rendezvous to every engine: the handshake
    // host plus five distinct ports.
    let rendezvous = init
        .parallel_config
        .data_parallel_rendezvous
        .as_ref()
        .expect("coordinated DP sends the DP rendezvous");
    assert_eq!(rendezvous.data_parallel_master_ip, "127.0.0.1");
    assert_eq!(rendezvous.data_parallel_size, 2);
    let mut ports = rendezvous.data_parallel_master_port_list.clone();
    assert_eq!(ports.len(), 4);
    ports.push(rendezvous.data_parallel_master_port);
    ports.sort_unstable();
    ports.dedup();
    assert_eq!(ports.len(), 5);
    assert!(!ports.contains(&0));

    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coordinator_wave_control_tracks_pause_running_and_rebroadcasts() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown0_tx, shutdown0_rx) = oneshot::channel();
    let engine0_task = tokio::spawn({
        let handshake_address = handshake_address.clone();
        async move {
            let mut engine = setup_mock_engine_sockets(handshake_address, &[0x00, 0x00]).await;
            let coordinator_address = engine
                .init
                .addresses
                .coordinator_input
                .clone()
                .expect("coordinator input address should be present");
            let mut coordinator =
                engine.coordinator.take().expect("coordinator sockets should be present");
            let data_socket = engine.data_sockets.first_mut().expect("data socket");

            // An idle engine handed a request starts the wave itself.
            let add = recv_engine_message(&mut data_socket.dealer).await;
            assert_eq!(add[0].as_ref(), &[0x00]);
            let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
            assert_eq!(request.request_id, "req-1");
            assert_eq!(request.current_wave, 0);
            send_start_wave(&mut coordinator.output_push, 0, 0).await;

            let (wave, exclude_engine) = recv_start_dp_wave(&mut coordinator.input_sub).await;
            assert_eq!((wave, exclude_engine), (0, Some(0)));

            let mut late_subscriber = SubSocket::new();
            late_subscriber.connect(&coordinator_address).await.unwrap();
            late_subscriber.subscribe("").await.unwrap();

            let replay = recv_start_dp_wave(&mut late_subscriber).await;
            assert_eq!(replay, (0, None));
            let replay = recv_start_dp_wave(&mut coordinator.input_sub).await;
            assert_eq!(replay, (0, None));

            timeout(
                Duration::from_millis(200),
                recv_start_dp_wave(&mut coordinator.input_sub),
            )
            .await
            .unwrap_err();

            send_outputs(
                &mut data_socket.push,
                RequestBatchOutputs {
                    outputs: vec![request_output(
                        "req-1",
                        vec![],
                        Some(EngineCoreFinishReason::Length),
                    )],
                    finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
                    ..Default::default()
                }
                .into(),
            )
            .await;

            send_outputs(
                &mut coordinator.output_push,
                DpControlOutput {
                    engine_index: 0,
                    timestamp: 0.0,
                    control: DpControlMessage::WaveComplete(0),
                }
                .into(),
            )
            .await;

            let add = recv_engine_message(&mut data_socket.dealer).await;
            assert_eq!(add[0].as_ref(), &[0x00]);
            let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
            assert_eq!(request.request_id, "req-3");
            assert_eq!(request.current_wave, 1);
            send_start_wave(&mut coordinator.output_push, 0, 1).await;

            let (wave, exclude_engine) = recv_start_dp_wave(&mut coordinator.input_sub).await;
            assert_eq!((wave, exclude_engine), (1, Some(0)));

            send_outputs(
                &mut data_socket.push,
                RequestBatchOutputs {
                    outputs: vec![request_output(
                        "req-3",
                        vec![],
                        Some(EngineCoreFinishReason::Length),
                    )],
                    finished_requests: Some(BTreeSet::from(["req-3".to_string()])),
                    ..Default::default()
                }
                .into(),
            )
            .await;

            let _ = shutdown0_rx.await;
        }
    });

    let (shutdown1_tx, shutdown1_rx) = oneshot::channel();
    let engine1_task = tokio::spawn({
        let handshake_address = handshake_address.clone();
        async move {
            let mut engine = setup_mock_engine_sockets(handshake_address, &[0x01, 0x00]).await;
            let mut coordinator =
                engine.coordinator.take().expect("coordinator sockets should be present");
            let data_socket = engine.data_sockets.first_mut().expect("data socket");

            let (wave, exclude_engine) = recv_start_dp_wave(&mut coordinator.input_sub).await;
            assert_eq!((wave, exclude_engine), (0, Some(0)));
            let replay = recv_start_dp_wave(&mut coordinator.input_sub).await;
            assert_eq!(replay, (0, None));

            let add = recv_engine_message(&mut data_socket.dealer).await;
            assert_eq!(add[0].as_ref(), &[0x00]);
            let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
            assert_eq!(request.request_id, "req-2");
            assert_eq!(request.current_wave, 0);

            timeout(
                Duration::from_millis(200),
                recv_start_dp_wave(&mut coordinator.input_sub),
            )
            .await
            .unwrap_err();

            send_outputs(
                &mut data_socket.push,
                RequestBatchOutputs {
                    engine_index: 1,
                    outputs: vec![request_output(
                        "req-2",
                        vec![],
                        Some(EngineCoreFinishReason::Length),
                    )],
                    finished_requests: Some(BTreeSet::from(["req-2".to_string()])),
                    ..Default::default()
                }
                .into(),
            )
            .await;

            let (wave, exclude_engine) = recv_start_dp_wave(&mut coordinator.input_sub).await;
            assert_eq!((wave, exclude_engine), (1, Some(0)));

            timeout(
                Duration::from_millis(200),
                recv_engine_message(&mut data_socket.dealer),
            )
            .await
            .unwrap_err();

            let _ = shutdown1_rx.await;
        }
    });

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            0,
            Some(CoordinatorMode::InProc),
        ),
        &ipc,
    )
    .await;

    let mut stream_1 = client.call(sample_request_with_id("req-1")).await.unwrap().into_outputs();
    let mut stream_2 = client.call(sample_request_with_id("req-2")).await.unwrap().into_outputs();

    let final_1 = timeout(Duration::from_secs(1), stream_1.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(final_1.request_id, "req-1");
    assert_eq!(final_1.finish_reason, Some(EngineCoreFinishReason::Length));
    assert!(timeout(Duration::from_secs(1), stream_1.next()).await.unwrap().is_none());

    let final_2 = timeout(Duration::from_secs(1), stream_2.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(final_2.request_id, "req-2");
    assert_eq!(final_2.finish_reason, Some(EngineCoreFinishReason::Length));
    assert!(timeout(Duration::from_secs(1), stream_2.next()).await.unwrap().is_none());

    tokio::time::sleep(Duration::from_millis(100)).await;

    let mut stream_3 = client.call(sample_request_with_id("req-3")).await.unwrap().into_outputs();
    let final_3 = timeout(Duration::from_secs(1), stream_3.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(final_3.request_id, "req-3");
    assert_eq!(final_3.finish_reason, Some(EngineCoreFinishReason::Length));
    assert!(timeout(Duration::from_secs(1), stream_3.next()).await.unwrap().is_none());

    tokio::time::sleep(Duration::from_millis(100)).await;

    let _ = shutdown0_tx.send(());
    let _ = shutdown1_tx.send(());
    engine0_task.await.unwrap();
    engine1_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coordinator_rebroadcasts_engine_start_wave_control() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown0_tx, shutdown0_rx) = oneshot::channel();
    let engine0_task = tokio::spawn({
        let handshake_address = handshake_address.clone();
        async move {
            let mut engine = setup_mock_engine_sockets(handshake_address, &[0x00, 0x00]).await;
            let mut coordinator =
                engine.coordinator.take().expect("coordinator sockets should be present");

            let (wave, exclude_engine) = recv_start_dp_wave(&mut coordinator.input_sub).await;
            assert_eq!((wave, exclude_engine), (4, Some(1)));

            let _ = shutdown0_rx.await;
        }
    });

    let (shutdown1_tx, shutdown1_rx) = oneshot::channel();
    let engine1_task = tokio::spawn({
        let handshake_address = handshake_address.clone();
        async move {
            let mut engine = setup_mock_engine_sockets(handshake_address, &[0x01, 0x00]).await;
            let mut coordinator =
                engine.coordinator.take().expect("coordinator sockets should be present");

            send_outputs(
                &mut coordinator.output_push,
                DpControlOutput {
                    engine_index: 1,
                    timestamp: 0.0,
                    control: DpControlMessage::StartWave(4),
                }
                .into(),
            )
            .await;

            let (wave, exclude_engine) = recv_start_dp_wave(&mut coordinator.input_sub).await;
            assert_eq!((wave, exclude_engine), (4, Some(1)));

            let _ = shutdown1_rx.await;
        }
    });

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            0,
            Some(CoordinatorMode::InProc),
        ),
        &ipc,
    )
    .await;

    tokio::time::sleep(Duration::from_millis(200)).await;

    let _ = shutdown0_tx.send(());
    let _ = shutdown1_tx.send(());
    engine0_task.await.unwrap();
    engine1_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coordinator_publishes_wave_state_to_frontend_subscribers() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (init_tx, init_rx) = oneshot::channel();
    let (subscribed_tx, subscribed_rx) = oneshot::channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let engine_task = tokio::spawn(async move {
        let mut engine = setup_mock_engine_sockets(handshake_address, &[0x00, 0x00]).await;
        let mut coordinator =
            engine.coordinator.take().expect("coordinator sockets should be present");

        // Finish wave 0 and start wave 1 before any frontend subscribes. The
        // `START_DP_WAVE` broadcast shows the coordinator processed both.
        send_start_wave(&mut coordinator.output_push, 0, 0).await;
        assert_eq!(
            recv_start_dp_wave(&mut coordinator.input_sub).await,
            (0, Some(0))
        );
        send_outputs(
            &mut coordinator.output_push,
            DpControlOutput {
                engine_index: 0,
                timestamp: 0.0,
                control: DpControlMessage::WaveComplete(0),
            }
            .into(),
        )
        .await;
        send_start_wave(&mut coordinator.output_push, 0, 1).await;
        assert_eq!(
            recv_start_dp_wave(&mut coordinator.input_sub).await,
            (1, Some(0))
        );
        let _ = init_tx.send(engine.init.clone());

        subscribed_rx.await.unwrap();
        send_outputs(
            &mut coordinator.output_push,
            DpControlOutput {
                engine_index: 0,
                timestamp: 0.0,
                control: DpControlMessage::WaveComplete(1),
            }
            .into(),
        )
        .await;

        let _ = shutdown_rx.await;
    });

    let client = connect_client_with_ipc(
        handshake_test_config(
            ipc.handshake_endpoint(),
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            Some(CoordinatorMode::InProc),
        ),
        &ipc,
    )
    .await;

    let init = init_rx.await.unwrap();
    let publish_address = init
        .addresses
        .frontend_stats_publish_address
        .expect("frontend publish address should be present");
    let mut frontend = SubSocket::new();
    frontend.connect(&publish_address).await.unwrap();
    frontend.subscribe("").await.unwrap();

    // The wave-only publish `(None, wave, engines_running)` as a msgpack
    // array. A frontend subscribing mid-wave first receives the current state.
    assert_eq!(recv_coordinator_publish(&mut frontend).await, "93c001c3");

    // A wave transition still pending when the frontend subscribed may publish
    // the same state again; the next distinct state is the one that follows.
    subscribed_tx.send(()).unwrap();
    let next_state = loop {
        let state = recv_coordinator_publish(&mut frontend).await;
        if state != "93c001c3" {
            break state;
        }
    };
    assert_eq!(next_state, "93c002c2");

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

/// Override the DP ranks a handshake-owned test config connects to.
fn with_engine_range(
    mut config: EngineCoreClientConfig,
    start_index: u32,
    dp_size: usize,
) -> EngineCoreClientConfig {
    let TransportMode::HandshakeOwner {
        engine_start_index,
        data_parallel_size,
        ..
    } = &mut config.transport_mode
    else {
        unreachable!("expected handshake-owned transport")
    };
    *engine_start_index = start_index;
    *data_parallel_size = dp_size;
    config
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hybrid_lb_frontends_split_ranks_and_follow_rank_zero_coordinator() {
    init_tracing();
    let head_ipc = IpcNamespace::new().unwrap();
    let node_ipc = IpcNamespace::new().unwrap();

    // Engine 0 runs on the rank-0 node and joins only that node's frontend.
    let (wave_done_tx, wave_done_rx) = oneshot::channel();
    let (head_shutdown_tx, head_shutdown_rx) = oneshot::channel();
    let engine0_task = tokio::spawn({
        let head_handshake = head_ipc.handshake_endpoint();
        async move {
            let mut engine = setup_mock_engine_sockets(head_handshake, &[0x00, 0x00]).await;
            let mut coordinator =
                engine.coordinator.take().expect("coordinator sockets should be present");

            // Woken by the wave that engine 1 starts, engine 0 later ends it.
            assert_eq!(
                recv_start_dp_wave(&mut coordinator.input_sub).await,
                (0, Some(1))
            );
            send_outputs(
                &mut coordinator.output_push,
                DpControlOutput {
                    engine_index: 0,
                    timestamp: 0.0,
                    control: DpControlMessage::WaveComplete(0),
                }
                .into(),
            )
            .await;
            let _ = wave_done_tx.send(());
            let _ = head_shutdown_rx.await;
        }
    });

    // Engine 1 runs on the other node and joins both frontends.
    let (init1_tx, init1_rx) = oneshot::channel();
    let (wave_tx, mut wave_rx) = mpsc::unbounded_channel();
    let (node_shutdown_tx, mut node_shutdown_rx) = oneshot::channel();
    let engine1_task = tokio::spawn({
        let head_handshake = head_ipc.handshake_endpoint();
        let node_handshake = node_ipc.handshake_endpoint();
        async move {
            let mut engine =
                setup_hybrid_mock_engine_sockets(head_handshake, node_handshake, &[0x01, 0x00])
                    .await;
            let _ = init1_tx.send(engine.init.clone());
            let mut coordinator =
                engine.coordinator.take().expect("coordinator sockets should be present");
            send_start_wave(&mut coordinator.output_push, 1, 0).await;
            assert_eq!(
                recv_start_dp_wave(&mut coordinator.input_sub).await,
                (0, Some(1))
            );

            // Report the wave stamped on every request until shutdown.
            let data_socket = engine.data_sockets.first_mut().expect("data socket");
            loop {
                tokio::select! {
                    message = recv_engine_message(&mut data_socket.dealer) => {
                        if message[0].as_ref() == [0x00] {
                            let request: EngineCoreRequest =
                                rmp_serde::from_slice(&message[1]).unwrap();
                            let _ = wave_tx.send(request.current_wave);
                        }
                    }
                    _ = &mut node_shutdown_rx => break,
                }
            }
        }
    });

    let head_config = with_engine_range(
        handshake_test_config(
            head_ipc.handshake_endpoint(),
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            Some(CoordinatorMode::InProc),
        ),
        0,
        2,
    );
    let node_config = with_engine_range(
        handshake_test_config(
            node_ipc.handshake_endpoint(),
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        1,
        2,
    );
    let (head, node) = tokio::join!(
        connect_client_with_ipc(head_config, &head_ipc),
        connect_client_with_ipc(node_config, &node_ipc),
    );

    // Rank 0 handshakes with both engines but connects only to its own.
    assert_eq!(head.engine_identities(), vec![[0x00, 0x00].as_slice()]);
    assert_eq!(node.engine_identities(), vec![[0x01, 0x00].as_slice()]);
    assert_eq!(
        (head.data_parallel_size(), node.data_parallel_size()),
        (2, 2)
    );

    // Engine 1 takes its I/O from its own frontend and the DP rendezvous from
    // rank 0.
    let init1 = init1_rx.await.unwrap();
    assert_eq!(init1.addresses.inputs, vec![node_ipc.input_endpoint()]);
    assert_eq!(
        init1
            .parallel_config
            .data_parallel_rendezvous
            .map(|rendezvous| rendezvous.data_parallel_size),
        Some(2)
    );

    // The rank-1 frontend comes to stamp its requests with the wave that rank
    // 0's coordinator advanced to.
    wave_done_rx.await.unwrap();
    let mut streams = Vec::new();
    timeout(Duration::from_secs(2), async {
        for i in 0.. {
            streams.push(node.call(sample_request_with_id(&format!("req-{i}"))).await.unwrap());
            if wave_rx.recv().await.unwrap() == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the rank-1 frontend should follow the rank-0 wave");
    drop(streams);

    let _ = head_shutdown_tx.send(());
    let _ = node_shutdown_tx.send(());
    engine0_task.await.unwrap();
    engine1_task.await.unwrap();
    head.shutdown().await.unwrap();
    node.shutdown().await.unwrap();
}

/// Connect a rank-0 frontend serving DP ranks [0, 1) of 2 while the given
/// engines join it, and return the startup error.
async fn rank_zero_startup_error(engines: Vec<([u8; 2], MockEngineConfig)>) -> String {
    let ipc = IpcNamespace::new().unwrap();
    let engine_tasks = engines
        .into_iter()
        .map(|(engine_id, config)| {
            tokio::spawn(crate::mock_engine::connect_to_frontend(
                ipc.handshake_endpoint(),
                EngineId::from(&engine_id),
                config,
            ))
        })
        .collect::<Vec<_>>();
    let config = with_engine_range(
        handshake_test_config(
            ipc.handshake_endpoint(),
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        0,
        2,
    );
    let Err(error) = EngineCoreClient::connect(config.with_local_input_output_addresses(
        Some(ipc.input_endpoint()),
        Some(ipc.output_endpoint()),
    ))
    .await
    else {
        panic!("rank-0 startup should fail");
    };
    for task in engine_tasks {
        task.abort();
    }
    error.to_report_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn partitioned_handshake_rejects_unexpected_ranks_and_headless_remote_engines() {
    init_tracing();
    let headless = MockEngineConfig::default();
    let hybrid = MockEngineConfig {
        headless: false,
        ..MockEngineConfig::default()
    };

    expect_test::expect!["unexpected startup handshake message: engine EngineId(0500) is not one of the expected DP ranks 0..2"].assert_eq(
        &rank_zero_startup_error(vec![
            ([0x00, 0x00], headless.clone()),
            ([0x05, 0x00], hybrid),
        ])
        .await,
    );
    expect_test::expect!["unexpected startup handshake message: the engine of DP rank 1 joined headless; in hybrid or external DP LB every node runs its own frontend"].assert_eq(
        &rank_zero_startup_error(vec![
            ([0x00, 0x00], headless.clone()),
            ([0x01, 0x00], headless),
        ])
        .await,
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handshake_checks_parallel_config_hashes_only_for_coordinated_dp() {
    init_tracing();

    async fn connect_engines_with_different_hashes(
        ipc: &IpcNamespace,
        coordinator_mode: Option<CoordinatorMode>,
    ) -> crate::Result<EngineCoreClient> {
        let engine_tasks = ["a", "b"]
            .into_iter()
            .enumerate()
            .map(|(index, hash)| {
                tokio::spawn(crate::mock_engine::connect_to_frontend(
                    ipc.handshake_endpoint(),
                    EngineId::from(&[index as u8, 0x00]),
                    MockEngineConfig {
                        parallel_config_hash: Some(hash.to_string()),
                        ..MockEngineConfig::default()
                    },
                ))
            })
            .collect::<Vec<_>>();
        let result = EngineCoreClient::connect(
            handshake_test_config(
                ipc.handshake_endpoint(),
                2,
                "test-model",
                Duration::from_secs(2),
                0,
                coordinator_mode,
            )
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
        )
        .await;
        for task in engine_tasks {
            task.abort();
        }
        result
    }

    // Dense DP ranks share no collectives, so their configs may differ.
    let ipc = IpcNamespace::new().unwrap();
    let client = connect_engines_with_different_hashes(&ipc, None).await.unwrap();
    client.shutdown().await.unwrap();

    let ipc = IpcNamespace::new().unwrap();
    let Err(error) =
        connect_engines_with_different_hashes(&ipc, Some(CoordinatorMode::InProc)).await
    else {
        panic!("coordinated DP startup should fail");
    };
    assert!(
        error
            .to_report_string()
            .contains("launch every DP rank with the same parallel config"),
        "{}",
        error.to_report_string()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn coordinator_accepts_stats_only_outputs() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let engine_task = tokio::spawn(async move {
        let mut engine = setup_mock_engine_sockets(handshake_address, &[0x00, 0x00]).await;
        let mut coordinator =
            engine.coordinator.take().expect("coordinator sockets should be present");
        let data_socket = engine.data_sockets.first_mut().expect("data socket");

        send_outputs(
            &mut coordinator.output_push,
            RequestBatchOutputs {
                outputs: Vec::new(),
                scheduler_stats: Some(Box::new(SchedulerStats {
                    num_running_reqs: 1,
                    current_wave: 0,
                    ..Default::default()
                })),
                ..Default::default()
            }
            .into(),
        )
        .await;

        let add = recv_engine_message(&mut data_socket.dealer).await;
        assert_eq!(add[0].as_ref(), &[0x00]);
        let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
        assert_eq!(request.request_id, "req-stats");

        send_outputs(
            &mut data_socket.push,
            RequestBatchOutputs {
                outputs: vec![request_output(
                    "req-stats",
                    vec![],
                    Some(EngineCoreFinishReason::Length),
                )],
                finished_requests: Some(BTreeSet::from(["req-stats".to_string()])),
                ..Default::default()
            }
            .into(),
        )
        .await;

        let _ = shutdown_rx.await;
    });

    let client = connect_client_with_ipc(
        handshake_test_config(
            ipc.handshake_endpoint(),
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            Some(CoordinatorMode::InProc),
        ),
        &ipc,
    )
    .await;

    let mut stream = client.call(sample_request_with_id("req-stats")).await.unwrap().into_outputs();
    let final_output =
        timeout(Duration::from_secs(1), stream.next()).await.unwrap().unwrap().unwrap();
    assert_eq!(final_output.request_id, "req-stats");
    assert_eq!(
        final_output.finish_reason,
        Some(EngineCoreFinishReason::Length)
    );
    assert!(client.is_healthy());

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_fail_closes_when_main_output_path_receives_dp_control() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-0".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add_1 = recv_engine_message(dealer).await;
                assert_eq!(add_1[0].as_ref(), &[0x00]);
                let request_1: EngineCoreRequest = rmp_serde::from_slice(&add_1[1]).unwrap();
                assert_eq!(request_1.client_index, 7);
                assert_eq!(request_1.request_id, "req-1");

                let add_2 = recv_engine_message(dealer).await;
                assert_eq!(add_2[0].as_ref(), &[0x00]);
                let request_2: EngineCoreRequest = rmp_serde::from_slice(&add_2[1]).unwrap();
                assert_eq!(request_2.client_index, 7);
                assert_eq!(request_2.request_id, "req-2");

                send_outputs(
                    push,
                    UtilityCallOutput {
                        output: UtilityOutput {
                            call_id: 1_u64.into(),
                            failure_message: None,
                            result: None,
                        },
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
                send_outputs(
                    push,
                    DpControlOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        control: DpControlMessage::StartWave(3),
                    }
                    .into(),
                )
                .await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output("req-1", vec![999], None)],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                tokio::time::sleep(Duration::from_millis(50)).await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            7,
            None,
        ),
        &ipc,
    )
    .await;
    assert_eq!(client.engine_identities()[0], b"engine-0");
    assert!(client.ready_responses()[0].max_model_len > 0);
    assert_eq!(client.vllm_version(), "test-vllm-version");

    let mut stream_1 = client.call(sample_request_with_id("req-1")).await.unwrap().into_outputs();
    let mut stream_2 = client.call(sample_request_with_id("req-2")).await.unwrap().into_outputs();

    let error_2 = timeout(Duration::from_secs(1), stream_2.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert!(is_unexpected_dispatcher_output(&error_2));

    let error_1 = timeout(Duration::from_secs(1), stream_1.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert!(is_unexpected_dispatcher_output(&error_1));

    assert_matches!(
        client.health_error().as_deref(),
        Some(error) if is_unexpected_dispatcher_output(error)
    );

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn duplicate_request_ids_are_rejected_without_sending_a_second_add() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-dup".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add_1 = recv_engine_message(dealer).await;
                assert_eq!(add_1[0].as_ref(), &[0x00]);
                let request_1: EngineCoreRequest = rmp_serde::from_slice(&add_1[1]).unwrap();
                assert_eq!(request_1.request_id, "req-1");

                timeout(Duration::from_millis(200), dealer.recv()).await.unwrap_err();

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            "req-1",
                            vec![],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let mut stream = client.call(sample_request()).await.unwrap().into_outputs();
    let error = match client.call(sample_request()).await {
        Ok(_) => panic!("expected duplicate request error"),
        Err(error) => error,
    };
    assert_matches!(
        error,
        Error::DuplicateRequestId { request_id } if request_id == "req-1"
    );

    let final_output =
        timeout(Duration::from_secs(1), stream.next()).await.unwrap().unwrap().unwrap();
    assert_eq!(
        final_output.finish_reason,
        Some(EngineCoreFinishReason::Length)
    );
    assert!(timeout(Duration::from_secs(1), stream.next()).await.unwrap().is_none());
    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finished_requests_without_final_output_is_treated_as_unexpected_close() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-finished-only".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: Vec::new(),
                        finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                timeout(Duration::from_millis(200), dealer.recv()).await.unwrap_err();
                let _ = push;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let mut stream = client.call(sample_request()).await.unwrap().into_outputs();
    let error = timeout(Duration::from_secs(1), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert_matches!(
        error,
        Error::RequestStreamClosed { request_id } if request_id == "req-1"
    );
    assert!(timeout(Duration::from_secs(1), stream.next()).await.unwrap().is_none());

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_a_live_stream_triggers_abort() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-drop".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output("req-1", vec![99], None)],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                let abort =
                    timeout(Duration::from_secs(1), recv_engine_message(dealer)).await.unwrap();
                assert_eq!(abort[0].as_ref(), &[0x01]);
                let aborted_ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                assert_eq!(aborted_ids, vec!["req-1".to_string()]);
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let mut stream = client.call(sample_request()).await.unwrap().into_outputs();
    let first = timeout(Duration::from_secs(1), stream.next()).await.unwrap().unwrap().unwrap();
    assert_eq!(first.new_token_ids, vec![99]);
    drop(stream);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test]
async fn dropping_multiple_live_streams_aborts_all_in_a_burst() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-burst".to_vec();
    let request_ids = ["req-1", "req-2", "req-3"];

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                for _ in 0..3 {
                    let add = recv_engine_message(dealer).await;
                    assert_eq!(add[0].as_ref(), &[0x00]);
                }
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output("req-1", vec![99], None),
                            request_output("req-2", vec![99], None),
                            request_output("req-3", vec![99], None),
                        ],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                // Aborts may coalesce into one burst or split across several.
                let mut aborted = BTreeSet::new();
                while aborted.len() < 3 {
                    let abort =
                        timeout(Duration::from_secs(1), recv_engine_message(dealer)).await.unwrap();
                    assert_eq!(abort[0].as_ref(), &[0x01]);
                    let ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                    aborted.extend(ids);
                }
                assert_eq!(
                    aborted,
                    BTreeSet::from([
                        "req-1".to_string(),
                        "req-2".to_string(),
                        "req-3".to_string()
                    ])
                );
                // No spurious extra aborts.
                timeout(Duration::from_millis(100), recv_engine_message(dealer))
                    .await
                    .unwrap_err();
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    // Open every request first so all three adds reach the engine before it
    // emits outputs, then drain the first token from each stream.
    let mut streams = Vec::new();
    for id in request_ids {
        streams.push(client.call(sample_request_with_id(id)).await.unwrap().into_outputs());
    }
    for stream in streams.iter_mut() {
        let first = timeout(Duration::from_secs(1), stream.next()).await.unwrap().unwrap().unwrap();
        assert_eq!(first.new_token_ids, vec![99]);
    }
    // Drop the whole burst back-to-back so the abort worker can batch them.
    drop(streams);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dispatcher_failure_propagates_to_streams_and_future_calls() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-fail".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                let _ = recv_engine_message(dealer).await;

                push.send(ZmqMessage::from(vec![0xc1])).await.unwrap();
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let mut stream_1 = client.call(sample_request_with_id("req-1")).await.unwrap().into_outputs();
    let mut stream_2 = client.call(sample_request_with_id("req-2")).await.unwrap().into_outputs();

    let error_1 = timeout(Duration::from_secs(1), stream_1.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    let error_2 = timeout(Duration::from_secs(1), stream_2.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert!(is_decode_error(&error_1));
    assert!(is_decode_error(&error_2));
    assert!(is_decode_error(
        client.health_error().as_deref().expect("health error recorded")
    ));

    let abort_error = client.abort(&["req-1".to_string()]).await.unwrap_err();
    assert!(is_decode_error(&abort_error));

    let add_error = match client.call(sample_request_with_id("req-3")).await {
        Ok(_) => panic!("expected dispatcher closed error"),
        Err(error) => error,
    };
    assert!(is_decode_error(&add_error));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn is_sleeping_wrapper_sends_typed_request_and_returns_typed_response() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-utility-success".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);

                let payload = decode_value(&utility[1]);
                let array = match payload {
                    Value::Array(array) => array,
                    other => panic!("expected utility payload array, got {other:?}"),
                };
                assert_eq!(array.len(), 4);
                assert_eq!(array[0], Value::from(5));
                let call_id = array[1].as_u64().expect("call_id");
                assert_eq!(array[2], Value::from("is_sleeping"));
                assert_eq!(array[3], Value::Array(Vec::new()));

                send_outputs(
                    push,
                    UtilityCallOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call_id.into(),
                            failure_message: None,
                            result: Some(utility_result_value(true)),
                        },
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            5,
            None,
        ),
        &ipc,
    )
    .await;

    let result = client.is_sleeping().await.unwrap();
    assert!(result);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn call_utility_waits_for_all_engines_before_returning_error() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (failure_sent_tx, failure_sent_rx) = oneshot::channel();
    let (shutdown_tx_0, engine_task_0) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0).into_frame().to_vec(),
        move |dealer, push| {
            Box::pin(async move {
                let utility = recv_engine_message(dealer).await;
                let payload = decode_value(&utility[1]);
                let call_id =
                    payload.as_array().and_then(|array| array[1].as_u64()).expect("call_id");
                send_outputs(
                    push,
                    UtilityCallOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call_id.into(),
                            failure_message: Some("boom".to_string()),
                            result: None,
                        },
                    }
                    .into(),
                )
                .await;
                let _ = failure_sent_tx.send(());
            })
        },
    );
    let (second_received_tx, second_received_rx) = oneshot::channel();
    let (release_second_tx, release_second_rx) = oneshot::channel();
    let (shutdown_tx_1, engine_task_1) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(1).into_frame().to_vec(),
        move |dealer, push| {
            Box::pin(async move {
                let utility = recv_engine_message(dealer).await;
                let payload = decode_value(&utility[1]);
                let call_id =
                    payload.as_array().and_then(|array| array[1].as_u64()).expect("call_id");
                let _ = second_received_tx.send(());
                let _ = release_second_rx.await;
                send_outputs(
                    push,
                    UtilityCallOutput {
                        engine_index: 1,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call_id.into(),
                            failure_message: None,
                            result: Some(utility_result_value(true)),
                        },
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = std::sync::Arc::new(
        connect_client_with_ipc(
            handshake_test_config(
                handshake_address,
                2,
                "test-model",
                Duration::from_secs(2),
                0,
                None,
            ),
            &ipc,
        )
        .await,
    );
    let call_client = client.clone();
    let call =
        tokio::spawn(async move { call_client.call_utility::<bool, _>("test_mutation", ()).await });

    failure_sent_rx.await.unwrap();
    second_received_rx.await.unwrap();
    timeout(Duration::from_secs(2), async {
        while client.pending_utility_call_count() != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("wait for first engine failure");
    assert!(!call.is_finished());

    let _ = release_second_tx.send(());
    let error = call.await.unwrap().unwrap_err();
    assert_matches!(
        error,
        Error::UtilityCallFailed {
            method,
            message,
            ..
        } if method == "test_mutation" && message == "boom"
    );

    let _ = shutdown_tx_0.send(());
    let _ = shutdown_tx_1.send(());
    engine_task_0.await.unwrap();
    engine_task_1.await.unwrap();
    let client = std::sync::Arc::try_unwrap(client)
        .unwrap_or_else(|_| panic!("utility task retained client after completion"));
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_utility_call_still_collects_the_reply() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (received_tx, received_rx) = oneshot::channel();
    let (cancelled_tx, cancelled_rx) = oneshot::channel::<()>();
    let (_shutdown, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        vec![0x00, 0x00],
        |dealer, push| {
            Box::pin(async move {
                let utility = recv_engine_message(dealer).await;
                let payload = decode_value(&utility[1]);
                let call_id = payload.as_array().expect("utility payload array")[1]
                    .as_u64()
                    .expect("call_id");
                let _ = received_tx.send(());
                cancelled_rx.await.unwrap();
                send_outputs(
                    push,
                    UtilityCallOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call_id.into(),
                            failure_message: None,
                            result: Some(utility_result_value(true)),
                        },
                    }
                    .into(),
                )
                .await;
                std::future::pending::<()>().await;
            })
        },
    );
    let client = std::sync::Arc::new(
        connect_client_with_ipc(
            handshake_test_config(
                handshake_address,
                1,
                "test-model",
                Duration::from_secs(2),
                0,
                None,
            ),
            &ipc,
        )
        .await,
    );
    let call_client = client.clone();
    let call =
        tokio::spawn(async move { call_client.call_utility::<bool, _>("add_lora", ()).await });

    received_rx.await.unwrap();
    call.abort();
    assert!(call.await.unwrap_err().is_cancelled());
    // The call keeps waiting for the engine after its caller is gone.
    assert_eq!(client.pending_utility_call_count(), 1);
    cancelled_tx.send(()).unwrap();
    timeout(Duration::from_secs(2), async {
        while client.pending_utility_call_count() > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the reply resolves the waiter");

    engine_task.abort();
    let client = std::sync::Arc::try_unwrap(client)
        .unwrap_or_else(|_| panic!("utility task retained client after cancellation"));
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dispatcher_failure_propagates_to_waiting_utility_calls() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-utility-dispatcher-fail".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);

                push.send(ZmqMessage::from(vec![0xc1])).await.unwrap();
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let error = client.call_utility::<bool, _>("is_sleeping", ()).await.unwrap_err();
    assert!(is_decode_error(&error));
    assert!(is_decode_error(
        client.health_error().as_deref().expect("health error recorded")
    ));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

// Runs the handshake on the test's own single-threaded runtime, where the clock
// can be paused; `EngineCoreClient::connect` would run it on the ZMQ runtime.
#[tokio::test]
async fn connect_times_out_without_ready_message() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let engine = async {
        wait_for_endpoint(&handshake_address, Duration::from_secs(5)).await.unwrap();

        let mut options = SocketOptions::default();
        options.peer_identity(PeerIdentity::try_from(b"engine-timeout".to_vec()).unwrap());
        let mut handshake = DealerSocket::with_options(options);
        handshake.connect(&handshake_address).await.unwrap();
        handshake
            .send(ZmqMessage::from(
                rmp_serde::to_vec_named(&ready_message("HELLO")).unwrap(),
            ))
            .await
            .unwrap();

        // INIT means the client is past the HELLO stage. From here on only the
        // READY timeout is pending, so the paused clock jumps straight to it.
        let _ = handshake.recv().await.unwrap();
        tokio::time::pause();
        // Keep the socket open until the client has given up.
        std::future::pending::<()>().await;
    };

    let (input_address, output_address) = (ipc.input_endpoint(), ipc.output_endpoint());
    let client = connect_handshake(
        &handshake_address,
        0,
        1,
        1,
        "127.0.0.1",
        Some(&input_address),
        Some(&output_address),
        false,
        false,
        Some(Duration::from_secs(10)),
    );
    let result = tokio::select! {
        result = client => result,
        () = engine => unreachable!("the engine never finishes"),
    };

    let error = match result {
        Ok(_) => panic!("expected ready timeout"),
        Err(error) => error,
    };

    let message = error.to_report_string();
    assert!(message.contains("timed out"), "{message}");
    assert!(message.contains("READY"), "{message}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn engine_core_dead_sentinel_marks_client_unhealthy_and_sticks() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-dead".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |_dealer, push| {
            Box::pin(async move {
                push.send(ZmqMessage::from(ENGINE_CORE_DEAD_SENTINEL.to_vec())).await.unwrap();
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    timeout(Duration::from_secs(2), async {
        while client.is_healthy() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("wait for unhealthy client");

    assert!(!client.is_healthy());
    assert_matches!(
        client.health_error().as_deref(),
        Some(Error::EngineCoreDead)
    );

    let error = client.call_utility::<bool, _>("is_sleeping", ()).await.unwrap_err();
    assert!(
        is_dispatcher_closed(&error) || is_engine_core_dead(&error),
        "unexpected error: {error:?}"
    );
    assert_matches!(
        client.health_error().as_deref(),
        Some(Error::EngineCoreDead)
    );

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

/// A killed engine sends no `ENGINE_CORE_DEAD` sentinel: its input connection
/// closing fails the in-flight requests and marks the client unhealthy.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn engine_disconnect_fails_in_flight_requests_and_marks_client_unhealthy() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (request_received_tx, request_received_rx) = oneshot::channel();
    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-killed".to_vec(),
        move |dealer, _push| {
            Box::pin(async move {
                recv_engine_message(dealer).await;
                let _ = request_received_tx.send(());
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let mut stream = client
        .call(sample_request_with_id("req-in-flight"))
        .await
        .unwrap()
        .into_outputs();
    timeout(Duration::from_secs(2), request_received_rx)
        .await
        .expect("wait for the engine to receive the request")
        .unwrap();

    // Drop the engine's sockets without a sentinel, as a killed process does.
    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();

    let error = timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("in-flight request must fail promptly")
        .expect("stream must yield the failure")
        .expect_err("request must fail");
    assert!(
        is_engine_disconnected(&error),
        "unexpected error: {error:?}"
    );
    assert!(!client.is_healthy());
    assert_matches!(
        client.health_error().as_deref(),
        Some(Error::EngineDisconnected { .. })
    );

    let error = client
        .call(sample_request_with_id("req-after-disconnect"))
        .await
        .err()
        .expect("later requests must be rejected");
    assert!(
        is_engine_disconnected(&error),
        "unexpected error: {error:?}"
    );

    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn output_loop_failure_marks_client_unhealthy_and_records_first_error() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-output-failure".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |_dealer, push| {
            Box::pin(async move {
                send_output_frames(
                    push,
                    vec![
                        bytes::Bytes::from_static(b"frame-1"),
                        bytes::Bytes::from_static(b"frame-2"),
                    ],
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    timeout(Duration::from_secs(2), async {
        while client.is_healthy() {
            let _ = client.call_utility::<bool, _>("is_sleeping", ()).await;
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("wait for unhealthy client");

    assert!(!client.is_healthy());
    assert!(is_decode_error(
        client.health_error().as_deref().expect("health error recorded")
    ));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_decodes_multipart_logprob_outputs() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-multipart-logprobs".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.request_id, "req-1");

                send_output_frames(push, multipart_logprob_output_frames("req-1")).await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let stream = client.call(sample_request()).await.unwrap().into_outputs();
    let outputs = stream.collect::<Vec<_>>().await;
    assert_eq!(outputs.len(), 1);

    let output = outputs.into_iter().next().unwrap().unwrap();
    assert_eq!(output.output.new_token_ids, vec![7, 8]);
    assert_eq!(
        output.output.finish_reason,
        Some(EngineCoreFinishReason::Length)
    );
    expect_sample_logprobs(output.output.new_logprobs.as_ref().expect("logprobs decoded"));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

/// The engine gathers sample logprobs at the widest request in its batch, so
/// each stream cuts the rows to what its own request asked for.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streams_cut_batched_sample_logprobs_to_each_request_width() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-logprobs-width".to_vec();
    // (request ID, `logprobs`, `logprob_token_ids`, expected entries per row)
    let cases = [
        ("top-0", Some(0), None, 1),
        ("token-ids-1", None, Some(vec![11]), 2),
        ("top-2", Some(2), None, 3),
        ("full-vocab", Some(-1), None, 3),
    ];

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        move |dealer, push| {
            Box::pin(async move {
                let mut outputs = Vec::new();
                for _ in 0..4 {
                    let add = recv_engine_message(dealer).await;
                    let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                    // Every row is three entries wide: the sampled token plus
                    // the two candidates of the widest request.
                    let entries = [10, 11, 12].map(|token_id| TokenLogprob {
                        token_id,
                        logprob: -1.0,
                        rank: 1,
                    });
                    outputs.push(EngineCoreOutput {
                        new_logprobs: Some(MaybeWireLogprobs::Direct(Logprobs {
                            positions: vec![
                                PositionLogprobs {
                                    entries: entries.to_vec()
                                };
                                2
                            ],
                        })),
                        ..request_output(
                            &request.request_id,
                            vec![10, 10],
                            Some(EngineCoreFinishReason::Length),
                        )
                    });
                }
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs,
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let mut streams = Vec::new();
    for (request_id, logprobs, logprob_token_ids, _) in &cases {
        let mut request = sample_request_with_id(request_id);
        let params = request.sampling_params.as_mut().unwrap();
        params.logprobs = *logprobs;
        params.logprob_token_ids = logprob_token_ids.clone();
        streams.push(client.call(request).await.unwrap().into_outputs());
    }
    for (stream, (request_id, _, _, width)) in streams.into_iter().zip(&cases) {
        let outputs = stream.collect::<Vec<_>>().await;
        let [output] = outputs.try_into().unwrap();
        let logprobs = output.unwrap().output.new_logprobs.expect("logprobs decoded");
        let rows = (logprobs.positions.iter())
            .map(|position| position.entries.iter().map(|entry| entry.token_id).collect())
            .collect::<Vec<Vec<u32>>>();
        assert_eq!(
            rows,
            vec![[10, 11, 12][..*width].to_vec(); 2],
            "{request_id}"
        );
    }

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_sends_prompt_block_hashes_for_engine_prefix_hash_config() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    // The engine's NONE_HASH for `sha256` with the default seed, and the
    // hashes the Python engine computes for this prompt.
    let ready_response = EngineCoreReadyResponse {
        prefix_hash_config: Some(PrefixHashConfig {
            hash_algo: "sha256".to_string(),
            hash_block_size: 16,
            none_hash: BlockHash(
                hex::decode("066b1e8987e027138e98701c46128929378935f9b6cd1549105ae6b4f0d71198")
                    .unwrap(),
            ),
            num_lookahead_tokens: 0,
        }),
        ..default_ready_response()
    };
    let edge_tokens = [0, 1, 23, 24, 255, 256, 65535, 65536, 151_645, 0x7fff_ffff];
    let request = EngineCoreRequest {
        prompt_token_ids: Some([edge_tokens.repeat(3), vec![7, 8]].concat().into()),
        block_hashes: None,
        ..sample_request()
    };

    let (shutdown_tx, engine_task) = spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        b"engine-block-hashes".to_vec(),
        ready_response,
        move |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                let hashes = request.block_hashes.expect("prompt block hashes");
                let hashes = hashes.iter().map(|hash| hex::encode(&hash.0)).collect::<Vec<_>>();
                assert_eq!(
                    hashes,
                    [
                        "00e88e4087ec88315eb29afe9c001411b274ead7ffbc56e35b824d2c8817b280",
                        "70de07ec6eed1e78ee32aa5f2c17e7eddda8068507c29e9562b43e0f0a872fe0",
                    ]
                );

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            "req-1",
                            vec![],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let outputs = client.call(request).await.unwrap().into_outputs().collect::<Vec<_>>().await;
    assert_eq!(outputs.len(), 1);
    outputs[0].as_ref().unwrap();

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_sends_large_multimodal_tensor_as_aux_frame() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-multimodal-aux".to_vec();
    let tensor_data = (0..64).map(|value| value as f32).collect::<Vec<_>>();
    let expected_bytes =
        tensor_data.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>();
    let mut request = sample_multimodal_request();
    request.mm_features.as_mut().unwrap()[0]
        .data
        .as_mut()
        .unwrap()
        .get_mut("pixel_values")
        .unwrap()
        .data = Some(MmKwargValue::Tensor(
        WireTensor::from_f32(vec![64], tensor_data).unwrap(),
    ));

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        move |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add.len(), 3);
                assert_eq!(add[0].as_ref(), &[0x00]);
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                let MmKwargValue::Tensor(tensor) =
                    request.mm_features.as_ref().unwrap()[0].data.as_ref().unwrap()["pixel_values"]
                        .data
                        .as_ref()
                        .unwrap()
                else {
                    panic!("expected tensor");
                };
                assert_eq!(tensor.data, WireArrayData::AuxIndex(1));
                assert_eq!(add[2].as_ref(), expected_bytes);

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            "req-mm",
                            vec![],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from(["req-mm".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let outputs = client.call(request).await.unwrap().into_outputs().collect::<Vec<_>>().await;
    assert_eq!(outputs.len(), 1);
    outputs[0].as_ref().unwrap();

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_engine_client_shares_transport_and_routes_by_inflight_count() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (engine_0_seen_tx, mut engine_0_seen_rx) = mpsc::unbounded_channel();
    let (engine_1_seen_tx, engine_1_seen_rx) = oneshot::channel();
    let (finish_req_1_tx, finish_req_1_rx) = oneshot::channel();
    let (finish_req_2_tx, finish_req_2_rx) = oneshot::channel();
    let (finish_req_3_tx, finish_req_3_rx) = oneshot::channel();

    let (init_rx_0, shutdown_tx_0, engine_task_0) = spawn_mock_engine_task_with_init(
        handshake_address.clone(),
        b"engine-0".to_vec(),
        |dealer, push| {
            Box::pin(async move {
                let add_1 = recv_engine_message(dealer).await;
                assert_eq!(add_1[0].as_ref(), &[0x00]);
                let request_1: EngineCoreRequest = rmp_serde::from_slice(&add_1[1]).unwrap();
                assert_eq!(request_1.request_id, "req-1");
                engine_0_seen_tx.send(request_1.request_id.clone()).unwrap();
                finish_req_1_rx.await.unwrap();
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            &request_1.request_id,
                            vec![10],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from([request_1.request_id.clone()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                let add_3 = recv_engine_message(dealer).await;
                assert_eq!(add_3[0].as_ref(), &[0x00]);
                let request_3: EngineCoreRequest = rmp_serde::from_slice(&add_3[1]).unwrap();
                assert_eq!(request_3.request_id, "req-3");
                engine_0_seen_tx.send(request_3.request_id.clone()).unwrap();
                finish_req_3_rx.await.unwrap();
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            &request_3.request_id,
                            vec![30],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from([request_3.request_id.clone()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );
    let (init_rx_1, shutdown_tx_1, engine_task_1) = spawn_mock_engine_task_with_init(
        handshake_address.clone(),
        b"engine-1".to_vec(),
        |dealer, push| {
            Box::pin(async move {
                let add_2 = recv_engine_message(dealer).await;
                assert_eq!(add_2[0].as_ref(), &[0x00]);
                let request_2: EngineCoreRequest = rmp_serde::from_slice(&add_2[1]).unwrap();
                assert_eq!(request_2.request_id, "req-2");
                let _ = engine_1_seen_tx.send(request_2.request_id.clone());
                finish_req_2_rx.await.unwrap();
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        engine_index: 1,
                        outputs: vec![request_output(
                            &request_2.request_id,
                            vec![20],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from([request_2.request_id.clone()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address.clone(),
            2,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let init_0 = timeout(Duration::from_secs(1), init_rx_0).await.unwrap().unwrap();
    let init_1 = timeout(Duration::from_secs(1), init_rx_1).await.unwrap().unwrap();
    assert_eq!(init_0.addresses.inputs, vec![ipc.input_endpoint()]);
    assert_eq!(init_1.addresses.inputs, vec![ipc.input_endpoint()]);
    assert_eq!(init_0.addresses.outputs, vec![ipc.output_endpoint()]);
    assert_eq!(init_1.addresses.outputs, vec![ipc.output_endpoint()]);
    // Without coordinated DP, engines keep their own rendezvous config.
    assert_eq!(init_0.parallel_config, HandshakeParallelConfig::default());
    assert_eq!(init_1.parallel_config, HandshakeParallelConfig::default());

    assert_eq!(client.input_address(), ipc.input_endpoint());
    assert_eq!(client.output_address(), ipc.output_endpoint());
    assert_eq!(client.engine_count(), 2);
    assert_eq!(
        client.engine_identities(),
        vec![b"engine-0".as_slice(), b"engine-1".as_slice()]
    );
    assert_eq!(client.ready_responses().len(), 2);
    assert_eq!(client.engine_identities()[0], b"engine-0");

    let mut stream_1 = client.call(sample_request_with_id("req-1")).await.unwrap().into_outputs();
    let mut stream_2 = client.call(sample_request_with_id("req-2")).await.unwrap().into_outputs();
    assert_eq!(
        timeout(Duration::from_secs(1), engine_0_seen_rx.recv()).await.unwrap().unwrap(),
        "req-1"
    );
    assert_eq!(
        timeout(Duration::from_secs(1), engine_1_seen_rx).await.unwrap().unwrap(),
        "req-2"
    );

    let _ = finish_req_1_tx.send(());
    let final_1 = timeout(Duration::from_secs(1), stream_1.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(final_1.engine_index, 0);
    assert_eq!(final_1.new_token_ids, vec![10]);
    assert_eq!(final_1.finish_reason, Some(EngineCoreFinishReason::Length));

    let mut stream_3 = client.call(sample_request_with_id("req-3")).await.unwrap().into_outputs();
    assert_eq!(
        timeout(Duration::from_secs(1), engine_0_seen_rx.recv()).await.unwrap().unwrap(),
        "req-3"
    );

    let _ = finish_req_3_tx.send(());
    let final_3 = timeout(Duration::from_secs(1), stream_3.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(final_3.engine_index, 0);
    assert_eq!(final_3.new_token_ids, vec![30]);
    assert_eq!(final_3.finish_reason, Some(EngineCoreFinishReason::Length));

    let _ = finish_req_2_tx.send(());
    let final_2 = timeout(Duration::from_secs(1), stream_2.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(final_2.engine_index, 1);
    assert_eq!(final_2.new_token_ids, vec![20]);
    assert_eq!(final_2.finish_reason, Some(EngineCoreFinishReason::Length));

    assert!(timeout(Duration::from_secs(1), stream_1.next()).await.unwrap().is_none());
    assert!(timeout(Duration::from_secs(1), stream_2.next()).await.unwrap().is_none());
    assert!(timeout(Duration::from_secs(1), stream_3.next()).await.unwrap().is_none());

    let _ = shutdown_tx_0.send(());
    let _ = shutdown_tx_1.send(());
    engine_task_0.await.unwrap();
    engine_task_1.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_engine_abort_is_grouped_and_utility_fans_out_to_all_engines() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx_0, engine_task_0) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0).into_frame().to_vec(),
        |dealer, push| {
            Box::pin(async move {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);
                let payload = decode_value(&utility[1]);
                let array = match payload {
                    Value::Array(array) => array,
                    other => panic!("expected utility payload array, got {other:?}"),
                };
                let call_id = array[1].as_u64().expect("call_id");
                assert_eq!(array[2], Value::from("is_sleeping"));
                send_outputs(
                    push,
                    UtilityCallOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call_id.into(),
                            failure_message: None,
                            result: Some(utility_result_value(true)),
                        },
                    }
                    .into(),
                )
                .await;

                let add_1 = recv_engine_message(dealer).await;
                assert_eq!(add_1[0].as_ref(), &[0x00]);
                let request_1: EngineCoreRequest = rmp_serde::from_slice(&add_1[1]).unwrap();
                assert_eq!(request_1.request_id, "req-1");

                let abort = recv_engine_message(dealer).await;
                assert_eq!(abort[0].as_ref(), &[0x01]);
                let aborted_ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                assert_eq!(aborted_ids, vec!["req-1".to_string()]);
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            "req-1",
                            vec![],
                            Some(EngineCoreFinishReason::Abort),
                        )],
                        finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (shutdown_tx_1, engine_task_1) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(1).into_frame().to_vec(),
        |dealer, push| {
            Box::pin(async move {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);
                let payload = decode_value(&utility[1]);
                let array = match payload {
                    Value::Array(array) => array,
                    other => panic!("expected utility payload array, got {other:?}"),
                };
                let call_id = array[1].as_u64().expect("call_id");
                assert_eq!(array[2], Value::from("is_sleeping"));
                send_outputs(
                    push,
                    UtilityCallOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call_id.into(),
                            failure_message: None,
                            result: Some(utility_result_value(true)),
                        },
                    }
                    .into(),
                )
                .await;

                let add_2 = recv_engine_message(dealer).await;
                assert_eq!(add_2[0].as_ref(), &[0x00]);
                let request_2: EngineCoreRequest = rmp_serde::from_slice(&add_2[1]).unwrap();
                assert_eq!(request_2.request_id, "req-2");

                let abort = recv_engine_message(dealer).await;
                assert_eq!(abort[0].as_ref(), &[0x01]);
                let aborted_ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                assert_eq!(aborted_ids, vec!["req-2".to_string()]);
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        engine_index: 1,
                        outputs: vec![request_output(
                            "req-2",
                            vec![],
                            Some(EngineCoreFinishReason::Abort),
                        )],
                        finished_requests: Some(BTreeSet::from(["req-2".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            5,
            None,
        ),
        &ipc,
    )
    .await;

    assert!(client.is_sleeping().await.unwrap());

    let mut stream_1 = client.call(sample_request_with_id("req-1")).await.unwrap().into_outputs();
    let mut stream_2 = client.call(sample_request_with_id("req-2")).await.unwrap().into_outputs();

    client
        .abort(&[
            "req-2".to_string(),
            "req-1".to_string(),
            "unknown".to_string(),
        ])
        .await
        .unwrap();

    let final_1 = timeout(Duration::from_secs(1), stream_1.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(final_1.engine_index, 0);
    assert_eq!(final_1.finish_reason, Some(EngineCoreFinishReason::Abort));

    let final_2 = timeout(Duration::from_secs(1), stream_2.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(final_2.engine_index, 1);
    assert_eq!(final_2.finish_reason, Some(EngineCoreFinishReason::Abort));

    let _ = shutdown_tx_0.send(());
    let _ = shutdown_tx_1.send(());
    engine_task_0.await.unwrap();
    engine_task_1.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wake_up_requires_every_engine_to_be_fully_awake() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let mut engines = Vec::new();
    for engine_index in 0..2 {
        let engine = spawn_mock_engine_task(
            handshake_address.clone(),
            EngineId::from_engine_index(engine_index).into_frame().to_vec(),
            move |dealer, push| {
                Box::pin(async move {
                    let results = if engine_index == 0 {
                        [true, false, true]
                    } else {
                        [false, true, true]
                    };
                    for (attempt, fully_awake) in results.into_iter().enumerate() {
                        let utility = recv_engine_message(dealer).await;
                        assert_eq!(utility[0].as_ref(), &[0x03]);
                        let payload = decode_value(&utility[1]);
                        let array = payload.as_array().expect("utility payload array");
                        let call_id = array[1].as_u64().expect("call_id");
                        assert_eq!(array[2], Value::from("wake_up"));
                        let tags = if attempt == 1 {
                            Value::Array(vec![Value::from("weights")])
                        } else {
                            Value::Nil
                        };
                        assert_eq!(array[3], Value::Array(vec![tags]));
                        send_outputs(
                            push,
                            UtilityCallOutput {
                                engine_index: u32::from(engine_index),
                                timestamp: 0.0,
                                output: UtilityOutput {
                                    call_id: call_id.into(),
                                    failure_message: None,
                                    result: Some(utility_result_value(fully_awake)),
                                },
                            }
                            .into(),
                        )
                        .await;
                    }
                })
            },
        );
        engines.push(engine);
    }
    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            5,
            None,
        ),
        &ipc,
    )
    .await;

    for (tags, expected) in [
        (None, false),
        (Some(vec!["weights".to_owned()]), false),
        (None, true),
    ] {
        assert_eq!(
            timeout(Duration::from_secs(2), client.wake_up(tags))
                .await
                .expect("wake timeout")
                .expect("wake result"),
            expected
        );
    }
    for (shutdown_tx, engine_task) in engines {
        let _ = shutdown_tx.send(());
        engine_task.await.unwrap();
    }
    client.shutdown().await.unwrap();
}

/// Serve utility calls as an engine that is ready unless paused or in a weight
/// update, in whatever order the client sends them, until `stop` fires.
async fn serve_readiness_engine(
    dealer: &mut DealerSocket,
    push: &mut PushSocket,
    mut paused: bool,
    mut stop: oneshot::Receiver<()>,
) {
    let mut updating_weights = false;
    loop {
        let utility = tokio::select! {
            utility = recv_engine_message(dealer) => utility,
            _ = &mut stop => return,
        };
        assert_eq!(utility[0].as_ref(), &[0x03]);
        let payload = decode_value(&utility[1]);
        let array = payload.as_array().expect("utility payload array");
        let call_id = array[1].as_u64().expect("call_id");
        let result = match array[2].as_str().expect("utility method") {
            "is_inference_ready" => utility_result_value(!paused && !updating_weights),
            "pause_generation" => {
                paused = true;
                utility_result_value(())
            }
            "resume_scheduler" | "checkpoint_restore" => {
                paused = false;
                utility_result_value(())
            }
            "collective_rpc" => match array[3][0].as_str().expect("worker method") {
                "staging_status" => utility_result_value([(true, None::<String>)]),
                "start_weight_update" => {
                    updating_weights = true;
                    utility_result_value([()])
                }
                method => panic!("unexpected worker method {method}"),
            },
            "finish_weight_update" => {
                updating_weights = false;
                utility_result_value(())
            }
            method => panic!("unexpected utility call {method}"),
        };
        send_outputs(
            push,
            UtilityCallOutput {
                engine_index: 0,
                timestamp: 0.0,
                output: UtilityOutput {
                    call_id: call_id.into(),
                    failure_message: None,
                    result: Some(result),
                },
            }
            .into(),
        )
        .await;
    }
}

/// Connect a client to [`serve_readiness_engine`], with `enable_sleep_mode`
/// set on the engine when it starts paused.
async fn connect_readiness_engine(
    engine_id: &'static [u8],
    start_paused: bool,
) -> (
    EngineCoreClient,
    IpcNamespace,
    [oneshot::Sender<()>; 2],
    tokio::task::JoinHandle<()>,
) {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let mut ready_response = crate::mock_engine::default_ready_response();
    ready_response.enable_sleep_mode = start_paused;
    let (stop_tx, stop_rx) = oneshot::channel();
    let (shutdown_tx, engine_task) = spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        engine_id.to_vec(),
        ready_response,
        move |dealer, push| Box::pin(serve_readiness_engine(dealer, push, start_paused, stop_rx)),
    );
    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;
    (client, ipc, [stop_tx, shutdown_tx], engine_task)
}

async fn shutdown_readiness_engine(
    client: EngineCoreClient,
    stop: [oneshot::Sender<()>; 2],
    engine_task: tokio::task::JoinHandle<()>,
) {
    for tx in stop {
        let _ = tx.send(());
    }
    engine_task.await.unwrap();
    client.shutdown().await.unwrap();
}

async fn wait_until_ready(readiness: &mut tokio::sync::watch::Receiver<bool>) {
    timeout(Duration::from_secs(2), readiness.wait_for(|ready| *ready))
        .await
        .expect("the engine reports ready")
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readiness_follows_engine_answers_around_pause() {
    let (client, _ipc, stop, engine_task) =
        connect_readiness_engine(b"engine-readiness-pause", false).await;
    let mut readiness = client.subscribe_readiness();
    assert!(*readiness.borrow());

    client.pause_generation(PauseMode::Abort, false).await.unwrap();
    assert!(!*readiness.borrow());
    client.resume_scheduler().await.unwrap();
    wait_until_ready(&mut readiness).await;

    shutdown_readiness_engine(client, stop, engine_task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readiness_follows_engine_answers_around_weight_update() {
    let (client, _ipc, stop, engine_task) =
        connect_readiness_engine(b"engine-readiness-weights", false).await;
    let mut readiness = client.subscribe_readiness();

    client.start_weight_update().await.unwrap();
    assert!(!*readiness.borrow());
    client.finish_weight_update(None).await.unwrap();
    wait_until_ready(&mut readiness).await;

    shutdown_readiness_engine(client, stop, engine_task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finish_weight_update_commits_no_version_when_one_engine_fails() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let mut engines = Vec::new();
    for (index, failure) in [(0u16, None), (1, Some("weight reload failed"))] {
        let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
        let (shutdown_tx, engine_task) = spawn_mock_engine_task(
            handshake_address.clone(),
            EngineId::from_engine_index(index).into_frame().to_vec(),
            move |dealer, push| {
                Box::pin(async move {
                    let call_id = recv_utility_call(dealer, "finish_weight_update").await;
                    send_outputs(
                        push,
                        UtilityCallOutput {
                            engine_index: index.into(),
                            timestamp: 0.0,
                            output: UtilityOutput {
                                call_id: call_id.into(),
                                failure_message: failure.map(str::to_owned),
                                result: failure.is_none().then(|| utility_result_value(())),
                            },
                        }
                        .into(),
                    )
                    .await;
                    tokio::select! {
                        biased;
                        utility = recv_engine_message(dealer) => {
                            panic!("engine {index} got a call after a failed finish: {utility:?}")
                        }
                        _ = &mut stop_rx => {}
                    }
                })
            },
        );
        engines.push(([stop_tx, shutdown_tx], engine_task));
    }
    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let error = client.finish_weight_update(Some("step-1")).await.unwrap_err();
    assert!(
        error.to_string().contains("weight reload failed"),
        "{error}"
    );

    for (stop, engine_task) in engines {
        for tx in stop {
            let _ = tx.send(());
        }
        engine_task.await.unwrap();
    }
    client.shutdown().await.unwrap();
}

async fn recv_utility_call(dealer: &mut DealerSocket, method: &str) -> u64 {
    let utility = recv_engine_message(dealer).await;
    assert_eq!(utility[0].as_ref(), &[0x03]);
    let payload = decode_value(&utility[1]);
    let array = payload.as_array().expect("utility payload array");
    assert_eq!(array[2], Value::from(method));
    array[1].as_u64().expect("call_id")
}

async fn reply_utility(push: &mut PushSocket, call_id: u64, result: UtilityResultEnvelope) {
    send_outputs(
        push,
        UtilityCallOutput {
            engine_index: 0,
            timestamp: 0.0,
            output: UtilityOutput {
                call_id: call_id.into(),
                failure_message: None,
                result: Some(result),
            },
        }
        .into(),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_pause_rechecks_only_after_the_engine_replies() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (pause_seen_tx, pause_seen_rx) = oneshot::channel();
    let (reply_tx, reply_rx) = oneshot::channel::<()>();
    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-readiness-cancel".to_vec(),
        move |dealer, push| {
            Box::pin(async move {
                let pause = recv_utility_call(dealer, "pause_generation").await;
                pause_seen_tx.send(()).unwrap();
                reply_rx.await.unwrap();
                reply_utility(push, pause, utility_result_value(())).await;
                let ask = recv_utility_call(dealer, "is_inference_ready").await;
                reply_utility(push, ask, utility_result_value(false)).await;
            })
        },
    );
    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;
    let readiness = client.subscribe_readiness();

    tokio::select! {
        _ = client.pause_generation(PauseMode::Wait, false) => {
            panic!("the pause returned before the engine replied")
        }
        _ = pause_seen_rx => {}
    }
    // The caller is gone, but the call still waits for the engine.
    assert!(!client.readiness_recheck_pending());
    assert!(!*readiness.borrow());
    reply_tx.send(()).unwrap();

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    assert!(!*readiness.borrow());
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readiness_starts_from_engine_answer_with_sleep_mode() {
    // Prepared for a checkpoint on startup.
    let (client, _ipc, stop, engine_task) =
        connect_readiness_engine(b"engine-readiness-startup", true).await;
    let mut readiness = client.subscribe_readiness();
    assert!(!*readiness.borrow());

    client.checkpoint_restore().await.unwrap();
    wait_until_ready(&mut readiness).await;

    shutdown_readiness_engine(client, stop, engine_task).await;
}

/// Render the `vllm:engine_sleep_state` series of one model as
/// `awake,weights_offloaded,discard_all` for engines 0 and 1.
fn engine_sleep_state_series(model_name: &str) -> [String; 2] {
    let rendered = vllm_metrics::METRICS.render().unwrap();
    [0, 1].map(|engine| {
        ["awake", "weights_offloaded", "discard_all"]
            .map(|state| {
                let prefix = format!(
                    "vllm:engine_sleep_state{{model_name=\"{model_name}\",engine=\"{engine}\",sleep_state=\"{state}\"}} "
                );
                rendered
                    .lines()
                    .find_map(|line| line.strip_prefix(&prefix))
                    .unwrap_or("missing")
                    .to_owned()
            })
            .join(",")
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sleep_and_wake_calls_record_engine_sleep_state() {
    init_tracing();
    // A model name of its own keeps other tests' clients off these series.
    const MODEL: &str = "engine-sleep-state-model";
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let mut engines = Vec::new();
    for engine_index in 0..2_u16 {
        // Each engine answers the calls in order; `None` stands for a `()`
        // result. On the partial wake-up only engine 1 reports fully awake.
        let answers = [
            ("sleep", None),
            ("wake_up", Some(engine_index == 1)),
            ("wake_up", Some(true)),
            ("release_kv_cache_memory", None),
            ("wake_up", Some(true)),
            ("sleep", None),
        ];
        engines.push(spawn_mock_engine_task(
            handshake_address.clone(),
            EngineId::from_engine_index(engine_index).into_frame().to_vec(),
            move |dealer, push| {
                Box::pin(async move {
                    for (method, fully_awake) in answers {
                        let utility = recv_engine_message(dealer).await;
                        let payload = decode_value(&utility[1]);
                        let array = payload.as_array().expect("utility payload array");
                        let call_id = array[1].as_u64().expect("call_id");
                        assert_eq!(array[2], Value::from(method));
                        send_outputs(
                            push,
                            UtilityCallOutput {
                                engine_index: u32::from(engine_index),
                                timestamp: 0.0,
                                output: UtilityOutput {
                                    call_id: call_id.into(),
                                    failure_message: None,
                                    result: fully_awake.map(utility_result_value),
                                },
                            }
                            .into(),
                        )
                        .await;
                    }
                })
            },
        ));
    }
    let client = connect_client_with_ipc(
        handshake_test_config(handshake_address, 2, MODEL, Duration::from_secs(2), 5, None),
        &ipc,
    )
    .await;

    let mut series = vec![("connected", engine_sleep_state_series(MODEL))];
    client
        .sleep(SleepLevel::OffloadWeights, PauseMode::default(), true)
        .await
        .unwrap();
    series.push(("sleep level 1", engine_sleep_state_series(MODEL)));
    assert!(!client.wake_up(Some(vec!["weights".to_owned()])).await.unwrap());
    series.push(("partial wake", engine_sleep_state_series(MODEL)));
    assert!(client.wake_up(None).await.unwrap());
    series.push(("full wake", engine_sleep_state_series(MODEL)));
    client.release_kv_cache_memory(true).await.unwrap();
    series.push(("release kv cache", engine_sleep_state_series(MODEL)));
    assert!(client.wake_up(None).await.unwrap());
    client.sleep(SleepLevel::DiscardAll, PauseMode::default(), true).await.unwrap();
    series.push(("sleep level 2", engine_sleep_state_series(MODEL)));

    expect_test::expect![[r#"
        [
            (
                "connected",
                [
                    "1,0,0",
                    "1,0,0",
                ],
            ),
            (
                "sleep level 1",
                [
                    "0,1,0",
                    "0,1,0",
                ],
            ),
            (
                "partial wake",
                [
                    "0,1,0",
                    "0,1,0",
                ],
            ),
            (
                "full wake",
                [
                    "1,0,0",
                    "1,0,0",
                ],
            ),
            (
                "release kv cache",
                [
                    "0,0,0",
                    "0,0,0",
                ],
            ),
            (
                "sleep level 2",
                [
                    "0,0,1",
                    "0,0,1",
                ],
            ),
        ]
    "#]]
    .assert_debug_eq(&series);

    for (shutdown_tx, engine_task) in engines {
        let _ = shutdown_tx.send(());
        engine_task.await.unwrap();
    }
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cache_config_info_exports_each_engine_cache_config() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let mut engines = Vec::new();
    for engine_index in 0..2_u16 {
        let ready_response = EngineCoreReadyResponse {
            cache_config_info: Some(BTreeMap::from([
                ("block_size".to_string(), "16".to_string()),
                (
                    "num_gpu_blocks".to_string(),
                    (1000 + engine_index).to_string(),
                ),
                // Keeps other tests' engines off these series.
                ("test".to_string(), "cache-config-info".to_string()),
            ])),
            ..crate::mock_engine::default_ready_response()
        };
        engines.push(spawn_mock_engine_task_with_ready(
            handshake_address.clone(),
            EngineId::from_engine_index(engine_index).into_frame().to_vec(),
            ready_response,
            |_dealer, _push| Box::pin(async {}),
        ));
    }
    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "cache-config-info-model",
            Duration::from_secs(2),
            0,
            None,
        ),
        &ipc,
    )
    .await;

    let rendered = vllm_metrics::METRICS.render().unwrap();
    let mut series = rendered
        .lines()
        .filter(|line| {
            line.starts_with("vllm:cache_config_info{")
                && line.contains("test=\"cache-config-info\"")
        })
        .collect::<Vec<_>>();
    // Family series render in hash order.
    series.sort();
    expect_test::expect![[r#"
        [
            "vllm:cache_config_info{block_size=\"16\",engine=\"0\",num_gpu_blocks=\"1000\",test=\"cache-config-info\"} 1.0",
            "vllm:cache_config_info{block_size=\"16\",engine=\"1\",num_gpu_blocks=\"1001\",test=\"cache-config-info\"} 1.0",
        ]
    "#]].assert_debug_eq(&series);

    for (shutdown_tx, engine_task) in engines {
        let _ = shutdown_tx.send(());
        engine_task.await.unwrap();
    }
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn collective_rpc_flattens_results_from_all_engines() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx_0, engine_task_0) = spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-0".to_vec(),
        |dealer, push| {
            Box::pin(async move {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);
                let payload = decode_value(&utility[1]);
                let array = match payload {
                    Value::Array(array) => array,
                    other => panic!("expected utility payload array, got {other:?}"),
                };
                let call_id = array[1].as_u64().expect("call_id");
                assert_eq!(array[2], Value::from("collective_rpc"));

                send_outputs(
                    push,
                    UtilityCallOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call_id.into(),
                            failure_message: None,
                            result: Some(utility_result_value(vec!["engine-0-worker"])),
                        },
                    }
                    .into(),
                )
                .await;
            })
        },
    );
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (shutdown_tx_1, engine_task_1) = spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-1".to_vec(),
        |dealer, push| {
            Box::pin(async move {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);
                let payload = decode_value(&utility[1]);
                let array = match payload {
                    Value::Array(array) => array,
                    other => panic!("expected utility payload array, got {other:?}"),
                };
                let call_id = array[1].as_u64().expect("call_id");
                assert_eq!(array[2], Value::from("collective_rpc"));

                send_outputs(
                    push,
                    UtilityCallOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call_id.into(),
                            failure_message: None,
                            result: Some(utility_result_value(vec!["engine-1-worker"])),
                        },
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            5,
            None,
        ),
        &ipc,
    )
    .await;

    let results = client
        .collective_rpc(
            "get_model_name",
            Option::<f64>::None,
            Vec::<String>::new(),
            BTreeMap::<String, String>::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        results,
        vec![
            Value::from("engine-0-worker"),
            Value::from("engine-1-worker")
        ]
    );

    let _ = shutdown_tx_0.send(());
    let _ = shutdown_tx_1.send(());
    engine_task_0.await.unwrap();
    engine_task_1.await.unwrap();
    client.shutdown().await.unwrap();
}

/// Spawn a mock engine that handles a single utility call, asserts the method
/// name and serialized args match, and replies with `result`.
fn spawn_mock_utility_engine(
    handshake_address: String,
    engine_id: Vec<u8>,
    expected_method: &'static str,
    expected_args: Value,
    result: bool,
) -> (
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
) {
    spawn_mock_engine_task(handshake_address, engine_id, move |dealer, push| {
        Box::pin(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);
            let payload = decode_value(&utility[1]);
            let array = match payload {
                Value::Array(array) => array,
                other => panic!("expected utility payload array, got {other:?}"),
            };
            // Utility requests serialize as `(client_index, call_id, method, args)`.
            let call_id = array[1].as_u64().expect("call_id");
            assert_eq!(array[2], Value::from(expected_method));
            assert_eq!(array[3], expected_args, "unexpected utility args");
            send_outputs(
                push,
                UtilityCallOutput {
                    engine_index: 0,
                    timestamp: 0.0,
                    output: UtilityOutput {
                        call_id: call_id.into(),
                        failure_message: None,
                        result: Some(utility_result_value(result)),
                    },
                }
                .into(),
            )
            .await;
        })
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn is_sleeping_returns_error_when_engines_disagree() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx_0, engine_task_0) = spawn_mock_utility_engine(
        handshake_address.clone(),
        b"engine-0".to_vec(),
        "is_sleeping",
        Value::Array(vec![]),
        true,
    );
    let (shutdown_tx_1, engine_task_1) = spawn_mock_utility_engine(
        handshake_address.clone(),
        b"engine-1".to_vec(),
        "is_sleeping",
        Value::Array(vec![]),
        false,
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            5,
            None,
        ),
        &ipc,
    )
    .await;

    let error = client.is_sleeping().await.unwrap_err();
    assert_matches!(
        &error,
        Error::InconsistentUtilityResults { method, .. } if method == "is_sleeping",
        "expected InconsistentUtilityResults, got {error:?}"
    );

    let _ = shutdown_tx_0.send(());
    let _ = shutdown_tx_1.send(());
    engine_task_0.await.unwrap();
    engine_task_1.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn is_sleeping_returns_value_when_all_engines_agree() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx_0, engine_task_0) = spawn_mock_utility_engine(
        handshake_address.clone(),
        b"engine-0".to_vec(),
        "is_sleeping",
        Value::Array(vec![]),
        true,
    );
    let (shutdown_tx_1, engine_task_1) = spawn_mock_utility_engine(
        handshake_address.clone(),
        b"engine-1".to_vec(),
        "is_sleeping",
        Value::Array(vec![]),
        true,
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            5,
            None,
        ),
        &ipc,
    )
    .await;

    assert!(client.is_sleeping().await.unwrap());

    let _ = shutdown_tx_0.send(());
    let _ = shutdown_tx_1.send(());
    engine_task_0.await.unwrap();
    engine_task_1.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reset_prefix_cache_returns_true_when_all_engines_succeed() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx_0, engine_task_0) = spawn_mock_utility_engine(
        handshake_address.clone(),
        b"engine-0".to_vec(),
        "reset_prefix_cache",
        Value::Array(vec![Value::from(false), Value::from(false)]),
        true,
    );
    let (shutdown_tx_1, engine_task_1) = spawn_mock_utility_engine(
        handshake_address.clone(),
        b"engine-1".to_vec(),
        "reset_prefix_cache",
        Value::Array(vec![Value::from(false), Value::from(false)]),
        true,
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            5,
            None,
        ),
        &ipc,
    )
    .await;

    assert!(client.reset_prefix_cache(false, false).await.unwrap());

    let _ = shutdown_tx_0.send(());
    let _ = shutdown_tx_1.send(());
    engine_task_0.await.unwrap();
    engine_task_1.await.unwrap();
    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reset_prefix_cache_returns_false_when_any_engine_fails() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx_0, engine_task_0) = spawn_mock_utility_engine(
        handshake_address.clone(),
        b"engine-0".to_vec(),
        "reset_prefix_cache",
        Value::Array(vec![Value::from(false), Value::from(false)]),
        true,
    );
    let (shutdown_tx_1, engine_task_1) = spawn_mock_utility_engine(
        handshake_address.clone(),
        b"engine-1".to_vec(),
        "reset_prefix_cache",
        Value::Array(vec![Value::from(false), Value::from(false)]),
        false,
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            2,
            "test-model",
            Duration::from_secs(2),
            5,
            None,
        ),
        &ipc,
    )
    .await;

    assert!(!client.reset_prefix_cache(false, false).await.unwrap());

    let _ = shutdown_tx_0.send(());
    let _ = shutdown_tx_1.send(());
    engine_task_0.await.unwrap();
    engine_task_1.await.unwrap();
    client.shutdown().await.unwrap();
}

#[test]
fn python_msgpack_fixtures_match_rust_encoding_and_record_nixl_metrics() {
    init_tracing();
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/tests/python_compat.py");
    let output = Command::new(&script)
        .output()
        .unwrap_or_else(|error| panic!("failed to execute {:?}: {error}", script));
    assert!(
        output.status.success(),
        "python fixture script failed: status={:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let stdout = String::from_utf8(output.stdout).unwrap();
    let mut lines = stdout.lines();
    let request_hex = lines.next().expect("missing request fixture line");
    let defaults_request_hex = lines.next().expect("missing defaults request fixture line");
    let multimodal_request_hex = lines.next().expect("missing multimodal request fixture line");
    let outputs_hex = lines.next().expect("missing outputs fixture line");
    let sampling_mask_outputs_hex =
        lines.next().expect("missing sampling mask outputs fixture line");
    let inline_logprobs_frames = lines.next().expect("missing inline logprobs fixture line");
    let multipart_logprobs_frames = lines.next().expect("missing multipart logprobs fixture line");
    let inline_prompt_frames = lines.next().expect("missing inline prompt logprobs fixture line");
    let multipart_prompt_frames =
        lines.next().expect("missing multipart prompt logprobs fixture line");
    let nixl_stats_hex = lines.next().expect("missing NIXL stats fixture line");
    let mooncake_stats_hex = lines.next().expect("missing Mooncake stats fixture line");
    let mooncake_transfer_stats_hex =
        lines.next().expect("missing Mooncake transfer stats fixture line");
    let umbp_stats_hex = lines.next().expect("missing UMBP stats fixture line");
    let multi_connector_stats_hex =
        lines.next().expect("missing MultiConnector stats fixture line");
    let multipart_pooling_frames =
        lines.next().expect("missing multipart pooling output fixture line");
    let ready_response_hex = lines.next().expect("missing ready response fixture line");
    let extended_outputs_hex = lines.next().expect("missing extended outputs fixture line");
    let lora_request_hex = lines.next().expect("missing LoRA request fixture line");
    let inplace_lora_request_hex =
        lines.next().expect("missing in-place LoRA request fixture line");
    let simple_cpu_offload_stats_hex =
        lines.next().expect("missing SimpleCPUOffload stats fixture line");
    let kv_offload_stats_hex = lines.next().expect("missing kv offload stats fixture line");
    let hisparse_stats_hex = lines.next().expect("missing HiSparse stats fixture line");
    let hf3fs_stats_hex = lines.next().expect("missing HF3FS stats fixture line");
    let inline_packed_logprobs_frames =
        lines.next().expect("missing inline packed logprobs fixture line");
    let multipart_packed_logprobs_frames =
        lines.next().expect("missing multipart packed logprobs fixture line");

    let request_bytes = hex::decode(request_hex).unwrap();
    let multimodal_request_bytes = hex::decode(multimodal_request_hex).unwrap();
    let outputs_bytes = hex::decode(outputs_hex).unwrap();
    let sampling_mask_outputs_bytes = hex::decode(sampling_mask_outputs_hex).unwrap();

    // Python sends prompt token ids as int32, the Rust frontend as uint32.
    let mut decoded_request: EngineCoreRequest = rmp_serde::from_slice(&request_bytes).unwrap();
    let expected_request = sample_request();
    assert_eq!(
        decode_prompt_token_ids(&decoded_request),
        Some(vec![11, 22])
    );
    decoded_request.prompt_token_ids = expected_request.prompt_token_ids.clone();
    assert_eq!(decoded_request, expected_request);

    // All-default sampling params -> empty map; must decode to Python defaults.
    let defaults_request_bytes = hex::decode(defaults_request_hex).unwrap();
    let decoded_defaults: EngineCoreRequest =
        rmp_serde::from_slice(&defaults_request_bytes).unwrap();
    assert_eq!(decoded_defaults.request_id, "req-defaults");
    let sampling = decoded_defaults
        .sampling_params
        .expect("defaults request carries sampling params");
    assert_eq!(
        sampling,
        EngineCoreSamplingParams {
            temperature: 1.0,
            watermarking: true,
            top_p: 1.0,
            top_k: 0,
            seed: None,
            max_tokens: 16,
            min_tokens: 0,
            thinking_token_budget: None,
            logprobs: None,
            prompt_logprobs: None,
            prompt_logprob_token_ids: None,
            prompt_logprob_start: None,
            min_p: 0.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            repetition_detection: None,
            stop_token_ids: Vec::new(),
            eos_token_id: None,
            all_stop_token_ids: BTreeSet::new(),
            logit_bias: None,
            allowed_token_ids: None,
            bad_words_token_ids: None,
            structured_outputs: None,
            logprob_token_ids: None,
            skip_reading_prefix_cache: None,
            extra_args: None,
            routed_experts_prompt_start: 0,
            stream_interval: None,
        },
    );

    let mut decoded_multimodal_request: EngineCoreRequest =
        rmp_serde::from_slice(&multimodal_request_bytes).unwrap();
    assert_eq!(
        decode_prompt_token_ids(&decoded_multimodal_request),
        Some(vec![101, 102, 103, 104])
    );
    decoded_multimodal_request.prompt_token_ids = sample_multimodal_request().prompt_token_ids;
    assert_eq!(decoded_multimodal_request, sample_multimodal_request());

    // The decode assertion above proves Python wire -> Rust struct. Also compare
    // Rust struct -> wire for the multimodal subtree, which is the frontend's
    // production direction when sending requests to Python EngineCore.
    let expected_multimodal_request = sample_multimodal_request();
    let decode_value = |bytes: &[u8]| {
        rmpv::decode::read_value(&mut Cursor::new(bytes)).expect("decode msgpack value")
    };
    let extract_mm_features = |value: Value| match value {
        Value::Array(items) => items.get(2).cloned().expect("request mm_features slot"),
        other => panic!("request should encode as tuple array, got {other:?}"),
    };
    let python_mm_features = extract_mm_features(decode_value(&multimodal_request_bytes));
    let rust_mm_features =
        decode_value(&rmp_serde::to_vec_named(&expected_multimodal_request.mm_features).unwrap());
    assert_eq!(python_mm_features, rust_mm_features);

    let decoded_sampling_mask_outputs =
        EngineCoreOutputs::from_frames(&[bytes::Bytes::from(sampling_mask_outputs_bytes)]).unwrap();
    let sampling_mask_output =
        &decoded_sampling_mask_outputs.as_request_batch().unwrap().outputs[0];
    assert!(sampling_mask_output.mm_cache_miss_hashes.is_none());
    assert_eq!(
        sampling_mask_output.new_sampling_mask.as_ref().unwrap().rows,
        vec![vec![2, 12, 16, 17, 18]]
    );

    let decoded_outputs =
        EngineCoreOutputs::from_frames(&[bytes::Bytes::copy_from_slice(&outputs_bytes)]).unwrap();
    // Match msgspec's base-schema result for the same extended Python message.
    let extended_frames = [bytes::Bytes::from(
        hex::decode(extended_outputs_hex).unwrap(),
    )];
    assert_eq!(
        EngineCoreOutputs::from_frames(&extended_frames).unwrap(),
        decoded_outputs
    );
    expect_test::expect![[r#"
        RequestBatch(
            RequestBatchOutputs {
                engine_index: 0,
                outputs: [
                    EngineCoreOutput {
                        request_id: "req-1",
                        new_token_ids: [
                            7,
                            8,
                        ],
                        new_logprobs: None,
                        new_prompt_logprobs_tensors: None,
                        pooling_output: None,
                        finish_reason: Some(
                            Error,
                        ),
                        stop_reason: None,
                        events: None,
                        kv_transfer_params: None,
                        ec_transfer_params: None,
                        trace_headers: None,
                        prefill_stats: None,
                        routed_experts: Some(
                            WireArray {
                                dtype: NumpyDtype {
                                    scalar: U8,
                                    endianness: Native,
                                },
                                shape: [
                                    2,
                                    1,
                                    2,
                                ],
                                data: RawView(
                                    b"\0\x01\x02\x03",
                                ),
                            },
                        ),
                        num_nans_in_logits: 0,
                        mm_cache_miss_hashes: None,
                        new_sampling_mask: None,
                        spec_decode_stats: Some(
                            SpecDecodeOutputStats {
                                num_spec_tokens: 3,
                                detailed: true,
                                steps: [
                                    SpecDecodeStep {
                                        drafted: 3,
                                        accepted: 1,
                                        verified: 2,
                                    },
                                ],
                            },
                        ),
                        prompt_token_id_logprobs: None,
                        error: Some(
                            RequestError {
                                code: "engine_paused",
                                message: "Generation is paused.",
                                retryable: true,
                            },
                        ),
                        watermarking: Some(
                            true,
                        ),
                        aux_objects: Some(
                            [
                                AuxObject {
                                    key: "job/@none/ab",
                                    start: 0,
                                    end: 16,
                                },
                            ],
                        ),
                        remaining_prefill_tokens: Some(
                            4,
                        ),
                    },
                ],
                scheduler_stats: None,
                timestamp: 0.0,
                finished_requests: Some(
                    {
                        "req-1",
                    },
                ),
                weight_version: Some(
                    "v7",
                ),
            },
        )
    "#]]
    .assert_debug_eq(&decoded_outputs);

    let decode_frames = |line: &str| {
        line.split_whitespace()
            .map(|frame| bytes::Bytes::from(hex::decode(frame).unwrap()))
            .collect::<Vec<_>>()
    };

    let inline_logprobs =
        EngineCoreOutputs::from_frames(&decode_frames(inline_logprobs_frames)).unwrap();
    expect_sample_logprobs(
        inline_logprobs.as_request_batch().unwrap().outputs[0]
            .new_logprobs
            .as_ref()
            .expect("inline logprobs decoded"),
    );

    let multipart_logprobs =
        EngineCoreOutputs::from_frames(&decode_frames(multipart_logprobs_frames)).unwrap();
    expect_sample_logprobs(
        multipart_logprobs.as_request_batch().unwrap().outputs[0]
            .new_logprobs
            .as_ref()
            .expect("multipart logprobs decoded"),
    );

    let inline_prompt =
        EngineCoreOutputs::from_frames(&decode_frames(inline_prompt_frames)).unwrap();
    expect_prompt_logprobs(
        inline_prompt.as_request_batch().unwrap().outputs[0]
            .new_prompt_logprobs_tensors
            .as_ref()
            .expect("inline prompt logprobs decoded"),
    );

    let multipart_prompt =
        EngineCoreOutputs::from_frames(&decode_frames(multipart_prompt_frames)).unwrap();
    expect_prompt_logprobs(
        multipart_prompt.as_request_batch().unwrap().outputs[0]
            .new_prompt_logprobs_tensors
            .as_ref()
            .expect("multipart prompt logprobs decoded"),
    );

    // Sample logprobs batched for transport: each output gets its rows back.
    for frames in [
        inline_packed_logprobs_frames,
        multipart_packed_logprobs_frames,
    ] {
        let packed = EngineCoreOutputs::from_frames(&decode_frames(frames)).unwrap();
        let outputs = &packed.as_request_batch().unwrap().outputs;
        assert_eq!(outputs.len(), 3);
        expect_sample_logprobs(outputs[0].new_logprobs.as_ref().expect("packed logprobs unpacked"));
        assert!(outputs[1].new_logprobs.is_none());
        let last = &outputs[2].new_logprobs.as_ref().unwrap().positions;
        assert_eq!(last.len(), 1);
        assert_eq!(
            last[0]
                .entries
                .iter()
                .map(|entry| (entry.token_id, entry.logprob, entry.rank))
                .collect::<Vec<_>>(),
            vec![(7, 7.0, 3), (8, 8.0, 1), (9, 9.0, 2)]
        );
    }

    let nixl_stats: KvConnectorStats =
        rmp_serde::from_slice(&hex::decode(nixl_stats_hex).unwrap()).unwrap();
    assert_matches!(nixl_stats, KvConnectorStats::Nixl(_));

    let mooncake_stats: KvConnectorStats =
        rmp_serde::from_slice(&hex::decode(mooncake_stats_hex).unwrap()).unwrap();
    assert_matches!(
        mooncake_stats,
        KvConnectorStats::Mooncake(stats)
            if stats.0.contains_key("load_get") && stats.0.contains_key("lookup_lease")
    );

    let mooncake_transfer_stats: KvConnectorStats =
        rmp_serde::from_slice(&hex::decode(mooncake_transfer_stats_hex).unwrap()).unwrap();
    assert_matches!(
        mooncake_transfer_stats,
        KvConnectorStats::MooncakeTransfer(stats) if stats.num_failed_transfers == [1]
    );

    let umbp_stats: KvConnectorStats =
        rmp_serde::from_slice(&hex::decode(umbp_stats_hex).unwrap()).unwrap();
    assert_matches!(
        umbp_stats,
        KvConnectorStats::Umbp(stats) if stats.0["store"].num_bytes == 4096
    );

    let hisparse_stats: KvConnectorStats =
        rmp_serde::from_slice(&hex::decode(hisparse_stats_hex).unwrap()).unwrap();
    assert_matches!(
        hisparse_stats,
        KvConnectorStats::HiSparse(stats) if stats.host_to_device_bytes == [8192, 4096]
    );

    let hf3fs_stats: KvConnectorStats =
        rmp_serde::from_slice(&hex::decode(hf3fs_stats_hex).unwrap()).unwrap();
    assert_matches!(
        hf3fs_stats,
        KvConnectorStats::Hf3fs(stats) if stats.num_failed_load == 2
    );

    let multi_connector_stats: KvConnectorStats =
        rmp_serde::from_slice(&hex::decode(multi_connector_stats_hex).unwrap()).unwrap();
    let KvConnectorStats::Multi(multi_connector_stats) = multi_connector_stats else {
        panic!("Python MultiConnector stats should decode as Multi");
    };
    assert!(multi_connector_stats.nixl.is_some());
    assert!(multi_connector_stats.mooncake_transfer.is_some());
    assert!(multi_connector_stats.mooncake.is_some());
    assert!(multi_connector_stats.umbp.is_some());
    assert!(multi_connector_stats.simple_cpu_offload.is_some());
    assert!(multi_connector_stats.offloading.is_some());
    assert!(multi_connector_stats.hisparse.is_some());
    assert!(multi_connector_stats.hf3fs.is_some());
    assert!(multi_connector_stats.other.contains_key("UnsupportedConnector"));
    let nixl_stats = multi_connector_stats.nixl.as_ref().expect("NIXL stats decode");
    assert_eq!(nixl_stats.num_failed_handshakes, [1]);
    assert_eq!(nixl_stats.num_notifications_after_expiry, [2]);
    assert_eq!(nixl_stats.num_declined_expired_reads, [1, 1]);

    let metrics = vllm_metrics::Metrics::new();
    let recorder = SchedulerStatsRecorder::new(
        &metrics.scheduler,
        "test-model",
        &[ConnectedEngine {
            engine_id: EngineId::from_engine_index(0),
            ready_response: crate::mock_engine::default_ready_response(),
        }],
    );
    recorder.record(
        0,
        &SchedulerStats {
            kv_connector_stats: Some(KvConnectorStats::Multi(multi_connector_stats)),
            ..Default::default()
        },
    );
    let rendered_metrics = metrics.render().unwrap();
    assert!(
        rendered_metrics.contains(
            "vllm:nixl_xfer_time_seconds_count{model_name=\"test-model\",engine=\"0\"} 2"
        )
    );
    assert!(
        rendered_metrics.contains(
            "vllm:nixl_bytes_transferred_count{model_name=\"test-model\",engine=\"0\"} 2"
        )
    );
    assert!(
        rendered_metrics.contains(
            "vllm:nixl_bytes_transferred_sum{model_name=\"test-model\",engine=\"0\"} 12288"
        )
    );
    assert!(rendered_metrics.contains(
        "vllm:nixl_num_failed_transfers_total{model_name=\"test-model\",engine=\"0\"} 2"
    ));
    assert!(rendered_metrics.contains(
        "vllm:nixl_num_failed_notifications_total{model_name=\"test-model\",engine=\"0\"} 1"
    ));
    assert!(rendered_metrics.contains(
        "vllm:nixl_num_notifications_after_expiry_total{model_name=\"test-model\",engine=\"0\"} 2"
    ));
    assert!(rendered_metrics.contains(
        "vllm:nixl_num_declined_expired_reads_total{model_name=\"test-model\",engine=\"0\"} 2"
    ));
    assert!(rendered_metrics.contains(
        "vllm:umbp_transfer_bytes_total{model_name=\"test-model\",engine=\"0\",\
         operation=\"load\"} 8192"
    ));
    assert!(rendered_metrics.contains(
        "vllm:simple_kv_offload_save_outcomes_total{model_name=\"test-model\",engine=\"0\",\
         outcome=\"stored\"} 3"
    ));
    assert!(rendered_metrics.contains(
        "vllm:kv_offload_load_bytes_total{model_name=\"test-model\",engine=\"0\"} 4096.0"
    ));
    assert!(
        rendered_metrics
            .contains("vllm:hisparse_cache_hits_total{model_name=\"test-model\",engine=\"0\"} 15")
    );
    assert!(rendered_metrics.contains(
        "vllm:hisparse_host_cache_usage_perc{model_name=\"test-model\",engine=\"0\"} 0.5"
    ));
    assert!(rendered_metrics.contains(
        "vllm:hisparse_host_block_reuse_gap_seconds_count{model_name=\"test-model\",\
         engine=\"0\"} 2"
    ));
    assert!(rendered_metrics.contains(
        "vllm:hf3fs_save_duration_seconds_count{model_name=\"test-model\",engine=\"0\"} 2"
    ));
    assert!(
        rendered_metrics
            .contains("vllm:hf3fs_num_failed_load_total{model_name=\"test-model\",engine=\"0\"} 2")
    );

    let simple_cpu_offload_stats: KvConnectorStats =
        rmp_serde::from_slice(&hex::decode(simple_cpu_offload_stats_hex).unwrap()).unwrap();
    let KvConnectorStats::SimpleCpuOffload(simple_cpu_offload_stats) = simple_cpu_offload_stats
    else {
        panic!("Python SimpleCPUOffload stats should decode as SimpleCpuOffload");
    };
    expect_test::expect![[r#"
        SimpleCpuOffloadData {
            save_outcomes: {
                [
                    "skipped_in_flight",
                ]: 1,
                [
                    "stored",
                ]: 3,
            },
            load_blocks: {
                []: 4,
            },
            used_blocks: {
                []: 9,
            },
            pending_store_blocks: {
                []: 2,
            },
            info: {
                [
                    "cpu",
                    "false",
                    "true",
                    "64",
                ]: 1,
            },
        }
    "#]]
    .assert_debug_eq(&simple_cpu_offload_stats.data);

    // OffloadingConnector shares the `types`/`data` envelope, but is not taken
    // for SimpleCPUOffload.
    let kv_offload_stats: KvConnectorStats =
        rmp_serde::from_slice(&hex::decode(kv_offload_stats_hex).unwrap()).unwrap();
    let KvConnectorStats::Offloading(kv_offload_stats) = kv_offload_stats else {
        panic!("Python OffloadingConnector stats should decode as Offloading");
    };
    expect_test::expect![[r#"
        OffloadingStats {
            data: {
                "vllm:kv_offload_cpu_cache_usage_perc": {
                    []: Value(
                        0.5,
                    ),
                },
                "vllm:kv_offload_load_bytes": {
                    []: Value(
                        4096.0,
                    ),
                },
                "vllm:kv_offload_load_size": {
                    []: Observations(
                        [
                            4096.0,
                        ],
                    ),
                },
                "vllm:kv_offload_load_time": {
                    []: Value(
                        0.25,
                    ),
                },
            },
            info: Some(
                [
                    {
                        "cpu_blocks_per_chunk": "4",
                        "cpu_kv_cache_size_bytes": "1048576",
                        "cpu_kv_cache_size_tokens": "None",
                        "cpu_num_chunks": "64",
                    },
                ],
            ),
        }
    "#]]
    .assert_debug_eq(&kv_offload_stats);
    let multipart_pooling =
        EngineCoreOutputs::from_frames(&decode_frames(multipart_pooling_frames)).unwrap();
    let pooling_tensor = multipart_pooling.as_request_batch().unwrap().outputs[0]
        .pooling_output
        .as_ref()
        .expect("multipart pooling output decoded");
    assert_eq!(pooling_tensor.shape, vec![2]);
    assert_eq!(pooling_tensor.to_f32_vec().unwrap(), vec![0.25, -0.5]);

    let map_keys = |bytes: &[u8]| -> BTreeSet<String> {
        match decode_value(bytes) {
            Value::Map(entries) => entries
                .into_iter()
                .filter_map(|(key, _)| key.as_str().map(str::to_owned))
                .collect(),
            other => panic!("ready response should encode as a map, got {other:?}"),
        }
    };
    let python_ready_keys = map_keys(&hex::decode(ready_response_hex).unwrap());
    let rust_ready_keys =
        map_keys(&rmp_serde::to_vec_named(&crate::mock_engine::default_ready_response()).unwrap());
    assert_eq!(
        rust_ready_keys, python_ready_keys,
        "EngineCoreReadyResponse drifted from the Python dataclass",
    );

    let ready_response: EngineCoreReadyResponse =
        rmp_serde::from_slice(&hex::decode(ready_response_hex).unwrap()).unwrap();
    let mut legacy_ready = serde_json::to_value(&ready_response).unwrap();
    legacy_ready.as_object_mut().unwrap().remove("effective_attention_block_size");
    legacy_ready.as_object_mut().unwrap().remove("supports_prompt_logprobs");
    legacy_ready.as_object_mut().unwrap().remove("allow_missing_mm_embeddings");
    legacy_ready.as_object_mut().unwrap().remove("is_kv_consumer");
    legacy_ready.as_object_mut().unwrap().remove("writes_aux_objects");
    legacy_ready.as_object_mut().unwrap().remove("max_mm_embeds_per_request");
    legacy_ready.as_object_mut().unwrap().remove("device_type");
    legacy_ready.as_object_mut().unwrap().remove("kv_connectors");
    legacy_ready.as_object_mut().unwrap().remove("kv_cache_metrics");
    legacy_ready.as_object_mut().unwrap().remove("supported_tasks");
    legacy_ready.as_object_mut().unwrap().remove("pooling_task");
    let legacy_ready: EngineCoreReadyResponse =
        rmp_serde::from_slice(&rmp_serde::to_vec_named(&legacy_ready).unwrap()).unwrap();
    assert!(legacy_ready.effective_attention_block_size.is_none());
    assert!(legacy_ready.supports_prompt_logprobs);
    assert!(!legacy_ready.allow_missing_mm_embeddings);
    assert!(!legacy_ready.is_kv_consumer);
    assert!(!legacy_ready.writes_aux_objects);
    assert!(legacy_ready.max_mm_embeds_per_request.is_none());
    assert!(legacy_ready.device_type.is_none());
    assert!(legacy_ready.kv_connectors.is_empty());
    assert!(!legacy_ready.kv_cache_metrics);
    assert_eq!(legacy_ready.kv_cache_device(), "GPU");
    assert!(legacy_ready.supported_tasks.is_empty());
    assert!(legacy_ready.pooling_task.is_none());
    assert!(ready_response.supports_lora);
    assert_eq!(ready_response.max_loras, 8);
    assert_eq!(
        ready_response.weight_transfer_backend.as_deref(),
        Some("nccl")
    );
    assert!(ready_response.enable_sleep_mode);
    assert!(ready_response.supports_draft_weight_updates);
    assert_eq!(ready_response.effective_attention_block_size, Some(64));
    assert_eq!(ready_response.config_hash.as_deref(), Some("0123456789"));
    assert!(ready_response.enable_expert_parallel);
    assert!(!ready_response.supports_prompt_logprobs);
    assert!(ready_response.allow_missing_mm_embeddings);
    assert!(ready_response.is_kv_consumer);
    assert!(ready_response.writes_aux_objects);
    assert_eq!(ready_response.max_mm_embeds_per_request, Some(16384));
    assert_eq!(ready_response.device_type.as_deref(), Some("cpu"));
    assert_eq!(
        ready_response.kv_connectors,
        ["NixlConnector", "OffloadingConnector"]
    );
    assert!(ready_response.kv_cache_metrics);
    assert_eq!(ready_response.kv_cache_device(), "CPU");
    let cuda_ready = EngineCoreReadyResponse {
        device_type: Some("cuda".to_string()),
        ..ready_response.clone()
    };
    assert_eq!(cuda_ready.kv_cache_device(), "GPU");
    assert_eq!(
        ready_response.supported_tasks,
        [
            EngineTask::Generation(GenerationTask::Generate),
            EngineTask::Pooling(PoolingTask::Embed),
        ]
    );
    assert_eq!(ready_response.pooling_task, Some(PoolingTask::Embed));
    assert_eq!(
        ready_response.cache_config_info,
        Some(BTreeMap::from([
            ("block_size".to_string(), "16".to_string()),
            ("mamba_block_size".to_string(), "None".to_string()),
        ]))
    );
    assert_eq!(
        ready_response.vllm_config,
        Some(serde_json::json!({
            "model_config": {"model": "test-model", "max_model_len": 32768},
            "cache_config": {"num_gpu_blocks": 1000, "gpu_memory_utilization": 0.9},
            "parallel_config": {"_api_process_count": 1, "_api_process_rank": -1},
            "speculative_config": null,
        }))
    );
    assert_eq!(
        ready_response.prefix_hash_config,
        Some(PrefixHashConfig {
            hash_algo: "sha256".to_string(),
            hash_block_size: 16,
            none_hash: BlockHash((0..32).collect()),
            num_lookahead_tokens: 1,
        })
    );
    let kv_events_config = ready_response.kv_events_config.expect("KV events config should decode");
    assert!(kv_events_config.enable_kv_cache_events);
    assert_eq!(kv_events_config.publisher, "zmq");
    assert_eq!(kv_events_config.endpoint, "tcp://127.0.0.1:5557");
    assert_eq!(
        kv_events_config.replay_endpoint.as_deref(),
        Some("tcp://127.0.0.1:5558")
    );
    assert_eq!(kv_events_config.topic, "kv");
    assert_eq!(kv_events_config.buffer_steps, 10_000);
    assert_eq!(kv_events_config.hwm, 100_000);
    assert_eq!(kv_events_config.max_queue_size, 100_000);
    assert_eq!(
        kv_events_config.snapshot_endpoint.as_deref(),
        Some("tcp://127.0.0.1:5559")
    );

    let lora_request_bytes = hex::decode(lora_request_hex).unwrap();
    let expected_lora_request = LoraRequest {
        lora_name: "adapter-a".to_string(),
        lora_int_id: 3,
        lora_path: "/adapters/a".to_string(),
        base_model_name: Some("base-model".to_string()),
        load_inplace: true,
        is_3d_lora_weight: true,
        lora_version: Some("step-1".to_string()),
    };
    let decoded_lora_request: EngineCoreRequest =
        rmp_serde::from_slice(&lora_request_bytes).unwrap();
    assert_eq!(
        decoded_lora_request.lora_request,
        Some(expected_lora_request.clone())
    );
    let python_lora_slot = match decode_value(&lora_request_bytes) {
        Value::Array(items) => items.get(6).cloned().expect("request lora_request slot"),
        other => panic!("request should encode as tuple array, got {other:?}"),
    };
    assert_eq!(
        decode_value(&rmp_serde::to_vec_named(&expected_lora_request).unwrap()),
        python_lora_slot,
    );

    let decoded_inplace_lora_request: LoraRequest =
        rmp_serde::from_slice(&hex::decode(inplace_lora_request_hex).unwrap()).unwrap();
    assert_eq!(
        decoded_inplace_lora_request,
        LoraRequest {
            lora_name: "adapter-b".to_string(),
            lora_int_id: 4,
            lora_path: "/adapters/b".to_string(),
            base_model_name: None,
            load_inplace: true,
            is_3d_lora_weight: false,
            lora_version: None,
        },
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrapped_connects_after_single_engine_registration() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let input_address = ipc.input_endpoint();
    let output_address = ipc.output_endpoint();

    let client_task = tokio::spawn({
        let input_address = input_address.clone();
        let output_address = output_address.clone();
        async move {
            EngineCoreClient::connect(bootstrapped_test_config(
                input_address,
                output_address,
                1,
                Duration::from_secs(2),
                0,
                None,
            ))
            .await
            .unwrap()
        }
    });

    let (_dealer, _push) =
        setup_bootstrapped_mock_engine(input_address, output_address, &[0x00, 0x00]).await;
    let client = client_task.await.unwrap();

    assert_eq!(client.engine_count(), 1);
    let engine_ids =
        client.engine_identities().into_iter().map(|id| id.to_vec()).collect::<Vec<_>>();
    assert_eq!(engine_ids, vec![vec![0x00, 0x00]]);

    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrapped_connects_with_contiguous_engine_ids() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let input_address = ipc.input_endpoint();
    let output_address = ipc.output_endpoint();

    let client_task = tokio::spawn({
        let input_address = input_address.clone();
        let output_address = output_address.clone();
        async move {
            EngineCoreClient::connect(bootstrapped_test_config(
                input_address,
                output_address,
                2,
                Duration::from_secs(2),
                0,
                None,
            ))
            .await
            .unwrap()
        }
    });

    let (_dealer0, _push0) = setup_bootstrapped_mock_engine(
        input_address.clone(),
        output_address.clone(),
        &[0x00, 0x00],
    )
    .await;
    let (_dealer1, _push1) =
        setup_bootstrapped_mock_engine(input_address, output_address, &[0x01, 0x00]).await;
    let client = client_task.await.unwrap();

    assert_eq!(client.engine_count(), 2);
    let engine_ids =
        client.engine_identities().into_iter().map(|id| id.to_vec()).collect::<Vec<_>>();
    assert_eq!(engine_ids, vec![vec![0x00, 0x00], vec![0x01, 0x00]]);

    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrapped_connects_with_nonzero_engine_start_index() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let input_address = ipc.input_endpoint();
    let output_address = ipc.output_endpoint();

    let client_task = tokio::spawn({
        let input_address = input_address.clone();
        let output_address = output_address.clone();
        async move {
            EngineCoreClient::connect(bootstrapped_test_config_with_start_index(
                input_address,
                output_address,
                3,
                1,
                Duration::from_secs(2),
                0,
                None,
            ))
            .await
            .unwrap()
        }
    });

    let (_dealer, _push) =
        setup_bootstrapped_mock_engine(input_address, output_address, &[0x03, 0x00]).await;
    let client = client_task.await.unwrap();

    assert_eq!(client.engine_count(), 1);
    let engine_ids =
        client.engine_identities().into_iter().map(|id| id.to_vec()).collect::<Vec<_>>();
    assert_eq!(engine_ids, vec![vec![0x03, 0x00]]);

    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrapped_rejects_unexpected_engine_id_for_start_index() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let input_address = ipc.input_endpoint();
    let output_address = ipc.output_endpoint();

    let client_task = tokio::spawn({
        let input_address = input_address.clone();
        let output_address = output_address.clone();
        async move {
            EngineCoreClient::connect(bootstrapped_test_config_with_start_index(
                input_address,
                output_address,
                3,
                1,
                Duration::from_secs(2),
                0,
                None,
            ))
            .await
        }
    });

    let _ = crate::mock_engine::connect_to_bootstrapped_frontend(
        input_address,
        output_address,
        &[0x00, 0x00],
        crate::mock_engine::MockEngineConfig {
            local: true,
            headless: true,
            ..Default::default()
        },
    )
    .await;
    let error = match client_task.await.unwrap() {
        Ok(_) => panic!("bootstrapped connect should reject unexpected engine id"),
        Err(error) => error,
    };

    assert!(
        error
            .to_string()
            .contains("received input registration for unexpected engine id")
    );
}

/// The startup error of a handshake-owning client whose sockets bind the given
/// endpoints, with the `held` TCP address replaced by `<held>`.
async fn handshake_bind_error(
    handshake: &str,
    input: Option<&str>,
    output: Option<&str>,
    held: &str,
) -> String {
    let config = EngineCoreClientConfig::new_single(handshake)
        .with_local_input_output_addresses(input.map(Into::into), output.map(Into::into));
    let Err(error) = EngineCoreClient::connect(config).await else {
        panic!("connect should fail to bind");
    };
    error.to_report_string().replace(held, "<held>").replace(
        &std::io::Error::from_raw_os_error(libc::EADDRINUSE).to_string(),
        "<EADDRINUSE>",
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn handshake_bind_failure_names_socket_and_endpoint() {
    init_tracing();
    let missing = "ipc:///nonexistent-vllm-test-dir/socket";
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let held = format!("tcp://{}", listener.local_addr().unwrap());
    let free = "tcp://127.0.0.1:0";

    expect_test::expect![[r#"
        failed to bind input socket at ipc:///nonexistent-vllm-test-dir/socket: Network Error: No such file or directory (os error 2)
        failed to bind output socket at ipc:///nonexistent-vllm-test-dir/socket: Network Error: No such file or directory (os error 2)
        failed to bind handshake socket at ipc:///nonexistent-vllm-test-dir/socket: Network Error: No such file or directory (os error 2)
        failed to bind input socket at <held>: Network Error: <EADDRINUSE>
    "#]]
    .assert_eq(
        &[
            handshake_bind_error(free, Some(missing), None, &held).await,
            handshake_bind_error(free, None, Some(missing), &held).await,
            handshake_bind_error(missing, None, None, &held).await,
            handshake_bind_error(free, Some(&held), None, &held).await,
        ]
        .map(|error| error + "\n")
        .concat(),
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrapped_connect_times_out_without_registration() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let result = EngineCoreClient::connect(bootstrapped_test_config(
        ipc.input_endpoint(),
        ipc.output_endpoint(),
        1,
        Duration::from_millis(100),
        0,
        None,
    ))
    .await;

    let error = match result {
        Ok(_) => panic!("bootstrapped connect should time out"),
        Err(error) => error,
    };
    assert_matches!(error, Error::InputRegistrationTimeout { .. });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrapped_external_coordinator_connects_and_subscribes() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let input_address = ipc.input_endpoint();
    let output_address = ipc.output_endpoint();
    let coordinator_address = ipc.endpoint("stats.sock");

    let mut stats_socket = XPubSocket::new();
    stats_socket.bind(&coordinator_address).await.unwrap();

    let client_task = tokio::spawn({
        let input_address = input_address.clone();
        let output_address = output_address.clone();
        let coordinator_address = coordinator_address.clone();
        async move {
            EngineCoreClient::connect(bootstrapped_test_config(
                input_address,
                output_address,
                1,
                Duration::from_secs(2),
                0,
                Some(CoordinatorMode::External {
                    address: coordinator_address,
                }),
            ))
            .await
            .unwrap()
        }
    });

    let (_dealer, _push) =
        setup_bootstrapped_mock_engine(input_address, output_address, &[0x00, 0x00]).await;
    let client = client_task.await.unwrap();

    timeout(
        Duration::from_secs(1),
        recv_xpub_subscription(&mut stats_socket),
    )
    .await
    .unwrap();

    client.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bootstrapped_external_coordinator_updates_wave_ignores_counts_and_sends_no_wakeup() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let input_address = ipc.input_endpoint();
    let output_address = ipc.output_endpoint();
    let coordinator_address = ipc.endpoint("stats.sock");

    let mut stats_socket = XPubSocket::new();
    stats_socket.bind(&coordinator_address).await.unwrap();

    let client_task = tokio::spawn({
        let input_address = input_address.clone();
        let output_address = output_address.clone();
        let coordinator_address = coordinator_address.clone();
        async move {
            EngineCoreClient::connect(bootstrapped_test_config(
                input_address,
                output_address,
                1,
                Duration::from_secs(2),
                0,
                Some(CoordinatorMode::External {
                    address: coordinator_address,
                }),
            ))
            .await
            .unwrap()
        }
    });

    let (mut dealer, mut push) =
        setup_bootstrapped_mock_engine(input_address, output_address, &[0x00, 0x00]).await;
    let client = client_task.await.unwrap();
    recv_xpub_subscription(&mut stats_socket).await;

    send_external_coordinator_publish(&mut stats_socket, &(vec![(11_u32, 3_u32)], 7_u32, false))
        .await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    let mut stream = client.call(sample_request()).await.unwrap().into_outputs();

    // The engine that receives the request starts the wave, not the frontend.
    timeout(
        Duration::from_millis(200),
        recv_xpub_message(&mut stats_socket),
    )
    .await
    .unwrap_err();

    let add = recv_engine_message(&mut dealer).await;
    assert_eq!(add[0].as_ref(), &[0x00]);
    let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
    assert_eq!(request.request_id, "req-1");
    assert_eq!(request.current_wave, 7);
    assert!(client.is_healthy());

    send_outputs(
        &mut push,
        RequestBatchOutputs {
            outputs: vec![request_output(
                "req-1",
                vec![],
                Some(EngineCoreFinishReason::Length),
            )],
            finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
            ..Default::default()
        }
        .into(),
    )
    .await;

    let final_output = timeout(Duration::from_secs(1), stream.next()).await.unwrap();
    assert!(final_output.is_some());

    client.shutdown().await.unwrap();
}

#[test]
fn validates_profile_prefixes() {
    use crate::client::valid_profile_prefix;

    for prefix in ["benchmark", "sharegpt_run-1", "profile.2"] {
        assert!(valid_profile_prefix(prefix), "{prefix}");
    }
    for prefix in ["", "../trace", "/tmp/trace", "trace name", "_trace"] {
        assert!(!valid_profile_prefix(prefix), "{prefix}");
    }
    assert!(!valid_profile_prefix(&"a".repeat(129)));
}

#[test]
fn client_config_rejects_fault_tolerance_with_multiple_engines() {
    let config = handshake_test_config(
        "ipc:///tmp/vllm-rs-ft-invalid".to_string(),
        2,
        "test-model",
        Duration::from_secs(1),
        0,
        None,
    )
    .with_fault_tolerance(true);

    let err = config.validate().unwrap_err();
    assert!(
        err.to_report_string()
            .contains("fault tolerance requires a single engine per frontend"),
        "unexpected error: {}",
        err.to_report_string()
    );
}

async fn push_ft_status(push: &mut PushSocket, engine_index: u32, payload: serde_json::Value) {
    use crate::protocol::fault_tolerance::FT_STATUS_CALL_ID;
    send_outputs(
        push,
        UtilityCallOutput {
            engine_index,
            timestamp: 0.0,
            output: UtilityOutput {
                call_id: FT_STATUS_CALL_ID.into(),
                failure_message: None,
                result: Some(utility_result_value(payload)),
            },
        }
        .into(),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fault_tolerance_status_pushes_and_recovery_lifecycle() {
    use crate::protocol::fault_tolerance::{
        FT_UTILITY_METHOD, FaultToleranceRequest, FaultToleranceResult,
    };

    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (push_stage_tx, mut push_stage_rx) = mpsc::unbounded_channel::<serde_json::Value>();
    let (utility_seen_tx, utility_seen_rx) = oneshot::channel::<(u64, FaultToleranceRequest)>();
    let (complete_recovery_tx, complete_recovery_rx) = oneshot::channel::<()>();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0).to_vec(),
        move |dealer, push| {
            Box::pin(async move {
                // Push 3 status transitions driven by the test.
                for _ in 0..3 {
                    let payload = push_stage_rx.recv().await.expect("status stage");
                    push_ft_status(push, 0, payload).await;
                }

                // Receive `handle_fault_tolerance` utility RPC and verify wire shape.
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);
                let payload = decode_value(&utility[1]);
                let array = payload.as_array().expect("utility payload array");
                assert_eq!(array[2], Value::from(FT_UTILITY_METHOD));
                let call_id = array[1].as_u64().expect("call_id");
                let args = array[3].as_array().expect("utility args array");
                assert_eq!(args.len(), 1);
                assert!(
                    matches!(args[0], Value::Map(_)),
                    "FaultToleranceRequest must be encoded as msgpack map, got {:?}",
                    args[0]
                );
                let ft_req: FaultToleranceRequest =
                    rmpv::ext::from_value(args[0].clone()).expect("decode FaultToleranceRequest");
                utility_seen_tx.send((call_id, ft_req.clone())).unwrap();

                // Hold recovery open until test verifies `recovering` & concurrent rejection.
                complete_recovery_rx.await.unwrap();

                // Python sentinel pushes healthy status before sending utility reply.
                push_ft_status(push, 0, serde_json::json!({"id": 0, "status": "healthy"})).await;
                reply_utility(
                    push,
                    call_id,
                    utility_result_value(FaultToleranceResult {
                        request_id: ft_req.request_id,
                        success: true,
                        reason: None,
                    }),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        )
        .with_fault_tolerance(true),
        &ipc,
    )
    .await;

    assert!(client.fault_tolerance_enabled());
    assert!(!client.is_faulted());
    assert_eq!(
        serde_json::to_value(client.fault_tolerance_status()).unwrap(),
        serde_json::json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{"id": 0, "status": "healthy"}],
        })
    );

    let mut status_rx = client.subscribe_fault_tolerance_status();
    let readiness_rx = client.subscribe_readiness();
    assert!(*readiness_rx.borrow());

    // 1. Push diagnosing -> faulted, readiness withdrawn, liveness unchanged
    push_stage_tx
        .send(serde_json::json!({"id": 0, "status": "diagnosing"}))
        .unwrap();
    timeout(Duration::from_secs(2), status_rx.changed()).await.unwrap().unwrap();
    assert!(client.is_faulted());
    assert!(!*readiness_rx.borrow());
    assert!(client.is_healthy());
    assert_eq!(
        serde_json::to_value(client.fault_tolerance_status()).unwrap(),
        serde_json::json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{"id": 0, "status": "diagnosing"}],
        })
    );

    // 2. Push unhealthy with fault_info and mask -> faulted
    push_stage_tx
        .send(serde_json::json!({
            "id": 0,
            "status": "unhealthy",
            "fault_info": "NCCL watchdog timeout",
            "mask": [1, 0],
        }))
        .unwrap();
    timeout(Duration::from_secs(2), status_rx.changed()).await.unwrap().unwrap();
    assert!(client.is_faulted());
    assert_eq!(
        serde_json::to_value(client.fault_tolerance_status()).unwrap(),
        serde_json::json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{
                "id": 0,
                "status": "unhealthy",
                "fault_info": "NCCL watchdog timeout",
                "mask": [1, 0],
            }],
        })
    );

    // 3. Push dead -> still faulted
    push_stage_tx.send(serde_json::json!({"id": 0, "status": "dead"})).unwrap();
    timeout(Duration::from_secs(2), status_rx.changed()).await.unwrap().unwrap();
    assert!(client.is_faulted());

    // 4. Start recovery instruction; verify `recovering` state & concurrent rejection.
    let mut params = serde_json::Map::new();
    params.insert("abort".to_string(), serde_json::json!(true));
    let req1 = FaultToleranceRequest {
        instruction: "scale_down".to_string(),
        params,
        request_id: "ft-round-1".to_string(),
    };
    let req2 = FaultToleranceRequest {
        instruction: "retry".to_string(),
        params: serde_json::Map::new(),
        request_id: "ft-round-2".to_string(),
    };

    let (result1, result2) = tokio::join!(client.handle_fault(req1.clone()), async {
        let (_call_id, seen_req) =
            timeout(Duration::from_secs(2), utility_seen_rx).await.unwrap().unwrap();
        assert_eq!(seen_req, req1);
        assert_eq!(
            serde_json::to_value(client.fault_tolerance_status()).unwrap(),
            serde_json::json!({
                "schema_version": 1,
                "total_engines": 1,
                "engines": [{
                    "id": 0,
                    "status": "dead",
                    "ft_state": "recovering",
                    "last_ft_request_id": "ft-round-1",
                }],
            })
        );
        // Second concurrent recovery is rejected immediately without mutating state.
        let rejected = client.handle_fault(req2).await;
        assert_eq!(
            serde_json::to_value(client.fault_tolerance_status()).unwrap()["engines"][0]["last_ft_request_id"],
            serde_json::json!("ft-round-1")
        );
        complete_recovery_tx.send(()).unwrap();
        rejected
    });

    assert_eq!(
        result2,
        FaultToleranceResult {
            request_id: "ft-round-2".to_string(),
            success: false,
            reason: Some("another recovery is in progress".to_string()),
        }
    );
    assert_eq!(
        result1,
        FaultToleranceResult {
            request_id: "ft-round-1".to_string(),
            success: true,
            reason: None,
        }
    );
    // Healthy status push replaced the entry and cleared ft_state/last_ft_request_id.
    assert!(!client.is_faulted());
    assert!(*readiness_rx.borrow());
    assert_eq!(
        serde_json::to_value(client.fault_tolerance_status()).unwrap(),
        serde_json::json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{"id": 0, "status": "healthy"}],
        })
    );

    let _ = shutdown_tx.send(());
    client.shutdown().await.unwrap();
    engine_task.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fault_tolerance_records_failed_recovery_after_status_push_and_clears_error_on_retry() {
    use crate::protocol::fault_tolerance::{
        FT_UTILITY_METHOD, FaultToleranceRequest, FaultToleranceResult,
    };

    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0).to_vec(),
        move |dealer, push| {
            Box::pin(async move {
                // First recovery: engine pushes `dead` status then returns failure.
                let call1 = recv_utility_call(dealer, FT_UTILITY_METHOD).await;
                push_ft_status(push, 0, serde_json::json!({"id": 0, "status": "dead"})).await;
                reply_utility(
                    push,
                    call1,
                    utility_result_value(FaultToleranceResult {
                        request_id: "ft-fail-1".to_string(),
                        success: false,
                        reason: Some("rank 1 did not respond".to_string()),
                    }),
                )
                .await;

                // Second recovery: returns a utility failure_message (transport/RPC error).
                let call2 = recv_utility_call(dealer, FT_UTILITY_METHOD).await;
                send_outputs(
                    push,
                    UtilityCallOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call2.into(),
                            failure_message: Some("sentinel crashed".to_string()),
                            result: None,
                        },
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        )
        .with_fault_tolerance(true),
        &ipc,
    )
    .await;

    let res1 = client
        .handle_fault(FaultToleranceRequest {
            instruction: "retry".to_string(),
            params: serde_json::Map::new(),
            request_id: "ft-fail-1".to_string(),
        })
        .await;
    assert_eq!(
        res1,
        FaultToleranceResult {
            request_id: "ft-fail-1".to_string(),
            success: false,
            reason: Some("rank 1 did not respond".to_string()),
        }
    );
    assert!(client.is_faulted());
    assert_eq!(
        serde_json::to_value(client.fault_tolerance_status()).unwrap(),
        serde_json::json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{
                "id": 0,
                "status": "dead",
                "ft_state": "failed",
                "last_ft_request_id": "ft-fail-1",
                "ft_error": "rank 1 did not respond",
            }],
        })
    );

    let res2 = client
        .handle_fault(FaultToleranceRequest {
            instruction: "scale_down".to_string(),
            params: serde_json::Map::new(),
            request_id: "ft-fail-2".to_string(),
        })
        .await;
    assert!(!res2.success);
    assert_eq!(res2.request_id, "ft-fail-2");
    assert!(
        res2.reason.as_deref().unwrap_or("").contains("sentinel crashed"),
        "unexpected reason: {:?}",
        res2.reason
    );
    let status2 = serde_json::to_value(client.fault_tolerance_status()).unwrap();
    assert_eq!(
        status2["engines"][0]["ft_state"],
        serde_json::json!("failed")
    );
    assert_eq!(
        status2["engines"][0]["last_ft_request_id"],
        serde_json::json!("ft-fail-2")
    );
    assert!(
        status2["engines"][0]["ft_error"]
            .as_str()
            .unwrap_or("")
            .contains("sentinel crashed")
    );

    let _ = shutdown_tx.send(());
    client.shutdown().await.unwrap();
    engine_task.await.unwrap();
}

async fn recv_ft_utility_call(
    dealer: &mut DealerSocket,
) -> (u64, crate::protocol::fault_tolerance::FaultToleranceRequest) {
    use crate::protocol::fault_tolerance::{FT_UTILITY_METHOD, FaultToleranceRequest};

    let utility = recv_engine_message(dealer).await;
    assert_eq!(utility[0].as_ref(), &[0x03]);
    let payload = decode_value(&utility[1]);
    let array = payload.as_array().expect("utility payload array");
    assert_eq!(array[2], Value::from(FT_UTILITY_METHOD));
    let call_id = array[1].as_u64().expect("call_id");
    let args = array[3].as_array().expect("utility args array");
    assert_eq!(args.len(), 1);
    let ft_req: FaultToleranceRequest =
        rmpv::ext::from_value(args[0].clone()).expect("decode FaultToleranceRequest");
    (call_id, ft_req)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fault_tolerance_pause_requires_healthy_and_preserves_state() {
    use crate::protocol::fault_tolerance::{
        FT_UTILITY_METHOD, FaultToleranceRequest, FaultToleranceResult,
    };

    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (pause1_seen_tx, pause1_seen_rx) = oneshot::channel::<FaultToleranceRequest>();
    let (pause1_finish_tx, pause1_finish_rx) = oneshot::channel::<()>();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0).to_vec(),
        move |dealer, push| {
            Box::pin(async move {
                // 1. Healthy pause succeeds; hold reply until caller verifies ft_state isn't recovering.
                let (call1, req1) = recv_ft_utility_call(dealer).await;
                let _ = pause1_seen_tx.send(req1);
                let _ = pause1_finish_rx.await;
                reply_utility(
                    push,
                    call1,
                    utility_result_value(FaultToleranceResult {
                        request_id: "ft-pause-1".to_string(),
                        success: true,
                        reason: None,
                    }),
                )
                .await;

                // 2. Engine-rejected pause (e.g. race) does not set ft_state/ft_error.
                let (call2, _req2) = recv_ft_utility_call(dealer).await;
                reply_utility(
                    push,
                    call2,
                    utility_result_value(FaultToleranceResult {
                        request_id: "ft-pause-race".to_string(),
                        success: false,
                        reason: Some("cannot pause: status is DIAGNOSING".to_string()),
                    }),
                )
                .await;

                // 3. Failed recovery sets unhealthy + ft_state=failed + ft_error.
                let call3 = recv_utility_call(dealer, FT_UTILITY_METHOD).await;
                push_ft_status(
                    push,
                    0,
                    serde_json::json!({
                        "id": 0,
                        "status": "unhealthy",
                        "fault_info": "FaultTolerancePause",
                    }),
                )
                .await;
                reply_utility(
                    push,
                    call3,
                    utility_result_value(FaultToleranceResult {
                        request_id: "ft-scale-fail".to_string(),
                        success: false,
                        reason: Some("removed_dp_ranks must be non-empty".to_string()),
                    }),
                )
                .await;
            })
        },
    );

    let client = connect_client_with_ipc(
        handshake_test_config(
            handshake_address,
            1,
            "test-model",
            Duration::from_secs(2),
            0,
            None,
        )
        .with_fault_tolerance(true),
        &ipc,
    )
    .await;

    // 1. Pause while healthy forwards RPC without setting ft_state="recovering".
    let pause_req = FaultToleranceRequest {
        instruction: "pause".to_string(),
        params: serde_json::Map::new(),
        request_id: "ft-pause-1".to_string(),
    };
    let pause_res = tokio::join!(client.handle_fault(pause_req.clone()), async {
        let seen = timeout(Duration::from_secs(2), pause1_seen_rx).await.unwrap().unwrap();
        assert_eq!(seen, pause_req);
        let in_flight = serde_json::to_value(client.fault_tolerance_status()).unwrap();
        assert_eq!(
            in_flight,
            serde_json::json!({
                "schema_version": 1,
                "total_engines": 1,
                "engines": [{"id": 0, "status": "healthy"}],
            })
        );
        pause1_finish_tx.send(()).unwrap();
    })
    .0;
    assert_eq!(
        pause_res,
        FaultToleranceResult {
            request_id: "ft-pause-1".to_string(),
            success: true,
            reason: None,
        }
    );

    // 2. Engine-rejected pause leaves cached healthy status untouched (no ft_state/ft_error).
    let race_res = client
        .handle_fault(FaultToleranceRequest {
            instruction: "pause".to_string(),
            params: serde_json::Map::new(),
            request_id: "ft-pause-race".to_string(),
        })
        .await;
    assert_eq!(
        race_res,
        FaultToleranceResult {
            request_id: "ft-pause-race".to_string(),
            success: false,
            reason: Some("cannot pause: status is DIAGNOSING".to_string()),
        }
    );
    assert_eq!(
        serde_json::to_value(client.fault_tolerance_status()).unwrap(),
        serde_json::json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{"id": 0, "status": "healthy"}],
        })
    );

    // 3. Record a failed recovery while unhealthy, then send pause: must reject locally
    // without touching ft_state, last_ft_request_id, or ft_error.
    let fail_res = client
        .handle_fault(FaultToleranceRequest {
            instruction: "scale_down".to_string(),
            params: serde_json::Map::new(),
            request_id: "ft-scale-fail".to_string(),
        })
        .await;
    assert!(!fail_res.success);
    let expected_failed = serde_json::json!({
        "schema_version": 1,
        "total_engines": 1,
        "engines": [{
            "id": 0,
            "status": "unhealthy",
            "fault_info": "FaultTolerancePause",
            "ft_state": "failed",
            "last_ft_request_id": "ft-scale-fail",
            "ft_error": "removed_dp_ranks must be non-empty",
        }],
    });
    assert_eq!(
        serde_json::to_value(client.fault_tolerance_status()).unwrap(),
        expected_failed
    );

    let rejected_pause = client
        .handle_fault(FaultToleranceRequest {
            instruction: "pause".to_string(),
            params: serde_json::Map::new(),
            request_id: "ft-pause-while-unhealthy".to_string(),
        })
        .await;
    assert_eq!(
        rejected_pause,
        FaultToleranceResult {
            request_id: "ft-pause-while-unhealthy".to_string(),
            success: false,
            reason: Some("cannot pause: status is UNHEALTHY".to_string()),
        }
    );
    assert_eq!(
        serde_json::to_value(client.fault_tolerance_status()).unwrap(),
        expected_failed
    );

    let _ = shutdown_tx.send(());
    client.shutdown().await.unwrap();
    engine_task.await.unwrap();
}
