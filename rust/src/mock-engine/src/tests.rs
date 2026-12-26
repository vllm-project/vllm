// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::time::Duration;

use anyhow::Result;
use futures::StreamExt as _;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use vllm_engine_core_client::protocol::output::EngineCoreFinishReason;
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
use vllm_engine_core_client::protocol::stats::PrefillStats;
use vllm_engine_core_client::test_utils::IpcNamespace;
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig, TransportMode};

use crate::{Opt, run};

fn client_config(handshake_address: String, engine_count: usize) -> EngineCoreClientConfig {
    EngineCoreClientConfig {
        transport_mode: TransportMode::HandshakeOwner {
            handshake_address,
            advertised_host: "127.0.0.1".to_string(),
            engine_start_index: 0,
            engine_count,
            data_parallel_size: engine_count,
            ready_timeout: Some(Duration::from_secs(5)),
            local_input_address: None,
            local_output_address: None,
        },
        coordinator_mode: None,
        model_name: "mock-model".to_string(),
        client_index: 0,
        engine_stats_enabled: true,
        assign_kv_event_addresses: false,
    }
}

async fn connect_with_mock(
    handshake_address: String,
    engine_count: usize,
    output_token_chunk_size: usize,
) -> (
    EngineCoreClient,
    CancellationToken,
    tokio::task::JoinHandle<Result<()>>,
) {
    let shutdown = CancellationToken::new();
    let task = tokio::spawn(run(
        Opt {
            handshake_address: handshake_address.clone(),
            engine_count,
            output_token_chunk_size,
            vocab_size: 32_000,
            seed: 0,
            log_requests: false,
            k31_kv_blocks: 0,
            k31_kv_block_size: 11264,
            k31_kv_land: 8,
            k31_step_ms: 0,
            k31_alloc_delay_ms: 0,
            k31_alloc_slow_every: 0,
            k31_alloc_slow_ms: 0,
            k31_alloc_ack: false,
        },
        shutdown.clone(),
    ));

    let client = timeout(
        Duration::from_secs(5),
        EngineCoreClient::connect(client_config(handshake_address, engine_count)),
    )
    .await
    .expect("client connect timeout")
    .expect("connect client");

    (client, shutdown, task)
}

fn sample_request(request_id: &str, max_tokens: u32) -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: request_id.to_string(),
        prompt_token_ids: Some(vec![1, 2, 3].into()),
        sampling_params: Some(EngineCoreSamplingParams {
            max_tokens,
            ..EngineCoreSamplingParams::for_test()
        }),
        arrival_time: 0.0,
        ..Default::default()
    }
}

async fn shutdown_mock(
    client: EngineCoreClient,
    shutdown: CancellationToken,
    task: tokio::task::JoinHandle<Result<()>>,
) {
    shutdown.cancel();
    client.shutdown().await.expect("client shutdown");
    task.await.expect("mock join").expect("mock run");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mock_engine_connects_over_ipc() {
    let ipc = IpcNamespace::new().expect("ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (client, shutdown, task) = connect_with_mock(handshake_address, 1, 1).await;
    assert_eq!(client.engine_count(), 1);
    assert_eq!(client.engine_identities()[0], &[0, 0]);
    assert_eq!(client.max_model_len(), 1024 * 1024);
    assert_eq!(client.vllm_version(), "test-vllm-version");
    shutdown_mock(client, shutdown, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mock_engine_registers_multiple_identities() {
    let ipc = IpcNamespace::new().expect("ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (client, shutdown, task) = connect_with_mock(handshake_address, 2, 1).await;
    assert_eq!(client.engine_count(), 2);
    assert_eq!(client.engine_identities(), vec![&[0, 0][..], &[1, 0][..]]);
    shutdown_mock(client, shutdown, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chunk_size_one_outputs_one_token_per_update() {
    let ipc = IpcNamespace::new().expect("ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (client, shutdown, task) = connect_with_mock(handshake_address, 1, 1).await;
    let mut stream = client.call(sample_request("req-1", 3)).await.expect("call").into_outputs();

    let first = stream.next().await.expect("first").expect("first ok");
    assert_eq!(first.new_token_ids.len(), 1);
    assert_eq!(first.finish_reason, None);
    assert_eq!(
        first.prefill_stats,
        Some(Box::new(PrefillStats {
            num_prompt_tokens: 3,
            num_computed_tokens: 3,
            ..Default::default()
        }))
    );
    let second = stream.next().await.expect("second").expect("second ok");
    assert_eq!(second.new_token_ids.len(), 1);
    assert_eq!(second.finish_reason, None);
    assert!(second.prefill_stats.is_none());
    let third = stream.next().await.expect("third").expect("third ok");
    assert_eq!(third.new_token_ids.len(), 1);
    assert_eq!(third.finish_reason, Some(EngineCoreFinishReason::Length));
    assert!(third.prefill_stats.is_none());
    assert!(stream.next().await.is_none());

    shutdown_mock(client, shutdown, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn long_prompt_sent_in_aux_frame_is_served() {
    let ipc = IpcNamespace::new().expect("ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (client, shutdown, task) = connect_with_mock(handshake_address, 1, 1).await;
    // Far above the client's default zero-copy threshold (256 bytes), so the
    // prompt token ids follow the payload in an auxiliary frame.
    let request = EngineCoreRequest {
        prompt_token_ids: Some((0..1024).collect::<Vec<u32>>().into()),
        ..sample_request("req-long", 1)
    };
    let mut stream = client.call(request).await.expect("call").into_outputs();

    let output = timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("stream timeout")
        .expect("output")
        .expect("output ok");
    assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Length));
    assert_eq!(
        output.prefill_stats.as_ref().unwrap().num_prompt_tokens,
        1024
    );

    shutdown_mock(client, shutdown, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn requested_logprobs_are_returned() {
    let ipc = IpcNamespace::new().expect("ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (client, shutdown, task) = connect_with_mock(handshake_address, 1, 4).await;
    // Four tokens of 21 candidates take more than the default zero-copy
    // threshold, so the sample logprobs come in auxiliary frames.
    let request = EngineCoreRequest {
        prompt_token_ids: Some(vec![11, 12, 13, 14].into()),
        sampling_params: Some(EngineCoreSamplingParams {
            max_tokens: 4,
            logprobs: Some(20),
            prompt_logprobs: Some(2),
            ..EngineCoreSamplingParams::for_test()
        }),
        ..sample_request("req-logprobs", 4)
    };
    let mut stream = client.call(request).await.expect("call").into_outputs();

    let output = stream.next().await.expect("output").expect("output ok");
    assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Length));
    let logprobs = output.new_logprobs.as_ref().expect("sample logprobs");
    assert_eq!(logprobs.positions.len(), 4);
    for (position, &token_id) in logprobs.positions.iter().zip(&output.new_token_ids) {
        assert_eq!(position.entries.len(), 21);
        assert_eq!(
            (position.entries[0].token_id, position.entries[0].rank),
            (token_id, 1)
        );
        assert_eq!(position.entries[1].token_id, token_id);
    }
    // Prompt logprobs score each prompt token after the first.
    let prompt_logprobs = output.new_prompt_logprobs_tensors.as_ref().expect("prompt logprobs");
    let scored: Vec<_> = prompt_logprobs
        .positions
        .iter()
        .map(|position| (position.entries.len(), position.entries[0].token_id))
        .collect();
    assert_eq!(scored, [(3, 12), (3, 13), (3, 14)]);
    assert!(stream.next().await.is_none());

    shutdown_mock(client, shutdown, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chunk_size_clips_final_output_to_max_tokens() {
    let ipc = IpcNamespace::new().expect("ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (client, shutdown, task) = connect_with_mock(handshake_address, 1, 4).await;
    let mut stream = client.call(sample_request("req-clip", 6)).await.expect("call").into_outputs();

    let first = stream.next().await.expect("first").expect("first ok");
    assert_eq!(first.new_token_ids.len(), 4);
    assert_eq!(first.finish_reason, None);
    let second = stream.next().await.expect("second").expect("second ok");
    assert_eq!(second.new_token_ids.len(), 2);
    assert_eq!(second.finish_reason, Some(EngineCoreFinishReason::Length));
    assert!(stream.next().await.is_none());

    shutdown_mock(client, shutdown, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_cancels_active_request_and_emits_terminal_output() {
    let ipc = IpcNamespace::new().expect("ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (client, shutdown, task) = connect_with_mock(handshake_address, 1, 1).await;
    let mut stream = client
        .call(sample_request("req-abort", 1_000_000))
        .await
        .expect("call")
        .into_outputs();
    let first = stream.next().await.expect("first").expect("first ok");
    assert_eq!(first.finish_reason, None);

    client.abort(&["req-abort".to_string()]).await.expect("abort");

    loop {
        let output = timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("stream timeout")
            .expect("terminal output")
            .expect("output ok");
        if output.finish_reason.is_some() {
            assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Abort));
            break;
        }
    }

    shutdown_mock(client, shutdown, task).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn utility_requests_return_minimal_success_responses() {
    let ipc = IpcNamespace::new().expect("ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (client, shutdown, task) = connect_with_mock(handshake_address, 1, 1).await;

    assert!(!client.is_sleeping().await.expect("is sleeping"));
    assert!(client.reset_prefix_cache(false, false).await.expect("reset prefix cache"));
    client.reset_mm_cache().await.expect("reset mm cache");
    client.reset_encoder_cache().await.expect("reset encoder cache");
    assert!(client.wake_up(Some(vec!["kv_cache".to_string()])).await.expect("wake up"));

    shutdown_mock(client, shutdown, task).await;
}
