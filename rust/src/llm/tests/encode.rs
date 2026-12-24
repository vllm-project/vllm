// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeSet;
use std::error::Error as _;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::oneshot;
use tokio::time::timeout;
use uuid::Uuid;
use vllm_engine_core_client::mock_engine::default_ready_response;
use vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse;
use vllm_engine_core_client::protocol::output::{
    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs, RequestError,
};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::stats::PrefillStats;
use vllm_engine_core_client::protocol::task::{EngineTask, PoolingTask};
use vllm_engine_core_client::protocol::tensor::WireTensor;
use vllm_engine_core_client::test_utils::{
    IpcNamespace, spawn_mock_engine_task, spawn_mock_engine_task_with_ready,
};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig, EngineId};
use vllm_llm::{AdmissionLimits, EncodeRequest, EngineCoreLlm, Error, Llm as _, PoolingParams};
use vllm_metrics::METRICS;
use zeromq::prelude::{SocketRecv, SocketSend};
use zeromq::{DealerSocket, PushSocket, ZmqMessage};

fn sample_request() -> EncodeRequest {
    EncodeRequest {
        request_id: "embed-1".to_string(),
        prompt_token_ids: vec![11, 22],
        task: PoolingTask::Embed,
        pooling_params: PoolingParams {
            use_activation: Some(false),
            dimensions: Some(2),
            step_tag_id: None,
            returned_token_ids: None,
        },
        arrival_time: Some(42.5),
        cache_salt: None,
        trace_headers: None,
        priority: 0,
        data_parallel_rank: None,
        session_id: None,
        lora_request: None,
    }
}

async fn recv_engine_request(dealer: &mut DealerSocket) -> EngineCoreRequest {
    let frames = dealer.recv().await.unwrap().into_vec();
    assert_eq!(frames[0].as_ref(), &[0x00]);
    rmp_serde::from_slice(&frames[1]).unwrap()
}

async fn send_outputs(push: &mut PushSocket, outputs: EngineCoreOutputs) {
    push.send(ZmqMessage::from(rmp_serde::to_vec_named(&outputs).unwrap()))
        .await
        .unwrap();
}

/// Finish `request_id` with the validation error engine-core reports for a
/// pooling task the model does not support.
async fn send_validation_error(push: &mut PushSocket, request_id: String) {
    let error = RequestError {
        code: RequestError::VALIDATION_ERROR.to_string(),
        message: "Unsupported task: 'embed'".to_string(),
        retryable: false,
        reasons: vec![],
    };
    send_request_error(push, request_id, error).await;
}

async fn send_request_error(push: &mut PushSocket, request_id: String, error: RequestError) {
    let output = EngineCoreOutput {
        request_id: request_id.clone(),
        finish_reason: Some(EngineCoreFinishReason::Error),
        error: Some(Box::new(error)),
        ..Default::default()
    };
    let outputs = RequestBatchOutputs {
        outputs: vec![output],
        finished_requests: Some(BTreeSet::from([request_id])),
        ..Default::default()
    };
    send_outputs(push, outputs.into()).await;
}

/// The terminal request metrics of `model_name`, with the name elided.
fn finished_request_series(model_name: &str) -> String {
    let rendered = METRICS.render().unwrap();
    let mut series: Vec<_> = (rendered.lines())
        .filter(|line| line.contains(model_name))
        .filter(|line| {
            line.starts_with("vllm:request_success_total")
                || line.starts_with("vllm:e2e_request_latency_seconds_count")
        })
        .map(|line| line.replace(model_name, "<model>"))
        .collect();
    series.sort();
    series.join("\n")
}

fn unique_model_name(prefix: &str) -> String {
    format!("{prefix}-{}", Uuid::new_v4().simple())
}

async fn connect_llm(
    handshake_address: String,
    model_name: &str,
    ipc: &IpcNamespace,
) -> EngineCoreLlm {
    let client = EngineCoreClient::connect(
        EngineCoreClientConfig::new_single(handshake_address)
            .with_model_name(model_name)
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
    )
    .await
    .unwrap();
    EngineCoreLlm::new(client).with_request_id_randomization(false)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn info_reports_engine_supported_tasks() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let ready_response = EngineCoreReadyResponse {
        supported_tasks: vec![PoolingTask::Embed.into(), PoolingTask::TokenEmbed.into()],
        ..default_ready_response()
    };
    let (shutdown_tx, engine_task) = spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        EngineId::from_engine_index(0),
        ready_response,
        |_dealer, _push| Box::pin(async {}),
    );

    let llm = connect_llm(handshake_address, "test-model", &ipc).await;
    assert_eq!(
        llm.info().supported_tasks,
        [
            EngineTask::Pooling(PoolingTask::Embed),
            EngineTask::Pooling(PoolingTask::TokenEmbed),
        ]
    );

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encode_returns_engine_validation_error() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0),
        |dealer, push| {
            Box::pin(async move {
                let request = recv_engine_request(dealer).await;
                send_validation_error(push, request.request_id).await;
            })
        },
    );

    let model_name = unique_model_name("encode-rejected");
    let llm = connect_llm(handshake_address, &model_name, &ipc).await;
    let error = llm.encode(sample_request()).await.unwrap_err();
    // The engine's message is the error's source, so a report carries it.
    assert_eq!(
        error.source().map(ToString::to_string).as_deref(),
        Some("Unsupported task: 'embed'")
    );
    assert!(matches!(
        error,
        Error::EngineRequestFailed { request_id, error: Some(error) }
            if request_id == "embed-1"
                && error.is_validation_error()
                && error.message == "Unsupported task: 'embed'"
    ));
    // Like Python, a request rejected before it ran leaves no request metrics.
    expect_test::expect![[r#"
        vllm:e2e_request_latency_seconds_count{model_name="<model>",engine="0"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="abort"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="error"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="length"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="repetition"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="stop"} 0"#]]
    .assert_eq(&finished_request_series(&model_name));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encode_counts_cache_failure_and_returns_its_details() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0),
        |dealer, push| {
            Box::pin(async move {
                let request = recv_engine_request(dealer).await;
                let error = RequestError {
                    code: RequestError::CACHE_LOAD_FAILED.into(),
                    message: "Cache dependency failed: KV_LOAD_FAILED".into(),
                    retryable: true,
                    reasons: vec!["KV_LOAD_FAILED".into()],
                };
                send_request_error(push, request.request_id, error).await;
            })
        },
    );

    let model_name = unique_model_name("encode-cache-failure");
    let llm = connect_llm(handshake_address, &model_name, &ipc).await;
    let error = llm.encode(sample_request()).await.unwrap_err();
    assert!(matches!(
        error,
        Error::EngineRequestFailed { error: Some(error), .. }
            if error.retryable && error.reasons == ["KV_LOAD_FAILED"]
    ));
    expect_test::expect![[r#"
        vllm:e2e_request_latency_seconds_count{model_name="<model>",engine="0"} 1
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="abort"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="error"} 1
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="length"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="repetition"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="stop"} 0"#]]
    .assert_eq(&finished_request_series(&model_name));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encode_holds_an_admission_slot_until_the_request_finishes() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (request_received_tx, request_received_rx) = oneshot::channel();
    let (finish_tx, finish_rx) = oneshot::channel::<()>();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0),
        move |dealer, push| {
            Box::pin(async move {
                let first = recv_engine_request(dealer).await;
                request_received_tx.send(()).unwrap();
                finish_rx.await.unwrap();
                send_validation_error(push, first.request_id).await;
                let second = recv_engine_request(dealer).await;
                send_validation_error(push, second.request_id).await;
            })
        },
    );

    let llm = connect_llm(handshake_address, "test-model", &ipc).await.with_admission_limits(
        AdmissionLimits {
            max_num_queued_reqs: Some(1),
            max_num_queued_tokens: None,
        },
    );
    let llm = Arc::new(llm);
    let first = tokio::spawn({
        let llm = Arc::clone(&llm);
        async move { llm.encode(sample_request()).await }
    });
    request_received_rx.await.unwrap();

    // Like Python, a pooling request takes a request slot until it finishes.
    let error = llm.encode(sample_request()).await.unwrap_err();
    assert!(matches!(error, Error::QueueFull), "{error:?}");

    finish_tx.send(()).unwrap();
    let error = first.await.unwrap().unwrap_err();
    assert!(
        matches!(error, Error::EngineRequestFailed { .. }),
        "{error:?}"
    );
    // A new ID: the client handles the first batch's `finished_requests` after
    // delivering its output, which would close a new request reusing the ID.
    let request = EncodeRequest {
        request_id: "embed-2".to_string(),
        ..sample_request()
    };
    let error = llm.encode(request).await.unwrap_err();
    assert!(
        matches!(error, Error::EngineRequestFailed { .. }),
        "{error:?}"
    );

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    Arc::into_inner(llm).unwrap().shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encode_lowers_request_and_collects_final_pooling_tensor() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let model_name = unique_model_name("encode-metrics");

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0),
        |dealer, push| {
            Box::pin(async move {
                let request = recv_engine_request(dealer).await;
                let params = request.pooling_params.as_ref().unwrap();
                assert_eq!(request.external_req_id.as_deref(), Some("embed-1"));
                assert_eq!(
                    request.prompt_token_ids.as_ref().unwrap().to_u32_vec(),
                    Some(vec![11, 22])
                );
                assert_eq!(params.task, PoolingTask::Embed);
                assert_eq!(params.use_activation, Some(false));
                assert_eq!(params.dimensions, Some(2));

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![EngineCoreOutput {
                            request_id: request.request_id.clone(),
                            pooling_output: Some(Box::new(
                                WireTensor::from_f32(vec![2], vec![0.25, -0.5]).unwrap(),
                            )),
                            finish_reason: Some(EngineCoreFinishReason::Stop),
                            prefill_stats: Some(Box::new(PrefillStats {
                                num_prompt_tokens: 2,
                                num_computed_tokens: 1,
                                num_cached_tokens: 1,
                                num_local_cached_tokens: 1,
                                ..Default::default()
                            })),
                            ..Default::default()
                        }],
                        finished_requests: Some(BTreeSet::from([request.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let llm = connect_llm(handshake_address, &model_name, &ipc).await;
    let mut request = sample_request();
    request.arrival_time = None;
    let output = llm.encode(request).await.unwrap();

    assert_eq!(output.request_id, "embed-1");
    assert_eq!(output.prompt_token_ids, vec![11, 22]);
    assert_eq!(output.output.shape, vec![2]);
    assert_eq!(output.output.data, vec![0.25, -0.5]);
    assert_eq!(output.cached_token_count, 1);

    let rendered = METRICS.render().unwrap();
    assert!(rendered.contains(&format!(
        "vllm:request_success_total{{model_name=\"{model_name}\",engine=\"0\",finished_reason=\"stop\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:prompt_tokens_total{{model_name=\"{model_name}\",engine=\"0\"}} 2"
    )));
    assert!(rendered.contains(&format!(
        "vllm:prompt_tokens_cached_total{{model_name=\"{model_name}\",engine=\"0\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:time_to_first_token_seconds_count{{model_name=\"{model_name}\",engine=\"0\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:request_generation_tokens_count{{model_name=\"{model_name}\",engine=\"0\"}} 1"
    )));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn encode_reports_terminal_output_without_pooling_tensor() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0),
        |dealer, push| {
            Box::pin(async move {
                let request = recv_engine_request(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![EngineCoreOutput {
                            request_id: request.request_id.clone(),
                            finish_reason: Some(EngineCoreFinishReason::Stop),
                            ..Default::default()
                        }],
                        finished_requests: Some(BTreeSet::from([request.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let llm = connect_llm(handshake_address, "test-model", &ipc).await;
    let error = llm.encode(sample_request()).await.unwrap_err();
    assert!(matches!(
        error,
        Error::InvalidPoolingOutput { request_id, message }
            if request_id == "embed-1"
                && message == "request finished without a pooling output"
    ));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelling_encode_future_aborts_engine_request() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0),
        |dealer, push| {
            Box::pin(async move {
                let request = recv_engine_request(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![EngineCoreOutput {
                            request_id: request.request_id.clone(),
                            pooling_output: Some(Box::new(
                                WireTensor::from_f32(vec![1], vec![0.5]).unwrap(),
                            )),
                            ..Default::default()
                        }],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                let abort = timeout(Duration::from_secs(1), dealer.recv()).await.unwrap().unwrap();
                let frames = abort.into_vec();
                assert_eq!(frames[0].as_ref(), &[0x01]);
                let aborted_ids: Vec<String> = rmp_serde::from_slice(&frames[1]).unwrap();
                assert_eq!(aborted_ids, vec![request.request_id]);
            })
        },
    );

    let model_name = unique_model_name("encode-cancelled");
    let llm = Arc::new(connect_llm(handshake_address, &model_name, &ipc).await);
    let encode_task = tokio::spawn({
        let llm = Arc::clone(&llm);
        async move { llm.encode(sample_request()).await }
    });
    // The engine can receive the request before `encode` resumes from sending
    // it, so wait until `encode` has consumed an unfinished output.
    let first_output = format!(
        r#"vllm:time_to_first_token_seconds_count{{model_name="{model_name}",engine="0"}} 1"#
    );
    timeout(Duration::from_secs(10), async {
        while !METRICS.render().unwrap().contains(&first_output) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap();
    encode_task.abort();
    assert!(encode_task.await.unwrap_err().is_cancelled());
    // Like a dropped generate stream, the request counts as aborted.
    expect_test::expect![[r#"
        vllm:e2e_request_latency_seconds_count{model_name="<model>",engine="0"} 1
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="abort"} 1
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="error"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="length"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="repetition"} 0
        vllm:request_success_total{model_name="<model>",engine="0",finished_reason="stop"} 0"#]]
    .assert_eq(&finished_request_series(&model_name));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    Arc::into_inner(llm)
        .expect("encode task released its Llm handle")
        .shutdown()
        .await
        .unwrap();
}
