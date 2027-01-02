// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::assert_matches;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::sync::{Arc, Once};
use std::time::Duration;

use futures::StreamExt as _;
use opentelemetry::trace::{SpanKind, TracerProvider as _};
use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider};
use tokio::sync::oneshot;
use tokio::time::timeout;
use tracing_subscriber::EnvFilter;
use uuid::Uuid;
use vllm_engine_core_client::mock_engine::default_ready_response;
use vllm_engine_core_client::protocol::dtype::TensorDtype;
use vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse;
use vllm_engine_core_client::protocol::logprobs::{
    Logprobs, MaybeWireLogprobs, PositionLogprobs, TokenLogprob,
};
use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_engine_core_client::protocol::multimodal::{MmFeatureSpec, MmModality, PlaceholderRange};
use vllm_engine_core_client::protocol::output::{
    EngineCoreEvent, EngineCoreEventType, EngineCoreFinishReason, EngineCoreOutput,
    EngineCoreOutputs, RequestBatchOutputs, SpecDecodeOutputStats, SpecDecodeStep,
};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
use vllm_engine_core_client::protocol::sampling_mask::{MaybeWireSamplingMask, SamplingMask};
use vllm_engine_core_client::protocol::stats::{PrefillStats, SchedulerStats};
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_engine_core_client::test_utils::{
    IpcNamespace, spawn_mock_engine_task, spawn_mock_engine_task_with_ready,
};
use vllm_engine_core_client::{AbortCause, EngineCoreClient, EngineCoreClientConfig, EngineId};
use vllm_llm::{
    AdmissionLimits, EngineCoreLlm, Error, FinishReason, GenerateOutputStreamExt as _,
    GeneratePromptInfo, GenerateRequest, MmInputs, WeightVersionSpan, WeightVersions,
};
use vllm_metrics::METRICS;
use zeromq::prelude::{SocketRecv, SocketSend};
use zeromq::{DealerSocket, PushSocket, ZmqMessage};

static TRACING: Once = Once::new();

fn request_output(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
) -> EngineCoreOutput {
    request_output_with_events(request_id, new_token_ids, finish_reason, None)
}

fn request_output_with_events(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
    events: Option<Vec<EngineCoreEvent>>,
) -> EngineCoreOutput {
    EngineCoreOutput {
        request_id: request_id.to_string(),
        new_token_ids,
        finish_reason,
        events,
        ..Default::default()
    }
}

fn request_output_with_logprobs(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
    new_logprobs: Option<Logprobs>,
    prompt_logprobs: Option<Logprobs>,
) -> EngineCoreOutput {
    EngineCoreOutput {
        request_id: request_id.to_string(),
        new_token_ids,
        new_logprobs: new_logprobs.map(MaybeWireLogprobs::Direct),
        new_prompt_logprobs_tensors: prompt_logprobs.map(MaybeWireLogprobs::Direct),
        finish_reason,
        ..Default::default()
    }
}

fn request_output_with_logprobs_and_kv(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
    new_logprobs: Option<Logprobs>,
    prompt_logprobs: Option<Logprobs>,
    kv_transfer_params: Option<serde_json::Value>,
    ec_transfer_params: Option<serde_json::Value>,
) -> EngineCoreOutput {
    EngineCoreOutput {
        request_id: request_id.to_string(),
        new_token_ids,
        new_logprobs: new_logprobs.map(MaybeWireLogprobs::Direct),
        new_prompt_logprobs_tensors: prompt_logprobs.map(MaybeWireLogprobs::Direct),
        finish_reason,
        kv_transfer_params: kv_transfer_params.map(Box::new),
        ec_transfer_params: ec_transfer_params.map(Box::new),
        ..Default::default()
    }
}

fn logprobs_for_position(
    sampled_token_id: u32,
    sampled_logprob: f32,
    sampled_rank: u32,
    top_token_id: u32,
    top_logprob: f32,
) -> Logprobs {
    Logprobs {
        positions: vec![PositionLogprobs {
            entries: vec![
                TokenLogprob {
                    token_id: sampled_token_id,
                    logprob: sampled_logprob,
                    rank: sampled_rank,
                },
                TokenLogprob {
                    token_id: top_token_id,
                    logprob: top_logprob,
                    rank: 1,
                },
            ],
        }],
    }
}

fn prompt_logprobs() -> Logprobs {
    Logprobs {
        positions: vec![
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: 11,
                        logprob: -0.1,
                        rank: 2,
                    },
                    TokenLogprob {
                        token_id: 7,
                        logprob: -0.05,
                        rank: 1,
                    },
                ],
            },
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: 22,
                        logprob: -0.2,
                        rank: 3,
                    },
                    TokenLogprob {
                        token_id: 8,
                        logprob: -0.1,
                        rank: 1,
                    },
                ],
            },
        ],
    }
}

fn sample_generate_request(request_id: &str, max_tokens: u32) -> GenerateRequest {
    GenerateRequest {
        request_id: request_id.to_string(),
        prompt_token_ids: vec![11, 22],
        sampling_params: EngineCoreSamplingParams {
            max_tokens,
            ..EngineCoreSamplingParams::for_test()
        },
        mm_inputs: None,
        arrival_time: Some(42.5),
        cache_salt: None,
        trace_headers: None,
        priority: 0,
        data_parallel_rank: None,
        session_id: None,
        kv_hints: None,
        reasoning_parser_kwargs: None,
        reasoning_ended: None,
        lora_request: None,
        stop_strings: None,
    }
}

async fn send_outputs(push: &mut PushSocket, outputs: EngineCoreOutputs) {
    push.send(ZmqMessage::from(rmp_serde::to_vec_named(&outputs).unwrap()))
        .await
        .unwrap();
}

async fn recv_engine_message(dealer: &mut DealerSocket) -> Vec<bytes::Bytes> {
    dealer.recv().await.unwrap().into_vec()
}

async fn connect_async_llm_with_ipc(
    handshake_address: String,
    client_index: u32,
    model_name: &str,
    ipc: &IpcNamespace,
) -> EngineCoreLlm {
    let client = EngineCoreClient::connect(
        EngineCoreClientConfig::new_single(handshake_address)
            .with_model_name(model_name)
            .with_client_index(client_index)
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
    )
    .await
    .unwrap();
    EngineCoreLlm::new(client)
}

fn request_metrics_model_name(prefix: &str) -> String {
    format!("{prefix}-{}", Uuid::new_v4().simple())
}

fn init_tracing() {
    TRACING.call_once(|| {
        let filter = EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new("vllm_engine_core_client=debug"));
        let _ = tracing_subscriber::fmt().with_test_writer().with_env_filter(filter).try_init();
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_streams_outputs() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-delta".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.external_req_id.as_deref(), Some("req-delta"));
                assert!(request.request_id.starts_with("req-delta-"));
                assert_ne!(request.request_id, "req-delta");
                assert_eq!(request.client_index, 7);
                assert_eq!(request.prompt_token_ids, Some(vec![11, 22].into()));

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            EngineCoreOutput {
                                remaining_prefill_tokens: Some(1),
                                ..request_output(&request.request_id, vec![], None)
                            },
                            request_output_with_logprobs(
                                &request.request_id,
                                vec![1, 2],
                                None,
                                Some(logprobs_for_position(1, -0.3, 4, 9, -0.1)),
                                Some(prompt_logprobs()),
                            ),
                            request_output_with_logprobs(
                                &request.request_id,
                                vec![3],
                                Some(EngineCoreFinishReason::Length),
                                Some(logprobs_for_position(3, -0.4, 5, 10, -0.2)),
                                None,
                            ),
                        ],
                        finished_requests: Some(BTreeSet::from([request.request_id.clone()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 7, "test-model", &ipc).await;
    let mut stream = llm.generate(sample_generate_request("req-delta", 3)).await.unwrap();
    let internal_id = stream.request_id().to_string();

    let progress = stream.next().await.unwrap().unwrap();
    assert!(progress.remaining_prefill_tokens.is_some());
    assert!(progress.prompt_info.is_none());
    assert!(progress.token_ids.is_empty());

    let first = stream.next().await.unwrap().unwrap();
    assert_eq!(first.request_id, internal_id);
    assert_eq!(
        first.prompt_info,
        Some(Box::new(GeneratePromptInfo {
            prompt_token_ids: vec![11, 22].into(),
            prompt_logprobs: Some(prompt_logprobs()),
            prompt_token_id_logprobs: None,
        }))
    );
    assert_eq!(first.token_ids, vec![1, 2]);
    assert_eq!(
        first.logprobs,
        Some(logprobs_for_position(1, -0.3, 4, 9, -0.1))
    );
    assert_eq!(first.finish_reason, None);

    let second = stream.next().await.unwrap().unwrap();
    assert_eq!(second.prompt_info, None);
    assert_eq!(second.token_ids, vec![3]);
    assert_eq!(
        second.logprobs,
        Some(logprobs_for_position(3, -0.4, 5, 10, -0.2))
    );
    assert_eq!(second.finish_reason, Some(FinishReason::Length));
    assert!(stream.next().await.is_none());

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_merges_outputs_by_stream_interval() {
    init_tracing();
    // Each combination resolves to an effective interval of three tokens.
    for (server, request) in [(2, Some(3)), (3, Some(1)), (3, None)] {
        check_merged_stream_outputs(server, request).await;
    }
}

async fn check_merged_stream_outputs(server_interval: u32, request_interval: Option<u32>) {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-stream-interval".to_vec();

    // One logprobs position per token, so merged outputs can be checked
    // against the logprobs of their concatenated tokens.
    fn token_logprobs(token_ids: &[u32]) -> Logprobs {
        Logprobs {
            positions: token_ids
                .iter()
                .map(|&token_id| PositionLogprobs {
                    entries: vec![TokenLogprob {
                        token_id,
                        logprob: -0.5,
                        rank: 1,
                    }],
                })
                .collect(),
        }
    }

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();

                // One engine step per batch.
                // The label changes within the merged output [2, 3, 4, 5].
                let steps: [(&[u32], &str, Option<EngineCoreFinishReason>); 6] = [
                    (&[1], "v7", None),
                    (&[2], "v7", None),
                    (&[3], "v8", None),
                    (&[4, 5], "v8", None),
                    (&[6], "v7", None),
                    (&[7], "v7", Some(EngineCoreFinishReason::Length)),
                ];
                for (step, (token_ids, weight_version, finish_reason)) in
                    steps.into_iter().enumerate()
                {
                    let mut output = request_output_with_logprobs(
                        &request.request_id,
                        token_ids.to_vec(),
                        finish_reason,
                        Some(token_logprobs(token_ids)),
                        None,
                    );
                    output.spec_decode_stats = Some(Box::new(SpecDecodeOutputStats {
                        num_spec_tokens: 3,
                        detailed: true,
                        steps: vec![SpecDecodeStep {
                            drafted: 3,
                            accepted: step as u32 % 3,
                            verified: 2,
                        }],
                    }));
                    // One [layer, top_k] = [1, 2] routing row per token.
                    let rows: Vec<u8> = token_ids.iter().flat_map(|&id| [id as u8, 0]).collect();
                    output.routed_experts = Some(Box::new(WireNdArray::from_raw(
                        TensorDtype::U8,
                        vec![token_ids.len(), 1, 2],
                        rows,
                    )));
                    send_outputs(
                        push,
                        RequestBatchOutputs {
                            outputs: vec![output],
                            weight_version: Some(weight_version.into()),
                            timestamp: step as f64 + 1.0,
                            ..Default::default()
                        }
                        .into(),
                    )
                    .await;
                }
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 7, "test-model", &ipc)
        .await
        .with_stream_interval(NonZeroU32::new(server_interval).unwrap());
    let mut request = sample_generate_request("req-stream-interval", 7);
    request.sampling_params.stream_interval = request_interval.map(|n| NonZeroU32::new(n).unwrap());
    let outputs: Vec<_> = llm
        .generate(request)
        .await
        .unwrap()
        .map(|output| output.unwrap())
        .collect()
        .await;

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();

    // The first output is yielded immediately, later ones once they carry at
    // least 3 tokens, and the terminal one flushes the rest.
    let shapes: Vec<_> = outputs
        .iter()
        .map(|output| {
            (
                output.prompt_info.is_some(),
                output.token_ids.clone(),
                output.finish_reason.clone(),
            )
        })
        .collect();
    assert_eq!(
        shapes,
        [
            (true, vec![1], None),
            (false, vec![2, 3, 4, 5], None),
            (false, vec![6, 7], Some(FinishReason::Length)),
        ]
    );
    for output in &outputs {
        assert_eq!(output.logprobs, Some(token_logprobs(&output.token_ids)));
    }
    let span = |version: &str, start, end| WeightVersionSpan {
        version: version.into(),
        start,
        end,
    };
    let collect_steps = |end: usize, trim: usize| {
        let mut totals = None;
        for (i, output) in outputs[..=end].iter().enumerate() {
            let mut chunks = output.spec_decode_chunks.clone();
            if i == end {
                chunks.drop_trailing(trim);
            }
            chunks.fold_into(&output.request_id, &mut totals).unwrap();
        }
        totals.unwrap()
    };
    let all = collect_steps(2, 0);
    assert_eq!(all.histogram, [2, 2, 2, 0]);
    assert_eq!(all.per_step_accepted, [0, 1, 2, 0, 1, 2]);
    // Stop on token 2 of [2, 3, 4, 5], excluding later verify steps.
    let stopped = collect_steps(1, 3);
    assert_eq!(stopped.histogram, [1, 1, 0, 0]);
    assert_eq!(stopped.per_step_accepted, [0, 1]);
    assert_eq!(
        (stopped.num_draft_tokens, stopped.num_verified_tokens),
        (6, 4)
    );
    // Token 4 shares its step with token 5. Keep the whole step.
    assert_eq!(collect_steps(1, 1).per_step_accepted, [0, 1, 2, 0]);
    // Each output carries the labels of its own tokens, merged like the tokens.
    let labels = |runs: &[(&str, usize)]| {
        let mut labels = WeightVersions::default();
        for &(version, num_tokens) in runs {
            labels.append(WeightVersions::new(Some(version.into()), num_tokens));
        }
        labels
    };
    let weight_versions: Vec<_> =
        outputs.iter().map(|output| output.weight_versions.clone()).collect();
    assert_eq!(
        weight_versions,
        [
            labels(&[("v7", 1)]),
            labels(&[("v7", 1), ("v8", 3)]),
            labels(&[("v7", 2)]),
        ]
    );
    let mut all = WeightVersions::default();
    for labels in weight_versions {
        all.append(labels);
    }
    assert_eq!(
        all.spans(),
        Some(vec![span("v7", 0, 2), span("v8", 2, 5), span("v7", 5, 7)])
    );
    // Each output carries the rows of its own tokens, merged like the tokens.
    let routed_rows = |token_ids: &[u32]| {
        WireNdArray::from_raw(
            TensorDtype::U8,
            vec![token_ids.len(), 1, 2],
            token_ids.iter().flat_map(|&id| [id as u8, 0]).collect(),
        )
    };
    let routed_experts: Vec<_> = outputs
        .iter()
        .map(|output| output.routed_experts.clone().concat().unwrap())
        .collect();
    assert_eq!(
        routed_experts,
        [
            Some(routed_rows(&[1])),
            Some(routed_rows(&[2, 3, 4, 5])),
            Some(routed_rows(&[6, 7])),
        ]
    );
    let last_token_timestamps: Vec<_> =
        outputs.iter().map(|output| output.timestamps.last_token_ts).collect();
    assert_eq!(last_token_timestamps, [1.0, 4.0, 6.0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn collect_output_aggregates_raw_tokens_logprobs_and_terminal_metadata() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-collect-output".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.external_req_id.as_deref(), Some("req-collect"));
                assert!(request.request_id.starts_with("req-collect-"));

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            EngineCoreOutput {
                                prefill_stats: Some(Box::new(PrefillStats {
                                    num_prompt_tokens: 2,
                                    num_cached_tokens: 1,
                                    num_local_cached_tokens: 1,
                                    num_cache_creation_tokens: 1,
                                    ..Default::default()
                                })),
                                new_sampling_mask: Some(MaybeWireSamplingMask::Direct(
                                    SamplingMask {
                                        rows: vec![vec![1, 33, 99]],
                                    },
                                )),
                                ..request_output_with_logprobs(
                                    &request.request_id,
                                    vec![33],
                                    None,
                                    Some(logprobs_for_position(33, -0.1, 1, 99, -0.2)),
                                    Some(prompt_logprobs()),
                                )
                            },
                            EngineCoreOutput {
                                new_sampling_mask: Some(MaybeWireSamplingMask::Direct(
                                    SamplingMask {
                                        rows: vec![vec![2, 44, 88]],
                                    },
                                )),
                                ..request_output_with_logprobs_and_kv(
                                    &request.request_id,
                                    vec![44],
                                    Some(EngineCoreFinishReason::Stop),
                                    Some(logprobs_for_position(44, -0.3, 1, 88, -0.4)),
                                    None,
                                    Some(serde_json::json!({"connector": "x"})),
                                    None,
                                )
                            },
                        ],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 7, "test-model", &ipc).await;
    let stream = llm.generate(sample_generate_request("req-collect", 4)).await.unwrap();
    let internal_id = stream.request_id().to_string();
    let collected = stream.collect_output().await.unwrap();

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();

    assert_eq!(collected.request_id, internal_id);
    assert_eq!(collected.prompt_token_ids, vec![11, 22]);
    assert_eq!(collected.token_ids, vec![33, 44]);
    assert_eq!(collected.finish_reason, FinishReason::stop_eos());
    assert_eq!(collected.usage.prompt_cache_usage.cached_token_count, 1);
    assert_eq!(
        collected.usage.prompt_cache_usage.cache_creation_token_count,
        1
    );
    assert_eq!(collected.prompt_logprobs, Some(prompt_logprobs()));
    assert_eq!(
        collected.logprobs.as_ref().map(|lp| lp.positions.len()),
        Some(2)
    );
    assert_eq!(
        collected.kv_transfer_params,
        Some(serde_json::json!({"connector": "x"}))
    );
    assert_eq!(
        collected.sampling_mask,
        Some(SamplingMask {
            rows: vec![vec![1, 33, 99], vec![2, 44, 88]],
        })
    );
}

#[tokio::test]
async fn collect_output_rejects_partial_sampling_mask() {
    let output = vllm_llm::GenerateOutput {
        request_id: "req-partial-mask".to_string(),
        prompt_info: Some(Box::new(GeneratePromptInfo {
            prompt_token_ids: Arc::from([11_u32, 22]),
            prompt_logprobs: None,
            prompt_token_id_logprobs: None,
        })),
        token_ids: vec![33, 44],
        logprobs: None,
        finish_reason: Some(FinishReason::Length),
        prompt_cache_usage: Default::default(),
        kv_transfer_params: None,
        ec_transfer_params: None,
        sampling_mask: Some(SamplingMask {
            rows: vec![vec![1, 33, 99]],
        }),
        spec_decode_chunks: Default::default(),
        weight_versions: WeightVersions::new(None, 2),
        routed_experts: Default::default(),
        aux_objects: None,
        remaining_prefill_tokens: None,
        timestamps: Default::default(),
    };

    let error = futures::stream::iter([Ok(output)]).collect_output().await.unwrap_err();
    assert_matches!(
        error,
        Error::SamplingMaskTokenCountMismatch {
            token_count: 2,
            row_count: 1,
            ..
        }
    );
}

/// Prefiller reuse controls response usage while decoder metrics retain KV work.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn remote_prefill_cache_usage_preserves_decoder_metrics() {
    let remote = |cached| {
        serde_json::json!({
            "do_remote_prefill": true,
            "remote_prefill_cached_tokens": cached,
        })
    };
    let cases = [
        ("positive", remote(serde_json::json!(5)), Some(5)),
        ("zero", remote(serde_json::json!(0)), Some(0)),
        (
            "missing_count",
            serde_json::json!({"do_remote_prefill": true}),
            None,
        ),
    ];
    let mut results = Vec::new();
    let mut expected = Vec::new();
    for (name, metadata, remote_count) in cases {
        let ipc = IpcNamespace::new().unwrap();
        let handshake_address = ipc.handshake_endpoint();
        let mut request = sample_generate_request(name, 2);
        request.prompt_token_ids = (1..=8).collect();
        request.sampling_params.extra_args =
            Some([("kv_transfer_params".to_string(), metadata)].into());
        let expected_args = request.sampling_params.extra_args.clone();
        let (shutdown_tx, engine_task) = spawn_mock_engine_task(
            handshake_address.clone(),
            b"engine-cache-usage".to_vec(),
            move |dealer, push| {
                Box::pin(async move {
                    let add = recv_engine_message(dealer).await;
                    let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                    assert_eq!(request.sampling_params.unwrap().extra_args, expected_args);
                    send_outputs(
                        push,
                        RequestBatchOutputs {
                            outputs: vec![
                                EngineCoreOutput {
                                    prefill_stats: Some(Box::new(PrefillStats {
                                        num_prompt_tokens: 8,
                                        num_cached_tokens: 7,
                                        num_local_cached_tokens: 0,
                                        num_external_cached_tokens: 7,
                                        num_computed_tokens: 1,
                                        ..Default::default()
                                    })),
                                    ..request_output(&request.request_id, vec![33], None)
                                },
                                request_output(
                                    &request.request_id,
                                    vec![44],
                                    Some(EngineCoreFinishReason::Length),
                                ),
                            ],
                            ..Default::default()
                        }
                        .into(),
                    )
                    .await;
                })
            },
        );
        let model_name = request_metrics_model_name(name);
        let llm = connect_async_llm_with_ipc(handshake_address, 0, &model_name, &ipc).await;
        let mut streamed_counts = Vec::new();
        let collected = llm
            .generate(request)
            .await
            .unwrap()
            .inspect(|output| {
                streamed_counts.push(output.as_ref().unwrap().prompt_cache_usage.cached_token_count)
            })
            .collect_output()
            .await
            .unwrap();
        results.push((
            name,
            streamed_counts,
            collected.usage.prompt_cache_usage.cached_token_count,
        ));
        expected.push((
            name,
            vec![remote_count.unwrap_or(7), remote_count.unwrap_or(0)],
            remote_count.unwrap_or(7),
        ));

        // Decoder metrics keep counting the transferred KV as cached.
        let rendered = METRICS.render().unwrap();
        assert!(rendered.contains(&format!(
            "vllm:prompt_tokens_cached_total{{model_name=\"{model_name}\",engine=\"0\"}} 7"
        )));
        assert!(rendered.contains(&format!(
            "vllm:prompt_tokens_by_source_total{{model_name=\"{model_name}\",engine=\"0\",source=\"external_kv_transfer\"}} 7"
        )));
        assert!(rendered.contains(&format!(
            "vllm:request_prefill_kv_computed_tokens_sum{{model_name=\"{model_name}\",engine=\"0\"}} 1.0"
        )));
        let _ = shutdown_tx.send(());
        engine_task.await.unwrap();
        llm.shutdown().await.unwrap();
    }
    assert_eq!(results, expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_propagates_unexpected_close_errors() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-close".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: Vec::new(),
                        finished_requests: Some(BTreeSet::from([request.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, "test-model", &ipc).await;
    let mut stream = llm.generate(sample_generate_request("req-close", 1)).await.unwrap();
    let internal_id = stream.request_id().to_string();

    let error = stream.next().await.unwrap().unwrap_err();
    assert_matches!(
        error,
        Error::EngineCoreClient(vllm_engine_core_client::Error::RequestStreamClosed {
            request_id
        }) if request_id == internal_id
    );
    assert!(stream.next().await.is_none());

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

/// When the engine reports a limit on the encoder cache tokens a request's
/// multimodal items may need together, a request exceeding it fails before
/// submission, counting a repeated item once; other requests reach the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mm_items_exceeding_encoder_cache_rejected_before_submission() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        b"engine-no-chunked-prefill".to_vec(),
        EngineCoreReadyResponse {
            max_mm_embeds_per_request: Some(1000),
            ..default_ready_response()
        },
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.external_req_id.as_deref(), Some("req-repeated"));
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            &request.request_id,
                            vec![1],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from([request.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, "test-model", &ipc).await;

    let mm_request = |request_id: &str, identifiers: [&str; 2]| {
        let mut request = sample_generate_request(request_id, 1);
        request.prompt_token_ids = vec![11; 1300];
        request.mm_inputs = Some(MmInputs::Features(
            identifiers
                .iter()
                .zip([0, 650])
                .map(|(identifier, offset)| MmFeatureSpec {
                    data: None,
                    modality: MmModality::Image,
                    identifier: identifier.to_string(),
                    mm_position: PlaceholderRange {
                        offset,
                        length: 600,
                        is_embed: None,
                    },
                    mm_hash: None,
                    is_metadata_only: false,
                })
                .collect(),
        ));
        request
    };

    let error = llm
        .generate(mm_request("req-distinct", ["a", "b"]))
        .await
        .map(|_| ())
        .unwrap_err();
    assert_matches!(
        error,
        Error::MmEmbedsExceedEncoderCache {
            num_embeds: 1200,
            max_embeds: 1000
        },
        "{error:?}"
    );

    let output = llm
        .generate(mm_request("req-repeated", ["a", "a"]))
        .await
        .unwrap()
        .next()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(output.finish_reason, Some(FinishReason::Length));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

/// When the engine reports that it does not compute prompt logprobs (under
/// `--kv-sharing-fast-prefill`), requests asking for them fail before
/// submission, including `prompt_logprobs=0`; other requests still reach the
/// engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_logprobs_rejected_when_engine_lacks_them() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        b"engine-fast-prefill".to_vec(),
        EngineCoreReadyResponse {
            supports_prompt_logprobs: false,
            ..default_ready_response()
        },
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.external_req_id.as_deref(), Some("req-plain"));
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            &request.request_id,
                            vec![1],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from([request.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, "test-model", &ipc).await;

    let mut prompt_logprobs = sample_generate_request("req-prompt-logprobs", 1);
    prompt_logprobs.sampling_params.prompt_logprobs = Some(0);
    let mut prompt_logprob_token_ids = sample_generate_request("req-prompt-token-ids", 1);
    prompt_logprob_token_ids.sampling_params.prompt_logprob_token_ids =
        Some(WireNdArray::from_i32(vec![1, 1], vec![7]).unwrap());
    for (request, expected) in [
        (prompt_logprobs, "prompt_logprobs"),
        (prompt_logprob_token_ids, "prompt_logprob_token_ids"),
    ] {
        let error = llm.generate(request).await.map(|_| ()).unwrap_err();
        assert_matches!(
            error,
            Error::PromptLogprobsUnsupported { parameter } if parameter == expected,
            "{error:?}"
        );
    }

    let output = llm
        .generate(sample_generate_request("req-plain", 1))
        .await
        .unwrap()
        .next()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(output.finish_reason, Some(FinishReason::Length));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_a_live_generate_stream_triggers_abort() {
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
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.external_req_id.as_deref(), Some("req-drop"));
                assert!(request.request_id.starts_with("req-drop-"));

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(&request.request_id, vec![99], None)],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                let abort =
                    timeout(Duration::from_secs(1), recv_engine_message(dealer)).await.unwrap();
                assert_eq!(abort[0].as_ref(), &[0x01]);
                let aborted_ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                assert_eq!(aborted_ids, vec![request.request_id]);
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, "test-model", &ipc).await;
    let mut stream = llm.generate(sample_generate_request("req-drop", 4)).await.unwrap();

    let output = stream.next().await.unwrap().unwrap();
    assert_eq!(output.token_ids, vec![99]);
    drop(stream);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn duplicate_external_request_ids_are_randomized_before_reaching_engine_core_client() {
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
                assert_eq!(request_1.external_req_id.as_deref(), Some("req-dup"));
                assert!(request_1.request_id.starts_with("req-dup-"));

                let add_2 = recv_engine_message(dealer).await;
                assert_eq!(add_2[0].as_ref(), &[0x00]);
                let request_2: EngineCoreRequest = rmp_serde::from_slice(&add_2[1]).unwrap();
                assert_eq!(request_2.external_req_id.as_deref(), Some("req-dup"));
                assert!(request_2.request_id.starts_with("req-dup-"));
                assert_ne!(request_1.request_id, request_2.request_id);

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            &request_1.request_id,
                            vec![],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from([request_1.request_id.clone()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            &request_2.request_id,
                            vec![],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from([request_2.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, "test-model", &ipc).await;
    let stream_1 = llm.generate(sample_generate_request("req-dup", 1)).await.unwrap();
    let stream_2 = llm.generate(sample_generate_request("req-dup", 1)).await.unwrap();
    let internal_id_1 = stream_1.request_id().to_string();
    let internal_id_2 = stream_2.request_id().to_string();
    let collected_1 = stream_1.collect_output().await.unwrap();
    let collected_2 = stream_2.collect_output().await.unwrap();
    assert_eq!(collected_1.request_id, internal_id_1);
    assert_eq!(collected_2.request_id, internal_id_2);
    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_resolves_external_request_id_to_internal_before_reaching_engine() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-abort".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.external_req_id.as_deref(), Some("req-abort"));
                assert!(request.request_id.starts_with("req-abort-"));
                assert_ne!(request.request_id, "req-abort");

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(&request.request_id, vec![7], None)],
                        weight_version: Some("v7".into()),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                // The abort frame must carry the internal engine id, not the
                // external "req-abort" id the caller aborted by.
                let abort =
                    timeout(Duration::from_secs(1), recv_engine_message(dealer)).await.unwrap();
                assert_eq!(abort[0].as_ref(), &[0x01]);
                let aborted_ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                assert_eq!(aborted_ids, vec![request.request_id]);
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, "test-model", &ipc).await;
    let mut stream = llm.generate(sample_generate_request("req-abort", 4)).await.unwrap();
    let internal_id = stream.request_id().to_string();
    assert_ne!(internal_id, "req-abort");

    let first = stream.next().await.unwrap().unwrap();
    assert_eq!(first.token_ids, vec![7]);
    assert_eq!(
        first.weight_versions,
        WeightVersions::new(Some("v7".into()), 1)
    );

    // Abort by the external id; engine-core only knows the internal id.
    llm.abort(&["req-abort".to_string()]).await.unwrap();

    // The consumer stream is finalized locally with a clean abort terminal
    // rather than hanging or surfacing as RequestStreamClosed. The engine sends
    // no final output for a client abort, so this output is synthesized.
    let terminal = stream.next().await.unwrap().unwrap();
    assert_eq!(terminal.finish_reason, Some(FinishReason::Abort));
    assert!(terminal.token_ids.is_empty());
    // The synthesized abort output carries no tokens, so no labels either.
    assert_eq!(terminal.weight_versions, WeightVersions::default());
    assert!(stream.next().await.is_none());

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    drop(stream);
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_by_external_id_aborts_all_internal_requests() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-abort-many".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add_1 = recv_engine_message(dealer).await;
                assert_eq!(add_1[0].as_ref(), &[0x00]);
                let request_1: EngineCoreRequest = rmp_serde::from_slice(&add_1[1]).unwrap();

                let add_2 = recv_engine_message(dealer).await;
                assert_eq!(add_2[0].as_ref(), &[0x00]);
                let request_2: EngineCoreRequest = rmp_serde::from_slice(&add_2[1]).unwrap();

                assert_eq!(request_1.external_req_id.as_deref(), Some("req-dup-abort"));
                assert_eq!(request_2.external_req_id.as_deref(), Some("req-dup-abort"));
                assert_ne!(request_1.request_id, request_2.request_id);

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output(&request_1.request_id, vec![7], None),
                            request_output(&request_2.request_id, vec![8], None),
                        ],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                // A single abort by the shared external id must abort both
                // internal engine ids it expanded into.
                let abort =
                    timeout(Duration::from_secs(1), recv_engine_message(dealer)).await.unwrap();
                assert_eq!(abort[0].as_ref(), &[0x01]);
                let mut aborted_ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                aborted_ids.sort();
                let mut expected = vec![request_1.request_id, request_2.request_id];
                expected.sort();
                assert_eq!(aborted_ids, expected);
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, "test-model", &ipc).await;
    let mut stream_1 = llm.generate(sample_generate_request("req-dup-abort", 4)).await.unwrap();
    let mut stream_2 = llm.generate(sample_generate_request("req-dup-abort", 4)).await.unwrap();
    assert_ne!(stream_1.request_id(), stream_2.request_id());

    assert_eq!(stream_1.next().await.unwrap().unwrap().token_ids, vec![7]);
    assert_eq!(stream_2.next().await.unwrap().unwrap().token_ids, vec![8]);

    llm.abort(&["req-dup-abort".to_string()]).await.unwrap();

    // Both internal requests the external id expanded into are finalized with a
    // clean abort terminal.
    for stream in [&mut stream_1, &mut stream_2] {
        let terminal = stream.next().await.unwrap().unwrap();
        assert_eq!(terminal.finish_reason, Some(FinishReason::Abort));
        assert!(stream.next().await.is_none());
    }

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    drop(stream_1);
    drop(stream_2);
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn connecting_exports_zero_valued_request_metrics_before_any_request() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = EngineId::from_engine_index(3);
    let model_name = request_metrics_model_name("metrics-startup-model");

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |_dealer, _push| Box::pin(async {}),
    );
    let llm = connect_async_llm_with_ipc(handshake_address, 0, &model_name, &ipc).await;

    let rendered = METRICS.render().unwrap();
    let mut series: Vec<_> = rendered
        .lines()
        .filter(|line| line.contains(&model_name))
        .filter(|line| {
            line.starts_with("vllm:request_success_total")
                || line.starts_with("vllm:prompt_tokens_total")
                || line.starts_with("vllm:generation_tokens_total")
                || line.starts_with("vllm:e2e_request_latency_seconds_count")
                || line.starts_with("vllm:admission_rejections_total")
        })
        .map(|line| line.replace(&model_name, "<model>"))
        .collect();
    series.sort();
    expect_test::expect![[r#"
        vllm:admission_rejections_total{model_name="<model>",reason="max_num_queued_reqs"} 0
        vllm:admission_rejections_total{model_name="<model>",reason="max_num_queued_tokens"} 0
        vllm:e2e_request_latency_seconds_count{model_name="<model>",engine="3"} 0
        vllm:generation_tokens_total{model_name="<model>",engine="3"} 0
        vllm:prompt_tokens_total{model_name="<model>",engine="3"} 0
        vllm:request_success_total{model_name="<model>",engine="3",finished_reason="abort"} 0
        vllm:request_success_total{model_name="<model>",engine="3",finished_reason="error"} 0
        vllm:request_success_total{model_name="<model>",engine="3",finished_reason="length"} 0
        vllm:request_success_total{model_name="<model>",engine="3",finished_reason="repetition"} 0
        vllm:request_success_total{model_name="<model>",engine="3",finished_reason="stop"} 0"#]]
    .assert_eq(&series.join("\n"));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_records_request_metrics_in_prometheus_output() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = EngineId::from_engine_index(4);
    let model_name = request_metrics_model_name("metrics-model");

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        engine_index: 4,
                        timestamp: 10.0,
                        outputs: vec![EngineCoreOutput {
                            num_nans_in_logits: 2,
                            prefill_stats: Some(Box::new(PrefillStats {
                                num_prompt_tokens: 2,
                                num_computed_tokens: 2,
                                ..Default::default()
                            })),
                            ..request_output_with_events(
                                &request.request_id,
                                vec![1],
                                None,
                                Some(vec![
                                    EngineCoreEvent {
                                        r#type: EngineCoreEventType::Queued,
                                        timestamp: 8.0,
                                    },
                                    EngineCoreEvent {
                                        r#type: EngineCoreEventType::Scheduled,
                                        timestamp: 9.0,
                                    },
                                ]),
                            )
                        }],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                // The scheduler also preempted a request that was then aborted,
                // whose PREEMPTED event never reaches the frontend. Stats are
                // recorded after a batch's outputs are delivered, so report
                // them before the final output.
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        engine_index: 4,
                        scheduler_stats: Some(Box::new(SchedulerStats {
                            num_preempted_reqs: 2,
                            ..Default::default()
                        })),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        engine_index: 4,
                        timestamp: 11.5,
                        outputs: vec![request_output_with_events(
                            &request.request_id,
                            vec![2, 3],
                            Some(EngineCoreFinishReason::Length),
                            Some(vec![EngineCoreEvent {
                                r#type: EngineCoreEventType::Preempted,
                                timestamp: 10.5,
                            }]),
                        )],
                        finished_requests: Some(BTreeSet::from([request.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, &model_name, &ipc).await;
    let mut request = sample_generate_request("req-metrics", 8);
    request.arrival_time = None;
    let mut stream = llm.generate(request).await.unwrap();

    assert_eq!(stream.next().await.unwrap().unwrap().token_ids, vec![1]);
    let final_output = stream.next().await.unwrap().unwrap();
    assert_eq!(final_output.token_ids, vec![2, 3]);
    assert_eq!(final_output.finish_reason, Some(FinishReason::Length));
    assert!(stream.next().await.is_none());

    let rendered = METRICS.render().unwrap();
    assert!(rendered.contains(&format!(
        "vllm:request_success_total{{model_name=\"{model_name}\",engine=\"4\",finished_reason=\"length\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:prompt_tokens_total{{model_name=\"{model_name}\",engine=\"4\"}} 2"
    )));
    assert!(rendered.contains(&format!(
        "vllm:prompt_tokens_by_source_total{{model_name=\"{model_name}\",engine=\"4\",source=\"local_compute\"}} 2"
    )));
    assert!(rendered.contains(&format!(
        "vllm:prompt_tokens_by_source_total{{model_name=\"{model_name}\",engine=\"4\",source=\"local_cache_hit\"}} 0"
    )));
    assert!(rendered.contains(&format!(
        "vllm:prompt_tokens_by_source_total{{model_name=\"{model_name}\",engine=\"4\",source=\"external_kv_transfer\"}} 0"
    )));
    assert!(rendered.contains(&format!(
        "vllm:prompt_tokens_cached_total{{model_name=\"{model_name}\",engine=\"4\"}} 0"
    )));
    assert!(rendered.contains(&format!(
        "vllm:generation_tokens_total{{model_name=\"{model_name}\",engine=\"4\"}} 3"
    )));
    assert!(rendered.contains(&format!(
        "vllm:corrupted_requests_total{{model_name=\"{model_name}\",engine=\"4\"}} 1"
    )));
    // The counter follows the scheduler; the event feeds only this request's
    // histogram.
    assert!(rendered.contains(&format!(
        "vllm:num_preemptions_total{{model_name=\"{model_name}\",engine=\"4\"}} 2"
    )));
    assert!(rendered.contains(&format!(
        "vllm:request_num_preemptions_sum{{model_name=\"{model_name}\",engine=\"4\"}} 1.0"
    )));
    assert!(rendered.contains(&format!(
        "vllm:request_num_preemptions_count{{model_name=\"{model_name}\",engine=\"4\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:time_to_first_token_seconds_count{{model_name=\"{model_name}\",engine=\"4\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:inter_token_latency_seconds_count{{model_name=\"{model_name}\",engine=\"4\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:e2e_request_latency_seconds_count{{model_name=\"{model_name}\",engine=\"4\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:request_prompt_tokens_count{{model_name=\"{model_name}\",engine=\"4\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:request_generation_tokens_count{{model_name=\"{model_name}\",engine=\"4\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:request_prefill_kv_computed_tokens_count{{model_name=\"{model_name}\",engine=\"4\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:request_queue_time_seconds_sum{{model_name=\"{model_name}\",engine=\"4\"}} 1.0"
    )));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

/// The engine reports `watermarking` on a request's first output only with a
/// `watermark_config`; the frontend counts each request at finish by what the
/// engine applied and whether the request asked for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_records_watermark_status_reported_by_engine() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = EngineId::from_engine_index(5);
    let model_name = request_metrics_model_name("watermark-model");
    // (request id, requested, applied by the engine): a greedy request the
    // sampler cannot watermark, an opt-out the engine enforces, and a plain
    // opt-out.
    let cases = [
        ("req-greedy", true, false),
        ("req-enforced", false, true),
        ("req-opt-out", false, false),
    ];

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        move |dealer, push| {
            Box::pin(async move {
                for (_, requested, applied) in cases {
                    let add = recv_engine_message(dealer).await;
                    let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                    assert_eq!(request.sampling_params.unwrap().watermarking, requested);
                    send_outputs(
                        push,
                        RequestBatchOutputs {
                            engine_index: 5,
                            outputs: vec![EngineCoreOutput {
                                watermarking: Some(applied),
                                ..request_output(&request.request_id, vec![1], None)
                            }],
                            ..Default::default()
                        }
                        .into(),
                    )
                    .await;
                    send_outputs(
                        push,
                        RequestBatchOutputs {
                            engine_index: 5,
                            outputs: vec![request_output(
                                &request.request_id,
                                vec![2],
                                Some(EngineCoreFinishReason::Length),
                            )],
                            finished_requests: Some(BTreeSet::from([request.request_id])),
                            ..Default::default()
                        }
                        .into(),
                    )
                    .await;
                }
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, &model_name, &ipc).await;
    let watermark_series = || {
        let rendered = METRICS.render().unwrap();
        let mut series: Vec<_> = rendered
            .lines()
            .filter(|line| line.starts_with("vllm:watermark_requests_total"))
            .filter(|line| line.contains(&model_name))
            .filter_map(|line| line.split_once("status=")?.1.split_once('}'))
            .map(|(status, count)| format!("{}={}", status.trim_matches('"'), count.trim()))
            .collect();
        series.sort();
        if series.is_empty() {
            "no series".to_string()
        } else {
            series.join(" ")
        }
    };
    // Nothing reveals a watermark config before the engine reports one.
    let mut progression = vec![format!("start: {}", watermark_series())];

    for (request_id, requested, _) in cases {
        let mut request = sample_generate_request(request_id, 8);
        request.sampling_params.watermarking = requested;
        let output = llm.generate(request).await.unwrap().collect_output().await.unwrap();
        assert_eq!(output.finish_reason, FinishReason::Length);
        progression.push(format!("{request_id}: {}", watermark_series()));
    }

    expect_test::expect![[r#"
        start: no series
        req-greedy: not_watermarked=0 skipped=1 watermarked=0
        req-enforced: not_watermarked=0 skipped=1 watermarked=1
        req-opt-out: not_watermarked=1 skipped=1 watermarked=1"#]]
    .assert_eq(&progression.join("\n"));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_without_engine_stats_exports_only_frontend_observed_metrics() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = EngineId::from_engine_index(6);
    let model_name = request_metrics_model_name("metrics-no-log-stats-model");
    let lora_name = request_metrics_model_name("metrics-no-log-stats-lora");
    let (finish_tx, finish_rx) = oneshot::channel::<()>();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        engine_id,
        EngineCoreReadyResponse {
            supports_lora: true,
            max_loras: 1,
            ..default_ready_response()
        },
        move |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();

                // Engines started with `--disable-log-stats` attach neither
                // lifecycle events nor scheduler stats to their outputs.
                for token in [1, 2] {
                    send_outputs(
                        push,
                        RequestBatchOutputs {
                            engine_index: 6,
                            timestamp: 10.0 + f64::from(token),
                            outputs: vec![request_output(&request.request_id, vec![token], None)],
                            ..Default::default()
                        }
                        .into(),
                    )
                    .await;
                }

                finish_rx.await.unwrap();
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        engine_index: 6,
                        timestamp: 13.0,
                        outputs: vec![request_output(
                            &request.request_id,
                            vec![3],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from([request.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let client = EngineCoreClient::connect(
        EngineCoreClientConfig::new_single(handshake_address)
            .with_model_name(&model_name)
            .with_engine_stats_enabled(false)
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
    )
    .await
    .unwrap();
    let llm = EngineCoreLlm::new(client);
    let mut request = sample_generate_request("req-no-log-stats", 8);
    request.arrival_time = None;
    request.lora_request = Some(LoraRequest {
        lora_name: lora_name.clone(),
        lora_int_id: 1,
        lora_path: "/unused".to_string(),
        base_model_name: None,
        load_inplace: false,
        is_3d_lora_weight: false,
        lora_version: None,
    });
    let mut stream = llm.generate(request).await.unwrap();

    assert_eq!(stream.next().await.unwrap().unwrap().token_ids, vec![1]);
    // The dispatcher handles the second batch only after finishing the first
    // one, including its LoRA info update.
    assert_eq!(stream.next().await.unwrap().unwrap().token_ids, vec![2]);
    assert!(!METRICS.render().unwrap().contains(&lora_name));

    finish_tx.send(()).unwrap();
    let final_output = stream.next().await.unwrap().unwrap();
    assert_eq!(final_output.finish_reason, Some(FinishReason::Length));
    assert!(stream.next().await.is_none());

    let rendered = METRICS.render().unwrap();
    for metric in [
        "vllm:time_to_first_token_seconds_count",
        "vllm:e2e_request_latency_seconds_count",
        "vllm:request_decode_time_seconds_count",
    ] {
        assert!(
            rendered.contains(&format!(
                "{metric}{{model_name=\"{model_name}\",engine=\"6\"}} 1"
            )),
            "{metric} should be exported"
        );
    }
    for metric in [
        "vllm:num_requests_running",
        "vllm:kv_cache_usage_perc",
        "vllm:num_preemptions_total",
        "vllm:request_num_preemptions_count",
        "vllm:request_queue_time_seconds_count",
        "vllm:request_prefill_time_seconds_count",
        "vllm:request_inference_time_seconds_count",
    ] {
        assert!(
            !rendered.contains(&format!("{metric}{{model_name=\"{model_name}\"")),
            "{metric} should not be exported"
        );
    }

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_stream_records_abort_terminal_request_metrics() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = EngineId::from_engine_index(5);
    let model_name = request_metrics_model_name("metrics-drop-model");

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.external_req_id.as_deref(), Some("req-metrics-drop"));
                assert!(request.request_id.starts_with("req-metrics-drop-"));

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        engine_index: 5,
                        timestamp: 10.0,
                        outputs: vec![request_output_with_events(
                            &request.request_id,
                            vec![99],
                            None,
                            Some(vec![
                                EngineCoreEvent {
                                    r#type: EngineCoreEventType::Queued,
                                    timestamp: 8.0,
                                },
                                EngineCoreEvent {
                                    r#type: EngineCoreEventType::Scheduled,
                                    timestamp: 9.0,
                                },
                            ]),
                        )],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;

                let abort =
                    timeout(Duration::from_secs(1), recv_engine_message(dealer)).await.unwrap();
                assert_eq!(abort[0].as_ref(), &[0x01]);
                let aborted_ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                assert_eq!(aborted_ids, vec![request.request_id]);
            })
        },
    );

    let llm = connect_async_llm_with_ipc(handshake_address, 0, &model_name, &ipc).await;
    let mut request = sample_generate_request("req-metrics-drop", 8);
    request.arrival_time = None;
    let mut stream = llm.generate(request).await.unwrap();
    assert_eq!(stream.next().await.unwrap().unwrap().token_ids, vec![99]);
    drop(stream);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    let rendered = METRICS.render().unwrap();
    assert!(rendered.contains(&format!(
        "vllm:request_success_total{{model_name=\"{model_name}\",engine=\"5\",finished_reason=\"abort\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:e2e_request_latency_seconds_count{{model_name=\"{model_name}\",engine=\"5\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:request_num_preemptions_sum{{model_name=\"{model_name}\",engine=\"5\"}} 0.0"
    )));
    assert!(rendered.contains(&format!(
        "vllm:request_num_preemptions_count{{model_name=\"{model_name}\",engine=\"5\"}} 1"
    )));

    llm.shutdown().await.unwrap();
}

/// The limits follow the outputs engine-core-client receives, not the reads of
/// each request's stream: only a barrier request's stream is read, and its
/// output comes last in each batch.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_limits_follow_engine_outputs_not_stream_reads() {
    init_tracing();
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let (outputs_tx, mut outputs_rx) = tokio::sync::mpsc::unbounded_channel::<EngineCoreOutputs>();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-admission".to_vec(),
        move |dealer, push| {
            Box::pin(async move {
                loop {
                    tokio::select! {
                        outputs = outputs_rx.recv() => match outputs {
                            Some(outputs) => send_outputs(push, outputs).await,
                            None => break,
                        },
                        // Adds and aborts need no reply.
                        _ = recv_engine_message(dealer) => {}
                    }
                }
            })
        },
    );
    // One output per request, `true` when it finishes the request.
    let batch = |outputs: &[(&str, bool)]| -> EngineCoreOutputs {
        let finished: BTreeSet<String> = (outputs.iter())
            .filter(|(_, finished)| *finished)
            .map(|(request_id, _)| request_id.to_string())
            .collect();
        RequestBatchOutputs {
            outputs: (outputs.iter())
                .map(|(request_id, finished)| {
                    let finish_reason = finished.then_some(EngineCoreFinishReason::Length);
                    request_output(request_id, vec![1], finish_reason)
                })
                .collect(),
            finished_requests: (!finished.is_empty()).then_some(finished),
            ..Default::default()
        }
        .into()
    };

    // Each request has a two-token prompt, so one prompt in prefill fills the
    // backlog.
    let llm = connect_async_llm_with_ipc(handshake_address, 0, "test-model", &ipc)
        .await
        .with_admission_limits(AdmissionLimits {
            max_num_queued_reqs: Some(3),
            max_num_queued_tokens: Some(2),
        });
    let mut barrier = llm.generate(sample_generate_request("req-barrier", 8)).await.unwrap();
    outputs_tx.send(batch(&[(barrier.request_id(), false)])).unwrap();
    barrier.next().await.unwrap().unwrap();
    let first = llm.generate(sample_generate_request("req-a", 2)).await.unwrap();

    // The first prompt holds the backlog until engine-core reports it, even
    // though nothing reads its stream.
    let error = (llm.generate(sample_generate_request("req-b", 2)).await)
        .map(|_| ())
        .unwrap_err();
    assert_matches!(error, Error::PrefillBacklogFull, "{error:?}");
    let progress = batch(&[(first.request_id(), false), (barrier.request_id(), false)]);
    outputs_tx.send(progress).unwrap();
    barrier.next().await.unwrap().unwrap();
    let second = llm.generate(sample_generate_request("req-b", 2)).await.unwrap();

    // Three unfinished requests fill the request limit until one finishes,
    // again with the finished request's stream unread.
    let error = (llm.generate(sample_generate_request("req-c", 2)).await)
        .map(|_| ())
        .unwrap_err();
    assert_matches!(error, Error::QueueFull, "{error:?}");
    let finish = batch(&[
        (first.request_id(), true),
        (second.request_id(), false),
        (barrier.request_id(), false),
    ]);
    outputs_tx.send(finish).unwrap();
    barrier.next().await.unwrap().unwrap();
    let _third = llm.generate(sample_generate_request("req-c", 2)).await.unwrap();

    drop((first, second));
    drop(outputs_tx);
    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

/// A finished request exports one `llm_request` server span under the
/// client's trace context, with Python's attributes; the trace headers stay in
/// the frontend.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generate_exports_llm_request_span_under_client_trace_context() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = EngineId::from_engine_index(0);

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.trace_headers, None);

                let events = vec![
                    EngineCoreEvent {
                        r#type: EngineCoreEventType::Queued,
                        timestamp: 8.0,
                    },
                    EngineCoreEvent {
                        r#type: EngineCoreEventType::Scheduled,
                        timestamp: 9.0,
                    },
                ];
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        timestamp: 10.0,
                        outputs: vec![request_output_with_events(
                            &request.request_id,
                            vec![1],
                            None,
                            Some(events),
                        )],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        timestamp: 11.5,
                        outputs: vec![request_output(
                            &request.request_id,
                            vec![2, 3],
                            Some(EngineCoreFinishReason::Length),
                        )],
                        finished_requests: Some(BTreeSet::from([request.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let exporter = InMemorySpanExporter::default();
    let provider = SdkTracerProvider::builder().with_simple_exporter(exporter.clone()).build();
    let llm = connect_async_llm_with_ipc(handshake_address, 0, "trace-model", &ipc)
        .await
        .with_tracer(Some(provider.tracer("test")));
    let mut request = sample_generate_request("req-trace", 8);
    request.sampling_params.temperature = 0.5;
    request.trace_headers = Some(BTreeMap::from([
        (
            "traceparent".to_string(),
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_string(),
        ),
        ("tracestate".to_string(), "vendor=value".to_string()),
    ]));
    let output = llm.generate(request).await.unwrap().collect_output().await.unwrap();
    assert_eq!(output.finish_reason, FinishReason::Length);

    let spans = exporter.get_finished_spans().unwrap();
    let [span] = spans.as_slice() else {
        panic!("expected one span, got {spans:?}");
    };
    assert_eq!(span.name, "llm_request");
    assert_eq!(span.span_kind, SpanKind::Server);
    assert_eq!(
        span.span_context.trace_id().to_string(),
        "4bf92f3577b34da6a3ce929d0e0e4736"
    );
    assert_eq!(span.parent_span_id.to_string(), "00f067aa0ba902b7");
    assert!(span.parent_span_is_remote);
    assert_eq!(span.span_context.trace_state().header(), "vendor=value");
    assert_eq!(
        span.start_time,
        std::time::UNIX_EPOCH + Duration::from_secs_f64(42.5)
    );
    // Arrival and the wall-clock latencies are frontend-observed; the rest
    // come from engine timestamps.
    let mut attributes: BTreeMap<_, _> = span
        .attributes
        .iter()
        .map(|kv| (kv.key.as_str(), kv.value.to_string()))
        .collect();
    for wall_clock in ["gen_ai.latency.e2e", "gen_ai.latency.time_to_first_token"] {
        let latency: f64 = attributes.remove(wall_clock).unwrap().parse().unwrap();
        assert!(latency > 0.0, "{wall_clock} = {latency}");
    }
    expect_test::expect![[r#"
        {
            "gen_ai.latency.time_in_model_decode": "1.5",
            "gen_ai.latency.time_in_model_inference": "2.5",
            "gen_ai.latency.time_in_model_prefill": "1",
            "gen_ai.latency.time_in_queue": "1",
            "gen_ai.request.id": "req-trace",
            "gen_ai.request.max_tokens": "8",
            "gen_ai.request.n": "1",
            "gen_ai.request.temperature": "0.5",
            "gen_ai.request.top_p": "1",
            "gen_ai.usage.completion_tokens": "3",
            "gen_ai.usage.prompt_tokens": "2",
        }
    "#]]
    .assert_debug_eq(&attributes);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
}

/// A request the frontend ends at a stop-string match is traced like Python's
/// output-processor finish; a client disconnect is not, as Python removes the
/// aborted request untraced.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropped_streams_export_spans_only_for_stop_string_matches() {
    for (cause, expected_spans) in [
        (AbortCause::StopStringMatched, 1),
        (AbortCause::DroppedStream, 0),
    ] {
        let ipc = IpcNamespace::new().unwrap();
        let handshake_address = ipc.handshake_endpoint();
        let (shutdown_tx, engine_task) = spawn_mock_engine_task(
            handshake_address.clone(),
            EngineId::from_engine_index(0),
            |dealer, push| {
                Box::pin(async move {
                    let add = recv_engine_message(dealer).await;
                    let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                    send_outputs(
                        push,
                        RequestBatchOutputs {
                            outputs: vec![request_output(&request.request_id, vec![1], None)],
                            ..Default::default()
                        }
                        .into(),
                    )
                    .await;
                    let abort =
                        timeout(Duration::from_secs(1), recv_engine_message(dealer)).await.unwrap();
                    assert_eq!(abort[0].as_ref(), &[0x01]);
                })
            },
        );

        let exporter = InMemorySpanExporter::default();
        let provider = SdkTracerProvider::builder().with_simple_exporter(exporter.clone()).build();
        let llm = connect_async_llm_with_ipc(handshake_address, 0, "trace-drop-model", &ipc)
            .await
            .with_tracer(Some(provider.tracer("test")));
        let mut stream = llm.generate(sample_generate_request("req-drop", 8)).await.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap().token_ids, vec![1]);
        cause.drop_as(stream);

        let _ = shutdown_tx.send(());
        engine_task.await.unwrap();
        llm.shutdown().await.unwrap();
        let spans = exporter.get_finished_spans().unwrap();
        assert_eq!(spans.len(), expected_spans, "{cause:?}: {spans:?}");
    }
}

/// An engine-reported abort is traced like Python's output processor traces
/// every engine finish, while still recording the abort request metrics.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn engine_reported_abort_records_metrics_and_exports_span() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let model_name = request_metrics_model_name("trace-abort-model");

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.trace_headers, None);
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        timestamp: 10.0,
                        outputs: vec![request_output(
                            &request.request_id,
                            vec![1],
                            Some(EngineCoreFinishReason::Abort),
                        )],
                        finished_requests: Some(BTreeSet::from([request.request_id])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let exporter = InMemorySpanExporter::default();
    let provider = SdkTracerProvider::builder().with_simple_exporter(exporter.clone()).build();
    let llm = connect_async_llm_with_ipc(handshake_address, 0, &model_name, &ipc)
        .await
        .with_tracer(Some(provider.tracer("test")));
    let mut request = sample_generate_request("req-engine-abort", 8);
    request.trace_headers = Some(BTreeMap::from([(
        "traceparent".to_string(),
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_string(),
    )]));
    let output = llm.generate(request).await.unwrap().collect_output().await.unwrap();
    assert_eq!(output.finish_reason, FinishReason::Abort);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    llm.shutdown().await.unwrap();
    let spans = exporter.get_finished_spans().unwrap();
    let [span] = spans.as_slice() else {
        panic!("expected one span, got {spans:?}");
    };
    assert_eq!(span.name, "llm_request");
    assert_eq!(
        span.span_context.trace_id().to_string(),
        "4bf92f3577b34da6a3ce929d0e0e4736"
    );
    assert_eq!(span.parent_span_id.to_string(), "00f067aa0ba902b7");
    let rendered = METRICS.render().unwrap();
    assert!(rendered.contains(&format!(
        "vllm:request_success_total{{model_name=\"{model_name}\",engine=\"0\",finished_reason=\"abort\"}} 1"
    )));
    assert!(rendered.contains(&format!(
        "vllm:e2e_request_latency_seconds_count{{model_name=\"{model_name}\",engine=\"0\"}} 1"
    )));
}
