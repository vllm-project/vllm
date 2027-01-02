// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeSet;

use vllm_engine_core_client::protocol::logprobs::{
    Logprobs, MaybeWireLogprobs, PositionLogprobs, TokenLogprob,
};
use vllm_engine_core_client::protocol::sampling_mask::{MaybeWireSamplingMask, SamplingMask};
use vllm_engine_core_client::protocol::stats::PrefillStats;

use super::*;

fn parallel_sampling_request(n: u32) -> pb::GenerateRequest {
    pb::GenerateRequest {
        request_id: "parallel-sampling".into(),
        prompt: Some(pb::generate_request::Prompt::Text("hello".into())),
        temperature: Some(1.0),
        sampling: Some(pb::RandomSampling {
            num_sequences: n,
            seed: Some(17),
            ..Default::default()
        }),
        response: Some(pb::ResponseOptions {
            prompt_token_ids: true,
            prompt_logprobs: true,
            output_token_ids: true,
            output_logprobs: true,
            ..Default::default()
        }),
        ..Default::default()
    }
}

async fn expect_aborted_requests(dealer: &mut DealerSocket, mut pending: BTreeSet<String>) {
    while !pending.is_empty() {
        let abort = recv_engine_message(dealer).await;
        assert_eq!(abort[0].as_ref(), &[0x01]);
        let ids: Vec<String> = rmp_serde::from_slice(&abort[1]).expect("decode abort IDs");
        for id in ids {
            assert!(pending.remove(&id), "unexpected abort: {id}");
        }
    }
}

fn logprobs(tokens: &[u8], logprob: f32) -> MaybeWireLogprobs {
    MaybeWireLogprobs::Direct(Logprobs {
        positions: tokens
            .iter()
            .map(|&token| PositionLogprobs {
                entries: vec![TokenLogprob {
                    token_id: token.into(),
                    logprob,
                    rank: 1,
                }],
            })
            .collect(),
    })
}

fn sampled_output(request_id: &str, index: usize, token: u8, finished: bool) -> EngineCoreOutput {
    let (cached, created) = [(2, 3), (4, 1), (0, 5)][index];
    EngineCoreOutput {
        prefill_stats: Some(Box::new(PrefillStats {
            num_prompt_tokens: 5,
            num_cached_tokens: cached,
            num_cache_creation_tokens: created,
            ..Default::default()
        })),
        new_logprobs: Some(logprobs(&[token], -(index as f32 + 1.0))),
        new_sampling_mask: Some(MaybeWireSamplingMask::Direct(SamplingMask {
            rows: vec![vec![token.into()]],
        })),
        ..request_output(
            request_id,
            vec![token.into()],
            finished.then_some(EngineCoreFinishReason::Length),
        )
    }
}

async fn parallel_sampling_engine(
    dealer: &mut DealerSocket,
    push: &mut PushSocket,
    mut acknowledgements: Option<tokio::sync::mpsc::Receiver<()>>,
) {
    let mut requests = Vec::new();
    for index in 0..3 {
        let request = decode_add_request(&recv_engine_message(dealer).await);
        assert_eq!(
            decode_prompt_token_ids(&request).unwrap(),
            b"hello".map(u32::from)
        );
        assert_eq!(
            request.sampling_params.as_ref().unwrap().seed,
            Some(17 + index)
        );
        requests.push((request.request_id, Some(logprobs(b"ello", -0.5))));
    }
    for (index, token, finished) in [
        (1, b'B', false),
        (2, b'C', false),
        (2, b'E', true),
        (1, b'D', true),
        (0, b'A', true),
    ] {
        let (request_id, prompt_logprobs) = &mut requests[index];
        let mut output = sampled_output(request_id, index, token, finished);
        output.new_prompt_logprobs_tensors = prompt_logprobs.take();
        send_outputs(
            push,
            RequestBatchOutputs {
                outputs: vec![output],
                ..Default::default()
            }
            .into(),
        )
        .await;
        if !finished && let Some(receiver) = acknowledgements.as_mut() {
            receiver.recv().await.expect("partial output received before candidates finish");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn returns_indexed_sequences_for_unary_and_streaming() {
    for streaming in [false, true] {
        let (received_tx, received_rx) = tokio::sync::mpsc::channel(1);
        let (inference, control, health, engine_task) = setup_grpc_service_with_engine_script(
            b"engine-grpc-parallel",
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            None,
            move |dealer, push| {
                boxed_test_future(parallel_sampling_engine(
                    dealer,
                    push,
                    streaming.then_some(received_rx),
                ))
            },
        )
        .await;
        let (channel, server_task) =
            start_grpc_test_server(inference, control, health, Default::default()).await;
        let mut client = InferenceClient::new(channel);
        let before = render_duration_count();
        let responses = if streaming {
            let mut stream =
                client.generate_stream(parallel_sampling_request(3)).await.unwrap().into_inner();
            let prompt = stream.message().await.unwrap().unwrap();
            assert!(prompt.outputs.is_none());
            assert!(prompt.sequences.is_empty());
            let mut responses = vec![prompt];
            for index in [1, 2] {
                let response = stream.message().await.unwrap().unwrap();
                assert_eq!(response.sequences.len(), 1);
                assert_eq!(response.sequences[0].index, index);
                received_tx.send(()).await.unwrap();
                responses.push(response);
            }
            while let Some(response) = stream.message().await.unwrap() {
                responses.push(response);
            }
            responses
        } else {
            vec![client.generate(parallel_sampling_request(3)).await.unwrap().into_inner()]
        };
        assert_eq!(render_duration_count() - before, 1.0);
        let prompt = responses[0].prompt_info.as_ref().unwrap();
        assert_eq!(prompt.token_ids, b"hello".map(u32::from));
        assert_eq!(prompt.logprobs, [0.0, -0.5, -0.5, -0.5, -0.5]);
        assert_eq!(
            (prompt.num_cached_tokens, prompt.num_cache_creation_tokens),
            if streaming {
                (Some(4), Some(1))
            } else {
                (Some(0), Some(5))
            }
        );
        assert_eq!(
            responses.iter().filter(|r| r.prompt_info.is_some()).count(),
            1
        );
        let mut tokens = vec![Vec::new(); 3];
        let mut texts = vec![String::new(); 3];
        let mut finishes = vec![None; 3];
        for response in responses {
            assert_eq!(response.outputs.as_ref(), response.sequences.first());
            if !streaming {
                assert_eq!(
                    response.sequences.iter().map(|s| s.index).collect::<Vec<_>>(),
                    [0, 1, 2]
                );
            }
            for sequence in response.sequences {
                let index = sequence.index as usize;
                assert_eq!(
                    sequence.logprobs,
                    vec![-(index as f32 + 1.0); sequence.token_ids.len()]
                );
                tokens[index].extend(sequence.token_ids);
                texts[index].push_str(&sequence.text);
                if let Some(finish) = sequence.finish_info {
                    assert!(finishes[index].replace(finish).is_none());
                    let mask: Vec<_> =
                        sequence.sampling_mask.into_iter().map(|row| row.ids).collect();
                    let expected: Vec<_> = tokens[index].iter().map(|&token| vec![token]).collect();
                    assert_eq!(mask, expected);
                } else {
                    assert!(sequence.sampling_mask.is_empty());
                }
            }
        }
        assert_eq!(tokens, [vec![65], vec![66, 68], vec![67, 69]]);
        assert_eq!(texts, ["A", "BD", "CE"]);
        assert_eq!(
            finishes
                .iter()
                .map(|f| f.as_ref().unwrap().num_output_tokens)
                .collect::<Vec<_>>(),
            [1, 2, 2]
        );
        assert_eq!(
            finishes
                .iter()
                .map(|f| f.as_ref().unwrap().num_cached_tokens)
                .collect::<Vec<_>>(),
            [Some(2), Some(4), Some(0)]
        );
        engine_task.await.unwrap();
        server_task.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_prefill_progress_identifies_each_sequence() {
    let (inference, control, health, engine_task) = setup_grpc_service_with_engine_script(
        b"engine-grpc-parallel-prefill",
        default_ready_response(),
        Arc::new(FakeTextBackend::default()),
        None,
        |dealer, push| {
            boxed_test_future(async move {
                let mut batch = RequestBatchOutputs::default();
                for (index, remaining) in [3, 1].into_iter().enumerate() {
                    let request = decode_add_request(&recv_engine_message(dealer).await);
                    batch.outputs.push(EngineCoreOutput {
                        remaining_prefill_tokens: Some(remaining),
                        ..request_output(&request.request_id, vec![], None)
                    });
                    batch.outputs.push(EngineCoreOutput {
                        remaining_prefill_tokens: Some(0),
                        ..sampled_output(&request.request_id, index, b'A', true)
                    });
                }
                send_outputs(push, batch.into()).await;
            })
        },
    )
    .await;
    let (channel, server_task) =
        start_grpc_test_server(inference, control, health, Default::default()).await;
    let mut client = InferenceClient::new(channel);
    let mut stream =
        client.generate_stream(parallel_sampling_request(2)).await.unwrap().into_inner();
    let mut remaining = [Vec::new(), Vec::new()];
    while let Some(response) = stream.message().await.unwrap() {
        if let Some(progress) = response.prefill_progress {
            remaining[progress.index as usize].push(progress.remaining_prefill_tokens);
        }
    }
    assert_eq!(remaining, [vec![3, 0], vec![1, 0]]);
    engine_task.await.unwrap();
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn validates_parallel_sampling_for_both_rpcs() {
    let (mut state, health, _engine_task) = setup_app_state_with_engine_script(
        b"engine-grpc-parallel-validation",
        default_ready_response(),
        Arc::new(FakeTextBackend::default()),
        |dealer, push| boxed_test_future(parallel_sampling_engine(dealer, push, None)),
    )
    .await;
    Arc::get_mut(&mut state).unwrap().api_server_options.max_n_sequences = 3;
    let (channel, server_task) = start_grpc_test_server(
        InferenceServer::new(InferenceServiceImpl::new(state.clone())),
        ControlServer::new(ControlServiceImpl::new(state)),
        health,
        Default::default(),
    )
    .await;
    let mut client = InferenceClient::new(channel);
    let mut assert_invalid = async |request: pb::GenerateRequest, message: &str| {
        for status in [
            client.generate(request.clone()).await.unwrap_err(),
            client.generate_stream(request).await.unwrap_err(),
        ] {
            assert_eq!(status.code(), Code::InvalidArgument);
            assert!(status.message().contains(message), "{status}");
        }
    };

    let mut greedy = parallel_sampling_request(3);
    greedy.temperature = Some(0.0);
    assert_invalid(greedy, "greedy").await;
    assert_invalid(parallel_sampling_request(4), "n must be at most 3, got 4").await;

    // TODO(#67065): Remove this block with the NIXL guard in `prepare_request`.
    // Both the dedicated field and extra_args_json can supply kv_transfer_params.
    {
        use pb::kv_cache_parameters::KvTransferParamsEncoding::KvTransferParamsJson;

        let mut transfer = parallel_sampling_request(3);
        transfer.kv = Some(pb::KvCacheParameters {
            kv_transfer_params_encoding: Some(KvTransferParamsJson(
                r#"{"do_remote_prefill":true}"#.into(),
            )),
            ..Default::default()
        });
        assert_invalid(transfer, "kv_transfer_params").await;

        let mut extra_args = parallel_sampling_request(3);
        extra_args.extra_args_json = Some(r#"{"kv_transfer_params":{}}"#.into());
        assert_invalid(extra_args, "kv_transfer_params").await;
    }
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn zero_and_one_return_single_sequence() {
    for n in [0, 1] {
        let (mut client, server_task, engine_task) = grpc_test_server(
            b"engine-grpc-single-sequence",
            default_stream_output_specs(),
        )
        .await;
        let response = client.generate(parallel_sampling_request(n)).await.unwrap().into_inner();
        assert_eq!(response.sequences, vec![response.outputs.unwrap()]);
        assert_eq!(response.sequences[0].index, 0);
        assert_eq!(response.sequences[0].text, "hi");
        engine_task.await.unwrap();
        server_task.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn engine_error_aborts_unfinished_sequences() {
    // In futures-util 0.3.32, try_join_all starts buffering out-of-order errors at 31.
    const N: u32 = 31;
    for streaming in [false, true] {
        let (inference, control, health, engine_task) = setup_grpc_service_with_engine_script(
            b"engine-grpc-parallel-error",
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            None,
            |dealer, push| {
                boxed_test_future(async move {
                    let mut requests = Vec::new();
                    for _ in 0..N {
                        requests.push(decode_add_request(&recv_engine_message(dealer).await));
                    }
                    send_outputs(
                        push,
                        engine_outputs_for_request(
                            &requests[1].request_id,
                            vec![(vec![], Some(EngineCoreFinishReason::Error))],
                        ),
                    )
                    .await;
                    expect_aborted_requests(
                        dealer,
                        requests
                            .into_iter()
                            .enumerate()
                            .filter(|(index, _)| *index != 1)
                            .map(|(_, request)| request.request_id)
                            .collect(),
                    )
                    .await;
                })
            },
        )
        .await;
        let (channel, server_task) =
            start_grpc_test_server(inference, control, health, Default::default()).await;
        let mut client = InferenceClient::new(channel);
        let status = tokio::time::timeout(Duration::from_secs(5), async {
            if streaming {
                let mut stream = client
                    .generate_stream(parallel_sampling_request(N))
                    .await
                    .unwrap()
                    .into_inner();
                loop {
                    match stream.message().await {
                        Err(status) => break status,
                        Ok(Some(response)) => assert!(response.sequences.is_empty()),
                        Ok(None) => panic!("error ended as a successful stream"),
                    }
                }
            } else {
                client.generate(parallel_sampling_request(N)).await.unwrap_err()
            }
        })
        .await
        .expect("error must not wait for unfinished candidates");
        assert_eq!(status.code(), Code::Internal);
        tokio::time::timeout(Duration::from_secs(5), engine_task)
            .await
            .expect("error must abort unfinished candidates")
            .unwrap();
        server_task.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn disconnect_aborts_all_sequences_before_output() {
    for streaming in [false, true] {
        let (submitted_tx, submitted_rx) = tokio::sync::oneshot::channel();
        let (inference, control, health, engine_task) = setup_grpc_service_with_engine_script(
            b"engine-grpc-parallel-disconnect",
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            None,
            move |dealer, _push| {
                boxed_test_future(async move {
                    let mut pending = BTreeSet::new();
                    for _ in 0..3 {
                        pending.insert(
                            decode_add_request(&recv_engine_message(dealer).await).request_id,
                        );
                    }
                    submitted_tx.send(()).unwrap();
                    expect_aborted_requests(dealer, pending).await;
                })
            },
        )
        .await;
        let (channel, server_task) =
            start_grpc_test_server(inference, control, health, Default::default()).await;
        let mut client = InferenceClient::new(channel);
        let request_task = tokio::spawn(async move {
            if streaming {
                let response = client.generate_stream(parallel_sampling_request(3)).await.unwrap();
                std::future::pending::<()>().await;
                drop(response);
            } else {
                client.generate(parallel_sampling_request(3)).await.unwrap();
            }
        });
        tokio::time::timeout(Duration::from_secs(5), submitted_rx)
            .await
            .unwrap()
            .unwrap();
        request_task.abort();
        assert!(request_task.await.unwrap_err().is_cancelled());
        tokio::time::timeout(Duration::from_secs(5), engine_task)
            .await
            .expect("disconnect must abort every candidate")
            .unwrap();
        server_task.abort();
    }
}
