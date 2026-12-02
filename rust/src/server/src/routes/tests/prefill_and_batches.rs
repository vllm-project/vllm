// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Zero-token chat completions, which only cache the prompt, and completions
//! of several prompts in one request.

use vllm_engine_core_client::protocol::output::{EngineCoreEvent, EngineCoreEventType};

use super::*;

/// An app whose engine answers `count` requests with `outputs(request)`, and
/// the requests it received.
async fn test_app_answering(
    count: usize,
    outputs: impl Fn(&EngineCoreRequest) -> EngineCoreOutputs + Send + 'static,
) -> (
    axum::Router,
    MockEngineTask,
    tokio::sync::oneshot::Receiver<Vec<EngineCoreRequest>>,
) {
    test_app_answering_with(
        ApiServerOptions {
            enable_prompt_tokens_details: true,
            ..Default::default()
        },
        count,
        outputs,
    )
    .await
}

/// [`test_app_answering`] with the given server options.
async fn test_app_answering_with(
    api_server_options: ApiServerOptions,
    count: usize,
    outputs: impl Fn(&EngineCoreRequest) -> EngineCoreOutputs + Send + 'static,
) -> (
    axum::Router,
    MockEngineTask,
    tokio::sync::oneshot::Receiver<Vec<EngineCoreRequest>>,
) {
    let (requests_tx, requests_rx) = tokio::sync::oneshot::channel();
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-openai-prefill-batches".to_vec(),
        move |dealer, push| {
            boxed_test_future(async move {
                let mut requests = Vec::new();
                for _ in 0..count {
                    let add = recv_engine_message(dealer).await;
                    requests.push(decode_add_request(&add));
                }
                for request in &requests {
                    send_outputs(push, outputs(request)).await;
                }
                requests_tx.send(requests).expect("send requests");
            })
        },
    ));
    let client = EngineCoreClient::connect(
        EngineCoreClientConfig::new_single(handshake_address)
            .with_model_name("test-model")
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
    )
    .await
    .expect("connect client");
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let app = build_router(Arc::new(
        AppState::new(vec!["model".to_string()], chat).with_api_server_options(api_server_options),
    ));
    (app, engine_task, requests_rx)
}

/// One output that finishes the request in the step at `done`, after it was
/// queued at `queued` and scheduled at `scheduled`, with a prefill that took 3
/// prompt tokens from the caches: 2 local, 1 external.
fn finished_output_with_lifecycle(
    request: &EngineCoreRequest,
    token_ids: Vec<u32>,
    finish_reason: EngineCoreFinishReason,
    [queued, scheduled, done]: [f64; 3],
) -> EngineCoreOutputs {
    let num_prompt_tokens = decode_prompt_token_ids(request).unwrap().len() as u32;
    let event = |r#type, timestamp| EngineCoreEvent { r#type, timestamp };
    RequestBatchOutputs {
        outputs: vec![EngineCoreOutput {
            events: Some(vec![
                event(EngineCoreEventType::Queued, queued),
                event(EngineCoreEventType::Scheduled, scheduled),
            ]),
            prefill_stats: Some(Box::new(PrefillStats {
                num_prompt_tokens,
                num_computed_tokens: num_prompt_tokens - 3,
                num_cached_tokens: 3,
                num_local_cached_tokens: 2,
                num_external_cached_tokens: 1,
                num_cache_creation_tokens: num_prompt_tokens - 3,
            })),
            ..request_output(&request.request_id, token_ids, Some(finish_reason))
        }],
        timestamp: done,
        ..Default::default()
    }
    .into()
}

/// Replace the server's own timings, which differ on every run, after
/// checking that the total covers the submission.
fn without_server_timing(mut metrics: serde_json::Value) -> serde_json::Value {
    let frontend_pre_ms = metrics["frontend_pre_ms"].as_f64().expect("frontend_pre_ms");
    let server_total_ms = metrics["server_total_ms"].as_f64().expect("server_total_ms");
    assert!(
        0.0 <= frontend_pre_ms && frontend_pre_ms <= server_total_ms,
        "{metrics}"
    );
    metrics["frontend_pre_ms"] = json!("<elapsed>");
    metrics["server_total_ms"] = json!("<elapsed>");
    metrics
}

/// One output that finishes the request, with its prompt's cache counts.
fn finished_output(
    request: &EngineCoreRequest,
    token_ids: Vec<u32>,
    finish_reason: EngineCoreFinishReason,
    num_cached_tokens: u32,
) -> EngineCoreOutputs {
    let num_prompt_tokens = decode_prompt_token_ids(request).unwrap().len() as u32;
    RequestBatchOutputs {
        outputs: vec![EngineCoreOutput {
            prefill_stats: Some(Box::new(PrefillStats {
                num_prompt_tokens,
                num_cached_tokens,
                num_local_cached_tokens: num_cached_tokens,
                num_cache_creation_tokens: num_prompt_tokens - num_cached_tokens,
                ..Default::default()
            })),
            ..request_output(&request.request_id, token_ids, Some(finish_reason))
        }],
        ..Default::default()
    }
    .into()
}

/// Drop the fields that differ on every run.
fn without_run_fields(mut json: serde_json::Value) -> serde_json::Value {
    json["id"] = json!("<id>");
    json["created"] = json!(0);
    json
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn zero_token_chat_completion_caches_the_prompt() {
    for budget in [
        json!({"max_completion_tokens": 0}),
        json!({"max_tokens": 0}),
    ] {
        let (mut app, engine_task, requests) = test_app_answering(1, |request| {
            finished_output(request, Vec::new(), EngineCoreFinishReason::Stop, 2)
        })
        .await;
        let mut body = json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": false,
            "temperature": 1.0,
            "top_p": 0.9,
            "top_k": 64,
            "stop": ["!"],
            "chat_template_kwargs": {"enable_thinking": false},
            "return_token_ids": true,
        });
        body.as_object_mut().unwrap().extend(budget.as_object().unwrap().clone());
        let (status, json) = post_json(&mut app, "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::OK, "{json}");
        engine_task.await.expect("mock engine task");

        let requests = requests.await.expect("engine requests");
        let [request] = requests.as_slice() else {
            panic!("one engine request: {requests:?}");
        };
        assert!(
            request.request_id.starts_with("chatprefill-"),
            "{}",
            request.request_id
        );
        // Like Python, the caller's sampling values don't reach the engine.
        let sampling = request.sampling_params.as_ref().expect("sampling params");
        assert!(sampling.prefill_only);
        assert_eq!(
            (
                sampling.max_tokens,
                sampling.min_tokens,
                sampling.watermarking,
                sampling.top_k
            ),
            (1, 0, false, 0)
        );
        let prompt_token_ids = decode_prompt_token_ids(request).unwrap();

        let mut expected = json!({
            "id": "<id>",
            "object": "chat.completion",
            "created": 0,
            "model": "model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "refusal": null,
                    "audio": null,
                    "function_call": null,
                    "reasoning": null,
                },
                "logprobs": null,
                "finish_reason": "length",
                "stop_reason": null,
                "token_ids": [],
                "routed_experts": null,
                "weight_versions": null,
            }],
            "service_tier": null,
            "usage": {
                "prompt_tokens": prompt_token_ids.len(),
                "total_tokens": prompt_token_ids.len(),
                "completion_tokens": 0,
                "prompt_tokens_details": {
                    "cached_tokens": 2,
                    "created_cache_tokens": prompt_token_ids.len() - 2,
                },
                "completion_tokens_details": null,
            },
            "metrics": null,
            "system_fingerprint": json["system_fingerprint"].clone(),
            "prompt_logprobs": null,
            "prompt_token_ids": prompt_token_ids,
            "prompt_text": null,
            "kv_transfer_params": null,
            "ec_transfer_params": null,
        });
        assert!(json["id"].as_str().unwrap().starts_with("chatprefill-"));
        assert_eq!(without_run_fields(json), expected.take());
    }
}

/// With per-request metrics, a prefill reports its queue time and, as its
/// time to first token, the time until the step that completed its prefill.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn zero_token_chat_completion_reports_prefill_metrics() {
    let (mut app, engine_task, requests) = test_app_answering_with(
        ApiServerOptions {
            enable_per_request_metrics: true,
            ..Default::default()
        },
        1,
        |request| {
            finished_output_with_lifecycle(
                request,
                Vec::new(),
                EngineCoreFinishReason::Stop,
                [10.0, 10.25, 10.75],
            )
        },
    )
    .await;
    let (status, json) = post_json(
        &mut app,
        "/v1/chat/completions",
        json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 0,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");
    let requests = requests.await.expect("engine requests");
    let num_prompt_tokens = decode_prompt_token_ids(&requests[0]).unwrap().len();

    assert_eq!(
        without_server_timing(json["metrics"].clone()),
        json!({
            "time_to_first_token_ms": 500.0,
            "generation_time_ms": null,
            "queue_time_ms": 250.0,
            "mean_itl_ms": null,
            "tokens_per_second": null,
            "speculative_decoding": null,
            "num_computed_tokens": num_prompt_tokens - 3,
            "num_cached_tokens": 3,
            "num_local_cached_tokens": 2,
            "num_external_cached_tokens": 1,
            "num_preemptions": 0,
            "frontend_pre_ms": "<elapsed>",
            "server_total_ms": "<elapsed>",
        })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn zero_token_chat_completion_fails_when_the_engine_generates() {
    let (mut app, engine_task, _requests) = test_app_answering(1, |request| {
        finished_output(
            request,
            vec![u32::from(b'h')],
            EngineCoreFinishReason::Length,
            0,
        )
    })
    .await;
    let (status, json) = post_json(
        &mut app,
        "/v1/chat/completions",
        json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 0,
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{json}");
    assert_eq!(
        json["error"]["message"],
        "The engine did not complete a zero-output prefill."
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn zero_token_chat_completion_answers_an_abort_with_its_finish_reason() {
    let (mut app, engine_task, _requests) = test_app_answering(1, |request| {
        finished_output(request, Vec::new(), EngineCoreFinishReason::Abort, 0)
    })
    .await;
    let (status, json) = post_json(
        &mut app,
        "/v1/chat/completions",
        json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 0,
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["choices"][0]["finish_reason"], "abort");
    assert_eq!(json["choices"][0]["message"]["content"], "");
    assert_eq!(json["usage"]["completion_tokens"], 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn zero_token_chat_completion_rejects_output_features() {
    let mut app = test_app().await;
    for (extra, message) in [
        (
            json!({"stream": true}),
            "Zero-token chat completions require stream=false and n=1.",
        ),
        (
            json!({"n": 2}),
            "Zero-token chat completions require stream=false and n=1.",
        ),
        (
            json!({"logprobs": true}),
            "Zero-token chat completions do not support beam search, positive min_tokens, \
             logprobs, or echo.",
        ),
        (
            json!({"echo": true}),
            "Zero-token chat completions do not support beam search, positive min_tokens, \
             logprobs, or echo.",
        ),
        (
            json!({"kv_transfer_params": {"do_remote_decode": true}}),
            "Zero-token chat completions do not support KV or encoder cache transfer.",
        ),
    ] {
        let mut body = json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 0,
        });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let (status, json) = post_json(&mut app, "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{extra}: {json}");
        assert_eq!(json["error"]["message"], message, "{extra}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_of_several_prompts_answer_each_prompt() {
    let prompts = ["is it safe? a", "is it safe? bb", "is it safe? ccc"];
    let (mut app, engine_task, requests) = test_app_answering(prompts.len(), |request| {
        let index: u32 = request.request_id.rsplit('-').next().unwrap().parse().unwrap();
        finished_output(
            request,
            vec![u32::from(b'0') + index],
            EngineCoreFinishReason::Length,
            10 + index,
        )
    })
    .await;
    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({
            "model": "model",
            "prompt": prompts,
            "max_tokens": 1,
            "temperature": 0,
            "allowed_token_ids": [48, 49, 50],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");

    let requests = requests.await.expect("engine requests");
    let id = json["id"].as_str().unwrap();
    for (index, (request, prompt)) in requests.iter().zip(prompts).enumerate() {
        assert_eq!(request.request_id, format!("{id}-{index}"));
        // Completions add special tokens by default.
        assert_eq!(
            decode_prompt_token_ids(request).unwrap(),
            fake_chat_tokenizer().encode(prompt, true).unwrap()
        );
        let sampling = request.sampling_params.as_ref().expect("sampling params");
        assert_eq!(
            (
                sampling.temperature,
                sampling.max_tokens,
                sampling.allowed_token_ids.as_deref()
            ),
            (0.0, 1, Some([48, 49, 50].as_slice()))
        );
    }
    let choices: Vec<_> = json["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|choice| (&choice["index"], &choice["text"]))
        .collect();
    assert_eq!(
        choices,
        [
            (&json!(0), &json!("0")),
            (&json!(1), &json!("1")),
            (&json!(2), &json!("2"))
        ]
    );
    // Without per-request metrics, the response keeps Python's fields.
    assert_eq!(json["metrics"], serde_json::Value::Null);
    assert!(json.get("prompt_metrics").is_none(), "{json}");
    // Like Python: prompt tokens add up, and the cached tokens are the last
    // prompt's.
    let prompt_lens: Vec<_> = prompts
        .iter()
        .map(|prompt| fake_chat_tokenizer().encode(prompt, true).unwrap().len())
        .collect();
    let prompt_tokens: usize = prompt_lens.iter().sum();
    assert_eq!(
        json["usage"],
        json!({
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens + 3,
            "completion_tokens": 3,
            "prompt_tokens_details": {
                "cached_tokens": 12,
                "created_cache_tokens": prompt_lens[2] - 12,
            },
            "completion_tokens_details": null,
        })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_of_several_prompts_number_choices_by_prompt_then_sample() {
    let (mut app, engine_task, _requests) = test_app_answering(4, |request| {
        // Sample `i` of prompt `p` has the engine request ID `{i}_{id}-{p}`.
        let (sample, parent) = request.request_id.split_once('_').unwrap();
        let prompt = parent.rsplit('-').next().unwrap();
        let text = format!("{prompt}{sample}");
        finished_output(request, token_ids(&text), EngineCoreFinishReason::Length, 0)
    })
    .await;
    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({
            "model": "model",
            "prompt": [[11, 12], [13, 14, 15]],
            "max_tokens": 2,
            "n": 2,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");
    let choices: Vec<_> = json["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|choice| (&choice["index"], &choice["text"]))
        .collect();
    assert_eq!(
        choices,
        [
            (&json!(0), &json!("00")),
            (&json!(1), &json!("01")),
            (&json!(2), &json!("10")),
            (&json!(3), &json!("11")),
        ]
    );
    assert_eq!(json["usage"]["prompt_tokens"], 5);
    assert_eq!(json["usage"]["completion_tokens"], 8);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_completions_of_several_prompts_are_rejected() {
    let mut app = test_app().await;
    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": ["a", "b"],
            "stream": true,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert_eq!(json["error"]["param"], "prompt");
}

/// Unlike Python, per-request metrics of several prompts are kept, one per
/// prompt in prompt order, in `prompt_metrics`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_of_several_prompts_report_metrics_per_prompt() {
    let (mut app, engine_task, _requests) = test_app_answering_with(
        ApiServerOptions {
            enable_per_request_metrics: true,
            ..Default::default()
        },
        2,
        |request| {
            let index: f64 = request.request_id.rsplit('-').next().unwrap().parse().unwrap();
            finished_output_with_lifecycle(
                request,
                vec![u32::from(b'a')],
                EngineCoreFinishReason::Length,
                [10.0, 10.0 + 0.25 * (index + 1.0), 11.0],
            )
        },
    )
    .await;
    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({
            "model": "model",
            "prompt": [[11, 12, 13, 14], [15, 16, 17, 18, 19]],
            "max_tokens": 1,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");

    assert_eq!(json["metrics"], serde_json::Value::Null);
    let prompt_metrics: Vec<_> = json["prompt_metrics"]
        .as_array()
        .expect("prompt_metrics")
        .iter()
        .cloned()
        .map(without_server_timing)
        .collect();
    let expected = |queue_time_ms: f64, num_computed_tokens: u32| {
        json!({
            "time_to_first_token_ms": 1000.0 - queue_time_ms,
            "generation_time_ms": 0.0,
            "queue_time_ms": queue_time_ms,
            "mean_itl_ms": null,
            "tokens_per_second": 1000.0 / (1000.0 - queue_time_ms),
            "speculative_decoding": null,
            "num_computed_tokens": num_computed_tokens,
            "num_cached_tokens": 3,
            "num_local_cached_tokens": 2,
            "num_external_cached_tokens": 1,
            "num_preemptions": 0,
            "frontend_pre_ms": "<elapsed>",
            "server_total_ms": "<elapsed>",
        })
    };
    assert_eq!(prompt_metrics, [expected(250.0, 1), expected(500.0, 2)]);
}

/// The final usage chunk of a stream carries the new metrics too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streams_report_metrics_in_their_final_usage_chunk() {
    for (uri, body) in [
        (
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_completion_tokens": 1,
            }),
        ),
        (
            "/v1/completions",
            json!({"model": "model", "prompt": [11, 12, 13, 14], "max_tokens": 1}),
        ),
    ] {
        let (mut app, engine_task, _requests) = test_app_answering_with(
            ApiServerOptions {
                enable_per_request_metrics: true,
                ..Default::default()
            },
            1,
            |request| {
                finished_output_with_lifecycle(
                    request,
                    vec![u32::from(b'a')],
                    EngineCoreFinishReason::Length,
                    [10.0, 10.25, 10.75],
                )
            },
        )
        .await;
        let mut body = body;
        body.as_object_mut().unwrap().extend(
            json!({"stream": true, "stream_options": {"include_usage": true}})
                .as_object()
                .unwrap()
                .clone(),
        );
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "{uri}");
        let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let payloads = sse_json_payloads(std::str::from_utf8(&bytes).expect("utf8 body"));
        let (usage_chunk, chunks) = payloads.split_last().expect("usage chunk");
        assert!(
            chunks.iter().all(|chunk| chunk.get("metrics").is_none()),
            "{uri}: {payloads:?}"
        );

        assert_eq!(
            without_server_timing(usage_chunk["metrics"].clone()),
            json!({
                "time_to_first_token_ms": 500.0,
                "generation_time_ms": 0.0,
                "queue_time_ms": 250.0,
                "tokens_per_second": 2.0,
                "num_computed_tokens": usage_chunk["usage"]["prompt_tokens"].as_u64().unwrap() - 3,
                "num_cached_tokens": 3,
                "num_local_cached_tokens": 2,
                "num_external_cached_tokens": 1,
                "num_preemptions": 0,
                "frontend_pre_ms": "<elapsed>",
                "server_total_ms": "<elapsed>",
            }),
            "{uri}"
        );
    }
}
