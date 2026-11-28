// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Zero-token chat completions, which only cache the prompt, and completions
//! of several prompts in one request.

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
        AppState::new(vec!["model".to_string()], chat).with_api_server_options(ApiServerOptions {
            enable_prompt_tokens_details: true,
            ..Default::default()
        }),
    ));
    (app, engine_task, requests_rx)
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
