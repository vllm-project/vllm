// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;
use axum::response::Response;
use futures::StreamExt as _;

fn messages_request() -> serde_json::Value {
    json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Hi"}],
    })
}

fn weather_tool() -> serde_json::Value {
    json!({"name": "get_weather", "input_schema": {
        "type": "object", "properties": {"city": {"type": "string"}}
    }})
}

async fn call_messages(app: &axum::Router, body: serde_json::Value) -> Response {
    app.clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn invalid_requests_use_the_messages_error_envelope() {
    let (mut app, _engine_task) = test_app().await;
    for (uri, body, status, kind, detail) in [
        (
            "/v1/messages",
            json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "messages": [{"role": "user", "content": "Hi"}]}).to_string(),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "max_tokens",
        ),
        (
            // Only a prefill leg (`do_remote_decode: true`) skips the thinking budget check.
            "/v1/messages",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "Hi"}],
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "kv_transfer_params": {"do_remote_decode": false},
            })
            .to_string(),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "budget_tokens",
        ),
        (
            "/v1/messages",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Hi"}],
                "top_k": -2,
            })
            .to_string(),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "top_k must be -1, 0, or a positive integer",
        ),
        (
            "/v1/messages",
            "{".to_owned(),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "JSON",
        ),
        (
            "/v1/messages/count_tokens",
            "{".to_owned(),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "JSON",
        ),
        (
            "/v1/messages/count_tokens",
            json!({"model": "missing", "messages": [{"role":"user","content":"Hi"}]}).to_string(),
            StatusCode::NOT_FOUND,
            "not_found_error",
            "missing",
        ),
        (
            "/v1/messages/count_tokens",
            json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "messages": [
                {"role": "user", "content": [{"type": "document", "source": {}}]}
            ]})
            .to_string(),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "document",
        ),
    ] {
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), status);
        let value: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(value["type"], "error");
        assert_eq!(value["error"]["type"], kind);
        assert!(value["error"]["message"].as_str().unwrap().contains(detail), "{value}");
        assert!(value["error"].get("code").is_none());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn count_tokens_validates_input_and_ignores_generation_options() {
    let (mut app, _engine_task) = test_app().await;
    for overrides in [
        json!({"thinking": {"type": "enabled"}}),
        json!({"thinking": {"type": "enabled", "budget_tokens": 1023}}),
        json!({"output_config": {"effort": "none"}}),
        json!({"context_management": {"edits": [{"type": "clear_thinking_20251015"}]}}),
        json!({"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}}),
        json!({"messages": [{"role": "user", "content": [{"type": "thinking", "thinking": "reason"}]}]}),
    ] {
        let mut body = messages_request();
        body["max_tokens"] = json!(2048);
        body.as_object_mut().unwrap().extend(overrides.as_object().unwrap().clone());
        for endpoint in ["/v1/messages", "/v1/messages/count_tokens"] {
            let (status, response) = post_json(&mut app, endpoint, body.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {response}");
            assert_eq!(response["error"]["type"], "invalid_request_error");
        }
    }
    for (field, value) in [
        (
            "thinking",
            json!({"type": "enabled", "budget_tokens": 1024}),
        ),
        ("max_tokens", json!(DEFAULT_MOCK_MAX_MODEL_LEN + 1)),
        ("temperature", json!(1.5)),
        ("top_p", json!(1.1)),
        ("min_tokens", json!(1025)),
        (
            "output_format",
            json!({"type": "json_schema", "schema": {}}),
        ),
    ] {
        let mut body = messages_request();
        body["max_tokens"] = json!(1024);
        body[field] = value;
        let (status, response) = post_json(&mut app, "/v1/messages", body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{field}: {response}");
        assert_eq!(response["error"]["type"], "invalid_request_error");
        let (status, response) = post_json(&mut app, "/v1/messages/count_tokens", body).await;
        assert_eq!(status, StatusCode::OK, "{field}: {response}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_forwards_json_schema_to_engine() {
    let schema =
        json!({"type": "object", "properties": {"answer": {"const": 42}}, "required": ["answer"]});
    let expected_schema = schema.clone();
    let renderer = Arc::new(vllm_chat::KimiK3ChatRenderer::new(
        Arc::new(fake_chat_tokenizer()),
        Default::default(),
        vllm_chat::KimiK3Variant::K3,
    ));
    let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::with_chat_renderer(renderer)),
        move |request| {
            let sampling_params = request.sampling_params.as_ref().unwrap();
            let structured_outputs = sampling_params.structured_outputs.as_ref().unwrap();
            assert_eq!(
                structured_outputs.params,
                vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams::json(expected_schema),
            );
            let tokens = decode_prompt_token_ids(request).unwrap();
            let prompt = fake_chat_tokenizer().decode(&tokens, false).unwrap();
            assert!(prompt.contains(r#""answer":{"const":42}"#), "{prompt}");
        },
    ).await;
    let mut request = messages_request();
    let (status, count_without_schema) =
        post_json(&mut app, "/v1/messages/count_tokens", request.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count_without_schema}");
    request["output_config"] = json!({"format": {"type": "json_schema", "schema": schema}});
    let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", request.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert!(
        count["input_tokens"].as_u64().unwrap()
            > count_without_schema["input_tokens"].as_u64().unwrap()
    );
    let (status, response) = post_json(&mut app, "/v1/messages", request).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["usage"]["input_tokens"], count["input_tokens"]);
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_and_count_tokens_share_schema_validation() {
    let (mut app, _engine_task) = test_app().await;
    let mut request = messages_request();
    let schema = (0..65).fold(
        json!({"type": "string"}),
        |items, _| json!({"type": "array", "items": items}),
    );
    request["output_config"] = json!({"format": {"type": "json_schema", "schema": schema}});
    let (generate_status, generate_error) =
        post_json(&mut app, "/v1/messages", request.clone()).await;
    let (count_status, count_error) =
        post_json(&mut app, "/v1/messages/count_tokens", request).await;
    assert_eq!(generate_status, StatusCode::BAD_REQUEST, "{generate_error}");
    assert_eq!(count_status, StatusCode::BAD_REQUEST, "{count_error}");
    assert_eq!(count_error, generate_error);
    assert_eq!(count_error["error"]["type"], "invalid_request_error");
    assert!(count_error["error"]["message"].as_str().unwrap().contains("nested too deeply"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_with_media_use_default_mm_lora() {
    let image = json!({"type": "image", "source": {
        "type": "base64", "media_type": "image/png",
        "data": TINY_PNG_DATA_URI.strip_prefix("data:image/png;base64,").unwrap()
    }});
    let cases = [
        (json!([{"role": "user", "content": [image]}]), Some("image")),
        (
            json!([
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "weather", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": [image]}]}
            ]),
            Some("image"),
        ),
        (json!([{"role": "user", "content": "hello"}]), None),
    ];
    let expected_loras = cases.each_ref().map(|(_, lora)| *lora);
    let (mut app, engine_task) = test_app_with_default_image_lora(expected_loras, |request| {
        if request.lora_request.is_some() {
            let features = request.mm_features.as_ref().unwrap();
            assert_eq!(features.len(), 1);
            assert_eq!(features[0].modality, MmModality::Image);
            assert!(features[0].data.as_ref().is_some_and(|data| !data.is_empty()));
        }
    })
    .await;

    for (messages, expected_lora) in cases {
        let model = "Qwen/Qwen1.5-0.5B-Chat";
        let body = json!({"model": model, "messages": messages, "max_tokens": 8});
        let (status, response) = post_json(&mut app, "/v1/messages", body).await;
        assert_eq!(status, StatusCode::OK, "{response}");
        assert_eq!(response["model"], expected_lora.unwrap_or(model));
    }
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_forwards_watermarking_and_custom_args_to_engine() {
    let mut body = messages_request();
    body["watermarking"] = json!(false);
    body["vllm_xargs"] =
        json!({"session_id": "body-session", "example_arg": ["label", 42, 0.5], "flag": true});
    let custom_args =
        json!({"session_id": "body-session", "example_arg": ["label", 42, 0.5], "flag": 1});
    let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::new()),
        move |request| {
            let sampling_params = request.sampling_params.as_ref().unwrap();
            assert!(!sampling_params.watermarking);
            assert_eq!(json!(sampling_params.extra_args), custom_args);
            assert_eq!(request.session_id.as_deref(), Some("body-session"));
        },
    )
    .await;
    let (status, response) = post_json(&mut app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.await.unwrap();
}

/// A P/D prefill leg as proxies send it: `max_tokens` 1 under the thinking
/// budget, transfer params forwarded to the engine, and the engine's KV
/// params returned for the decode leg.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_forward_transfer_params_for_disaggregated_prefill() {
    let kv_params = json!({"do_remote_prefill": true, "remote_block_ids": [1, 2]});
    let returned_kv_params = kv_params.clone();
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
        b"engine-openai",
        move |request_id| {
            RequestBatchOutputs {
                outputs: vec![request_output_with_logprobs_and_kv(
                    request_id,
                    vec![b'h' as u32],
                    Some(EngineCoreFinishReason::Length),
                    None,
                    None,
                    None,
                    Some(returned_kv_params),
                    None,
                )],
                ..Default::default()
            }
            .into()
        },
        |request| {
            let sampling_params = request.sampling_params.as_ref().unwrap();
            assert_eq!(
                json!(sampling_params.extra_args),
                json!({
                    "kv_transfer_params": {"do_remote_decode": true},
                    "ec_transfer_params": {"do_remote_encode": true},
                })
            );
        },
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));
    let mut body = messages_request();
    body["max_tokens"] = json!(1);
    body["stream"] = json!(false);
    body["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
    body["kv_transfer_params"] = json!({"do_remote_decode": true});
    body["ec_transfer_params"] = json!({"do_remote_encode": true});
    let (status, response) = post_json(&mut app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.await.unwrap();
    assert_eq!(response["kv_transfer_params"], kv_params);
}

/// Like chat, `top_k` of `-1` or `0` disables top-k sampling even when the
/// generation config sets a default.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_top_k_disable_overrides_the_model_default() {
    for (top_k, expected) in [(None, 20), (Some(-1), 0), (Some(0), 0)] {
        let mut body = messages_request();
        if let Some(top_k) = top_k {
            body["top_k"] = json!(top_k);
        }
        let backend = FakeChatBackend {
            sampling_hints: vllm_text::SamplingHints {
                default_top_k: Some(20),
                ..Default::default()
            },
            ..FakeChatBackend::new()
        };
        let (mut app, engine_task) =
            test_app_with_backend_and_engine_request_check(Arc::new(backend), move |request| {
                assert_eq!(request.sampling_params.as_ref().unwrap().top_k, expected);
            })
            .await;
        let (status, response) = post_json(&mut app, "/v1/messages", body).await;
        assert_eq!(status, StatusCode::OK, "{top_k:?}: {response}");
        engine_task.await.unwrap();
    }
}

/// Like Python, every endpoint takes only strings, numbers, or booleans, or
/// lists of those, as `vllm_xargs` values.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn custom_args_reject_non_scalar_values_on_every_route() {
    let (mut app, _engine_task) = test_app().await;
    let messages = json!([{"role": "user", "content": "Hi"}]);
    for (uri, mut body) in [
        ("/v1/messages", messages_request()),
        (
            "/v1/chat/completions",
            json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "messages": messages}),
        ),
    ] {
        body["vllm_xargs"] = json!({"example_arg": {"nested": 1}});
        let (status, response) = post_json(&mut app, uri, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {response}");
        assert!(
            response.to_string().contains("must be a string, number, or boolean"),
            "{uri}: {response}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn assistant_prefix_is_counted_without_echoing_it_in_the_response() {
    let (mut app, engine_task) = test_app_with_stream_output_specs(vec![(
        bytes_to_token_ids(b"continuation"),
        Some(EngineCoreFinishReason::Length),
    )])
    .await;
    let input = json!({"model": "Qwen/Qwen1.5-0.5B-Chat",
    "system": "Be precise.", "messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "Com"}, {"type": "text", "text": "plete"}
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": "pre"}, {"type": "text", "text": "fix"}
        ]}
    ]});
    let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", input.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert_eq!(
        count["input_tokens"],
        b"system: Be precise.\nuser: Complete\nassistant: prefix\n".len()
    );
    let mut generation = input;
    generation["max_tokens"] = json!(20);
    let (status, response) = post_json(&mut app, "/v1/messages", generation).await;
    engine_task.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["usage"]["input_tokens"], count["input_tokens"]);
    assert_eq!(
        response["content"],
        json!([{"type": "text", "text": "continuation"}])
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn count_and_generation_render_the_same_reasoning_and_tool_history() {
    let expected = token_ids(
        "history:unset|unset|user::Hi;assistant:reason:answer;get_weather(call_1);tool::;call_1;user::Next;",
    );
    let expected_count = expected.len();
    let backend = hf_chat_backend(REASONING_TEMPLATE).await;
    let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
        move |llm| ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend),
        move |request| assert_eq!(decode_prompt_token_ids(request).unwrap(), expected),
    )
    .await;
    let body = json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "max_tokens": 64,
        "chat_template_kwargs": {"prompt_prefix": "history:"},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        "tools": [weather_tool()], "tool_choice": {"type": "none"},
        "messages": [{"role": "user", "content": "Hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "reason", "signature": "opaque-signature"},
                {"type": "text", "text": "answer"},
                {"type": "redacted_thinking", "data": "opaque-data"},
                {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1"}]},
            {"role": "user", "content": "Next"}]});
    let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert_eq!(count["input_tokens"], expected_count);
    let (status, response) = post_json(&mut app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.finish().await;
}

/// `/v1/messages/render` returns the tokens `/v1/messages` prefills for the same
/// body: system text with a billing header, thinking and effort, tools, tool
/// history and template kwargs all go through the route's own conversion.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_render_matches_the_prompt_messages_prefills() {
    let backend = hf_chat_backend(REASONING_TEMPLATE).await;
    let body = json!({"max_tokens": 2048, "stream": true,
        "system": "x-anthropic-billing-header: cc_version=1\nBe precise.",
        "thinking": {"type": "enabled", "budget_tokens": 1024}, "output_config": {"effort": "high"},
        "chat_template_kwargs": {"prompt_prefix": "history:"},
        "tools": [weather_tool()], "tool_choice": {"type": "none"},
        "messages": [{"role": "user", "content": "Hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "reason", "signature": "opaque-signature"},
                {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}]}]});

    let mut render_app = build_render_router(Arc::new(RenderState {
        model: "backend-model".to_string(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_string()]),
        max_model_len: None,
        text: TextRequestProcessor::new(Arc::new(FakeChatBackend::new()), u32::MAX),
        chat: ChatRequestProcessor::new(backend.clone(), MmInputFormat::for_test(), None),
        lora_modules: Vec::new(),
    }));
    let mut render_body = body.clone();
    render_body["model"] = json!("render-model");
    let (status, rendered) = post_json(&mut render_app, "/v1/messages/render", render_body).await;
    assert_eq!(status, StatusCode::OK, "{rendered}");
    assert_eq!(rendered["model"], "render-model");
    assert_eq!(rendered["stream"], true);
    assert_eq!(
        rendered["stream_options"],
        json!({"include_usage": true, "continuous_usage_stats": true})
    );
    assert_eq!(rendered["sampling_params"]["max_tokens"], 2048);
    let rendered_ids: Vec<u32> = serde_json::from_value(rendered["token_ids"].clone()).unwrap();
    assert_eq!(
        rendered_ids,
        token_ids(
            "history:high|true|system::Be precise.;user::Hi;assistant:reason:;get_weather(call_1);tool::sunny;call_1;"
        )
    );

    let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
        move |llm| ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend),
        move |request| assert_eq!(decode_prompt_token_ids(request).unwrap(), rendered_ids),
    )
    .await;
    let mut served_body = body;
    served_body["model"] = json!("Qwen/Qwen1.5-0.5B-Chat");
    let (status, response) = post_json(&mut app, "/v1/messages", served_body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.finish().await;
}

/// A final assistant turn that calls a tool is closed history, so its calls stay
/// in the prompt; only a turn with text alone is continued as a prefill.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_render_keeps_tool_calls_of_a_final_assistant_turn() {
    let backend = hf_chat_backend(REASONING_TEMPLATE).await;
    let mut render_app = build_render_router(Arc::new(RenderState {
        model: "backend-model".to_string(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_string()]),
        max_model_len: None,
        text: TextRequestProcessor::new(Arc::new(FakeChatBackend::new()), u32::MAX),
        chat: ChatRequestProcessor::new(backend, MmInputFormat::for_test(), None),
        lora_modules: Vec::new(),
    }));
    for (assistant, expected) in [
        (
            json!([{"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}]),
            "unset|unset|user::Weather?;assistant::Checking.;get_weather(call_1);",
        ),
        (
            json!([{"type": "text", "text": "Checking."}]),
            "unset|unset|user::Weather?;assistant::Checking.",
        ),
    ] {
        let body = json!({"model": "render-model", "max_tokens": 64,
            "tools": [weather_tool()], "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": assistant}]});
        let (status, rendered) = post_json(&mut render_app, "/v1/messages/render", body).await;
        assert_eq!(status, StatusCode::OK, "{rendered}");
        let rendered_ids: Vec<u32> = serde_json::from_value(rendered["token_ids"].clone()).unwrap();
        assert_eq!(rendered_ids, token_ids(expected), "{expected}");
    }
}

#[tokio::test]
async fn messages_render_forwards_stop_sequences() {
    let mut render_app = test_render_app();

    let (status, rendered) = post_json(
        &mut render_app,
        "/v1/messages/render",
        json!({
            "model": "render-model",
            "max_tokens": 64,
            "stop_sequences": ["END", "STOP"],
            "messages": [{"role": "user", "content": "Hi"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{rendered}");
    assert_eq!(rendered["sampling_params"]["stop"], json!(["END", "STOP"]));

    let (status, empty_rendered) = post_json(
        &mut render_app,
        "/v1/messages/render",
        json!({
            "model": "render-model",
            "max_tokens": 64,
            "stop_sequences": [],
            "messages": [{"role": "user", "content": "Hi"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{empty_rendered}");
    assert!(
        empty_rendered["sampling_params"]
            .as_object()
            .expect("sampling_params object")
            .get("stop")
            .is_none()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn thinking_controls_reach_renderer_and_engine() {
    let backend = hf_chat_backend(REASONING_TEMPLATE).await;
    for (thinking, effort, expected_controls, expected_budget) in [
        (
            json!({"type": "enabled", "budget_tokens": 1024}),
            json!("high"),
            "high|true",
            Some(1024),
        ),
        (
            json!({"type": "adaptive"}),
            json!(null),
            "unset|unset",
            None,
        ),
        (
            json!({"type": "disabled"}),
            json!("high"),
            "none|false",
            None,
        ),
        (
            json!({"type": "between_tools"}),
            json!("max"),
            "none|false",
            None,
        ),
    ] {
        let expected_tokens = token_ids(&format!("{expected_controls}|user::Hi;"));
        let backend = backend.clone();
        let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
            move |llm| ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend),
            move |request| {
                assert_eq!(decode_prompt_token_ids(request).unwrap(), expected_tokens);
                assert_eq!(
                    request.sampling_params.as_ref().unwrap().thinking_token_budget,
                    expected_budget
                );
            },
        )
        .await;
        let body = json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "max_tokens": 2048,
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": thinking, "output_config": {"effort": effort}});
        let (status, response) = post_json(&mut app, "/v1/messages", body).await;
        engine_task.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{response}");
    }
}

/// Disabled thinking lowers to `none` effort, which a template that rejects it
/// renders with the fallback effort on every Messages route.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn disabled_thinking_falls_back_when_the_template_rejects_none() {
    let backend = hf_chat_backend(concat!(
        "{% if reasoning_effort == 'none' %}",
        "{{ raise_exception('reasoning_effort=none is not supported') }}{% endif %}",
        "{{ reasoning_effort }}|{% for message in messages %}{{ message.role }}:{{ message.content }};{% endfor %}",
    ))
    .await;
    let expected = token_ids("low|user:Hi;");
    let body = json!({"max_tokens": 64, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Hi"}]});

    let mut render_app = build_render_router(Arc::new(RenderState {
        model: "backend-model".to_string(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_string()]),
        max_model_len: None,
        text: TextRequestProcessor::new(Arc::new(FakeChatBackend::new()), u32::MAX),
        chat: ChatRequestProcessor::new(backend.clone(), MmInputFormat::for_test(), None),
        lora_modules: Vec::new(),
    }));
    let mut render_body = body.clone();
    render_body["model"] = json!("render-model");
    let (status, rendered) = post_json(&mut render_app, "/v1/messages/render", render_body).await;
    assert_eq!(status, StatusCode::OK, "{rendered}");
    assert_eq!(rendered["token_ids"], json!(expected));

    let expected_count = expected.len();
    let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
        move |llm| ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend),
        move |request| assert_eq!(decode_prompt_token_ids(request).unwrap(), expected),
    )
    .await;
    let mut body = body;
    body["model"] = json!("Qwen/Qwen1.5-0.5B-Chat");
    let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert_eq!(count["input_tokens"], expected_count);
    let (status, response) = post_json(&mut app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_strip_billing_headers_only_from_system_instructions() {
    let header = "x-anthropic-billing-header: cch=123";
    let mut body = messages_request();
    body["system"] = json!([{"type": "text", "text": format!("{header}\nInstructions")}]);
    body["messages"] = json!([
        {"role": "system", "content": header},
        {"role": "user", "content": header},
    ]);
    let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::new()),
        move |request| {
            let prompt = token_ids(&format!("system: Instructions\nuser: {header}\nassistant:"));
            assert_eq!(decode_prompt_token_ids(request).unwrap(), prompt);
        },
    )
    .await;
    let (status, response) = post_json(&mut app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_report_text_and_stop_reason() {
    for (output, finish, min_tokens, text, expected, stop_sequence) in [
        (
            "Hello",
            EngineCoreFinishReason::Length,
            0,
            "Hello",
            "max_tokens",
            None,
        ),
        ("", EngineCoreFinishReason::Stop, 0, "", "end_turn", None),
        (
            "STOPHiSTOP",
            EngineCoreFinishReason::Length,
            4,
            "STOPHi",
            "stop_sequence",
            Some("STOP"),
        ),
    ] {
        let (mut app, engine_task) = test_app_with_stream_output_specs(vec![(
            bytes_to_token_ids(output.as_bytes()),
            Some(finish),
        )])
        .await;
        let (status, body) = post_json(
            &mut app,
            "/v1/messages",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat", "max_tokens": 10, "min_tokens": min_tokens, "stop_sequences": ["STOP"],
                "messages": [{"role": "user", "content": "Hi"}]
            }),
        )
        .await;
        engine_task.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["type"], "message");
        assert_eq!(body["role"], "assistant");
        assert_eq!(body["content"], json!([{"type": "text", "text": text}]));
        assert_eq!(body["stop_reason"], expected);
        assert_eq!(body.get("stop_sequence"), Some(&json!(stop_sequence)));
        assert_eq!(body["usage"]["output_tokens"], output.len());
        assert_eq!(body["usage"].get("output_tokens_details"), None);
    }
}

/// An app whose model has a context window of `max_model_len` tokens and whose
/// engine answers one request with `output`, cut at the `max_tokens` it was sent.
async fn app_with_context_window(
    max_model_len: usize,
    backend: FakeChatBackend,
    output: &str,
) -> (axum::Router, MockEngineTask) {
    let mut ready = default_ready_response();
    ready.max_model_len = max_model_len as u64;
    let mut output = token_ids(output);
    let (state, engine_task) = test_admin_state_with_backend_and_engine_script(
        ready,
        Arc::new(backend),
        |state| state,
        move |dealer, push| {
            boxed_test_future(async move {
                let request = decode_add_request(&recv_engine_message(dealer).await);
                output.truncate(request.sampling_params.as_ref().unwrap().max_tokens as usize);
                send_outputs(
                    push,
                    engine_outputs_for_request(
                        &request.request_id,
                        vec![(output, Some(EngineCoreFinishReason::Length))],
                    ),
                )
                .await;
            })
        },
    )
    .await;
    (build_router(state), engine_task)
}

/// Claude Code compacts the conversation when an error matches
/// `prompt is too long[^0-9]*(\d+)\s*tokens?\s*>\s*(\d+)`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn prompts_over_the_context_window_are_reported_like_anthropic() {
    let prompt_len = token_ids("user: Hi\nassistant:").len();
    let mut errors = Vec::new();
    // The second window holds the prompt but no output token.
    for max_model_len in [prompt_len - 1, prompt_len] {
        let (mut app, _engine_task) =
            app_with_context_window(max_model_len, FakeChatBackend::new(), "").await;
        for stream in [false, true] {
            let mut body = messages_request();
            body["max_tokens"] = json!(1);
            body["stream"] = json!(stream);
            let (status, error) = post_json(&mut app, "/v1/messages", body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
            errors.push(error.to_string());
        }
    }
    expect_test::expect![[r#"
        {"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 19 tokens > 18 maximum"}}
        {"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 19 tokens > 18 maximum"}}
        {"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 19 tokens > 18 maximum"}}
        {"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 19 tokens > 18 maximum"}}"#]].assert_eq(&errors.join("\n"));
}

/// Output cut by the context window has its own stop reason. `max_tokens` means
/// that the reply used up the limit of the request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_tell_a_full_context_window_from_max_tokens() {
    let prompt_len = token_ids("user: Hi\nassistant:").len();
    for (room, max_tokens, output_tokens, stop_reason) in [
        (8, 9, 8, "model_context_window_exceeded"),
        (8, 8, 8, "max_tokens"),
        (8, 7, 7, "max_tokens"),
    ] {
        for stream in [false, true] {
            let (app, engine_task) =
                app_with_context_window(prompt_len + room, FakeChatBackend::new(), "a long answer")
                    .await;
            let mut body = messages_request();
            body["max_tokens"] = json!(max_tokens);
            body["stream"] = json!(stream);
            let response = call_messages(&app, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            engine_task.await.unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            let (stop, usage) = if stream {
                let events = sse_json_payloads(text);
                let delta = &events[events.len() - 2];
                (
                    delta["delta"]["stop_reason"].clone(),
                    delta["usage"].clone(),
                )
            } else {
                let message: serde_json::Value = serde_json::from_str(text).unwrap();
                (message["stop_reason"].clone(), message["usage"].clone())
            };
            assert_eq!(stop, stop_reason, "stream={stream}: {text}");
            assert_eq!(usage["output_tokens"], output_tokens);
        }
    }
}

/// A tool call cut by the context window comes back with an empty input, like
/// one cut by `max_tokens`, instead of failing the request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn context_window_keeps_truncated_tool_calls() {
    let backend = || FakeChatBackend::with_model_id("moonshotai/Kimi-K2.5");
    let mut body = messages_request();
    body["tools"] = json!([weather_tool()]);
    let (mut app, _engine_task) =
        test_app_with_backend_and_stream_output_specs(Arc::new(backend()), Vec::new()).await;
    let mut count_body = body.clone();
    count_body.as_object_mut().unwrap().remove("max_tokens");
    let (_, count) = post_json(&mut app, "/v1/messages/count_tokens", count_body).await;
    let prompt_len = count["input_tokens"].as_u64().unwrap() as usize;
    let output = KIMI_OUTPUT_WITH_TRUNCATED_TOOL_CALL;

    let max_model_len = prompt_len + token_ids(output).len();
    let (mut app, engine_task) = app_with_context_window(max_model_len, backend(), output).await;
    body["max_tokens"] = json!(max_model_len);
    let (status, message) = post_json(&mut app, "/v1/messages", body).await;
    engine_task.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{message}");
    assert_eq!(message["stop_reason"], "model_context_window_exceeded");
    assert_eq!(message["content"][1]["name"], "get_weather");
    assert_eq!(message["content"][1]["input"], json!({}));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_preserve_reasoning_blocks_and_usage() {
    for (output, finish, expected_stop, expected_text) in [
        (
            "<think>reason</think>answer!",
            EngineCoreFinishReason::Stop,
            "end_turn",
            Some("answer"),
        ),
        (
            "<think>unfinished",
            EngineCoreFinishReason::Length,
            "max_tokens",
            None,
        ),
    ] {
        let output_ids = token_ids(output);
        let output_tokens = output_ids.len();
        let (mut app, engine_task) = test_app_with_backend_and_stream_output_specs(
            Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
            vec![(output_ids, Some(finish))],
        )
        .await;
        let (status, mut body) = post_json(
            &mut app,
            "/v1/messages",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat", "max_tokens": 64,
                "messages": [{"role": "user", "content": "Hi"}]
            }),
        )
        .await;
        engine_task.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{body}");
        let signature = body["content"][0]["signature"].as_str().unwrap();
        assert!(!signature.is_empty());
        body["content"][0]["signature"] = json!("<signature>");
        let thinking = if expected_text.is_some() {
            "reason"
        } else {
            "unfinished"
        };
        let mut expected = vec![json!({"type": "thinking",
            "thinking": thinking,
            "signature": "<signature>"})];
        if let Some(text) = expected_text {
            expected.push(json!({"type": "text", "text": text}));
        }
        assert_eq!(body["content"], json!(expected));
        assert_eq!(body["stop_reason"], expected_stop);
        assert_eq!(body["stop_sequence"], json!(null));
        assert_eq!(body["usage"]["output_tokens"], output_tokens);
        assert_eq!(
            body["usage"]["output_tokens_details"],
            json!({"thinking_tokens": thinking.len()})
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_logs_completion_only_after_tool_arguments_are_decoded() {
    for (arguments, expected_status) in [
        (r#"{"city":"Paris"}"#, StatusCode::OK),
        (r#"{"city":}"#, StatusCode::INTERNAL_SERVER_ERROR),
    ] {
        let output = format!(
            "Checking the weather. <|tool_calls_section_begin|>\
             <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>\
             {arguments}<|tool_call_end|><|tool_calls_section_end|>"
        );
        let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
            b"engine-messages-log-outputs",
            vec![
                (token_ids(&output), None),
                (vec![], Some(EngineCoreFinishReason::Stop)),
            ],
            Arc::new(FakeChatBackend::with_model_id("moonshotai/Kimi-K2.5")),
        )
        .await;
        let mut app = build_router(Arc::new(
            AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
                .with_api_server_options(log_outputs(crate::config::OutputLogging::Complete)),
        ));
        let mut request = messages_request();
        request["tools"] = json!([weather_tool()]);
        let capture = OutputLogCapture::start();
        let (status, response) = post_json(&mut app, "/v1/messages", request).await;
        engine_task.await.unwrap();

        assert_eq!(status, expected_status, "{response}");
        let output_logs = capture.lines();
        if status == StatusCode::OK {
            assert_eq!(response["content"][1]["input"], json!({"city": "Paris"}));
            assert!(
                output_logs.contains("Checking the weather."),
                "{output_logs}"
            );
        } else {
            assert_eq!(response["type"], "error");
            assert_eq!(response["error"]["type"], "api_error");
            assert_eq!(
                response["error"]["message"],
                "Model returned invalid tool arguments"
            );
            assert!(output_logs.is_empty(), "{output_logs}");
        }
    }
}

const KIMI_OUTPUT_WITH_TRUNCATED_TOOL_CALL: &str = concat!(
    "<|tool_calls_section_begin|>",
    "<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>",
    r#"{"city":"Paris"}"#,
    "<|tool_call_end|>",
    "<|tool_call_begin|>functions.get_weather:1<|tool_call_argument_begin|>",
    r#"{"city":"#,
);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn truncated_tool_calls_preserve_ids_and_stop_reason() {
    const STOP_SEQUENCE: &str = "CUT_HERE";
    for (streaming, stop_sequence, stop_reason) in [
        (false, None, "max_tokens"),
        (false, Some(STOP_SEQUENCE), "stop_sequence"),
        (true, Some(STOP_SEQUENCE), "stop_sequence"),
    ] {
        let mut output = KIMI_OUTPUT_WITH_TRUNCATED_TOOL_CALL.to_owned();
        if let Some(stop) = stop_sequence {
            output.push_str(stop);
        }
        let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
            Arc::new(FakeChatBackend::with_model_id("moonshotai/Kimi-K2.5")),
            vec![(token_ids(&output), Some(EngineCoreFinishReason::Length))],
        )
        .await;
        let mut request_body = messages_request();
        request_body["tools"] = json!([weather_tool()]);
        if let Some(stop) = stop_sequence {
            request_body["stop_sequences"] = json!([stop]);
        }
        request_body["stream"] = json!(streaming);
        let response = call_messages(&app, request_body).await;
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        engine_task.await.unwrap();
        let response_body = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(
            status,
            StatusCode::OK,
            "stream={streaming}: {response_body}"
        );

        if streaming {
            let events = sse_json_payloads(response_body);
            let tool_call_ids: Vec<_> = events
                .iter()
                .filter_map(|event| event["content_block"]["id"].as_str())
                .collect();
            assert_eq!(
                tool_call_ids,
                ["functions.get_weather:0", "functions.get_weather:1"]
            );
            let arguments_for_block = |block_index| {
                events
                    .iter()
                    .filter(|event| event["index"] == block_index)
                    .filter_map(|event| event["delta"]["partial_json"].as_str())
                    .collect::<String>()
            };
            assert_eq!(arguments_for_block(0), r#"{"city":"Paris"}"#);
            assert_eq!(arguments_for_block(1), r#"{"city":"#);
            let terminal_delta = &events[events.len() - 2]["delta"];
            assert_eq!(terminal_delta["stop_reason"], stop_reason);
            assert_eq!(terminal_delta["stop_sequence"], json!(stop_sequence));
            assert_eq!(events.last().unwrap()["type"], "message_stop");
        } else {
            let message: serde_json::Value = serde_json::from_str(response_body).unwrap();
            assert_eq!(message["stop_reason"], stop_reason);
            assert_eq!(message["stop_sequence"], json!(stop_sequence));
            assert_eq!(
                message["content"],
                json!([
                    {"type": "tool_use", "id": "functions.get_weather:0", "name": "get_weather", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "functions.get_weather:1", "name": "get_weather", "input": {}}
                ])
            );
        }
    }
}

const KIMI_OUTPUT_WITH_TWO_TOOL_CALLS: &str = concat!(
    "<|tool_calls_section_begin|>",
    "<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>",
    r#"{"city":"Paris"}"#,
    "<|tool_call_end|>",
    "<|tool_call_begin|>functions.get_weather:1<|tool_call_argument_begin|>",
    r#"{"city":"Rome"}"#,
    "<|tool_call_end|>",
    "<|tool_calls_section_end|>",
);

/// Like Python, which declares `disable_parallel_tool_use` as `bool | None`,
/// an explicit `null` means the same as omitting it: parallel tool calls stay
/// allowed. Only `true` limits the response to one tool call.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_treat_null_disable_parallel_tool_use_as_omitted() {
    for (disable_parallel_tool_use, expected_tool_calls) in [
        (None, 2),
        (Some(json!(null)), 2),
        (Some(json!(false)), 2),
        (Some(json!(true)), 1),
    ] {
        let (mut app, engine_task) = test_app_with_backend_and_stream_output_specs(
            Arc::new(FakeChatBackend::with_model_id("moonshotai/Kimi-K2.5")),
            vec![(
                token_ids(KIMI_OUTPUT_WITH_TWO_TOOL_CALLS),
                Some(EngineCoreFinishReason::Stop),
            )],
        )
        .await;
        let mut body = messages_request();
        body["tools"] = json!([weather_tool()]);
        body["tool_choice"] = json!({"type": "auto"});
        if let Some(value) = disable_parallel_tool_use.clone() {
            body["tool_choice"]["disable_parallel_tool_use"] = value;
        }
        let (status, response) = post_json(&mut app, "/v1/messages", body).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{disable_parallel_tool_use:?}: {response}"
        );
        engine_task.await.unwrap();
        let tool_calls = response["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|block| block["type"] == "tool_use")
            .count();
        assert_eq!(
            tool_calls, expected_tool_calls,
            "{disable_parallel_tool_use:?}: {response}"
        );
    }

    let (mut app, _engine_task) = test_app().await;
    let mut body = messages_request();
    body["tools"] = json!([weather_tool()]);
    body["tool_choice"] = json!({"type": "auto", "disable_parallel_tool_use": null});
    let (status, response) = post_json(&mut app, "/v1/messages/count_tokens", body).await;
    assert_eq!(status, StatusCode::OK, "count_tokens null: {response}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streams_thinking_and_tools_in_order_with_named_events() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        weather_tool_call_output_specs(),
    )
    .await;
    let mut body = messages_request();
    body["stream"] = json!(true);
    body["tools"] = json!([weather_tool()]);
    let response = call_messages(&app, body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    engine_task.await.unwrap();
    let sse = std::str::from_utf8(&bytes).unwrap();
    let payloads = sse_json_payloads(sse);
    let event_names: Vec<_> = sse.lines().filter_map(|line| line.strip_prefix("event: ")).collect();
    assert_eq!(
        event_names,
        payloads
            .iter()
            .map(|payload| payload["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
    );
    assert!(!sse.contains("[DONE]"));
    assert_eq!(payloads[0]["message"]["stop_reason"], json!(null));
    assert_eq!(payloads[0]["message"]["content"], json!([]));
    assert_eq!(
        payloads[0]["message"]["usage"].get("output_tokens_details"),
        None
    );
    let signature = payloads
        .iter()
        .position(|payload| payload["delta"]["type"] == "signature_delta")
        .unwrap();
    assert_eq!(payloads[signature]["index"], 0);
    assert!(!payloads[signature]["delta"]["signature"].as_str().unwrap().is_empty());
    let thinking: String = payloads[..signature]
        .iter()
        .filter_map(|payload| payload["delta"]["thinking"].as_str())
        .collect();
    assert_eq!(thinking, "Need tool.");
    assert_eq!(
        payloads[signature + 1],
        json!({"type": "content_block_stop", "index": 0})
    );
    let tool = &payloads[signature + 2];
    assert_eq!(tool["index"], 1);
    assert_eq!(tool["content_block"]["type"], "tool_use");
    assert_eq!(tool["content_block"]["name"], "get_weather");
    assert!(!tool["content_block"]["id"].as_str().unwrap().is_empty());
    let args: String = payloads
        .iter()
        .filter(|payload| payload["index"] == 1 && payload["delta"]["type"] == "input_json_delta")
        .map(|payload| payload["delta"]["partial_json"].as_str().unwrap())
        .collect();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&args).unwrap(),
        json!({"city":"Paris"})
    );
    let terminal = &payloads[payloads.len() - 2];
    assert_eq!(terminal["delta"]["stop_reason"], "tool_use");
    let expected_tokens: usize =
        weather_tool_call_output_specs().iter().map(|(tokens, _)| tokens.len()).sum();
    assert_eq!(terminal["usage"]["output_tokens"], expected_tokens);
    assert_eq!(
        terminal["usage"]["output_tokens_details"],
        json!({"thinking_tokens": thinking.len()})
    );
    assert_eq!(event_names.last(), Some(&"message_stop"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_reports_prefill_usage_and_aborts_on_disconnect() {
    let (state, engine_task) = test_admin_state_with_backend_and_engine_script(
        default_ready_response(),
        Arc::new(FakeChatBackend::new()),
        |state| {
            state.with_api_server_options(ApiServerOptions {
                enable_prompt_tokens_details: true,
                ..Default::default()
            })
        },
        move |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                let prefill_output = EngineCoreOutput {
                    prefill_stats: Some(Box::new(PrefillStats {
                        num_cached_tokens: 2,
                        num_cache_creation_tokens: 3,
                        ..Default::default()
                    })),
                    ..request_output(&request.request_id, token_ids("a"), None)
                };
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![prefill_output],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
                let abort = recv_engine_message(dealer).await;
                assert_eq!(abort[0].as_ref(), &[0x01]);
                let ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                assert_eq!(ids, [request.request_id]);
            })
        },
    )
    .await;
    let app = build_router(state);
    let mut request = messages_request();
    request["stream"] = json!(true);
    let response = call_messages(&app, request).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.into_body().into_data_stream();
    let start = tokio::time::timeout(Duration::from_secs(3), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let start = std::str::from_utf8(&start).unwrap();
    assert!(start.starts_with("event: message_start\n"), "{start}");
    let start_events = sse_json_payloads(start);
    assert_eq!(
        start_events[0]["message"]["usage"],
        json!({
            "input_tokens": token_ids("user: Hi\nassistant:").len() - 5,
            "output_tokens": 0,
            "cache_read_input_tokens": 2,
            "cache_creation_input_tokens": 3,
        })
    );
    drop(stream);
    tokio::time::timeout(Duration::from_secs(3), engine_task.finish())
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_error_uses_anthropic_envelope_and_ends_the_stream() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::new()),
        vec![(vec![UNKNOWN_DECODE_TOKEN_ID], None)],
    )
    .await;
    let mut body = messages_request();
    body["stream"] = json!(true);
    let response = call_messages(&app, body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    engine_task.await.unwrap();
    let sse = std::str::from_utf8(&bytes).unwrap();
    assert!(sse.contains("event: error\n"), "{sse}");
    assert!(!sse.contains("event: message_stop"), "{sse}");
    assert_eq!(
        sse_json_payloads(sse).last().unwrap()["error"]["type"],
        "api_error"
    );
}

/// Like chat completions, a tool-call-only reply is logged as its tool calls,
/// and a stream logs each delta under `--enable-log-deltas`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_messages_tool_calls_and_stream_deltas() {
    let mut logs = Vec::new();
    for stream in [false, true] {
        let mut body = messages_request();
        body["tools"] = json!([weather_tool()]);
        body["stream"] = json!(stream);
        logs.push(
            output_logs_for_request(
                log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
                weather_tool_call_output_specs(),
                "/v1/messages",
                body,
            )
            .await,
        );
    }
    expect_test::expect![[r#"
        DEBUG message=generated response details token_ids=[61441, 78, 101, 101, 100, 32, 116, 111, 111, 108, 46, 61442, 60, 116, 111, 111, 108, 95, 99, 97, 108, 108, 62, 10, 123, 34, 110, 97, 109, 101, 34, 58, 34, 103, 101, 116, 95, 119, 101, 97, 116, 104, 101, 114, 34, 44, 32, 34, 97, 114, 103, 117, 109, 101, 110, 116, 115, 34, 58, 123, 34, 99, 105, 116, 121, 34, 58, 34, 80, 97, 114, 105, 115, 34, 125, 125, 10, 60, 47, 116, 111, 111, 108, 95, 99, 97, 108, 108, 62]
        INFO message=generated response output="[tool_calls: get_weather({\"city\":\"Paris\"})]" finish_reason="tool_use"
        ---
        DEBUG message=generated response details stream="delta" token_ids=[61441, 78, 101, 101, 100, 32, 116, 111, 111, 108, 46, 61442]
        INFO message=generated response stream="delta" output="[reasoning: Need tool.]"
        DEBUG message=generated response details stream="delta" token_ids=[34, 97, 114, 103, 117, 109, 101, 110, 116, 115, 34, 58, 123, 34, 99, 105, 116, 121, 34, 58, 34, 80, 97, 114, 105, 115, 34, 125, 125, 10, 60, 47, 116, 111, 111, 108, 95, 99, 97, 108, 108, 62]
        INFO message=generated response stream="delta" output="[tool_calls: {\"city\":\"Paris\"}]" finish_reason="tool_use"
        INFO message=generated response stream="complete" output="[tool_calls: get_weather({\"city\":\"Paris\"})]" finish_reason="tool_use""#]].assert_eq(&logs.join("\n---\n"));
}

/// The template prints the up-front list, which holds every tool, then each
/// message with the tools it carries.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_attach_added_tools_to_their_system_message() {
    let backend = hf_chat_backend(concat!(
        "{% macro names(tools) %}{% for t in tools or [] %}{{ t.function.name }}",
        "{% if t.function.description %}({{ t.function.description }}){% endif %}",
        "{% if t.function.defer_loading %}?{% endif %},{% endfor %}{% endmacro %}",
        "{{ names(tools) }}|{% for m in messages %}",
        "{{ 'system' if m.role == 'developer' else m.role }}:{{ m.content }}[{{ names(m.tools) }}];",
        "{% endfor %}",
    ))
    .await;
    let mut app = build_render_router(Arc::new(RenderState {
        model: "backend-model".to_owned(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_owned()]),
        max_model_len: None,
        text: TextRequestProcessor::new(Arc::new(FakeChatBackend::new()), u32::MAX),
        chat: ChatRequestProcessor::new(backend, MmInputFormat::for_test(), None),
        lora_modules: Vec::new(),
    }));

    let text = |text: &str| json!({"type": "text", "text": text});
    let reference = |name: &str| {
        json!({"type": "tool_addition", "cache_control": {"type": "ephemeral"},
            "tool": {"type": "tool_reference", "name": name}})
    };
    let definition = |name: &str, description: &str| {
        json!({"type": "tool_addition", "tool": {"type": "tool_definition", "definition":
            {"name": name, "description": description, "input_schema": {}}}})
    };
    for (first, second, expected) in [
        // A deferred tool named by reference is loaded at the message.
        (
            json!([text("New."), reference("search")]),
            json!("Go."),
            "get_weather,search,|user:Hi[];system:New.[search,];system:Go.[];",
        ),
        // A tool given by value, next to one by reference, without text.
        (
            json!([definition("lookup", "v1"), reference("search")]),
            json!("Go."),
            "get_weather,lookup(v1),search,|user:Hi[];system:[lookup(v1),search,];system:Go.[];",
        ),
        // Naming a loaded tool changes nothing.
        (
            json!([reference("get_weather")]),
            json!([text("Go."), reference("get_weather")]),
            "get_weather,search?,|user:Hi[];system:Go.[];",
        ),
        // The latest definition of a name wins, wherever the earlier one was.
        (
            json!([definition("lookup", "v1")]),
            json!([definition("lookup", "v2"), definition("get_weather", "v2")]),
            "search?,lookup(v2),get_weather(v2),|user:Hi[];system:[lookup(v2),get_weather(v2),];",
        ),
    ] {
        let body = json!({"model": "render-model", "max_tokens": 1,
            "tools": [weather_tool(), {"name": "search", "input_schema": {}, "defer_loading": true}],
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "Hi"},
                {"role": "system", "content": first}, {"role": "system", "content": second}]});
        let (status, rendered) = post_json(&mut app, "/v1/messages/render", body).await;
        assert_eq!(status, StatusCode::OK, "{rendered}");
        let rendered: Vec<u32> = serde_json::from_value(rendered["token_ids"].clone()).unwrap();
        assert_eq!(
            fake_chat_tokenizer().decode(&rendered, false).unwrap(),
            expected
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_reject_invalid_tool_changes() {
    let (mut app, _engine_task) = test_app().await;
    let reference = json!({"type": "tool_reference", "name": "unknown"});
    let definition = json!({"type": "tool_definition", "definition": weather_tool()});
    for (role, block, expected_error) in [
        (
            "system",
            json!({"type": "tool_addition", "tool": {"type": "tool_reference"}}),
            "missing field `name`",
        ),
        (
            "system",
            json!({"type": "tool_addition", "tool": reference}),
            "'unknown', which is not declared",
        ),
        (
            "system",
            json!({"type": "tool_removal", "tool": reference}),
            "unknown variant `tool_removal`",
        ),
        (
            "user",
            json!({"type": "tool_addition", "tool": definition}),
            "unknown variant `tool_addition`",
        ),
    ] {
        let mut body = messages_request();
        body["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role": role, "content": [block]}));
        let (status, response) = post_json(&mut app, "/v1/messages/count_tokens", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
        let message = response["error"]["message"].as_str().unwrap();
        assert!(message.contains(expected_error), "{message}");
    }
}
