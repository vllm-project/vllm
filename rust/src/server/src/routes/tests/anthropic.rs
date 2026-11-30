// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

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
async fn messages_forwards_watermarking_and_custom_args_to_engine() {
    let custom_args = json!({"session_id": "body-session", "example_arg": ["label", 42, 0.5]});
    for (session_header, expected_session) in [
        (None, "body-session"),
        (Some("header-session"), "header-session"),
    ] {
        let mut body = messages_request();
        body["watermarking"] = json!(false);
        body["vllm_xargs"] = custom_args.clone();
        let expected_custom_args = custom_args.clone();
        let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
            Arc::new(FakeChatBackend::new()),
            move |request| {
                let sampling_params = request.sampling_params.as_ref().unwrap();
                assert!(!sampling_params.watermarking);
                assert_eq!(json!(sampling_params.extra_args), expected_custom_args);
                assert_eq!(request.session_id.as_deref(), Some(expected_session));
            },
        )
        .await;
        let mut request = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json");
        if let Some(session_header) = session_header {
            request = request.header("X-Session-ID", session_header);
        }
        let response = app.call(request.body(Body::from(body.to_string())).unwrap()).await.unwrap();
        let status = response.status();
        let response_body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(status, StatusCode::OK, "{response_body:?}");
        engine_task.await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_rejects_invalid_and_reserved_custom_args_before_engine_submission() {
    let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::new()),
        |request| assert!(request.sampling_params.as_ref().unwrap().extra_args.is_none()),
    )
    .await;
    for (custom_args, error_message) in [
        (json!({"example_arg": [true]}), "must be strings or numbers"),
        (
            json!({"kv_transfer_params": "reserved"}),
            "kv_transfer_params",
        ),
        (
            json!({"ec_transfer_params": "reserved"}),
            "ec_transfer_params",
        ),
    ] {
        let mut body = messages_request();
        body["vllm_xargs"] = custom_args;
        let (status, response) = post_json(&mut app, "/v1/messages", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
        assert_eq!(response["error"]["type"], "invalid_request_error");
        assert!(
            response["error"]["message"].as_str().unwrap().contains(error_message),
            "{response}"
        );
    }
    let (status, response) = post_json(&mut app, "/v1/messages", messages_request()).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.await.unwrap();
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
    assert_eq!(event_names.last(), Some(&"message_stop"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streamed_messages_reports_cache_usage_before_generation_finishes() {
    let (allow_finish, wait_for_start) = tokio::sync::oneshot::channel();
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
                wait_for_start.await.unwrap();
                send_outputs(
                    push,
                    engine_outputs_for_request(
                        &request.request_id,
                        vec![(token_ids("!"), Some(EngineCoreFinishReason::Stop))],
                    ),
                )
                .await;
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
    allow_finish.send(()).unwrap();
    let mut rest = Vec::new();
    while let Some(chunk) = stream.next().await {
        rest.extend_from_slice(&chunk.unwrap());
    }
    engine_task.finish().await;
    let start_events = sse_json_payloads(start);
    let start_usage = &start_events[0]["message"]["usage"];
    let events = sse_json_payloads(std::str::from_utf8(&rest).unwrap());
    let finish = &events[events.len() - 2]["usage"];
    assert_eq!(
        start_usage,
        &json!({
            "input_tokens": token_ids("user: Hi\nassistant:").len() - 5,
            "output_tokens": 0,
            "cache_read_input_tokens": 2,
            "cache_creation_input_tokens": 3,
        })
    );
    assert_eq!(finish["cache_read_input_tokens"], 2);
    assert_eq!(finish["cache_creation_input_tokens"], 3);
    assert_eq!(
        finish["input_tokens"],
        token_ids("user: Hi\nassistant:").len() - 5
    );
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
async fn count_tokens_accepts_tool_call_history() {
    let (mut app, _engine_task) = test_app().await;
    let body = json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "tools": [weather_tool()], "messages": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1"}]}
    ]});
    let (status, response) = post_json(&mut app, "/v1/messages/count_tokens", body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert!(response["input_tokens"].as_u64().unwrap() > 0);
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn dropping_the_messages_stream_aborts_the_engine_request() {
    let (state, engine_task) =
        test_admin_state_with_ready_and_engine_script(default_ready_response(), |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                let output = engine_outputs_for_request(
                    &request.request_id,
                    vec![(token_ids("hello"), None)],
                );
                send_outputs(push, output).await;
                let abort = recv_engine_message(dealer).await;
                assert_eq!(abort[0].as_ref(), &[0x01]);
                let ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
                assert_eq!(ids, [request.request_id]);
            })
        })
        .await;
    let app = build_router(state);
    let mut body = messages_request();
    body["stream"] = json!(true);
    let response = call_messages(&app, body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let start = tokio::time::timeout(Duration::from_secs(3), body.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(std::str::from_utf8(&start).unwrap().contains("event: message_start"));
    drop(body);
    tokio::time::timeout(Duration::from_secs(3), engine_task)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_text_generation_reports_content_and_stop() {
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
            "HelloSTOP",
            EngineCoreFinishReason::Length,
            0,
            "Hello",
            "stop_sequence",
            Some("STOP"),
        ),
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
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_assistant_prefix_count_matches_generation_without_echo() {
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
    let (status, response) = post_json(&mut app, "/v1/messages", input.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
    assert_eq!(response["error"]["type"], "invalid_request_error");
    let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", input.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    // The fixture renderer appends `assistant:` only for a new turn.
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
async fn anthropic_errors_cover_extraction_and_counting() {
    let (mut app, _engine_task) = test_app().await;
    for (uri, body, status, kind) in [
        (
            "/v1/messages",
            "{".to_owned(),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
        ),
        (
            "/v1/messages/count_tokens",
            "{".to_owned(),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
        ),
        (
            "/v1/messages/count_tokens",
            json!({"model": "missing", "messages": [{"role":"user","content":"Hi"}]}).to_string(),
            StatusCode::NOT_FOUND,
            "not_found_error",
        ),
        (
            "/v1/messages/count_tokens",
            json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "messages": [
                {"role": "user", "content": [{"type": "document", "source": {}}]}
            ]})
            .to_string(),
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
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
        assert!(value["error"].get("code").is_none());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_reasoning_output_preserves_blocks_and_usage() {
    // The decoder removes the terminal stop token ('!') from visible content.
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
        let mut expected = vec![json!({"type": "thinking",
            "thinking": if expected_text.is_some() { "reason" } else { "unfinished" },
            "signature": "<signature>"})];
        if let Some(text) = expected_text {
            expected.push(json!({"type": "text", "text": text}));
        }
        assert_eq!(body["content"], json!(expected));
        assert_eq!(body["stop_reason"], expected_stop);
        assert_eq!(body["stop_sequence"], json!(null));
        assert_eq!(body["usage"]["output_tokens"], output_tokens);
    }
}

const ANTHROPIC_REASONING_TEMPLATE: &str = concat!(
    "{{ prompt_prefix | default('') }}",
    "{{ reasoning_effort | default('unset') }}|",
    "{% if enable_thinking is defined %}{{ enable_thinking | tojson }}{% else %}unset{% endif %}|",
    "{% for message in messages %}{{ message.role }}:{{ message.reasoning or '' }}:{{ message.content }};{% endfor %}",
);

async fn anthropic_hf_backend(chat_template: &str) -> vllm_chat::DynChatBackend {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
    fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({
            "chat_template": chat_template
        })
        .to_string(),
    )
    .unwrap();
    let files = vllm_text::backend::hf::ResolvedModelFiles::new(dir.path().to_str().unwrap(), None)
        .await
        .unwrap();
    Arc::new(
        vllm_chat::HfChatBackend::from_resolved_model_files(
            files,
            "test-model".into(),
            vllm_chat::LoadModelBackendsOptions {
                language_model_only: true,
                ..Default::default()
            },
            Arc::new(fake_chat_tokenizer()),
        )
        .unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_replays_thinking_without_signatures_or_redacted_data() {
    let expected = token_ids("history:unset|unset|user::Hi;assistant:reason:answer;user::Next;");
    let expected_count = expected.len();
    let backend = anthropic_hf_backend(ANTHROPIC_REASONING_TEMPLATE).await;
    let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
        move |llm| ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend),
        move |request| assert_eq!(decode_prompt_token_ids(request).unwrap(), expected),
    )
    .await;
    let body = json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "max_tokens": 64,
        "chat_template_kwargs": {"prompt_prefix": "history:"},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        "messages": [{"role": "user", "content": "Hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "reason", "signature": "opaque-signature"},
                {"type": "text", "text": "answer"},
                {"type": "redacted_thinking", "data": "opaque-data"}
            ]},
            {"role": "user", "content": "Next"}]});
    let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert_eq!(count["input_tokens"], expected_count);
    let (status, response) = post_json(&mut app, "/v1/messages", body).await;
    engine_task.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{response}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_thinking_controls_reach_renderer_and_engine() {
    let backend = anthropic_hf_backend(ANTHROPIC_REASONING_TEMPLATE).await;
    for (thinking, effort, disabled_reasoning_override, expected_controls, expected_budget) in [
        (
            json!({"type": "enabled", "budget_tokens": 1024}),
            json!("high"),
            None,
            "xhigh|true",
            Some(1024),
        ),
        (
            json!({"type": "adaptive"}),
            json!(null),
            None,
            "unset|unset",
            None,
        ),
        (
            json!({"type": "disabled"}),
            json!("high"),
            None,
            "none|false",
            None,
        ),
        (
            json!({"type": "between_tools"}),
            json!("max"),
            None,
            "none|false",
            None,
        ),
        (
            json!({"type": "disabled"}),
            json!("max"),
            Some("low"),
            "low|true",
            None,
        ),
    ] {
        let expected_tokens = token_ids(&format!("{expected_controls}|user::Hi;"));
        let expected_count = expected_tokens.len();
        let backend = backend.clone();
        let mut reasoning_effort_map = HashMap::from([("high".into(), "xhigh".into())]);
        if let Some(mapped_effort) = disabled_reasoning_override {
            reasoning_effort_map.insert("none".into(), mapped_effort.into());
            reasoning_effort_map.insert("low".into(), "max".into());
        }
        let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
            move |llm| {
                ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend)
                    .with_reasoning_effort_map(reasoning_effort_map)
            },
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
        let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{count}");
        assert_eq!(count["input_tokens"], expected_count);
        let (status, response) = post_json(&mut app, "/v1/messages", body).await;
        engine_task.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{response}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_uses_minimum_effort_when_harmony_cannot_disable_thinking() {
    let renderer = Arc::new(
        vllm_chat::HarmonyChatRenderer::with_options(Default::default(), "2026-01-01", false)
            .unwrap(),
    );
    let mut expected_request = ChatRequest::for_test();
    expected_request.messages = vec![ChatMessage::user("Hi")];
    expected_request.chat_options.reasoning_effort = Some("low".into());
    let expected_tokens =
        renderer.render(&expected_request).unwrap().prompt.into_token_ids().unwrap();
    let expected_count = expected_tokens.len();
    let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::with_chat_renderer(renderer)),
        move |request| {
            assert_eq!(decode_prompt_token_ids(request).unwrap(), expected_tokens);
        },
    )
    .await;
    let mut request = messages_request();
    request["thinking"] = json!({"type": "disabled"});
    let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", request.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert_eq!(count["input_tokens"], expected_count);
    let (status, response) = post_json(&mut app, "/v1/messages", request).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn anthropic_request_validation_for_generation_and_counting() {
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
async fn anthropic_inline_system_falls_back_when_required() {
    let body = json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "max_tokens": 16, "system": "Base",
    "messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Answer"},
        {"role": "system", "content": "Reminder"},
        {"role": "user", "content": "Next"}
    ]});
    for (template, expected) in [
        (
            "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}",
            "system:Reminder;user:Next;",
        ),
        (
            "{% for m in messages %}{% if m.role == 'system' and not loop.first %}{{ raise_exception('System must be first') }}{% endif %}{{ m.role }}:{{ m.content }};{% endfor %}",
            "user:Reminder\n\nNext;",
        ),
    ] {
        let expected = token_ids(&format!("system:Base;user:Hi;assistant:Answer;{expected}"));
        let expected_count = expected.len();
        let backend = anthropic_hf_backend(template).await;
        let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
            move |llm| ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend),
            move |request| assert_eq!(decode_prompt_token_ids(request).unwrap(), expected),
        )
        .await;
        let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{count}");
        assert_eq!(count["input_tokens"], expected_count);
        let (status, response) = post_json(&mut app, "/v1/messages", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{response}");
        engine_task.await.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_strip_billing_headers_only_from_system_instructions() {
    let header = "x-anthropic-billing-header: cch=123";
    let body = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "max_tokens": 16,
        "system": [{"type": "text", "text": format!("{header}\nBase\nKeep this line too.")}],
        "messages": [
            {"role": "user", "content": header},
            {"role": "assistant", "content": "Answer"},
            {"role": "system", "content": header},
            {"role": "system", "content": format!("{header}\r\nReminder")},
            {"role": "user", "content": "Next"}
        ]
    });
    let expected = token_ids(&format!(
        "system:Base\nKeep this line too.;user:{header};assistant:Answer;system:Reminder;user:Next;"
    ));
    let expected_count = expected.len();
    let backend =
        anthropic_hf_backend("{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}")
            .await;
    let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
        move |llm| ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend),
        move |request| assert_eq!(decode_prompt_token_ids(request).unwrap(), expected),
    )
    .await;
    let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert_eq!(count["input_tokens"], expected_count);
    let (status, response) = post_json(&mut app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.await.unwrap();
}
