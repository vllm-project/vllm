// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! HTTP-level coverage for the Rust OpenAI Responses API.

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use serde_json::json;
use serial_test::serial;
use tower::Service as _;
use vllm_engine_core_client::protocol::output::{
    EngineCoreEvent, EngineCoreEventType, EngineCoreFinishReason,
};

use super::*;

fn reasoning_answer_output_specs() -> Vec<(Vec<u32>, Option<EngineCoreFinishReason>)> {
    vec![
        (token_ids("<think>Need tool.</think>"), None),
        (bytes_to_token_ids(b"answer"), None),
        // '!' is the fake tokenizer's stop token; it is suppressed from the
        // visible text but carries the finish reason.
        (vec![b'!' as u32], Some(EngineCoreFinishReason::Stop)),
    ]
}

fn weather_function_tool() -> serde_json::Value {
    json!({
        "type": "function",
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}}
        }
    })
}

async fn responses_call(app: &axum::Router, body: serde_json::Value) -> axum::response::Response {
    app.clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app")
}

/// Run one request as a stream and return the response object carried by its
/// terminal event.
async fn responses_stream_terminal(
    app: &axum::Router,
    mut body: serde_json::Value,
) -> serde_json::Value {
    body["stream"] = json!(true);
    let response = responses_call(app, body).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let mut payloads = sse_json_payloads(std::str::from_utf8(&body).expect("utf8 body"));
    payloads.pop().expect("terminal event")["response"].take()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_log_outputs_logs_complete_outputs_and_stream_deltas() {
    let mut logs = Vec::new();
    for stream in [false, true] {
        logs.push(
            output_logs_for_request(
                log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
                reasoning_then_content_output_specs(),
                "/v1/responses",
                json!({"input": "hello", "stream": stream}),
            )
            .await,
        );
    }
    expect_test::expect![[r#"
        DEBUG message=generated response details token_ids=[61441, 71, 114, 101, 101, 116, 46, 61442, 72, 105, 33]
        INFO message=generated response output="Hi!" finish_reason="length"
        ---
        DEBUG message=generated response details stream="delta" token_ids=[61441, 71, 114, 101, 101, 116, 46, 61442]
        INFO message=generated response stream="delta" output="[reasoning: Greet.]"
        DEBUG message=generated response details stream="delta" token_ids=[72, 105]
        INFO message=generated response stream="delta" output="Hi"
        DEBUG message=generated response details stream="delta" token_ids=[33]
        INFO message=generated response stream="delta" output="!" finish_reason="length"
        INFO message=generated response stream="complete" output="Hi!" finish_reason="length""#]].assert_eq(&logs.join("\n---\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_log_outputs_omits_hidden_reasoning_deltas() {
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        reasoning_then_content_output_specs(),
        "/v1/responses",
        json!({"input": "hello", "stream": true, "include_reasoning": false}),
    )
    .await;
    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[72, 105]
        INFO message=generated response stream="delta" output="Hi"
        DEBUG message=generated response details stream="delta" token_ids=[33]
        INFO message=generated response stream="delta" output="!" finish_reason="length"
        INFO message=generated response stream="complete" output="Hi!" finish_reason="length""#]]
    .assert_eq(&logs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_log_outputs_without_deltas_respects_max_log_len() {
    let mut logs = Vec::new();
    for stream in [false, true] {
        let mut options = log_outputs(crate::config::OutputLogging::Complete);
        options.log_outputs.max_log_len = Some(1);
        logs.push(
            output_logs_for_request(
                options,
                reasoning_then_content_output_specs(),
                "/v1/responses",
                json!({"input": "hello", "stream": stream}),
            )
            .await,
        );
    }
    expect_test::expect![[r#"
        DEBUG message=generated response details token_ids=[61441]
        INFO message=generated response output="H" finish_reason="length"
        ---
        INFO message=generated response stream="complete" output="H" finish_reason="length""#]]
    .assert_eq(&logs.join("\n---\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_log_outputs_disabled_logs_nothing() {
    for stream in [false, true] {
        let logs = output_logs_for_request(
            log_outputs(crate::config::OutputLogging::Disabled),
            reasoning_then_content_output_specs(),
            "/v1/responses",
            json!({"input": "hello", "stream": stream}),
        )
        .await;
        assert!(logs.is_empty(), "{logs}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_log_outputs_describes_tool_calls_without_text() {
    let mut logs = Vec::new();
    for stream in [false, true] {
        let output = output_logs_for_request(
            log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
            weather_tool_call_output_specs(),
            "/v1/responses",
            json!({"input": "hello", "stream": stream, "tools": [weather_function_tool()]}),
        )
        .await;
        logs.push(
            output
                .lines()
                .filter(|line| line.starts_with("INFO"))
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }
    expect_test::expect![[r#"
        INFO message=generated response output="[tool_calls: get_weather({\"city\":\"Paris\"})]" finish_reason="stop"
        ---
        INFO message=generated response stream="delta" output="[reasoning: Need tool.]"
        INFO message=generated response stream="delta" output="[tool_calls: {\"city\":\"Paris\"}]" finish_reason="stop"
        INFO message=generated response stream="complete" output="[tool_calls: get_weather({\"city\":\"Paris\"})]" finish_reason="stop""#]].assert_eq(&logs.join("\n---\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_log_outputs_flushes_text_released_at_finish() {
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        vec![(
            token_ids("Hello<tool_ca"),
            Some(EngineCoreFinishReason::Length),
        )],
        "/v1/responses",
        json!({"input": "hello", "stream": true, "tools": [weather_function_tool()]}),
    )
    .await;
    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[72, 101, 108, 108, 111, 60, 116, 111, 111, 108, 95, 99, 97]
        INFO message=generated response stream="delta" output="Hello<tool_ca" finish_reason="length"
        INFO message=generated response stream="complete" output="Hello<tool_ca" finish_reason="length""#]].assert_eq(&logs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_log_outputs_keeps_deltas_before_a_stream_error() {
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        vec![
            (token_ids("Hello"), None),
            (token_ids("!"), Some(EngineCoreFinishReason::Error)),
        ],
        "/v1/responses",
        json!({"input": "hello", "stream": true}),
    )
    .await;
    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[72, 101, 108, 108, 111]
        INFO message=generated response stream="delta" output="Hello"
        DEBUG message=generated response details stream="delta" token_ids=[33]
        INFO message=generated response stream="delta" output="!""#]]
    .assert_eq(&logs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_empty_model_uses_served_model() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = responses_stream_terminal(&app, json!({"model": "", "input": "hello"})).await;
    engine_task.await.expect("mock engine task");
    assert_eq!(response["model"], "Qwen/Qwen1.5-0.5B-Chat");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_sampling_metadata_matches_engine_defaults_and_overrides() {
    for (overrides, temperature, top_p, min_p) in [
        (json!({}), 0.6, 0.95, 0.0),
        (
            json!({
                "temperature": 0.2, "top_p": 0.8, "min_p": 0.1, "max_output_tokens": 7,
                "presence_penalty": 0.5, "frequency_penalty": -0.5
            }),
            0.2,
            0.8,
            0.1,
        ),
    ] {
        // The engine resolves `max_tokens` against the context, so echo what
        // it received rather than a constant.
        let engine_values = Arc::new(std::sync::Mutex::new(None));
        let backend = FakeChatBackend {
            sampling_hints: vllm_text::SamplingHints {
                default_temperature: Some(0.6),
                default_top_p: Some(0.95),
                ..Default::default()
            },
            ..FakeChatBackend::new()
        };
        let (app, engine_task) =
            test_app_with_backend_and_engine_request_check(Arc::new(backend), {
                let engine_values = Arc::clone(&engine_values);
                move |request| {
                    let params = request.sampling_params.as_ref().unwrap();
                    assert_eq!(params.temperature, temperature);
                    assert_eq!(params.top_p, top_p);
                    assert_eq!(params.min_p, min_p);
                    *engine_values.lock().unwrap() = Some((
                        params.max_tokens,
                        params.presence_penalty,
                        params.frequency_penalty,
                    ));
                }
            })
            .await;
        let mut request = json!({"input": "hello"});
        request.as_object_mut().unwrap().extend(overrides.as_object().unwrap().clone());
        let response = responses_stream_terminal(&app, request).await;
        engine_task.await.expect("mock engine task");
        let (max_tokens, presence_penalty, frequency_penalty) =
            engine_values.lock().unwrap().expect("engine request");
        if let Some(requested) = overrides.get("max_output_tokens") {
            assert_eq!(json!(max_tokens), *requested);
        }
        assert!((response["temperature"].as_f64().unwrap() - f64::from(temperature)).abs() < 1e-6);
        assert!((response["top_p"].as_f64().unwrap() - f64::from(top_p)).abs() < 1e-6);
        assert_eq!(response["max_output_tokens"], json!(max_tokens));
        assert_eq!(response["presence_penalty"], json!(presence_penalty));
        assert_eq!(response["frequency_penalty"], json!(frequency_penalty));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_rejects_invalid_controls_before_inference() {
    let (app, _engine_task) = test_app_with_engine_handle().await;
    for (field, value) in [
        ("metadata", json!([])),
        ("metadata", json!({"nested": {"value": "no"}})),
        ("metadata", json!({"number": 1})),
        ("metadata", json!({"x".repeat(65): "value"})),
        ("metadata", json!({"key": "x".repeat(513)})),
        (
            "metadata",
            serde_json::to_value(
                (0..17)
                    .map(|i| (i.to_string(), "value"))
                    .collect::<std::collections::HashMap<_, _>>(),
            )
            .unwrap(),
        ),
        ("service_tier", json!("bogus")),
        ("include", json!(["reasoning.reasoning_text.logprobs"])),
        ("include", json!(["unknown"])),
        (
            "include",
            json!(["message.output_text.logprobs", "file_search_call.results"]),
        ),
        ("top_logprobs", json!(-1)),
        ("top_logprobs", json!(21)),
        ("reasoning", json!({"summary": "unknown"})),
        ("text", json!({"verbosity": "unknown"})),
        ("media_io_kwargs", json!({"image": {}})),
        ("mm_processor_kwargs", json!({})),
        ("enable_response_messages", json!(true)),
        ("prompt_cache_retention", json!("1w")),
        ("prompt_cache_options", json!({"ttl": "1h"})),
        ("prompt_cache_options", json!({"mode": "bogus"})),
    ] {
        let response = responses_call(&app, json!({"input": "hello", field: value})).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{field}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_accepts_codex_controls_and_metadata_boundaries() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let metadata = (0..16)
        .map(|i| (format!("{i:064}"), "é".repeat(512)))
        .collect::<std::collections::HashMap<_, _>>();
    let response = responses_stream_terminal(
        &app,
        json!({
            "input": "hello", "metadata": metadata,
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"summary": "auto"}, "text": {"verbosity": "low"},
            "service_tier": "default"
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(response["metadata"], json!(metadata));
    assert_eq!(response["service_tier"], "default");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_echoes_prompt_cache_and_safety_fields() {
    /// Collect the four echoed keys, failing if any is missing.
    fn echoed(response: &serde_json::Value) -> serde_json::Value {
        let keys = [
            "prompt_cache_key",
            "prompt_cache_options",
            "prompt_cache_retention",
            "safety_identifier",
        ];
        keys.into_iter()
            .map(|key| {
                let value = response.get(key).unwrap_or_else(|| panic!("missing `{key}`"));
                (key.to_string(), value.clone())
            })
            .collect::<serde_json::Map<_, _>>()
            .into()
    }

    // Absent fields are echoed as `null`.
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = responses_call(&app, json!({"input": "hello"})).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let response: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        echoed(&response),
        json!({
            "prompt_cache_key": null,
            "prompt_cache_options": null,
            "prompt_cache_retention": null,
            "safety_identifier": null,
        })
    );

    // Defaults are applied to the echoed options, the request-only
    // `prewarm` is dropped, and the legacy `in-memory` spelling is echoed in
    // its current form, on every lifecycle event of the stream.
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = responses_call(
        &app,
        json!({
            "input": "hello",
            "stream": true,
            "prompt_cache_key": "tenant-a",
            "prompt_cache_options": {"mode": "explicit", "prewarm": true},
            "prompt_cache_retention": "in-memory",
            "safety_identifier": "user-1234",
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let events = sse_json_payloads(std::str::from_utf8(&body).expect("utf8 body"))
        .into_iter()
        .filter(|event| event.get("response").is_some())
        .collect::<Vec<_>>();
    assert_eq!(
        events.iter().map(|event| event["type"].as_str().unwrap()).collect::<Vec<_>>(),
        [
            "response.created",
            "response.in_progress",
            "response.completed"
        ]
    );
    for event in &events {
        assert_eq!(
            echoed(&event["response"]),
            json!({
                "prompt_cache_key": "tenant-a",
                "prompt_cache_options": {
                    "mode": "explicit",
                    "ttl": "30m",
                    "comparison_response_id": null,
                },
                "prompt_cache_retention": "in_memory",
                "safety_identifier": "user-1234",
            }),
            "{}",
            event["type"]
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_empty_history_is_client_error() {
    let (app, _engine_task) = test_app_with_engine_handle().await;
    for input in [
        json!([]),
        json!([
            {"role": "user", "content": "hello"},
            {"type": "reasoning", "status": "incomplete", "content": [], "summary": []}
        ]),
    ] {
        let response = responses_call(&app, json!({"input": input})).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        let error: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["param"], "input");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_non_streaming_text_input_returns_response_object() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello"
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let json: serde_json::Value = serde_json::from_str(&text).expect("decode json");

    let id = json["id"].as_str().expect("id");
    assert!(id.starts_with("resp_"), "{text}");
    assert_eq!(json["object"], "response");
    assert_eq!(json["status"], "completed");
    assert_eq!(json["model"], "Qwen/Qwen1.5-0.5B-Chat");

    let output = json["output"].as_array().expect("output items");
    assert_eq!(output.len(), 1, "{text}");
    let item = &output[0];
    assert_eq!(item["type"], "message");
    assert_eq!(item["role"], "assistant");
    assert_eq!(item["status"], "completed");
    assert!(
        item["id"].as_str().expect("item id").starts_with("msg_"),
        "{text}"
    );
    assert_eq!(item["content"][0]["type"], "output_text");
    // The fake tokenizer treats '!' as the stop token: it is counted in the
    // usage output tokens but suppressed from the visible text.
    assert_eq!(item["content"][0]["text"], "hi");

    assert_eq!(json["usage"]["input_tokens"], 22);
    assert_eq!(json["usage"]["output_tokens"], 3);
    assert_eq!(json["usage"]["total_tokens"], 25);
    assert_eq!(json["usage"]["input_tokens_details"]["cached_tokens"], 0);
    assert_eq!(
        json["usage"]["input_tokens_details"]["cache_write_tokens"],
        0
    );

    // Echoed request metadata with OpenAI defaults applied.
    assert_eq!(json["background"], false);
    assert_eq!(json["parallel_tool_calls"], true);
    assert_eq!(json["service_tier"], "auto");
    assert_eq!(json["temperature"], 1.0);
    assert_eq!(json["top_p"], 1.0);
    assert_eq!(json["tool_choice"], "none");
    assert_eq!(json["tools"], json!([]));
    assert_eq!(json["truncation"], "disabled");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_accepts_auto_tool_choice_without_tools() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let json = responses_stream_terminal(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "tool_choice": "auto"
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(json["status"], "completed");
    assert_eq!(json["tool_choice"], "none");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_invalid_tool_choice_reports_tool_choice_parameter() {
    let (app, _engine_task) = test_app_with_engine_handle().await;

    for request in [
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "tool_choice": "required",
        }),
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "tools": [weather_function_tool()],
            "tool_choice": {"type": "function", "name": "missing"},
        }),
    ] {
        let response = responses_call(&app, request).await;

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
        assert_eq!(json["error"]["param"], "tool_choice");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_accepts_output_presentation_controls() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let json = responses_stream_terminal(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"summary": "auto"},
            "text": {"verbosity": "low"}
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(json["status"], "completed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_auto_truncation_reaches_engine() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let json = responses_stream_terminal(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "truncation": "auto"
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(json["truncation"], "auto");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_watermarking_defaults_and_opt_out_reach_engine_core() {
    for (watermarking, expected) in [
        (None, true),
        (Some(json!(null)), true),
        (Some(json!(true)), true),
        (Some(json!(false)), false),
    ] {
        let (app, engine_task) = test_app_with_backend_and_engine_request_check(
            Arc::new(FakeChatBackend::new()),
            move |request| {
                let params = request.sampling_params.as_ref().expect("sampling params");
                assert_eq!(params.watermarking, expected);
            },
        )
        .await;

        let mut body = json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "stream": true,
        });
        if let Some(watermarking) = watermarking {
            body["watermarking"] = watermarking;
        }
        let response = responses_call(&app, body).await;

        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.expect("drain response");
        engine_task.await.expect("mock engine task");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_thinking_token_budget_reaches_engine_core() {
    for (budget, expected) in [(None, None), (Some(256), Some(256)), (Some(-1), None)] {
        // Assert after the response drains, so a mismatch fails the test
        // instead of stalling the mock engine mid-request.
        let (budget_tx, budget_rx) = std::sync::mpsc::channel();
        let (app, engine_task) = test_app_with_backend_and_engine_request_check(
            Arc::new(FakeChatBackend::new()),
            move |request| {
                let params = request.sampling_params.as_ref().expect("sampling params");
                budget_tx.send(params.thinking_token_budget).expect("send budget");
            },
        )
        .await;

        let mut body = json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "stream": true,
        });
        if let Some(budget) = budget {
            body["thinking_token_budget"] = json!(budget);
        }
        let response = responses_call(&app, body).await;

        assert_eq!(response.status(), StatusCode::OK);
        to_bytes(response.into_body(), usize::MAX).await.expect("drain response");
        engine_task.await.expect("mock engine task");
        assert_eq!(budget_rx.recv().expect("engine request"), expected);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_per_request_metrics_follow_server_option() {
    for (enabled, stream, empty_with_tool_parser) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
            b"engine-openai-responses-metrics",
            move |request_id| {
                let text: &[u8] = if empty_with_tool_parser { b"!" } else { b"Hi!" };
                let mut output = request_output(
                    request_id,
                    bytes_to_token_ids(text),
                    Some(EngineCoreFinishReason::Stop),
                );
                output.events = Some(vec![EngineCoreEvent {
                    r#type: EngineCoreEventType::Scheduled,
                    timestamp: 1.0,
                }]);
                RequestBatchOutputs {
                    outputs: vec![output],
                    timestamp: 2.0,
                    ..Default::default()
                }
                .into()
            },
            |_| {},
            Arc::new(FakeChatBackend::new().with_parser_selections(
                if empty_with_tool_parser {
                    ParserSelection::Explicit("hermes".to_string())
                } else {
                    ParserSelection::None
                },
                ParserSelection::Auto,
            )),
        )
        .await;
        let app = build_router(Arc::new(
            AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
                .with_api_server_options(ApiServerOptions {
                    enable_per_request_metrics: enabled,
                    ..Default::default()
                }),
        ));
        let response = responses_call(
            &app,
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "input": "hello",
                "stream": stream,
            }),
        )
        .await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let text = String::from_utf8(body.to_vec()).expect("utf8 body");
        let payloads = if stream {
            sse_json_payloads(&text)
        } else {
            vec![serde_json::from_str(&text).expect("decode json")]
        };
        // Only the final response carries metrics, as in Python.
        let (terminal, lifecycle) = payloads.split_last().expect("response payload");
        let final_response = if stream {
            &terminal["response"]
        } else {
            terminal
        };
        assert_eq!(final_response["metrics"].is_object(), enabled, "{text}");
        if enabled {
            let metrics = &final_response["metrics"];
            assert_eq!(metrics["time_to_first_token_ms"], 1000.0);
            if stream && !empty_with_tool_parser {
                assert_eq!(
                    metrics["time_to_first_content_token_ms"],
                    metrics["time_to_first_token_ms"]
                );
            } else {
                assert!(metrics["time_to_first_content_token_ms"].is_null());
            }
        }
        assert!(
            lifecycle.iter().all(|event| event["response"].get("metrics").is_none()),
            "{text}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_header_request_id_takes_precedence() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .header("X-Request-Id", "header-req")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "request_id": "body-req",
                        "input": "hello",
                        "stream": true
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let payloads = sse_json_payloads(std::str::from_utf8(&body).expect("utf8 body"));
    assert_eq!(
        payloads.last().expect("terminal event")["response"]["id"],
        "resp_header-req"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_body_request_id_derives_response_id() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let json = responses_stream_terminal(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "request_id": "body-req",
            "input": "hello"
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(json["id"], "resp_body-req");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_non_streaming_length_finish_is_incomplete() {
    let (app, engine_task) = test_app_with_stream_output_specs(vec![
        (vec![b'h' as u32], None),
        (vec![b'i' as u32], Some(EngineCoreFinishReason::Length)),
    ])
    .await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "max_output_tokens": 2
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let json: serde_json::Value = serde_json::from_str(&text).expect("decode json");

    assert_eq!(json["status"], "incomplete", "{text}");
    assert_eq!(json["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(json["max_output_tokens"], 2);
    let message = json["output"]
        .as_array()
        .expect("output items")
        .iter()
        .find(|item| item["type"] == "message")
        .expect("message item");
    assert_eq!(message["status"], "incomplete");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_length_finish_only_marks_the_last_tool_incomplete() {
    for stream in [false, true] {
        let mut outputs = weather_tool_call_output_specs();
        outputs.last_mut().unwrap().1 = None;
        outputs.push((
            bytes_to_token_ids(b"\n<tool_call>\n{\"name\":\"get_weather\", \"arguments\":{\"city\":\"Rome\"}}\n</tool_call>"),
            Some(EngineCoreFinishReason::Length),
        ));
        let response = length_limited_response(outputs, stream).await;
        let statuses = response["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| {
                (
                    item["type"].as_str().unwrap(),
                    item["status"].as_str().unwrap(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            statuses,
            [
                ("reasoning", "completed"),
                ("function_call", "completed"),
                ("function_call", "incomplete"),
            ],
            "stream={stream}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_length_finish_marks_truncated_reasoning_incomplete() {
    for stream in [false, true] {
        let response = length_limited_response(
            vec![
                (token_ids("<think>Need"), None),
                (
                    bytes_to_token_ids(b" more"),
                    Some(EngineCoreFinishReason::Length),
                ),
            ],
            stream,
        )
        .await;
        assert_eq!(
            response["output"].as_array().unwrap().len(),
            1,
            "{response}"
        );
        assert_eq!(response["output"][0]["type"], "reasoning");
        assert_eq!(response["output"][0]["status"], "incomplete");
    }
}

/// Run one length-limited tool-enabled request and return its final response,
/// checking in streaming mode that the `output_item.done` items match it.
async fn length_limited_response(
    outputs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
    stream: bool,
) -> serde_json::Value {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        outputs,
    )
    .await;
    let response = responses_call(
        &app,
        json!({"input": "weather?", "tools": [weather_function_tool()], "stream": stream}),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    engine_task.await.unwrap();
    let response: serde_json::Value = if stream {
        let text = String::from_utf8(body.to_vec()).unwrap();
        let payloads = sse_json_payloads(&text);
        let terminal = payloads.last().unwrap();
        let done = payloads
            .iter()
            .filter(|event| event["type"] == "response.output_item.done")
            .map(|event| event["item"].clone())
            .collect::<Vec<_>>();
        assert_eq!(json!(done), terminal["response"]["output"]);
        terminal["response"].clone()
    } else {
        serde_json::from_slice(&body).unwrap()
    };
    assert_eq!(response["status"], "incomplete");
    response
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_streaming_length_finish_emits_incomplete_event() {
    let (app, engine_task) = test_app_with_stream_output_specs(vec![
        (vec![b'h' as u32], None),
        (vec![b'i' as u32], Some(EngineCoreFinishReason::Length)),
    ])
    .await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "max_output_tokens": 2,
            "stream": true,
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read streaming body");
    engine_task.await.expect("mock engine task");
    let stream = String::from_utf8(body.to_vec()).expect("utf8 body");

    let payloads = sse_json_payloads(&stream);
    let event_names: Vec<&str> =
        stream.lines().filter_map(|line| line.strip_prefix("event: ")).collect();
    let terminal = payloads.last().expect("terminal event");

    assert_eq!(event_names.last(), Some(&"response.incomplete"), "{stream}");
    assert_eq!(terminal["type"], "response.incomplete");
    assert_eq!(terminal["response"]["status"], "incomplete");
    assert_eq!(
        terminal["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    let item_done = payloads
        .iter()
        .find(|event| event["type"] == "response.output_item.done")
        .expect("output item done");
    assert_eq!(item_done["item"]["status"], "incomplete");
    assert_eq!(item_done["item"], terminal["response"]["output"][0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_streaming_abort_keeps_cancelled_status() {
    let (app, engine_task) = test_app_with_stream_output_specs(vec![
        (vec![b'h' as u32], None),
        (vec![b'i' as u32], Some(EngineCoreFinishReason::Abort)),
    ])
    .await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "stream": true,
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read streaming body");
    engine_task.await.expect("mock engine task");
    let stream = String::from_utf8(body.to_vec()).expect("utf8 body");
    let terminal = sse_json_payloads(&stream).pop().expect("terminal event");

    assert_eq!(terminal["type"], "response.completed");
    assert_eq!(terminal["response"]["status"], "cancelled");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_streaming_error_includes_failed_response_error() {
    let (app, engine_task) = test_app_with_stream_output_specs(vec![
        (vec![b'h' as u32], None),
        (vec![], Some(EngineCoreFinishReason::Error)),
    ])
    .await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "stream": true
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let payloads = sse_json_payloads(std::str::from_utf8(&body).expect("utf8 body"));

    let failed = payloads.last().expect("response.failed event");
    assert_eq!(failed["type"], "response.failed");
    assert_eq!(failed["response"]["status"], "failed");
    assert_eq!(failed["response"]["error"]["code"], "server_error");
    assert_eq!(
        failed["response"]["error"]["message"],
        "The model failed to generate a response."
    );
    assert_eq!(failed["response"]["output"][0]["content"][0]["text"], "h");
    assert_eq!(failed["response"]["usage"]["input_tokens"], 22);
    assert_eq!(failed["response"]["usage"]["output_tokens"], 1);
    assert_eq!(failed["response"]["usage"]["total_tokens"], 23);
    assert!(payloads.iter().any(|event| {
        event["type"] == "response.output_item.done" && event["item"]["content"][0]["text"] == "h"
    }));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_stream_error_preserves_partial_item_and_closes_it_once() {
    let (app, engine_task) = test_app_with_stream_output_specs(vec![
        (bytes_to_token_ids(b"partial"), None),
        (vec![UNKNOWN_DECODE_TOKEN_ID], None),
    ])
    .await;
    let response = responses_call(&app, json!({"input": "hello", "stream": true})).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    engine_task.await.expect("mock engine task");
    let events = sse_json_payloads(std::str::from_utf8(&body).unwrap());
    let added = events
        .iter()
        .find(|event| event["type"] == "response.output_item.added")
        .unwrap();
    let done: Vec<_> = events
        .iter()
        .enumerate()
        .filter(|(_, event)| event["type"] == "response.output_item.done")
        .collect();
    assert_eq!(done.len(), 1);
    let failed: Vec<_> = events
        .iter()
        .enumerate()
        .filter(|(_, event)| event["type"] == "response.failed")
        .collect();
    assert_eq!(failed.len(), 1);
    assert!(done[0].0 < failed[0].0);
    assert_eq!(failed[0].0, events.len() - 1);
    assert!(!events.iter().any(|event| matches!(
        event["type"].as_str(),
        Some("response.completed" | "response.incomplete")
    )));
    let failed = &failed[0].1["response"];
    assert_eq!(failed["status"], "failed");
    assert_eq!(
        failed["error"]["message"],
        "The response stream failed before generation completed."
    );
    assert_eq!(failed["output"][0]["id"], added["item"]["id"]);
    assert_eq!(failed["output"][0], done[0].1["item"]);
    assert_eq!(failed["output"][0]["content"][0]["text"], "partial");
    assert!(failed["usage"].is_null());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_non_streaming_includes_reasoning_item() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        reasoning_answer_output_specs(),
    )
    .await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello"
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let json: serde_json::Value = serde_json::from_str(&text).expect("decode json");

    let output = json["output"].as_array().expect("output items");
    let types: Vec<&str> = output.iter().map(|item| item["type"].as_str().unwrap()).collect();
    assert_eq!(types, ["reasoning", "message"], "{text}");
    let reasoning = &output[0];
    assert!(
        reasoning["id"].as_str().expect("item id").starts_with("rs_"),
        "{text}"
    );
    assert_eq!(reasoning["content"][0]["type"], "reasoning_text");
    assert_eq!(reasoning["content"][0]["text"], "Need tool.");
    assert_eq!(output[1]["content"][0]["text"], "answer");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_include_reasoning_false_excludes_reasoning_item() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        reasoning_answer_output_specs(),
    )
    .await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "include_reasoning": false
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let json: serde_json::Value = serde_json::from_str(&text).expect("decode json");

    let output = json["output"].as_array().expect("output items");
    assert_eq!(output.len(), 1, "{text}");
    assert_eq!(output[0]["type"], "message");
    assert_eq!(output[0]["content"][0]["text"], "answer");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_streaming_hides_reasoning_when_requested() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        reasoning_answer_output_specs(),
    )
    .await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "stream": true,
            "include_reasoning": false
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let payloads = sse_json_payloads(std::str::from_utf8(&body).expect("utf8 body"));
    assert!(
        payloads
            .iter()
            .all(|payload| !payload["type"].as_str().unwrap().contains("reasoning"))
    );

    let message_added = payloads
        .iter()
        .find(|payload| payload["type"] == "response.output_item.added")
        .expect("message added");
    assert_eq!(message_added["output_index"], 0);
    let completed = &payloads.last().expect("completed event")["response"];
    assert_eq!(completed["output"][0]["id"], message_added["item"]["id"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_function_call_roundtrip_across_turns() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        weather_tool_call_output_specs(),
    )
    .await;
    let json = responses_stream_terminal(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "weather in Paris?",
            "tools": [weather_function_tool()]
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");

    let output = json["output"].as_array().expect("output items");
    let call = output
        .iter()
        .find(|item| item["type"] == "function_call")
        .expect("function call item");
    assert_eq!(call["name"], "get_weather", "{json}");
    assert_eq!(call["arguments"], "{\"city\":\"Paris\"}", "{json}");
    assert!(
        call["id"].as_str().expect("item id").starts_with("fc_"),
        "{json}"
    );
    let call_id = call["call_id"].as_str().expect("call id");
    assert!(call_id.starts_with("call_"), "{json}");
    assert_eq!(json["tool_choice"], "auto");
    assert_eq!(json["tools"], json!([weather_function_tool()]));

    // Second turn: replay the history items plus the tool output.
    let (app, engine_task) = test_app_with_engine_handle().await;
    let json = responses_stream_terminal(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "max_output_tokens": 64,
            "input": [
                {"role": "user", "content": "weather in Paris?"},
                {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "get_weather",
                    "arguments": "{\"city\":\"Paris\"}"
                },
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": "sunny"
                }
            ]
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(json["status"], "completed", "{json}");
    assert_eq!(json["output"][0]["content"][0]["text"], "hi");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_streaming_emits_ordered_event_sequence() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "stream": true,
            "input": "hello"
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers().get("content-type").and_then(|value| value.to_str().ok()),
        Some("text/event-stream; charset=utf-8")
    );
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");

    let payloads = sse_json_payloads(&text);
    let types: Vec<&str> =
        payloads.iter().map(|payload| payload["type"].as_str().unwrap()).collect();
    assert_eq!(
        types,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed"
        ],
        "{text}"
    );

    // Every `data:` payload carries a globally increasing sequence number,
    // and the matching `event:` line names the same event type.
    let event_names: Vec<&str> =
        text.lines().filter_map(|line| line.strip_prefix("event: ")).collect();
    assert_eq!(event_names.len(), payloads.len(), "{text}");
    for (index, (event_name, payload)) in event_names.iter().zip(&payloads).enumerate() {
        assert_eq!(*event_name, payload["type"].as_str().unwrap(), "{text}");
        assert_eq!(payload["sequence_number"], index as u64, "{text}");
    }

    let created = &payloads[0]["response"];
    assert_eq!(created["status"], "in_progress");
    assert_eq!(created["output"], json!([]));
    assert_eq!(
        created.get("usage"),
        Some(&serde_json::Value::Null),
        "{text}"
    );
    assert!(
        created["id"].as_str().expect("id").starts_with("resp_"),
        "{text}"
    );

    // Deltas join to the final message text ('!' is the fake tokenizer's
    // stop token and is suppressed).
    let deltas: String = payloads
        .iter()
        .filter(|payload| payload["type"] == "response.output_text.delta")
        .map(|payload| payload["delta"].as_str().unwrap())
        .collect();
    assert_eq!(deltas, "hi");

    // The streamed item ID matches the terminal response payload.
    let added = payloads
        .iter()
        .find(|payload| payload["type"] == "response.output_item.added")
        .expect("added event");
    let item_id = added["item"]["id"].as_str().expect("item id");
    assert!(item_id.starts_with("msg_"), "{text}");
    assert_eq!(payloads[4]["item_id"], item_id);

    let completed = &payloads.last().expect("completed event")["response"];
    assert_eq!(completed["id"], created["id"]);
    assert_eq!(completed["status"], "completed");
    assert_eq!(completed["output"][0]["id"], item_id);
    assert_eq!(completed["output"][0]["content"][0]["text"], "hi");
    assert_eq!(completed["usage"]["input_tokens"], 22);
    assert_eq!(completed["usage"]["output_tokens"], 3);
}

/// The fake tokenizer with Harmony's structural tokens.
fn harmony_tokenizer() -> TestTokenizer {
    [
        "<|start|>",
        "<|message|>",
        "<|end|>",
        "<|call|>",
        "<|return|>",
        "<|channel|>",
        "<|constrain|>",
    ]
    .into_iter()
    .zip(0xF200..)
    .fold(fake_chat_tokenizer(), |tokenizer, (token, id)| {
        tokenizer.with_special_token(token, id)
    })
}

/// A backend that parses Harmony messages, for gpt-oss.
fn harmony_backend() -> FakeChatBackend {
    let tokenizer = Arc::new(harmony_tokenizer());
    FakeChatBackend {
        parsers: ResolvedParsers::new(
            "openai/gpt-oss-20b",
            tokenizer.clone(),
            &ParserSelection::Auto,
            &ParserSelection::Auto,
            &crate::builtin_registry(),
        )
        .unwrap(),
        tokenizer: Some(tokenizer),
        ..FakeChatBackend::new()
    }
}

/// The `phase` of each message item in `items`, `None` where the key is
/// absent.
fn message_phases<'a>(
    items: impl IntoIterator<Item = &'a serde_json::Value>,
) -> Vec<Option<&'a str>> {
    items
        .into_iter()
        .filter(|item| item["type"] == "message")
        .map(|item| item.get("phase").map(|phase| phase.as_str().unwrap()))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_message_phase_agrees_across_events_and_output() {
    let harmony = || {
        let completion = [
            "<|channel|>commentary<|message|>One.<|end|>",
            "<|start|>assistant<|channel|>commentary<|message|>Two.<|end|>",
            "<|start|>assistant<|channel|>final<|message|>Done.",
        ]
        .concat();
        let tokens = harmony_tokenizer().encode(&completion, false).unwrap();
        // '!' is the fake tokenizer's stop token.
        let outputs = tokens
            .chunks(3)
            .map(|chunk| (chunk.to_vec(), None))
            .chain([(vec![u32::from(b'!')], Some(EngineCoreFinishReason::Stop))])
            .collect();
        (Arc::new(harmony_backend()), outputs)
    };
    let positional = || {
        (
            Arc::new(FakeChatBackend::new()),
            default_stream_output_specs(),
        )
    };
    let labeled = [Some("commentary"), Some("final_answer")];
    for ((backend, outputs), texts, phases) in [
        (harmony(), &["One.\nTwo.", "Done."][..], &labeled[..]),
        // A model that tells text apart only by position omits the key.
        (positional(), &["hi"][..], &[None][..]),
    ] {
        for stream in [false, true] {
            let (app, engine_task) =
                test_app_with_backend_and_stream_output_specs(backend.clone(), outputs.clone())
                    .await;
            let payloads =
                responses_payloads(&app, json!({ "input": "hello", "stream": stream })).await;
            engine_task.await.expect("mock engine task");
            let output = if stream {
                let items = |kind: &str| -> Vec<_> {
                    payloads
                        .iter()
                        .filter(|payload| payload["type"] == kind)
                        .map(|payload| &payload["item"])
                        .collect()
                };
                assert_eq!(message_phases(items("response.output_item.added")), phases);
                assert_eq!(message_phases(items("response.output_item.done")), phases);
                &payloads.last().unwrap()["response"]["output"]
            } else {
                &payloads[0]["output"]
            };
            let output = output.as_array().unwrap();
            assert_eq!(message_phases(output), phases, "stream={stream}");
            let output_texts: Vec<_> =
                output.iter().map(|item| item["content"][0]["text"].as_str().unwrap()).collect();
            assert_eq!(output_texts, texts, "stream={stream}");
        }
    }
}

/// Commentary is content. A stop string can lie across two phases on a route
/// that joins them into one text, but not where each is an item of its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stop_string_matches_the_text_of_phases_as_the_route_presents_it() {
    let chat = |stop: &str| json!({"messages": [{"role": "user", "content": "Hi"}], "stop": stop});
    let responses = |stop: &str| json!({"input": "Hi", "stop": stop});
    for (uri, body, text_pointers, texts) in [
        (
            "/v1/chat/completions",
            chat(".\nDone"),
            &["/choices/0/message/content"][..],
            &["One.\nTwo"][..],
        ),
        (
            "/v1/responses",
            responses(".\nTwo"),
            &["/output/0/content/0/text", "/output/1/content/0/text"],
            &["One"],
        ),
        (
            "/v1/responses",
            responses(".\nDone"),
            &["/output/0/content/0/text", "/output/1/content/0/text"],
            &["One.\nTwo.", "Done."],
        ),
    ] {
        let completion = "<|channel|>commentary<|message|>One.<|end|>\
             <|start|>assistant<|channel|>commentary<|message|>Two.<|end|>\
             <|start|>assistant<|channel|>final<|message|>Done.";
        let tokens = harmony_tokenizer().encode(completion, false).unwrap();
        let (mut app, engine_task) = test_app_with_backend_and_stream_output_specs(
            Arc::new(harmony_backend()),
            vec![(tokens, Some(EngineCoreFinishReason::Length))],
        )
        .await;
        let mut request = json!({"model": "Qwen/Qwen1.5-0.5B-Chat"});
        request.as_object_mut().unwrap().extend(body.as_object().unwrap().clone());
        let (status, response) = post_json(&mut app, uri, request).await;
        assert_eq!(status, StatusCode::OK, "{response}");
        engine_task.finish().await;
        let actual: Vec<_> = text_pointers
            .iter()
            .filter_map(|pointer| response.pointer(pointer)?.as_str())
            .collect();
        assert_eq!(actual, texts, "{uri}: {response}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_streaming_emits_function_call_events() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        weather_tool_call_output_specs(),
    )
    .await;
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "stream": true,
            "input": "weather in Paris?",
            "tools": [weather_function_tool()]
        }),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_json_payloads(&text);

    let types: Vec<&str> =
        payloads.iter().map(|payload| payload["type"].as_str().unwrap()).collect();
    assert_eq!(
        types,
        [
            "response.created",
            "response.in_progress",
            // Reasoning item ("Need tool.").
            "response.output_item.added",
            "response.content_part.added",
            "response.reasoning_text.delta",
            "response.reasoning_text.done",
            "response.content_part.done",
            "response.output_item.done",
            // Function call item.
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed"
        ],
        "{text}"
    );

    let completed = &payloads.last().expect("completed event")["response"];
    let output = completed["output"].as_array().expect("output items");
    assert_eq!(output.len(), 2, "{text}");
    assert_eq!(output[0]["type"], "reasoning");
    assert_eq!(output[0]["content"][0]["text"], "Need tool.");
    for index in [3, 6] {
        assert_eq!(payloads[index]["item_id"], output[0]["id"]);
        assert_eq!(payloads[index]["output_index"], 0);
        assert_eq!(payloads[index]["content_index"], 0);
        assert_eq!(payloads[index]["part"]["type"], "reasoning_text");
    }
    let call = &output[1];
    assert_eq!(call["type"], "function_call");
    assert_eq!(call["name"], "get_weather");
    assert_eq!(call["arguments"], "{\"city\":\"Paris\"}");

    // The streamed function-call item ID matches the terminal payload.
    let call_added = payloads
        .iter()
        .filter(|payload| payload["type"] == "response.output_item.added")
        .nth(1)
        .expect("function call added event");
    assert_eq!(call_added["item"]["id"], call["id"]);
    assert_eq!(call_added["output_index"], 1);
    assert_eq!(call_added["item"]["call_id"], call["call_id"]);
    let arguments: String = payloads
        .iter()
        .filter(|payload| payload["type"] == "response.function_call_arguments.delta")
        .map(|payload| payload["delta"].as_str().unwrap())
        .collect();
    assert_eq!(arguments, "{\"city\":\"Paris\"}");
}

fn computer_use_namespace_tool() -> serde_json::Value {
    json!({
        "type": "namespace",
        "name": "mcp__computer_use",
        "description": "Computer control tools.",
        "tools": [{
            "type": "function",
            "name": "get_app_state",
            "description": "Get the current state of a desktop application.",
            "parameters": {
                "type": "object",
                "properties": {"app": {"type": "string"}},
                "required": ["app"]
            }
        }]
    })
}

/// The model calls a namespaced function by its flat `<namespace>__<name>`.
fn namespaced_tool_call_output_specs() -> Vec<(Vec<u32>, Option<EngineCoreFinishReason>)> {
    vec![
        (
            bytes_to_token_ids(b"<tool_call>\n{\"name\":\"mcp__computer_use__get_app_state\", "),
            None,
        ),
        (
            bytes_to_token_ids(b"\"arguments\":{\"app\":\"Chrome\"}}\n</tool_call>"),
            Some(EngineCoreFinishReason::Stop),
        ),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_namespace_tool_call_reports_function_name_and_namespace() {
    for stream in [false, true] {
        let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
            Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
            namespaced_tool_call_output_specs(),
        )
        .await;
        let request = json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "Inspect Google Chrome.",
            "tools": [computer_use_namespace_tool()],
            "stream": stream,
        });
        let response = responses_call(&app, request).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let text = String::from_utf8(body.to_vec()).expect("utf8 body");

        let json = if stream {
            let payloads = sse_json_payloads(&text);
            let event = |event_type: &str| {
                payloads
                    .iter()
                    .find(|payload| payload["type"] == event_type)
                    .unwrap_or_else(|| panic!("{event_type} event: {text}"))
            };
            let added = &event("response.output_item.added")["item"];
            assert_eq!(added["name"], "get_app_state", "{text}");
            assert_eq!(added["namespace"], "mcp__computer_use", "{text}");
            assert_eq!(
                event("response.function_call_arguments.done")["name"],
                "get_app_state",
                "{text}"
            );
            let done = &event("response.output_item.done")["item"];
            assert_eq!(done["name"], "get_app_state", "{text}");
            assert_eq!(done["namespace"], "mcp__computer_use", "{text}");
            payloads.last().expect("terminal event")["response"].clone()
        } else {
            serde_json::from_str(&text).expect("decode json")
        };

        let call = json["output"]
            .as_array()
            .expect("output items")
            .iter()
            .find(|item| item["type"] == "function_call")
            .unwrap_or_else(|| panic!("function call item: {json}"));
        assert_eq!(call["name"], "get_app_state", "{json}");
        assert_eq!(call["namespace"], "mcp__computer_use", "{json}");
        assert_eq!(call["arguments"], "{\"app\":\"Chrome\"}", "{json}");
        assert_eq!(json["tools"], json!([computer_use_namespace_tool()]));
    }
}

/// Codex declares its tools through an `additional_tools` input item instead
/// of `tools`; they reach the model and the echo like top-level tools.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_additional_tools_item_declares_tools() {
    for stream in [false, true] {
        let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
            Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
            namespaced_tool_call_output_specs(),
        )
        .await;
        let request = json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [computer_use_namespace_tool()]
                },
                {"role": "user", "content": "Inspect Google Chrome."}
            ],
        });
        let json = if stream {
            responses_stream_terminal(&app, request).await
        } else {
            let response = responses_call(&app, request).await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
            serde_json::from_slice(&body).expect("decode json")
        };
        engine_task.await.expect("mock engine task");

        let call = json["output"]
            .as_array()
            .expect("output items")
            .iter()
            .find(|item| item["type"] == "function_call")
            .unwrap_or_else(|| panic!("function call item: {json}"));
        assert_eq!(call["name"], "get_app_state", "{json}");
        assert_eq!(call["namespace"], "mcp__computer_use", "{json}");
        assert_eq!(json["tool_choice"], "auto", "{json}");
        assert_eq!(json["tools"], json!([computer_use_namespace_tool()]));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_store_dependent_features_are_rejected() {
    let (app, engine_task) = test_app_with_engine_handle().await;

    // background=true requires a response store.
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "background": true
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["param"], "background");

    // previous_response_id cannot be resolved without a store; unknown IDs
    // fail like every other unknown response ID.
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "previous_response_id": "resp_missing"
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(
        json["error"]["message"],
        "Response with id 'resp_missing' not found."
    );
    assert_eq!(json["error"]["type"], "NotFoundError");
    assert_eq!(json["error"]["code"], 404);

    // Retrieval and cancellation of never-stored responses are 404.
    for (method, uri) in [
        ("GET", "/v1/responses/resp_missing"),
        ("POST", "/v1/responses/resp_missing/cancel"),
    ] {
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{method} {uri}");
    }

    // Built-in tool types are rejected: only function tools are supported.
    let response = responses_call(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "tools": [{"type": "web_search_preview"}]
        }),
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    let message = json["error"]["message"].as_str().expect("error message");
    assert!(
        message.contains("tools.0.type") && message.contains("web_search_preview"),
        "{message}"
    );

    // store=true executes normally (store-off Python parity).
    let json = responses_stream_terminal(
        &app,
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": "hello",
            "store": true
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(json["status"], "completed");
}

/// `/v1/responses/render` returns the tokens `/v1/responses` prefills for the
/// same body: instructions, reasoning effort, tools, function call history and
/// template kwargs all go through the route's own conversion.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_render_matches_the_prompt_responses_prefills() {
    let backend = hf_chat_backend(REASONING_TEMPLATE).await;
    let body = json!({"max_output_tokens": 2048, "stream": true,
        "instructions": "Be precise.",
        "reasoning": {"effort": "high"},
        "chat_template_kwargs": {"prompt_prefix": "history:"},
        "tools": [weather_function_tool()], "tool_choice": "none",
        "input": [{"role": "user", "content": "Hi"},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather",
                "arguments": "{\"city\":\"Paris\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}]});

    let mut render_app = build_render_router(Arc::new(RenderState {
        model: "backend-model".to_string(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_string()]),
        max_model_len: None,
        text: TextRequestProcessor::new(Arc::new(FakeChatBackend::new()), u32::MAX),
        chat: ChatRequestProcessor::new(backend.clone(), None, None),
        lora_modules: Vec::new(),
    }));
    let mut render_body = body.clone();
    render_body["model"] = json!("render-model");
    render_body["request_id"] = json!("render");
    let (status, rendered) = post_json(&mut render_app, "/v1/responses/render", render_body).await;
    assert_eq!(status, StatusCode::OK, "{rendered}");
    assert_eq!(rendered["request_id"], "resp_render");
    assert_eq!(rendered["model"], "render-model");
    assert_eq!(rendered["stream"], true);
    assert!(rendered.get("stream_options").is_none(), "{rendered}");
    assert_eq!(rendered["sampling_params"]["max_tokens"], 2048);
    let rendered_ids: Vec<u32> = serde_json::from_value(rendered["token_ids"].clone()).unwrap();
    assert_eq!(
        rendered_ids,
        token_ids(
            "history:high|true|system::Be precise.;user::Hi;assistant::;get_weather(call_1);tool::sunny;call_1;"
        )
    );

    let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
        move |llm| ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend),
        move |request| assert_eq!(decode_prompt_token_ids(request).unwrap(), rendered_ids),
    )
    .await;
    let mut served_body = body;
    served_body["model"] = json!("Qwen/Qwen1.5-0.5B-Chat");
    let (status, response) = post_json(&mut app, "/v1/responses", served_body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.finish().await;
}

/// Like Python's stateless render endpoint, `previous_response_id` is a 400.
#[tokio::test]
async fn responses_render_rejects_previous_response_id() {
    let (status, json) = post_json(
        &mut test_render_app(),
        "/v1/responses/render",
        json!({"model": "render-model", "input": "hi", "previous_response_id": "resp_1"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert_eq!(json["error"]["param"], "previous_response_id");
}

/// Responses render carries the request-level fields into the generate
/// request, with the transfer params hoisted out of `vllm_xargs`, like
/// Python's `render_responses_request`.
#[tokio::test]
async fn responses_render_carries_request_fields() {
    let (status, json) = post_json(
        &mut test_render_app(),
        "/v1/responses/render",
        json!({"model": "render-model", "input": "hi", "max_output_tokens": 12,
            "stream": true, "cache_salt": "request-salt", "priority": 3,
            "kv_transfer_params": {"do_remote_prefill": true},
            "ec_transfer_params": {"remote": true}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["model"], "render-model");
    assert_eq!(json["stream"], true);
    assert_eq!(json["sampling_params"]["max_tokens"], 12);
    assert_eq!(json["cache_salt"], "request-salt");
    assert_eq!(json["priority"], 3);
    assert_eq!(
        json["kv_transfer_params"],
        json!({"do_remote_prefill": true})
    );
    assert_eq!(json["ec_transfer_params"], json!({"remote": true}));
    assert!(
        json["sampling_params"].get("vllm_xargs").is_none(),
        "{json}"
    );
}

fn tool_search_tool() -> serde_json::Value {
    json!({"type": "tool_search", "execution": "client"})
}

/// The Jira namespace a tool search loads, with its function deferred.
fn jira_namespace_tool() -> serde_json::Value {
    json!({
        "type": "namespace",
        "name": "jira",
        "description": "Jira tools.",
        "tools": [{
            "type": "function",
            "name": "search_issues",
            "description": "Search Jira issues with a JQL query.",
            "defer_loading": true,
            "parameters": {
                "type": "object",
                "properties": {"jql": {"type": "string", "description": "The JQL query."}},
                "required": ["jql"],
                "additionalProperties": false
            }
        }]
    })
}

/// One tool call of `name` in the fake Qwen3 output format.
fn qwen3_tool_call_output_specs(
    name: &str,
    arguments: &str,
    finish_reason: EngineCoreFinishReason,
) -> Vec<(Vec<u32>, Option<EngineCoreFinishReason>)> {
    let call =
        format!("<tool_call>\n{{\"name\":\"{name}\", \"arguments\":{arguments}}}\n</tool_call>");
    vec![(bytes_to_token_ids(call.as_bytes()), Some(finish_reason))]
}

/// A call of the `tool_search` tool is a `tool_search_call` item, streamed as
/// added and done with no argument events, and incomplete when the token
/// limit cut generation; the tools are echoed as declared.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_tool_search_calls_are_tool_search_call_items() {
    for (finish_reason, status) in [
        (EngineCoreFinishReason::Stop, "completed"),
        (EngineCoreFinishReason::Length, "incomplete"),
    ] {
        for stream in [false, true] {
            let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
                Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
                qwen3_tool_call_output_specs("tool_search", r#"{"query":"jira"}"#, finish_reason),
            )
            .await;
            let request = json!({
                "input": "Find a tool that can search Jira, then list my open bugs.",
                "tools": [tool_search_tool()],
                "tool_choice": "required",
                "stream": stream,
            });
            let response = responses_call(&app, request).await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
            engine_task.await.expect("mock engine task");
            let text = String::from_utf8(body.to_vec()).expect("utf8 body");

            let json = if stream {
                let payloads = sse_json_payloads(&text);
                let items = payloads
                    .iter()
                    .filter(|payload| payload["type"] != "response.created")
                    .filter(|payload| payload["type"] != "response.in_progress")
                    .map(|payload| payload["type"].as_str().unwrap())
                    .collect::<Vec<_>>();
                let terminal = if status == "completed" {
                    "response.completed"
                } else {
                    "response.incomplete"
                };
                assert_eq!(
                    items,
                    [
                        "response.output_item.added",
                        "response.output_item.done",
                        terminal
                    ],
                    "{text}"
                );
                let (added, done) = (&payloads[2]["item"], &payloads[3]["item"]);
                assert_eq!(added["status"], "in_progress", "{text}");
                assert_eq!(added["arguments"], json!({}), "{text}");
                assert_eq!(
                    (&added["id"], &added["call_id"]),
                    (&done["id"], &done["call_id"])
                );
                let terminal = payloads.last().expect("terminal event")["response"].clone();
                assert_eq!(terminal["output"], json!([done]));
                terminal
            } else {
                serde_json::from_str(&text).expect("decode json")
            };

            let call = &json["output"][0];
            assert_eq!(json["output"].as_array().unwrap().len(), 1, "{json}");
            assert_eq!(call["type"], "tool_search_call", "{json}");
            assert!(call["id"].as_str().unwrap().starts_with("tsc_"), "{json}");
            assert!(
                call["call_id"].as_str().unwrap().starts_with("call_"),
                "{json}"
            );
            assert_eq!(call["execution"], "client", "{json}");
            assert_eq!(call["status"], status, "{json}");
            assert_eq!(call["arguments"], json!({"query": "jira"}), "{json}");
            assert_eq!(json["tools"], json!([tool_search_tool()]));
        }
    }
}

/// A tool search result replayed in the input loads its tools, declared or
/// not: the model may call them, and a call of a loaded namespace function is
/// reported with its namespace.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_tool_search_results_load_callable_tools() {
    for tools in [
        json!([tool_search_tool(), jira_namespace_tool()]),
        json!([tool_search_tool()]),
    ] {
        let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
            Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
            qwen3_tool_call_output_specs(
                "jira__search_issues",
                r#"{"jql":"assignee = currentUser()"}"#,
                EngineCoreFinishReason::Stop,
            ),
        )
        .await;
        let response = responses_call(
            &app,
            json!({
                "input": [
                    {"role": "user", "content": "Find a tool that can search Jira, then list my open bugs."},
                    {
                        "type": "tool_search_call",
                        "call_id": "call_1",
                        "execution": "client",
                        "arguments": {"query": "jira"}
                    },
                    {
                        "type": "tool_search_output",
                        "call_id": "call_1",
                        "execution": "client",
                        "tools": [jira_namespace_tool()]
                    }
                ],
                "tools": tools,
                "tool_choice": "required",
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

        let call = &json["output"][0];
        assert_eq!(call["type"], "function_call", "{json}");
        assert_eq!(
            (&call["namespace"], &call["name"]),
            (&json!("jira"), &json!("search_issues")),
            "{json}"
        );
        assert_eq!(call["arguments"], r#"{"jql":"assignee = currentUser()"}"#);
        assert_eq!(json["tools"], tools);
    }
}

/// A named tool choice may force a tool that only a search loaded, by its
/// flat name or, for a namespace function, by its function name.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_tool_choice_can_force_a_tool_a_search_loaded() {
    let jira_search = json!({
        "type": "function",
        "name": "jira_search",
        "parameters": {"type": "object", "properties": {"jql": {"type": "string"}}}
    });
    for (chosen, called) in [
        ("jira_search", "jira_search"),
        ("jira__search_issues", "jira__search_issues"),
        ("search_issues", "jira__search_issues"),
    ] {
        let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
            Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
            qwen3_tool_call_output_specs(
                called,
                r#"{"jql":"assignee = currentUser()"}"#,
                EngineCoreFinishReason::Stop,
            ),
        )
        .await;
        let response = responses_call(
            &app,
            json!({
                "input": [
                    {"role": "user", "content": "List my open bugs."},
                    {"type": "tool_search_call", "call_id": "call_1", "arguments": {"query": "jira"}},
                    {
                        "type": "tool_search_output",
                        "call_id": "call_1",
                        "tools": [jira_search, jira_namespace_tool()]
                    }
                ],
                "tools": [tool_search_tool()],
                "tool_choice": {"type": "function", "name": chosen},
            }),
        )
        .await;
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
        assert_eq!(status, StatusCode::OK, "{chosen}: {json}");
        engine_task.await.expect("mock engine task");

        assert_eq!(
            json["tool_choice"],
            json!({"type": "function", "name": called}),
            "{chosen}"
        );
        let call = &json["output"][0];
        assert_eq!(call["type"], "function_call", "{json}");
        let reported = match call["namespace"].as_str() {
            Some(namespace) => format!("{namespace}__{}", call["name"].as_str().unwrap()),
            None => call["name"].as_str().unwrap().to_string(),
        };
        assert_eq!(reported, called, "{json}");
    }
}

/// This frontend runs no tool search, and a search cannot load one.
#[tokio::test]
async fn responses_reject_tool_search_tools_the_client_does_not_run() {
    for (tools, input, expected) in [
        (
            json!([{"type": "tool_search"}]),
            json!("hi"),
            "missing field `execution`",
        ),
        (
            json!([{"type": "tool_search", "execution": "server"}]),
            json!("hi"),
            "unknown variant `server`, expected `client`",
        ),
        (
            json!([tool_search_tool()]),
            json!([
                {"type": "tool_search_call", "call_id": "call_1", "arguments": {}},
                {"type": "tool_search_output", "call_id": "call_1", "tools": [tool_search_tool()]}
            ]),
            "tool_search_output items cannot load a tool_search tool.",
        ),
    ] {
        let (status, json) = post_json(
            &mut test_render_app(),
            "/v1/responses/render",
            json!({"model": "render-model", "input": input, "tools": tools}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
        let message = json["error"]["message"].as_str().unwrap();
        assert!(message.contains(expected), "{message}");
    }
}

/// A chat template that expands tool references from `tools` gets the search
/// result as references when it lists every loaded tool, and as schema lines
/// otherwise, as does a template that does not render references.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_render_writes_tool_search_results_as_the_template_allows() {
    const EXPANDS_REFERENCES: &str = "{%- for m in messages %}{{ m.role }}:\
        {%- if m.content is string %}{{ m.content }}\
        {%- else %}{%- for p in m.content %}\
        {%- if p.type == 'tool_reference' %}{%- for t in tools %}\
        {%- if t.function.name == p.name %}<{{ t.function.description }}>{%- endif %}\
        {%- endfor %}{%- else %}{{ p.text }}{%- endif %}\
        {%- endfor %}{%- endif %};{%- endfor %}";
    const PRINTS_TEXT: &str = "{%- for m in messages %}{{ m.role }}:{{ m.content }};{%- endfor %}";
    let mut results = Vec::new();
    for (template, tools) in [
        (
            EXPANDS_REFERENCES,
            json!([tool_search_tool(), jira_namespace_tool()]),
        ),
        (EXPANDS_REFERENCES, json!([tool_search_tool()])),
        (
            PRINTS_TEXT,
            json!([tool_search_tool(), jira_namespace_tool()]),
        ),
    ] {
        let backend = hf_chat_backend(template).await;
        let mut app = build_render_router(Arc::new(RenderState {
            model: "backend-model".to_string(),
            served_model_names: ServedModelNames::new(vec!["render-model".to_string()]),
            max_model_len: None,
            text: TextRequestProcessor::new(Arc::new(FakeChatBackend::new()), u32::MAX),
            chat: ChatRequestProcessor::new(backend, None, None),
            lora_modules: Vec::new(),
        }));
        let (status, rendered) = post_json(
            &mut app,
            "/v1/responses/render",
            json!({
                "model": "render-model",
                "input": [
                    {"role": "user", "content": "Find my open bugs."},
                    {"type": "tool_search_call", "call_id": "call_1", "arguments": {}},
                    {"type": "tool_search_output", "call_id": "call_1", "tools": [jira_namespace_tool()]}
                ],
                "tools": tools,
                // The test model has no tool parser.
                "tool_choice": "none",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{rendered}");
        let ids: Vec<u32> = serde_json::from_value(rendered["token_ids"].clone()).unwrap();
        let prompt = fake_chat_tokenizer().decode(&ids, false).unwrap();
        results.push(prompt.split_once("tool:").unwrap().1.to_string());
    }
    expect_test::expect![[r#"
        <Search Jira issues with a JQL query.>;
        {"name": "jira__search_issues", "parameters": {"type": "object", "properties": {"jql": {"type": "string", "description": "The JQL query."}}, "required": ["jql"], "additionalProperties": false}, "type": "function", "description": "Search Jira issues with a JQL query."};
        {"name": "jira__search_issues", "parameters": {"type": "object", "properties": {"jql": {"type": "string", "description": "The JQL query."}}, "required": ["jql"], "additionalProperties": false}, "type": "function", "description": "Search Jira issues with a JQL query."};"#]].assert_eq(&results.join("\n"));
}

/// The sampled logprob of the generated token at `index`, distinct for every
/// position.
fn sampled_logprob(index: usize) -> f64 {
    -1.0 - index as f64 * 0.125
}

/// Engine outputs that score every generated token: the sampled token ranks
/// second, after `Z` and before `W`, with a score distinct per position.
fn scored_outputs(
    request_id: &str,
    chunks: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
) -> EngineCoreOutputs {
    let mut index = 0;
    let outputs = chunks
        .into_iter()
        .map(|(token_ids, finish_reason)| {
            let positions = token_ids
                .iter()
                .map(|&token_id| {
                    let entry = |token_id, logprob: f64, rank| TokenLogprob {
                        token_id,
                        logprob: logprob as f32,
                        rank,
                    };
                    let row = PositionLogprobs {
                        entries: vec![
                            entry(token_id, sampled_logprob(index), 2),
                            entry(u32::from(b'Z'), -0.5, 1),
                            entry(token_id, sampled_logprob(index), 2),
                            entry(u32::from(b'W'), -3.0, 3),
                        ],
                    };
                    index += 1;
                    row
                })
                .collect();
            request_output_with_logprobs(
                request_id,
                token_ids,
                finish_reason,
                None,
                Some(Logprobs { positions }),
                None,
            )
        })
        .collect();
    RequestBatchOutputs {
        outputs,
        ..Default::default()
    }
    .into()
}

/// An app whose engine scores the tokens of `chunks` and checks the
/// requested candidate count.
async fn scored_responses_app(
    chunks: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
    engine_logprobs: Option<i32>,
) -> (axum::Router, MockEngineTask) {
    scored_responses_app_with(
        FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B"),
        ApiServerOptions::default(),
        chunks,
        engine_logprobs,
    )
    .await
}

/// [`scored_responses_app`] serving `backend` under `options`.
async fn scored_responses_app_with(
    backend: FakeChatBackend,
    options: ApiServerOptions,
    chunks: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
    engine_logprobs: Option<i32>,
) -> (axum::Router, MockEngineTask) {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
        b"engine-openai-responses-logprobs",
        move |request_id| scored_outputs(request_id, chunks),
        move |request| {
            assert_eq!(
                request.sampling_params.as_ref().unwrap().logprobs,
                engine_logprobs
            );
        },
        Arc::new(backend),
    )
    .await;
    (
        build_router(Arc::new(
            AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
                .with_api_server_options(options),
        )),
        engine_task,
    )
}

/// The expected row of the single-byte token `token` generated at `index`,
/// with `top_logprobs` candidates.
fn expected_row(index: usize, token: u8, top_logprobs: usize) -> serde_json::Value {
    let candidates = [
        json!({"token": "Z", "bytes": [b'Z'], "logprob": -0.5}),
        json!({"token": (token as char).to_string(), "bytes": [token], "logprob": sampled_logprob(index)}),
        json!({"token": "W", "bytes": [b'W'], "logprob": -3.0}),
    ];
    json!({
        "token": (token as char).to_string(),
        "bytes": [token],
        "logprob": sampled_logprob(index),
        "top_logprobs": candidates[..top_logprobs],
    })
}

/// `<think>Yes</think>Yes!`: the same text scored differently in reasoning
/// and in the answer, which holds positions 5 to 7.
fn yes_tokens() -> Vec<u32> {
    let mut tokens = token_ids("<think>Yes</think>Yes");
    tokens.push(u32::from(b'!'));
    tokens
}

/// The chunkings of `tokens` to replay: one update per token, one update for
/// all, and updates that straddle the reasoning boundary.
fn chunkings(
    tokens: &[u32],
    splits: &[usize],
) -> Vec<Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>> {
    let finish = |chunks: Vec<Vec<u32>>| {
        let last = chunks.len() - 1;
        chunks
            .into_iter()
            .enumerate()
            .map(|(index, chunk)| {
                (
                    chunk,
                    (index == last).then_some(EngineCoreFinishReason::Stop),
                )
            })
            .collect()
    };
    let mut straddling = Vec::new();
    let mut start = 0;
    for &end in splits.iter().chain([&tokens.len()]) {
        straddling.push(tokens[start..end].to_vec());
        start = end;
    }
    vec![
        finish(tokens.iter().map(|&token| vec![token]).collect()),
        finish(vec![tokens.to_vec()]),
        finish(straddling),
    ]
}

/// The payloads of a streamed request, or the buffered response.
async fn responses_payloads(app: &axum::Router, body: serde_json::Value) -> Vec<serde_json::Value> {
    let response = responses_call(app, body.clone()).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    if body["stream"] == json!(true) {
        sse_json_payloads(std::str::from_utf8(&bytes).expect("utf8 body"))
    } else {
        vec![serde_json::from_slice(&bytes).expect("decode json")]
    }
}

/// The `output_text` part of the only message item of a terminal response.
fn message_part(response: &serde_json::Value) -> &serde_json::Value {
    let messages: Vec<_> = response["output"]
        .as_array()
        .expect("output items")
        .iter()
        .filter(|item| item["type"] == "message")
        .collect();
    assert_eq!(messages.len(), 1, "{response}");
    &messages[0]["content"][0]
}

/// Every surface of a streamed answer part carries its own view of the rows:
/// the delta rows spell the delta (when the expected rows spell the part),
/// `output_text.done` and the items carry all rows, and the `content_part.*`
/// events carry none.
fn assert_streamed_answer_rows(payloads: &[serde_json::Value], expected: &[serde_json::Value]) {
    let of_type = |kind: &str| -> Vec<&serde_json::Value> {
        payloads.iter().filter(|payload| payload["type"] == kind).collect()
    };
    let expected_spelling: String =
        expected.iter().map(|row| row["token"].as_str().unwrap()).collect();
    let spells_part = of_type("response.output_text.done")
        .iter()
        .any(|done| done["text"] == expected_spelling.as_str());
    let mut delta_rows = Vec::new();
    for delta in of_type("response.output_text.delta") {
        let rows = delta["logprobs"].as_array().expect("delta logprobs");
        if spells_part {
            let spelled: String = rows.iter().map(|row| row["token"].as_str().unwrap()).collect();
            assert_eq!(spelled, delta["delta"].as_str().unwrap(), "{delta}");
        }
        delta_rows.extend(rows.iter().cloned());
    }
    assert_eq!(delta_rows, expected);
    let [text_done] = of_type("response.output_text.done")[..] else {
        panic!("one output_text.done");
    };
    assert_eq!(text_done["logprobs"].as_array().unwrap(), expected);
    for kind in ["response.content_part.added", "response.content_part.done"] {
        for event in of_type(kind) {
            if event["part"]["type"] == "output_text" {
                assert_eq!(event["part"]["logprobs"], json!([]), "{event}");
            }
        }
    }
    let message_done: Vec<_> = of_type("response.output_item.done")
        .into_iter()
        .filter(|event| event["item"]["type"] == "message")
        .collect();
    assert_eq!(message_done.len(), 1);
    assert_eq!(
        message_done[0]["item"]["content"][0]["logprobs"].as_array().unwrap(),
        expected
    );
    let terminal = &payloads.last().expect("terminal event")["response"];
    assert_eq!(
        message_part(terminal)["logprobs"].as_array().unwrap(),
        expected
    );
}

/// The answer reports the scores of its own tokens, not those of the same
/// text in reasoning, in every chunking, in both response modes, and whether
/// reasoning is shown or not. `top_logprobs` lists the ranked candidates, so
/// with 1 the sampled token, ranked second, is not among them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_output_text_logprobs_follow_the_answer_tokens() {
    let tokens = yes_tokens();
    let expected: Vec<_> = (5..8).map(|index| expected_row(index, b"Yes"[index - 5], 1)).collect();
    for chunks in chunkings(&tokens, &[2, 6]) {
        for stream in [true, false] {
            for include_reasoning in [true, false] {
                let (app, engine_task) = scored_responses_app(chunks.clone(), Some(1)).await;
                let payloads = responses_payloads(
                    &app,
                    json!({
                        "input": "hello",
                        "stream": stream,
                        "include_reasoning": include_reasoning,
                        "include": ["message.output_text.logprobs"],
                        "top_logprobs": 1,
                    }),
                )
                .await;
                engine_task.await.expect("mock engine task");
                let case =
                    format!("{chunks:?} stream={stream} include_reasoning={include_reasoning}");
                let terminal = if stream {
                    assert_streamed_answer_rows(&payloads, &expected);
                    &payloads.last().unwrap()["response"]
                } else {
                    &payloads[0]
                };
                assert_eq!(terminal["status"], "completed", "{case}");
                assert_eq!(terminal["top_logprobs"], 1, "{case}");
                let part = message_part(terminal);
                assert_eq!(part["text"], "Yes", "{case}");
                assert_eq!(part["logprobs"].as_array().unwrap(), &expected, "{case}");
                let reasoning_items = terminal["output"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|item| item["type"] == "reasoning")
                    .count();
                assert_eq!(reasoning_items, usize::from(include_reasoning), "{case}");
            }
        }
    }
}

/// The count is echoed, normalized, and limits the candidates; `0` reports
/// the sampled tokens alone. Without the selector nothing is scored and the
/// answer surfaces carry empty lists.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_top_logprobs_count_and_selector() {
    let tokens = yes_tokens();
    for (top_logprobs, selected, echoed, engine_logprobs) in [
        (json!(null), true, 0, Some(0)),
        (json!(0), true, 0, Some(0)),
        (json!(3), true, 3, Some(3)),
        (json!(2), false, 2, None),
    ] {
        let (app, engine_task) = scored_responses_app(
            vec![(tokens.clone(), Some(EngineCoreFinishReason::Stop))],
            engine_logprobs,
        )
        .await;
        let mut body = json!({"input": "hello", "stream": true, "top_logprobs": top_logprobs});
        if selected {
            body["include"] = json!(["message.output_text.logprobs"]);
        }
        let payloads = responses_payloads(&app, body).await;
        engine_task.await.expect("mock engine task");
        let expected: Vec<_> = if selected {
            let count = usize::try_from(echoed).unwrap();
            (5..8).map(|index| expected_row(index, b"Yes"[index - 5], count)).collect()
        } else {
            Vec::new()
        };
        assert_streamed_answer_rows(&payloads, &expected);
        assert_eq!(
            payloads.last().unwrap()["response"]["top_logprobs"],
            echoed,
            "{top_logprobs}"
        );
    }
}

/// A length-limited answer keeps the rows of the tokens it shows, and text
/// around a tool call reports only its own tokens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_output_text_logprobs_skip_tool_calls_and_survive_truncation() {
    let mut truncated = token_ids("<think>Yes</think>Ye");
    let truncated_len = truncated.len();
    let (app, engine_task) = scored_responses_app(
        vec![
            (truncated.drain(..4).collect(), None),
            (truncated, Some(EngineCoreFinishReason::Length)),
        ],
        Some(1),
    )
    .await;
    assert_eq!(truncated_len, 7);
    let body = json!({
        "input": "hello", "stream": true,
        "include": ["message.output_text.logprobs"], "top_logprobs": 1,
    });
    let payloads = responses_payloads(&app, body.clone()).await;
    engine_task.await.expect("mock engine task");
    assert_eq!(payloads.last().unwrap()["type"], "response.incomplete");
    assert_streamed_answer_rows(
        &payloads,
        &[expected_row(5, b'Y', 1), expected_row(6, b'e', 1)],
    );

    let mut tokens = bytes_to_token_ids(
        b"Hi<tool_call>\n{\"name\":\"get_weather\", \"arguments\":{}}\n</tool_call>",
    );
    tokens.push(u32::from(b'!'));
    let (app, engine_task) =
        scored_responses_app(chunkings(&tokens, &[3])[2].clone(), Some(1)).await;
    let mut body = body;
    body["tools"] = json!([weather_function_tool()]);
    let payloads = responses_payloads(&app, body).await;
    engine_task.await.expect("mock engine task");
    let terminal = &payloads.last().unwrap()["response"];
    let types: Vec<_> = terminal["output"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["type"].clone())
        .collect();
    assert_eq!(types, ["message", "function_call"], "{terminal}");
    assert_streamed_answer_rows(
        &payloads,
        &[expected_row(0, b'H', 1), expected_row(1, b'i', 1)],
    );
}

/// A token reports its row with its first byte. A token `\n\nA` after
/// `</think>` starts in the framing the parser drops, so the answer `A` has
/// no row, and the answer keeps only the row of `B`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_output_text_logprobs_follow_the_first_byte_of_a_split_token() {
    const SPLIT: u32 = 0xF0F0;
    let mut tokens = token_ids("<think>x</think>");
    tokens.extend([SPLIT, u32::from(b'B'), u32::from(b'!')]);
    for chunks in chunkings(&tokens, &[3, 4]) {
        for stream in [true, false] {
            let backend = FakeChatBackend {
                tokenizer: Some(Arc::new(
                    fake_chat_tokenizer().with_regular_token("\n\nA", SPLIT),
                )),
                ..FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")
            };
            let (app, engine_task) =
                scored_responses_app_with(backend, Default::default(), chunks.clone(), Some(1))
                    .await;
            let payloads = responses_payloads(
                &app,
                json!({
                    "input": "hello",
                    "stream": stream,
                    "include": ["message.output_text.logprobs"],
                    "top_logprobs": 1,
                }),
            )
            .await;
            engine_task.await.expect("mock engine task");
            let expected = [expected_row(4, b'B', 1)];
            let terminal = if stream {
                assert_streamed_answer_rows(&payloads, &expected);
                &payloads.last().unwrap()["response"]
            } else {
                &payloads[0]
            };
            let case = format!("{chunks:?} stream={stream}");
            let part = message_part(terminal);
            assert_eq!(part["text"], "AB", "{case}");
            assert_eq!(part["logprobs"].as_array().unwrap(), &expected, "{case}");
        }
    }
}

/// `--return-tokens-as-token-ids` labels the sampled token and every candidate
/// `token_id:{id}` and leaves their bytes alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_output_text_logprob_tokens_follow_return_tokens_as_token_ids() {
    let chunks = vec![
        (vec![u32::from(b'A')], None),
        (vec![u32::from(b'!')], Some(EngineCoreFinishReason::Stop)),
    ];
    let options = ApiServerOptions {
        default_return_tokens_as_token_ids: true,
        ..Default::default()
    };
    let backend = FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B");
    let (app, engine_task) = scored_responses_app_with(backend, options, chunks, Some(2)).await;
    let payloads = responses_payloads(
        &app,
        json!({
            "input": "hello",
            "include": ["message.output_text.logprobs"],
            "top_logprobs": 2,
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    let part = message_part(&payloads[0]);
    assert_eq!(part["text"], "A");
    assert_eq!(
        part["logprobs"],
        json!([{
            "token": "token_id:65",
            "bytes": [b'A'],
            "logprob": sampled_logprob(0),
            "top_logprobs": [
                {"token": "token_id:90", "bytes": [b'Z'], "logprob": -0.5},
                {"token": "token_id:65", "bytes": [b'A'], "logprob": sampled_logprob(0)},
            ],
        }])
    );
}

/// Rows report each token's raw bytes, not the UTF-8 of its label: the three
/// byte tokens of `你` report one byte each, as sampled token and as candidate.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_output_text_logprob_bytes_are_the_raw_token_bytes() {
    let chunks = "你"
        .bytes()
        .map(|byte| (vec![u32::from(byte)], None))
        .chain([(vec![u32::from(b'!')], Some(EngineCoreFinishReason::Stop))])
        .collect();
    let (app, engine_task) = scored_responses_app(chunks, Some(2)).await;
    let payloads = responses_payloads(
        &app,
        json!({
            "input": "hello",
            "include": ["message.output_text.logprobs"],
            "top_logprobs": 2,
        }),
    )
    .await;
    engine_task.await.expect("mock engine task");
    let part = message_part(&payloads[0]);
    assert_eq!(part["text"], "你");
    let rows = part["logprobs"].as_array().unwrap();
    let bytes: Vec<_> = rows.iter().map(|row| &row["bytes"]).collect();
    assert_eq!(bytes, [&json!([0xE4]), &json!([0xBD]), &json!([0xA0])]);
    for row in rows {
        assert_eq!(row["top_logprobs"][1]["bytes"], row["bytes"], "{row}");
    }
}
