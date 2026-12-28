// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! With a parser, stop strings match only the content of a chat response.

use super::*;

fn qwen3_backend() -> Arc<FakeChatBackend> {
    Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B"))
}

/// Post `body` to a chat route whose model generates `output` and then ends at
/// its length limit.
async fn respond(uri: &str, mut body: serde_json::Value, output: &str) -> serde_json::Value {
    let (mut app, engine_task) = test_app_with_backend_and_stream_output_specs(
        qwen3_backend(),
        vec![(token_ids(output), Some(EngineCoreFinishReason::Length))],
    )
    .await;
    body["model"] = json!("Qwen/Qwen1.5-0.5B-Chat");
    let (status, response) = post_json(&mut app, uri, body).await;
    assert_eq!(status, StatusCode::OK, "{uri}: {response}");
    engine_task.finish().await;
    response
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stop_string_in_reasoning_does_not_end_the_output() {
    let messages = json!([{"role": "user", "content": "Hi"}]);
    for (uri, body, parts) in [
        (
            "/v1/chat/completions",
            json!({"messages": messages, "stop": ["</block>"]}),
            [
                ("/choices/0/message/reasoning", "draft </block>"),
                ("/choices/0/message/content", "<block>no"),
                ("/choices/0/finish_reason", "stop"),
                ("/choices/0/stop_reason", "</block>"),
            ],
        ),
        (
            "/v1/messages",
            json!({"messages": messages, "max_tokens": 128, "stop_sequences": ["</block>"]}),
            [
                ("/content/0/thinking", "draft </block>"),
                ("/content/1/text", "<block>no"),
                ("/stop_reason", "stop_sequence"),
                ("/stop_sequence", "</block>"),
            ],
        ),
        (
            "/v1/responses",
            json!({"input": "Hi", "stop": ["</block>"]}),
            [
                ("/output/0/content/0/text", "draft </block>"),
                ("/output/1/content/0/text", "<block>no"),
                ("/output/1/status", "completed"),
                ("/status", "completed"),
            ],
        ),
    ] {
        let output = "<think>draft </block></think><block>no</block> more";
        let response = respond(uri, body, output).await;
        for (pointer, expected) in parts {
            assert_eq!(
                response.pointer(pointer),
                Some(&json!(expected)),
                "{uri} {pointer}: {response}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stop_string_in_a_tool_call_does_not_end_the_output() {
    let response = respond(
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": [{"type": "function", "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            }}],
            "stop": ["Paris", "get_weather"],
        }),
        "Let me check.\n<tool_call>\n\
         {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    )
    .await;

    let message = &response["choices"][0]["message"];
    assert_eq!(message["content"], "Let me check.", "{response}");
    let function = &message["tool_calls"][0]["function"];
    assert_eq!(function["name"], "get_weather");
    assert_eq!(function["arguments"], r#"{"city": "Paris"}"#);
    assert_eq!(response["choices"][0]["stop_reason"], json!(null));
}

/// The engine never finishes these samples: each ends once its own content
/// completes the stop string, and counts as a normal finish.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn content_stop_string_ends_every_engine_request() {
    let (state, engine_task) = test_admin_state_with_backend_and_engine_script(
        default_ready_response(),
        qwen3_backend(),
        |state| state,
        |dealer, push| {
            boxed_test_future(async move {
                let mut request_ids = Vec::new();
                for text in ["<think>END</think>one END", "two END"] {
                    let request = decode_add_request(&recv_engine_message(dealer).await);
                    let output_specs = vec![(token_ids(text), None)];
                    send_outputs(
                        push,
                        engine_outputs_for_request(&request.request_id, output_specs),
                    )
                    .await;
                    request_ids.push(request.request_id);
                }
                let mut aborted = Vec::new();
                while aborted.len() < request_ids.len() {
                    let abort = recv_engine_message(dealer).await;
                    assert_eq!(abort[0].as_ref(), b"\x01");
                    aborted.extend(rmp_serde::from_slice::<Vec<String>>(&abort[1]).unwrap());
                }
                aborted.sort();
                request_ids.sort();
                assert_eq!(aborted, request_ids);
            })
        },
    )
    .await;
    let mut app = build_router_with_gates(state, RouteGates::default());
    let before = METRICS.render().unwrap();

    let body = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "messages": [{"role": "user", "content": "Hi"}],
        "stop": "END",
        "n": 2,
    });
    let (status, response) = tokio::time::timeout(
        Duration::from_secs(10),
        post_json(&mut app, "/v1/chat/completions", body),
    )
    .await
    .expect("the stop string ends both samples");
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.finish().await;

    let choices = response["choices"].as_array().unwrap();
    let mut contents: Vec<_> = choices
        .iter()
        .map(|choice| choice["message"]["content"].as_str().unwrap())
        .collect();
    contents.sort_unstable();
    assert_eq!(contents, ["one ", "two "]);
    for choice in choices {
        assert_eq!(choice["finish_reason"], "stop", "{response}");
        assert_eq!(choice["stop_reason"], "END", "{response}");
    }
    let finished = |reason: &str| {
        metric_delta(
            &before,
            &METRICS.render().unwrap(),
            "vllm:request_success_total",
            Some(&format!(
                "model_name=\"test-model\",engine=\"0\",finished_reason=\"{reason}\""
            )),
        )
    };
    assert_eq!((finished("stop"), finished("abort")), (2.0, 0.0));
}

/// The frontend that parses the output matches the stop strings, so a rendered
/// request carries them only when no parser is active for it.
#[tokio::test]
async fn render_leaves_out_stop_strings_with_a_parser() {
    let tool = json!([{"type": "function", "function": {"name": "f", "parameters": {}}}]);
    let hermes = || ParserSelection::Explicit("hermes".to_string());
    let qwen3 = || ParserSelection::Explicit("qwen3".to_string());
    for (tool_parser, reasoning_parser, tools, stop) in [
        (hermes(), ParserSelection::None, None, Some("END")),
        (hermes(), ParserSelection::None, Some(&tool), None),
        (ParserSelection::None, qwen3(), None, None),
    ] {
        let case = format!("{tool_parser:?}, {reasoning_parser:?}, tools: {tools:?}");
        let backend = FakeChatBackend::new().with_parser_selections(tool_parser, reasoning_parser);
        let mut app = build_render_router(Arc::new(RenderState {
            chat: ChatRequestProcessor::new(Arc::new(backend), None, None),
            ..test_render_state(Some(128))
        }));
        let mut body = json!({
            "model": "render-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 8,
            "stop": ["END"],
        });
        if let Some(tools) = tools {
            body["tools"] = tools.clone();
        }
        let uri = "/v1/chat/completions/render";

        let (status, rendered) = post_json(&mut app, uri, body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{case}: {rendered}");
        assert_eq!(
            rendered.pointer("/sampling_params/stop"),
            stop.map(|stop| json!([stop])).as_ref(),
            "{case}"
        );
        assert_eq!(rendered["stream"], json!(false), "{case}");

        body["stop"] = json!([""]);
        let (status, error) = post_json(&mut app, uri, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: {error}");
    }
}
