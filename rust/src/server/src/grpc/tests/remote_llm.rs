// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! A frontend over `GrpcLlm` (`--remote-generation-url`) generating on this
//! gRPC server, with the mock engine behind the worker.

use std::num::NonZeroU32;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use expect_test::expect;
use serde_json::json;
use tower::Service as _;
use vllm_engine_core_client::protocol::stats::PrefillStats;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;
use vllm_llm::{GenerateOutputStreamExt as _, Llm as _};
use vllm_remote_llm::GrpcLlm;
use vllm_text::{TextRequest, TextRequestProcessor};

use super::*;
use crate::config::ApiServerOptions;
use crate::routes::build_router;

/// The worker's gRPC server, with `worker` as its text backend and `script`
/// as its engine, serving `vllm.Control` only with `serve_control`, and a
/// `GrpcLlm` that generates on it.
async fn remote_llm<F>(
    worker: FakeTextBackend,
    serve_control: bool,
    script: F,
) -> (GrpcLlm, tokio::task::JoinHandle<()>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let (inference, control, engine_health, engine_task) = setup_grpc_service_with_engine_script(
        b"engine-remote-llm",
        default_ready_response(),
        Arc::new(worker),
        None,
        script,
    )
    .await;
    let (channel, server_task) = start_grpc_test_server(
        inference,
        serve_control.then_some(control),
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let llm = GrpcLlm::new(channel, NonZeroU32::new(1024).unwrap());
    // `GrpcLlm` turns ready once it knows whether the worker has a tokenizer.
    tokio::time::timeout(
        Duration::from_secs(10),
        llm.subscribe_readiness().wait_for(|r| *r),
    )
    .await
    .expect("the worker turns serving")
    .expect("readiness channel");
    (llm, server_task, engine_task)
}

/// The worker's gRPC server, with `worker` as its text backend and `script`
/// as its engine, and an HTTP frontend that generates on it through `GrpcLlm`.
async fn remote_llm_app<F>(
    worker: FakeTextBackend,
    script: F,
) -> (axum::Router, tokio::task::JoinHandle<()>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let (llm, server_task, engine_task) = remote_llm(worker, true, script).await;
    let chat = ChatLlm::from_shared_backend(llm, Arc::new(FakeTextBackend::default()));
    let state = AppState::new(vec!["test-model".to_string()], chat).with_api_server_options(
        ApiServerOptions {
            enable_prompt_tokens_details: true,
            ..Default::default()
        },
    );
    (build_router(Arc::new(state)), server_task, engine_task)
}

/// The first engine output of a prompt with 2 tokens served from the prefix
/// cache and 3 newly written to it, which only the first output reports.
fn first_output_with_cached_tokens(request_id: &str) -> EngineCoreOutput {
    EngineCoreOutput {
        prefill_stats: Some(Box::new(PrefillStats {
            num_prompt_tokens: 5,
            num_cached_tokens: 2,
            num_local_cached_tokens: 2,
            num_cache_creation_tokens: 3,
            ..Default::default()
        })),
        ..request_output(request_id, vec![b'h' as u32], None)
    }
}

/// Generates "hello" for the next request without finishing it, so that only
/// a stop string ends it, then expects the request's abort.
async fn generate_hello_until_aborted(dealer: &mut DealerSocket, push: &mut PushSocket) {
    let request_id = decode_add_request(&recv_engine_message(dealer).await).request_id;
    let mut outputs = vec![first_output_with_cached_tokens(&request_id)];
    outputs.extend(b"ello".map(|token| request_output(&request_id, vec![u32::from(token)], None)));
    send_outputs(
        push,
        RequestBatchOutputs {
            outputs,
            ..Default::default()
        }
        .into(),
    )
    .await;

    let abort = recv_engine_message(dealer).await;
    assert_eq!(abort[0].as_ref(), b"\x01");
    assert_eq!(
        decode_value(&abort[1]).expect("decode abort payload"),
        Value::Array(vec![Value::from(request_id)])
    );
}

/// The completion text, finish and stop reasons, and usage that `body` gets
/// from `/v1/completions`.
async fn post_completion(mut app: axum::Router, body: serde_json::Value) -> String {
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    let choice = &json["choices"][0];
    serde_json::to_string_pretty(&json!({
        "text": choice["text"],
        "finish_reason": choice["finish_reason"],
        "stop_reason": choice["stop_reason"],
        "usage": json["usage"],
    }))
    .expect("encode json")
}

/// A stop string that spans tokens reaches the worker, which matches it and
/// ends the request. The frontend cuts the text where the worker stopped, as
/// with a local engine, and reports the prefix-cache counts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_completion_stops_on_a_stop_string_that_spans_tokens() {
    let (app, server_task, engine_task) =
        remote_llm_app(FakeTextBackend::default(), |dealer, push| {
            boxed_test_future(generate_hello_until_aborted(dealer, push))
        })
        .await;

    let completion = post_completion(
        app,
        json!({"model": "test-model", "prompt": "hello", "max_tokens": 8, "stop": ["ll"]}),
    )
    .await;

    expect![[r#"
        {
          "text": "he",
          "finish_reason": "stop",
          "stop_reason": "ll",
          "usage": {
            "prompt_tokens": 5,
            "total_tokens": 9,
            "completion_tokens": 4,
            "prompt_tokens_details": {
              "cached_tokens": 2,
              "created_cache_tokens": 3
            },
            "completion_tokens_details": null
          }
        }"#]]
    .assert_eq(&completion);
    tokio::time::timeout(Duration::from_secs(10), engine_task)
        .await
        .expect("the worker aborts the request")
        .expect("mock engine task");
    server_task.abort();
}

/// The worker ends a request on a stop string with its terminal frame, which a
/// gateway between the two reads, rather than the frontend cancelling the RPC
/// once its own text layer matches the stop string.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_request_ends_with_the_worker_stop_string_finish() {
    request_ends_with_the_worker_stop_string_finish(true).await;
}

/// A gateway that routes only `vllm.Inference` hides the worker's
/// `vllm.Control`. `GrpcLlm` then assumes a worker with a tokenizer, and the
/// worker still ends the request on the stop string.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_request_ends_with_the_worker_stop_string_finish_without_control() {
    request_ends_with_the_worker_stop_string_finish(false).await;
}

async fn request_ends_with_the_worker_stop_string_finish(serve_control: bool) {
    let (llm, server_task, engine_task) =
        remote_llm(FakeTextBackend::default(), serve_control, |dealer, push| {
            boxed_test_future(generate_hello_until_aborted(dealer, push))
        })
        .await;
    let processor = TextRequestProcessor::new(Arc::new(FakeTextBackend::default()), 1024);
    let mut request = TextRequest::for_test();
    request.prompt = Prompt::Text("hello".to_string());
    request.decode_options.stop_strings = Some(vec!["ll".to_string()]);
    let prepared = processor.prepare(request).expect("prepare request");

    // `GrpcLlm` yields the terminal output only after the RPC ends with an OK
    // status, so this output is what the worker sent on the wire.
    let output = tokio::time::timeout(Duration::from_secs(10), async {
        llm.generate(prepared.generate_request).await?.collect_output().await
    })
    .await
    .expect("the worker ends the request")
    .expect("generate");

    expect![[r#"
        (
            "hell",
            Stop(
                Some(
                    Text(
                        "ll",
                    ),
                ),
            ),
        )
    "#]]
    .assert_debug_eq(&(
        String::from_utf8(output.token_ids.iter().map(|&id| id as u8).collect()).unwrap(),
        output.finish_reason,
    ));
    engine_task.await.expect("mock engine task");
    server_task.abort();
}

/// `include_stop_str_in_output` stays in the frontend: the worker ends the
/// request on the token that completes the stop string, and the frontend keeps
/// the string in the text.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_completion_keeps_the_stop_string_on_request() {
    let (app, server_task, engine_task) =
        remote_llm_app(FakeTextBackend::default(), |dealer, push| {
            boxed_test_future(generate_hello_until_aborted(dealer, push))
        })
        .await;

    let completion = post_completion(
        app,
        json!({
            "model": "test-model",
            "prompt": "hello",
            "max_tokens": 8,
            "stop": ["ll"],
            "include_stop_str_in_output": true,
        }),
    )
    .await;

    expect![[r#"
        {
          "text": "hell",
          "finish_reason": "stop",
          "stop_reason": "ll",
          "usage": {
            "prompt_tokens": 5,
            "total_tokens": 9,
            "completion_tokens": 4,
            "prompt_tokens_details": {
              "cached_tokens": 2,
              "created_cache_tokens": 3
            },
            "completion_tokens_details": null
          }
        }"#]]
    .assert_eq(&completion);
    tokio::time::timeout(Duration::from_secs(10), engine_task)
        .await
        .expect("the worker aborts the request")
        .expect("mock engine task");
    server_task.abort();
}

/// A worker without a tokenizer (`--skip-tokenizer-init`, `--tokens-only`)
/// rejects stop strings, so `GrpcLlm` keeps them and the frontend matches them
/// itself, as before the worker could.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_completion_stops_on_a_stop_string_without_a_worker_tokenizer() {
    let worker = FakeTextBackend {
        skip_tokenizer_init: true,
        ..Default::default()
    };
    let (app, server_task, engine_task) = remote_llm_app(worker, |dealer, push| {
        boxed_test_future(generate_hello_until_aborted(dealer, push))
    })
    .await;

    let completion = post_completion(
        app,
        json!({"model": "test-model", "prompt": "hello", "max_tokens": 8, "stop": ["ll"]}),
    )
    .await;

    expect![[r#"
        {
          "text": "he",
          "finish_reason": "stop",
          "stop_reason": "ll",
          "usage": {
            "prompt_tokens": 5,
            "total_tokens": 9,
            "completion_tokens": 4,
            "prompt_tokens_details": {
              "cached_tokens": 2,
              "created_cache_tokens": 3
            },
            "completion_tokens_details": null
          }
        }"#]]
    .assert_eq(&completion);
    tokio::time::timeout(Duration::from_secs(10), engine_task)
        .await
        .expect("the frontend cancels the request")
        .expect("mock engine task");
    server_task.abort();
}

/// A `GrpcLlm` request keeps its structured-output constraint, reasoning gate
/// and stream interval through the worker's gRPC server.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_forwards_structured_outputs_and_stream_interval() {
    let schema = serde_json::json!({"type": "object", "properties": {"b": {}, "a": {}}});
    let tag = r#"{"type": "structural_tag", "format": {"type": "any_text"}}"#;
    // The worker parses a schema sent as a string.
    let cases = [
        (StructuredOutputsParams::json(schema.clone()), None),
        (
            StructuredOutputsParams::json(schema.to_string().into()),
            Some(StructuredOutputsParams::json(schema)),
        ),
        (StructuredOutputsParams::regex("a+"), None),
        (
            StructuredOutputsParams::choice(vec!["yes".into(), "no".into()]),
            None,
        ),
        (StructuredOutputsParams::grammar("root ::= \"a\""), None),
        (StructuredOutputsParams::json_object(), None),
        (StructuredOutputsParams::structural_tag(tag), None),
    ];
    let (received_tx, mut received) = tokio::sync::mpsc::unbounded_channel();
    let num_requests = cases.len();
    let (llm, server_task, engine_task) =
        remote_llm(FakeTextBackend::default(), true, move |dealer, push| {
            boxed_test_future(async move {
                for _ in 0..num_requests {
                    let request = decode_add_request(&recv_engine_message(dealer).await);
                    let outputs = (0..6)
                        .map(|i| {
                            let finish = (i == 5).then_some(EngineCoreFinishReason::Length);
                            (vec![u32::from(b'a') + i], finish)
                        })
                        .collect();
                    send_outputs(
                        push,
                        engine_outputs_for_request(&request.request_id, outputs),
                    )
                    .await;
                    received_tx.send(request).expect("test receives the request");
                }
            })
        })
        .await;
    let processor = TextRequestProcessor::new(Arc::new(FakeTextBackend::default()), 1024);

    for (sent, parsed) in cases {
        let mut request = TextRequest::for_test();
        request.sampling_params.structured_outputs = Some(sent.clone());
        request.sampling_params.stream_interval = NonZeroU32::new(4);
        request.reasoning_ended = Some(false);
        let prepared = processor.prepare(request).expect("prepare request");
        let outputs = llm.generate(prepared.generate_request).await.expect("generate");
        let sizes: Vec<_> =
            outputs.map(|output| output.expect("output").token_ids.len()).collect().await;
        assert_eq!(sizes, [1, 4, 1]);

        let request = received.recv().await.expect("engine request");
        let structured_outputs = request.sampling_params.unwrap().structured_outputs.unwrap();
        assert_eq!(structured_outputs.params, parsed.unwrap_or(sent));
        assert_eq!(request.reasoning_ended, Some(false));
    }
    engine_task.await.expect("mock engine task");
    server_task.abort();
}

const WIDE_PNG_DATA_URI: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAHAAAAA4CAIAAACqiesdAAAAgElEQVR4nO3QAQkAIADAMOMY0YjGsoTgkcEDnI25ti42nh98FlCg7YACbQcUaDugQNsBBdoOKNB2QIG2Awq0HVCg7YACbQcUaDugQNsBBdoOKNB2QIG2Awq0HVCg7YACbQcUaDugQNsBBdoOKNB2QIG2Awq0HVCg7YACbQcUaLsDFgF1/yNNcDUAAAAASUVORK5CYII=";

struct MultimodalChatRenderer;

impl ChatRenderer for MultimodalChatRenderer {
    fn render(&self, request: &ChatRequest) -> vllm_chat::Result<RenderedPrompt> {
        let mut rendered = String::new();
        for message in &request.messages {
            let content = match message {
                vllm_chat::ChatMessage::System { content }
                | vllm_chat::ChatMessage::Developer { content, .. }
                | vllm_chat::ChatMessage::User { content }
                | vllm_chat::ChatMessage::ToolResponse { content, .. }
                | vllm_chat::ChatMessage::Custom { content, .. } => content,
                vllm_chat::ChatMessage::Assistant { .. } => continue,
            };
            match content {
                vllm_chat::ChatContent::Text(text) => rendered.push_str(text),
                vllm_chat::ChatContent::Parts(parts) => {
                    for part in parts {
                        match part {
                            vllm_chat::ChatContentPart::Text { text } => rendered.push_str(text),
                            vllm_chat::ChatContentPart::ImageUrl { .. } => {
                                rendered.push_str("<|image_pad|>");
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(RenderedPrompt {
            prompt: Prompt::Text(rendered),
            media_order: None,
            effective_template_kwargs: Default::default(),
        })
    }
}

struct MultimodalChatBackend {
    model_info: vllm_chat::multimodal::MultimodalModelInfo,
}

impl TextBackend for MultimodalChatBackend {
    fn tokenizer(&self) -> DynTokenizer {
        Arc::new(TestTokenizer::new().with_regular_token("<|image_pad|>", QWEN_IMAGE_TOKEN_ID))
    }

    fn model_id(&self) -> &str {
        "test-model"
    }
}

impl ChatBackend for MultimodalChatBackend {
    fn chat_renderer(&self) -> DynChatRenderer {
        Arc::new(MultimodalChatRenderer)
    }

    fn multimodal_model_info(&self) -> Option<&vllm_chat::multimodal::MultimodalModelInfo> {
        Some(&self.model_info)
    }

    fn new_chat_output_processor(
        &self,
        request: &mut ChatRequest,
        options: NewChatOutputProcessorOptions,
    ) -> vllm_chat::Result<DynChatOutputProcessor> {
        let parsers = ResolvedParsers::new(
            self.model_id(),
            self.tokenizer(),
            &ParserSelection::Auto,
            &ParserSelection::Auto,
            &crate::builtin_registry(),
        )?;
        Ok(Box::new(DefaultChatOutputProcessor::new(
            request,
            &parsers,
            options.tool_strict_level,
        )?))
    }
}

fn multimodal_chat_backend() -> Arc<dyn ChatTextBackend> {
    Arc::new(MultimodalChatBackend {
        model_info: qwen_multimodal_model_info(Default::default()),
    })
}

async fn remote_llm_with_backend<F>(
    worker: Arc<dyn ChatTextBackend>,
    serve_control: bool,
    script: F,
) -> (GrpcLlm, tokio::task::JoinHandle<()>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let (inference, control, engine_health, engine_task) = setup_grpc_service_with_engine_script(
        b"engine-remote-mm",
        default_ready_response(),
        worker,
        None,
        script,
    )
    .await;
    let (channel, server_task) = start_grpc_test_server(
        inference,
        serve_control.then_some(control),
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let llm = GrpcLlm::new(channel, NonZeroU32::new(1024).unwrap());
    tokio::time::timeout(
        Duration::from_secs(10),
        llm.subscribe_readiness().wait_for(|r| *r),
    )
    .await
    .expect("the worker turns serving")
    .expect("readiness channel");
    (llm, server_task, engine_task)
}

async fn post_chat(
    mut app: axum::Router,
    body: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("build chat request"),
        )
        .await
        .expect("call chat app");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read chat response");
    let json = serde_json::from_slice(&bytes).expect("decode chat json");
    (status, json)
}

/// A multimodal chat request routed through `GrpcLlm` expands placeholders on
/// the frontend without decoding pixel tensors, forwards compact raw image
/// bytes + placeholder metadata over gRPC, and produces the exact same
/// `EngineCoreRequest` (`prompt_token_ids` and `mm_features`) and HTTP response
/// as a local `EngineCoreLlm` frontend.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_multimodal_chat_matches_local() {
    let request_body = json!({
        "model": "test-model",
        "max_tokens": 8,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first:"},
                    {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI, "detail": "high"}},
                    {"type": "text", "text": " second:"},
                    {"type": "image_url", "image_url": {"url": WIDE_PNG_DATA_URI, "detail": "low"}},
                    {"type": "text", "text": " done"}
                ]
            }
        ]
    });

    // Local `EngineCoreLlm` baseline.
    let (local_tx, mut local_rx) = tokio::sync::mpsc::unbounded_channel();
    let (local_state, _local_health, local_engine) = setup_app_state_with_engine_script(
        b"engine-local-mm",
        default_ready_response(),
        multimodal_chat_backend(),
        move |dealer, push| {
            boxed_test_future(async move {
                let request = decode_add_request(&recv_engine_message(dealer).await);
                send_outputs(
                    push,
                    engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
                )
                .await;
                local_tx.send(request).expect("send local engine request");
            })
        },
    )
    .await;
    let (local_status, local_json) =
        post_chat(build_router(local_state), request_body.clone()).await;
    assert_eq!(
        local_status,
        StatusCode::OK,
        "local chat failed: {local_json}"
    );
    let local_request = local_rx.recv().await.expect("local engine request");
    local_engine.await.expect("local mock engine");

    // Remote `GrpcLlm` frontend -> gRPC worker -> mock engine.
    let (remote_tx, mut remote_rx) = tokio::sync::mpsc::unbounded_channel();
    let (llm, server_task, remote_engine) =
        remote_llm_with_backend(multimodal_chat_backend(), true, move |dealer, push| {
            boxed_test_future(async move {
                let request = decode_add_request(&recv_engine_message(dealer).await);
                send_outputs(
                    push,
                    engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
                )
                .await;
                remote_tx.send(request).expect("send remote engine request");
            })
        })
        .await;
    let chat = ChatLlm::from_shared_backend(llm, multimodal_chat_backend());
    let state = AppState::new(vec!["test-model".to_string()], chat);
    let (remote_status, remote_json) = post_chat(build_router(Arc::new(state)), request_body).await;
    assert_eq!(
        remote_status,
        StatusCode::OK,
        "remote chat failed: {remote_json}"
    );
    let remote_request = remote_rx.recv().await.expect("remote engine request");
    remote_engine.await.expect("remote mock engine");
    server_task.abort();

    assert_eq!(
        remote_json["choices"][0]["message"]["content"],
        local_json["choices"][0]["message"]["content"]
    );
    assert_eq!(
        remote_json["choices"][0]["finish_reason"],
        local_json["choices"][0]["finish_reason"]
    );
    assert_eq!(remote_json["usage"], local_json["usage"]);

    assert_eq!(
        remote_request.prompt_token_ids,
        local_request.prompt_token_ids
    );
    let local_features = local_request.mm_features.expect("local mm_features");
    let remote_features = remote_request.mm_features.expect("remote mm_features");
    assert_eq!(local_features.len(), 2);
    assert_ne!(
        local_features[0].mm_position.length, local_features[1].mm_position.length,
        "test images should exercise distinct placeholder lengths"
    );
    assert_eq!(remote_features, local_features);
}

/// `GrpcLlm` fails closed on multimodal requests whenever the worker does not
/// explicitly advertise `supports_pre_expanded_media` in `ModelInfo` — both
/// when `vllm.Control` is unavailable behind a gateway and when the worker is
/// text-only — rejecting before fetching remote media or submitting to the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_rejects_multimodal_when_worker_lacks_pre_expanded_support() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind media spy");
    let media_url = format!(
        "http://{}/should-not-fetch.png",
        listener.local_addr().unwrap()
    );
    let fetch_count = Arc::new(AtomicUsize::new(0));
    let fetch_counter = Arc::clone(&fetch_count);
    let spy_task = tokio::spawn(async move {
        while let Ok((_stream, _)) = listener.accept().await {
            fetch_counter.fetch_add(1, Ordering::SeqCst);
        }
    });

    let request_body = json!({
        "model": "test-model",
        "max_tokens": 8,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe "},
                    {"type": "image_url", "image_url": {"url": media_url}}
                ]
            }
        ]
    });

    for (label, worker, serve_control) in [
        ("missing control service", multimodal_chat_backend(), false),
        (
            "text-only worker",
            Arc::new(FakeTextBackend::default()) as Arc<dyn ChatTextBackend>,
            true,
        ),
    ] {
        let (llm, server_task, engine_task) =
            remote_llm_with_backend(worker, serve_control, |_dealer, _push| {
                boxed_test_future(async {})
            })
            .await;
        let chat = ChatLlm::from_shared_backend(llm, multimodal_chat_backend());
        let state = AppState::new(vec!["test-model".to_string()], chat);
        let (status, json) = post_chat(build_router(Arc::new(state)), request_body.clone()).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{label}: expected 400 Bad Request, got {status}: {json}"
        );
        let message = json["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("remote worker does not support pre-expanded multimodal media"),
            "{label}: unexpected error message: {message}"
        );
        engine_task.await.expect("mock engine receives no request");
        server_task.abort();
    }
    spy_task.abort();
    assert_eq!(
        fetch_count.load(Ordering::SeqCst),
        0,
        "frontend must reject before fetching media when worker lacks pre-expanded support"
    );
}
