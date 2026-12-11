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
use vllm_chat::ChatMessage;
use vllm_engine_core_client::protocol::stats::PrefillStats;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;
use vllm_llm::{GenerateOutputStreamExt as _, Llm as _};
use vllm_remote_llm::GrpcLlm;
use vllm_text::{TextRequest, TextRequestProcessor};

use super::*;
use crate::config::ApiServerOptions;
use crate::grpc::pb;
use crate::routes::build_router;
use crate::routes::tests::sse_json_payloads;

/// The worker's gRPC server, with `worker` as its text backend and `script`
/// as its engine, which reports `ready`, serving `vllm.Control` only with
/// `serve_control`, and a `GrpcLlm` that generates on it.
async fn remote_llm<F>(
    worker: FakeTextBackend,
    ready: EngineCoreReadyResponse,
    serve_control: bool,
    script: F,
) -> (GrpcLlm, tokio::task::JoinHandle<()>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let (inference, control, engine_health, engine_task) = setup_grpc_service_with_engine_script(
        b"engine-remote-llm",
        ready,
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
    wait_ready(&llm).await;
    (llm, server_task, engine_task)
}

/// `GrpcLlm` turns ready once it knows whether the worker has a tokenizer.
async fn wait_ready(llm: &GrpcLlm) {
    tokio::time::timeout(
        Duration::from_secs(10),
        llm.subscribe_readiness().wait_for(|r| *r),
    )
    .await
    .expect("the worker turns serving")
    .expect("readiness channel");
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
    let (llm, server_task, engine_task) =
        remote_llm(worker, default_ready_response(), true, script).await;
    (app_over(llm), server_task, engine_task)
}

/// An HTTP frontend that generates through `llm`.
fn app_over(llm: GrpcLlm) -> axum::Router {
    let chat = ChatLlm::from_shared_backend(llm, Arc::new(FrontendBackend::default()));
    let state = AppState::new(vec!["test-model".to_string()], chat);
    build_router(Arc::new(with_test_options(state)))
}

fn with_test_options(state: AppState) -> AppState {
    state.with_api_server_options(ApiServerOptions {
        enable_prompt_tokens_details: true,
        ..Default::default()
    })
}

/// The same frontend as `remote_llm_app`, generating on a local mock engine
/// that runs `script`.
async fn local_app<F>(script: F) -> (axum::Router, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let (state, _health, engine_task) = setup_app_state_with_engine_script(
        b"engine-local-llm",
        default_ready_response(),
        Arc::new(FrontendBackend::default()),
        script,
    )
    .await;
    let state = Arc::into_inner(state).expect("the state has no other owner");
    (
        build_router(Arc::new(with_test_options(state))),
        engine_task,
    )
}

/// An engine script for one request, given its ID, as a function pointer so
/// that one scenario can run it against both a remote and a local engine.
type Script = for<'a> fn(&'a mut DealerSocket, &'a mut PushSocket, String) -> TestFuture<'a>;

/// Runs `script` on the next engine request, after passing the request to
/// `on_request`.
fn serve_request(
    script: Script,
    on_request: impl FnOnce(EngineCoreRequest) + Send + 'static,
) -> impl for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static
{
    move |dealer, push| {
        boxed_test_future(async move {
            let request = recv_add_request(dealer).await;
            let request_id = request.request_id.clone();
            on_request(request);
            script(dealer, push, request_id).await;
        })
    }
}

/// The frontend's text and chat backend. Unlike `FakeTextBackend`, whose chat
/// renderer returns an empty prompt, it renders the messages' text, so that
/// chat-style requests have prompt tokens. The worker keeps `FakeTextBackend`:
/// it receives token IDs.
#[derive(Default)]
struct FrontendBackend(FakeTextBackend);

impl TextBackend for FrontendBackend {
    fn tokenizer(&self) -> DynTokenizer {
        self.0.tokenizer()
    }

    fn model_id(&self) -> &str {
        self.0.model_id()
    }

    fn sampling_hints(&self) -> vllm_text::Result<SamplingHints> {
        self.0.sampling_hints()
    }
}

impl ChatBackend for FrontendBackend {
    fn chat_renderer(&self) -> DynChatRenderer {
        Arc::new(JoinedTextRenderer)
    }

    fn new_chat_output_processor(
        &self,
        request: &mut ChatRequest,
        options: NewChatOutputProcessorOptions,
    ) -> vllm_chat::Result<DynChatOutputProcessor> {
        self.0.new_chat_output_processor(request, options)
    }
}

struct JoinedTextRenderer;

impl ChatRenderer for JoinedTextRenderer {
    fn render(&self, request: &ChatRequest) -> vllm_chat::Result<RenderedPrompt> {
        let text = request
            .messages
            .iter()
            .map(ChatMessage::text_content)
            .collect::<vllm_chat::Result<Vec<_>>>()?
            .join("\n");
        Ok(RenderedPrompt {
            prompt: Prompt::Text(text),
            media_order: None,
            effective_template_kwargs: Default::default(),
        })
    }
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

async fn recv_add_request(dealer: &mut DealerSocket) -> EngineCoreRequest {
    decode_add_request(&recv_engine_message(dealer).await)
}

/// Sends "h" and then `tail` for `request_id` without finishing it.
async fn send_h_and_then(push: &mut PushSocket, request_id: &str, tail: &[u8]) {
    let mut outputs = vec![first_output_with_cached_tokens(request_id)];
    outputs.extend(
        tail.iter()
            .map(|&token| request_output(request_id, vec![u32::from(token)], None)),
    );
    send_outputs(
        push,
        RequestBatchOutputs {
            outputs,
            ..Default::default()
        }
        .into(),
    )
    .await;
}

async fn expect_abort(dealer: &mut DealerSocket, request_id: String) {
    let abort = recv_engine_message(dealer).await;
    assert_eq!(abort[0].as_ref(), b"\x01");
    assert_eq!(
        decode_value(&abort[1]).expect("decode abort payload"),
        Value::Array(vec![Value::from(request_id)])
    );
}

/// Generates "hello" for the request without finishing it, so that only
/// a stop string ends it, then expects the request's abort.
fn hello_until_aborted<'a>(
    dealer: &'a mut DealerSocket,
    push: &'a mut PushSocket,
    request_id: String,
) -> TestFuture<'a> {
    boxed_test_future(async move {
        send_h_and_then(push, &request_id, b"ello").await;
        expect_abort(dealer, request_id).await;
    })
}

/// Generates "hel" and finishes the request at its length limit.
fn hel_until_length<'a>(
    _dealer: &'a mut DealerSocket,
    push: &'a mut PushSocket,
    request_id: String,
) -> TestFuture<'a> {
    boxed_test_future(async move {
        send_outputs(
            push,
            RequestBatchOutputs {
                outputs: vec![
                    first_output_with_cached_tokens(&request_id),
                    request_output(&request_id, vec![u32::from(b'e')], None),
                    request_output(
                        &request_id,
                        vec![u32::from(b'l')],
                        Some(EngineCoreFinishReason::Length),
                    ),
                ],
                ..Default::default()
            }
            .into(),
        )
        .await;
    })
}

/// Sends "he" for the request, then expects its abort once the client
/// goes away.
fn hello_prefix_until_aborted<'a>(
    dealer: &'a mut DealerSocket,
    push: &'a mut PushSocket,
    request_id: String,
) -> TestFuture<'a> {
    boxed_test_future(async move {
        send_h_and_then(push, &request_id, b"e").await;
        expect_abort(dealer, request_id).await;
    })
}

fn json_request(uri: &str, body: &serde_json::Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("build request")
}

/// Posts `body` to `uri`. A streaming response comes back as its SSE JSON
/// payloads in an array, anything else as its JSON body.
async fn post_json(
    mut app: axum::Router,
    uri: &str,
    body: &serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let response = app.call(json_request(uri, body)).await.expect("call app");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let text = String::from_utf8(bytes.to_vec()).expect("utf-8 body");
    let json = if status == StatusCode::OK && body["stream"] == true {
        sse_json_payloads(&text).into()
    } else {
        serde_json::from_str(&text).expect("json body")
    };
    (status, json)
}

/// Replaces what differs between two runs of a request, such as generated IDs
/// and timestamps, with a placeholder.
fn normalize(value: &mut serde_json::Value) {
    const GENERATED: [&str; 6] = [
        "id",
        "item_id",
        "created",
        "created_at",
        "completed_at",
        "system_fingerprint",
    ];
    match value {
        serde_json::Value::Object(map) => {
            for (key, value) in map {
                if GENERATED.contains(&key.as_str()) && !value.is_null() {
                    *value = json!("<placeholder>");
                } else {
                    normalize(value);
                }
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(normalize),
        _ => {}
    }
}

/// Waits for the mock engine's script to finish, so that the assertions in it
/// ran.
async fn finish_engine(engine_task: MockEngineTask) {
    tokio::time::timeout(Duration::from_secs(10), engine_task)
        .await
        .expect("the engine script finishes")
        .expect("mock engine task");
}

/// Removes the error messages, which differ between the two engines: over
/// `GrpcLlm` they carry the worker's gRPC status.
fn without_error_messages(value: &serde_json::Value) -> serde_json::Value {
    let mut value = value.clone();
    fn remove(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(map) => {
                if let Some(serde_json::Value::Object(error)) = map.get_mut("error") {
                    error.remove("message");
                }
                map.values_mut().for_each(remove);
            }
            serde_json::Value::Array(items) => items.iter_mut().for_each(remove),
            _ => {}
        }
    }
    remove(&mut value);
    value
}

fn pretty(value: &serde_json::Value) -> String {
    serde_json::to_string_pretty(value).expect("encode json")
}

/// Runs `body` against `uri` twice, over `GrpcLlm` and over a local engine,
/// both running `script`, and checks that the engine requests and the
/// responses are the same apart from error messages. Returns the remote status
/// and normalized body.
async fn post_matching_local(
    uri: &str,
    body: serde_json::Value,
    script: Script,
) -> serde_json::Value {
    let (remote_tx, remote_request) = tokio::sync::oneshot::channel();
    let (app, server_task, engine_task) = remote_llm_app(
        FakeTextBackend::default(),
        serve_request(script, |request| remote_tx.send(request).unwrap()),
    )
    .await;
    let mut remote = post_json(app, uri, &body).await;
    finish_engine(engine_task).await;
    server_task.abort();

    let (local_tx, local_request) = tokio::sync::oneshot::channel();
    let (app, engine_task) = local_app(serve_request(script, |request| {
        local_tx.send(request).unwrap()
    }))
    .await;
    let mut local = post_json(app, uri, &body).await;
    finish_engine(engine_task).await;

    let [remote_request, local_request] =
        [remote_request.await, local_request.await].map(|request| EngineCoreRequest {
            request_id: "<placeholder>".to_string(),
            arrival_time: 0.0,
            // The worker does not get the frontend's ID, so it makes its own.
            external_req_id: None,
            ..request.expect("the engine receives the request")
        });
    assert_eq!(
        remote_request, local_request,
        "GrpcLlm sends a different engine request"
    );

    let [remote, local] = [&mut remote, &mut local].map(|(status, body)| {
        normalize(body);
        json!({"status": status.as_u16(), "body": body})
    });
    assert_eq!(
        without_error_messages(&remote),
        without_error_messages(&local),
        "GrpcLlm differs from a local engine"
    );
    remote
}

/// The completion text, finish and stop reasons, and usage that `body` gets
/// from `/v1/completions`.
async fn post_completion(app: axum::Router, body: serde_json::Value) -> String {
    let (status, json) = post_json(app, "/v1/completions", &body).await;
    assert_eq!(status, StatusCode::OK);
    let choice = &json["choices"][0];
    pretty(&json!({
        "text": choice["text"],
        "finish_reason": choice["finish_reason"],
        "stop_reason": choice["stop_reason"],
        "usage": json["usage"],
    }))
}

/// A stop string that spans tokens reaches the worker, which matches it and
/// ends the request. The frontend cuts the text where the worker stopped, as
/// with a local engine, and reports the prefix-cache counts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_completion_stops_on_a_stop_string_that_spans_tokens() {
    let (app, server_task, engine_task) = remote_llm_app(
        FakeTextBackend::default(),
        serve_request(hello_until_aborted, drop),
    )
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
    finish_engine(engine_task).await;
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
    let (llm, server_task, engine_task) = remote_llm(
        FakeTextBackend::default(),
        default_ready_response(),
        serve_control,
        serve_request(hello_until_aborted, drop),
    )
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
    finish_engine(engine_task).await;
    server_task.abort();
}

/// `include_stop_str_in_output` stays in the frontend: the worker ends the
/// request on the token that completes the stop string, and the frontend keeps
/// the string in the text.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_completion_keeps_the_stop_string_on_request() {
    let (app, server_task, engine_task) = remote_llm_app(
        FakeTextBackend::default(),
        serve_request(hello_until_aborted, drop),
    )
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
    finish_engine(engine_task).await;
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
    let (app, server_task, engine_task) =
        remote_llm_app(worker, serve_request(hello_until_aborted, drop)).await;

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
    finish_engine(engine_task).await;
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
    let (llm, server_task, engine_task) = remote_llm(
        FakeTextBackend::default(),
        default_ready_response(),
        true,
        move |dealer, push| {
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
        },
    )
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

fn chat_messages() -> serde_json::Value {
    json!([{"role": "user", "content": "hello"}])
}

/// Chat over `GrpcLlm`: the worker's stop string finish, `stop_reason` and
/// both prefix-cache counts reach the response as with a local engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_chat_matches_local() {
    let response = post_matching_local(
        "/v1/chat/completions",
        json!({"model": "test-model", "messages": chat_messages(), "max_tokens": 8, "stop": ["ll"]}),
        hello_until_aborted,
    )
    .await;
    expect![[r#"
        {
          "status": 200,
          "body": {
            "id": "<placeholder>",
            "object": "chat.completion",
            "created": "<placeholder>",
            "model": "test-model",
            "choices": [
              {
                "index": 0,
                "message": {
                  "role": "assistant",
                  "content": "he",
                  "refusal": null,
                  "audio": null,
                  "function_call": null,
                  "reasoning": null
                },
                "logprobs": null,
                "finish_reason": "stop",
                "stop_reason": "ll",
                "token_ids": null,
                "routed_experts": null,
                "weight_versions": null
              }
            ],
            "service_tier": null,
            "usage": {
              "prompt_tokens": 5,
              "total_tokens": 9,
              "completion_tokens": 4,
              "prompt_tokens_details": {
                "cached_tokens": 2,
                "created_cache_tokens": 3
              },
              "completion_tokens_details": null
            },
            "metrics": null,
            "system_fingerprint": null,
            "prompt_logprobs": null,
            "prompt_token_ids": null,
            "prompt_text": null,
            "kv_transfer_params": null,
            "ec_transfer_params": null
          }
        }"#]]
    .assert_eq(&pretty(&response));
}

/// The same as `remote_llm_chat_matches_local`, streamed, with the usage in
/// its own final chunk.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_chat_stream_matches_local() {
    let response = post_matching_local(
        "/v1/chat/completions",
        json!({
            "model": "test-model",
            "messages": chat_messages(),
            "max_tokens": 8,
            "stop": ["ll"],
            "stream": true,
            "stream_options": {"include_usage": true},
        }),
        hello_until_aborted,
    )
    .await;
    expect![[r#"
        {
          "status": 200,
          "body": [
            {
              "id": "<placeholder>",
              "object": "chat.completion.chunk",
              "created": "<placeholder>",
              "model": "test-model",
              "choices": [
                {
                  "index": 0,
                  "delta": {
                    "role": "assistant"
                  },
                  "finish_reason": null
                }
              ],
              "prompt_token_ids": null,
              "prompt_text": null
            },
            {
              "id": "<placeholder>",
              "object": "chat.completion.chunk",
              "created": "<placeholder>",
              "model": "test-model",
              "choices": [
                {
                  "index": 0,
                  "delta": {
                    "content": "h"
                  },
                  "finish_reason": null
                }
              ]
            },
            {
              "id": "<placeholder>",
              "object": "chat.completion.chunk",
              "created": "<placeholder>",
              "model": "test-model",
              "choices": [
                {
                  "index": 0,
                  "delta": {
                    "content": "e"
                  },
                  "finish_reason": null
                }
              ]
            },
            {
              "id": "<placeholder>",
              "object": "chat.completion.chunk",
              "created": "<placeholder>",
              "model": "test-model",
              "choices": [
                {
                  "index": 0,
                  "delta": {},
                  "finish_reason": "stop",
                  "stop_reason": "ll"
                }
              ]
            },
            {
              "id": "<placeholder>",
              "object": "chat.completion.chunk",
              "created": "<placeholder>",
              "model": "test-model",
              "choices": [],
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
            }
          ]
        }"#]]
    .assert_eq(&pretty(&response));
}

/// A length finish is `status: incomplete` in Responses.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_responses_matches_local() {
    let response = post_matching_local(
        "/v1/responses",
        json!({"model": "test-model", "input": "hello", "max_output_tokens": 3}),
        hel_until_length,
    )
    .await;
    expect![[r#"
        {
          "status": 200,
          "body": {
            "id": "<placeholder>",
            "object": "response",
            "created_at": "<placeholder>",
            "status": "incomplete",
            "error": null,
            "background": false,
            "incomplete_details": {
              "reason": "max_output_tokens"
            },
            "instructions": null,
            "max_output_tokens": 3,
            "model": "test-model",
            "output": [
              {
                "type": "message",
                "id": "<placeholder>",
                "role": "assistant",
                "status": "incomplete",
                "content": [
                  {
                    "type": "output_text",
                    "text": "hel",
                    "annotations": []
                  }
                ]
              }
            ],
            "parallel_tool_calls": true,
            "previous_response_id": null,
            "prompt": null,
            "reasoning": null,
            "service_tier": "auto",
            "temperature": 1.0,
            "text": null,
            "tool_choice": "none",
            "tools": [],
            "top_p": 1.0,
            "top_logprobs": null,
            "truncation": "disabled",
            "usage": {
              "input_tokens": 5,
              "input_tokens_details": {
                "cached_tokens": 2,
                "cache_write_tokens": 3,
                "input_tokens_per_turn": [],
                "cached_tokens_per_turn": []
              },
              "output_tokens": 3,
              "output_tokens_details": {
                "reasoning_tokens": 0,
                "tool_output_tokens": 0,
                "output_tokens_per_turn": [],
                "tool_output_tokens_per_turn": []
              },
              "total_tokens": 8
            },
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "kv_transfer_params": null,
            "ec_transfer_params": null,
            "max_tool_calls": null,
            "metadata": null,
            "prompt_cache_key": null,
            "prompt_cache_options": null,
            "prompt_cache_retention": null,
            "safety_identifier": null,
            "user": null
          }
        }"#]]
    .assert_eq(&pretty(&response));
}

/// The same as `remote_llm_responses_matches_local`, streamed: the events end
/// with `response.incomplete`, which carries the usage.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_responses_stream_matches_local() {
    let mut response = post_matching_local(
        "/v1/responses",
        json!({"model": "test-model", "input": "hello", "max_output_tokens": 3, "stream": true}),
        hel_until_length,
    )
    .await;
    // `remote_llm_responses_matches_local` shows the whole response object.
    for event in response["body"].as_array_mut().expect("events") {
        if let Some(object) = event.get_mut("response") {
            *object = json!({"status": object["status"], "usage": object["usage"]});
        }
    }
    expect![[r#"
        {
          "status": 200,
          "body": [
            {
              "type": "response.created",
              "sequence_number": 0,
              "response": {
                "status": "in_progress",
                "usage": null
              }
            },
            {
              "type": "response.in_progress",
              "sequence_number": 1,
              "response": {
                "status": "in_progress",
                "usage": null
              }
            },
            {
              "type": "response.output_item.added",
              "sequence_number": 2,
              "output_index": 0,
              "item": {
                "type": "message",
                "id": "<placeholder>",
                "role": "assistant",
                "status": "in_progress",
                "content": []
              }
            },
            {
              "type": "response.content_part.added",
              "sequence_number": 3,
              "item_id": "<placeholder>",
              "output_index": 0,
              "content_index": 0,
              "part": {
                "type": "output_text",
                "text": "",
                "annotations": [],
                "logprobs": []
              }
            },
            {
              "type": "response.output_text.delta",
              "sequence_number": 4,
              "item_id": "<placeholder>",
              "output_index": 0,
              "content_index": 0,
              "delta": "h",
              "logprobs": []
            },
            {
              "type": "response.output_text.delta",
              "sequence_number": 5,
              "item_id": "<placeholder>",
              "output_index": 0,
              "content_index": 0,
              "delta": "e",
              "logprobs": []
            },
            {
              "type": "response.output_text.delta",
              "sequence_number": 6,
              "item_id": "<placeholder>",
              "output_index": 0,
              "content_index": 0,
              "delta": "l",
              "logprobs": []
            },
            {
              "type": "response.output_text.done",
              "sequence_number": 7,
              "item_id": "<placeholder>",
              "output_index": 0,
              "content_index": 0,
              "text": "hel",
              "logprobs": []
            },
            {
              "type": "response.content_part.done",
              "sequence_number": 8,
              "item_id": "<placeholder>",
              "output_index": 0,
              "content_index": 0,
              "part": {
                "type": "output_text",
                "text": "hel",
                "annotations": []
              }
            },
            {
              "type": "response.output_item.done",
              "sequence_number": 9,
              "output_index": 0,
              "item": {
                "type": "message",
                "id": "<placeholder>",
                "role": "assistant",
                "status": "incomplete",
                "content": [
                  {
                    "type": "output_text",
                    "text": "hel",
                    "annotations": []
                  }
                ]
              }
            },
            {
              "type": "response.incomplete",
              "sequence_number": 10,
              "response": {
                "status": "incomplete",
                "usage": {
                  "input_tokens": 5,
                  "input_tokens_details": {
                    "cached_tokens": 2,
                    "cache_write_tokens": 3,
                    "input_tokens_per_turn": [],
                    "cached_tokens_per_turn": []
                  },
                  "output_tokens": 3,
                  "output_tokens_details": {
                    "reasoning_tokens": 0,
                    "tool_output_tokens": 0,
                    "output_tokens_per_turn": [],
                    "tool_output_tokens_per_turn": []
                  },
                  "total_tokens": 8
                }
              }
            }
          ]
        }"#]]
    .assert_eq(&pretty(&response));
}

/// The prompt frame's cache counts reach Messages' usage, and the worker's
/// stop string finish becomes `stop_reason: stop_sequence`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_messages_matches_local() {
    let response = post_matching_local(
        "/v1/messages",
        json!({
            "model": "test-model",
            "messages": chat_messages(),
            "max_tokens": 8,
            "stop_sequences": ["ll"],
        }),
        hello_until_aborted,
    )
    .await;
    expect![[r#"
        {
          "status": 200,
          "body": {
            "type": "message",
            "id": "<placeholder>",
            "role": "assistant",
            "content": [
              {
                "type": "text",
                "text": "he"
              }
            ],
            "model": "test-model",
            "stop_reason": "stop_sequence",
            "stop_sequence": "ll",
            "usage": {
              "input_tokens": 0,
              "output_tokens": 4,
              "cache_read_input_tokens": 2,
              "cache_creation_input_tokens": 3
            }
          }
        }"#]]
    .assert_eq(&pretty(&response));
}

/// The same as `remote_llm_messages_matches_local`, streamed: `message_start`
/// reports the prompt frame's cache counts before any token arrives.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_messages_stream_matches_local() {
    let response = post_matching_local(
        "/v1/messages",
        json!({
            "model": "test-model",
            "messages": chat_messages(),
            "max_tokens": 8,
            "stop_sequences": ["ll"],
            "stream": true,
        }),
        hello_until_aborted,
    )
    .await;
    expect![[r#"
        {
          "status": 200,
          "body": [
            {
              "type": "message_start",
              "message": {
                "type": "message",
                "id": "<placeholder>",
                "role": "assistant",
                "content": [],
                "model": "test-model",
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                  "input_tokens": 0,
                  "output_tokens": 0,
                  "cache_read_input_tokens": 2,
                  "cache_creation_input_tokens": 3
                }
              }
            },
            {
              "type": "content_block_start",
              "index": 0,
              "content_block": {
                "type": "text",
                "text": ""
              }
            },
            {
              "type": "content_block_delta",
              "index": 0,
              "delta": {
                "type": "text_delta",
                "text": "h"
              }
            },
            {
              "type": "content_block_delta",
              "index": 0,
              "delta": {
                "type": "text_delta",
                "text": "e"
              }
            },
            {
              "type": "content_block_stop",
              "index": 0
            },
            {
              "type": "message_delta",
              "delta": {
                "stop_reason": "stop_sequence",
                "stop_sequence": "ll"
              },
              "usage": {
                "input_tokens": 0,
                "output_tokens": 4,
                "cache_read_input_tokens": 2,
                "cache_creation_input_tokens": 3
              }
            },
            {
              "type": "message_stop"
            }
          ]
        }"#]]
    .assert_eq(&pretty(&response));
}

/// Dropping a streaming response cancels the RPC, and the worker aborts the
/// engine request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_stream_disconnect_aborts_the_worker_request() {
    let (mut app, server_task, engine_task) = remote_llm_app(
        FakeTextBackend::default(),
        serve_request(hello_prefix_until_aborted, drop),
    )
    .await;
    let body = json!({
        "model": "test-model",
        "messages": chat_messages(),
        "max_tokens": 8,
        "stream": true,
    });
    let response = app.call(json_request("/v1/chat/completions", &body)).await.expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let mut body = response.into_body().into_data_stream();
    tokio::time::timeout(Duration::from_secs(10), body.next())
        .await
        .expect("the first chunk arrives")
        .expect("the stream is not empty")
        .expect("read chunk");
    drop(body);

    finish_engine(engine_task).await;
    server_task.abort();
}

/// Dropping the request of a non-streaming response cancels the RPC, and the
/// worker aborts the engine request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_non_stream_disconnect_aborts_the_worker_request() {
    let (generating_tx, generating_rx) = tokio::sync::oneshot::channel();
    let (app, server_task, engine_task) =
        remote_llm_app(FakeTextBackend::default(), move |dealer, push| {
            boxed_test_future(async move {
                let request_id = recv_add_request(dealer).await.request_id;
                send_h_and_then(push, &request_id, b"e").await;
                generating_tx.send(()).expect("the test waits for generation");
                expect_abort(dealer, request_id).await;
            })
        })
        .await;
    let body = json!({"model": "test-model", "messages": chat_messages(), "max_tokens": 8});
    let request = post_json(app, "/v1/chat/completions", &body);

    // The engine never finishes the request: drop it once the engine generates.
    tokio::time::timeout(Duration::from_secs(10), async {
        tokio::select! {
            _ = request => panic!("the request finished"),
            generating = generating_rx => generating.expect("the engine generates"),
        }
    })
    .await
    .expect("the engine receives the request");

    finish_engine(engine_task).await;
    server_task.abort();
}

/// Sends "h" and then finishes the request with an engine error.
fn h_then_engine_error<'a>(
    _dealer: &'a mut DealerSocket,
    push: &'a mut PushSocket,
    request_id: String,
) -> TestFuture<'a> {
    boxed_test_future(async move {
        send_outputs(
            push,
            RequestBatchOutputs {
                outputs: vec![
                    first_output_with_cached_tokens(&request_id),
                    request_output(&request_id, vec![], Some(EngineCoreFinishReason::Error)),
                ],
                ..Default::default()
            }
            .into(),
        )
        .await;
    })
}

/// An engine error after the first token is a 500 for a non-streaming request
/// and an error event after the first chunk for a streaming one, as with a
/// local engine.
///
/// Unlike a local engine, which answers "Internal server error", the message
/// carries the worker's status message. Pinned here as the current behavior.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_engine_error_reaches_the_client() {
    let mut responses = Vec::new();
    for stream in [false, true] {
        let body = json!({
            "model": "test-model",
            "messages": chat_messages(),
            "max_tokens": 8,
            "stream": stream,
        });
        responses
            .push(post_matching_local("/v1/chat/completions", body, h_then_engine_error).await);
    }

    expect![[r#"
        [
          {
            "status": 500,
            "body": {
              "error": {
                "message": "failed to collect chat completion response: remote error: code: 'Internal error', message: \"engine failed during generation\"",
                "type": "InternalServerError",
                "param": null,
                "code": 500
              }
            }
          },
          {
            "status": 200,
            "body": [
              {
                "id": "<placeholder>",
                "object": "chat.completion.chunk",
                "created": "<placeholder>",
                "model": "test-model",
                "choices": [
                  {
                    "index": 0,
                    "delta": {
                      "role": "assistant"
                    },
                    "finish_reason": null
                  }
                ],
                "prompt_token_ids": null,
                "prompt_text": null
              },
              {
                "id": "<placeholder>",
                "object": "chat.completion.chunk",
                "created": "<placeholder>",
                "model": "test-model",
                "choices": [
                  {
                    "index": 0,
                    "delta": {
                      "content": "h"
                    },
                    "finish_reason": null
                  }
                ]
              },
              {
                "error": {
                  "message": "chat stream failed: remote error: code: 'Internal error', message: \"engine failed during generation\"",
                  "type": "InternalServerError",
                  "param": null,
                  "code": 500
                }
              }
            ]
          }
        ]"#]].assert_eq(&pretty(&json!(responses)));
}

/// An engine error mid-stream ends a streaming `/v1/responses` with
/// `response.failed`. A local engine reports the usage and that the model
/// failed. Over `GrpcLlm` the worker turns the error into a gRPC status, so
/// the usage never arrives and the message differs. Pinned here as the current
/// behavior.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_responses_stream_engine_error_differs_from_local() {
    let body = json!({"model": "test-model", "input": "hello", "stream": true});
    let (app, server_task, engine_task) = remote_llm_app(
        FakeTextBackend::default(),
        serve_request(h_then_engine_error, drop),
    )
    .await;
    let (_, remote) = post_json(app, "/v1/responses", &body).await;
    finish_engine(engine_task).await;
    server_task.abort();
    let (app, engine_task) = local_app(serve_request(h_then_engine_error, drop)).await;
    let (_, local) = post_json(app, "/v1/responses", &body).await;
    finish_engine(engine_task).await;

    let [remote, local] = [remote, local].map(|events| {
        let last = events.as_array().and_then(|e| e.last()).expect("events").clone();
        let response = &last["response"];
        json!({
            "type": last["type"],
            "status": response["status"],
            "usage": response["usage"],
            "error": response["error"],
        })
    });
    expect![[r#"
        {
          "remote": {
            "type": "response.failed",
            "status": "failed",
            "usage": null,
            "error": {
              "code": "server_error",
              "message": "The response stream failed before generation completed."
            }
          },
          "local": {
            "type": "response.failed",
            "status": "failed",
            "usage": {
              "input_tokens": 5,
              "input_tokens_details": {
                "cached_tokens": 2,
                "cache_write_tokens": 3,
                "input_tokens_per_turn": [],
                "cached_tokens_per_turn": []
              },
              "output_tokens": 1,
              "output_tokens_details": {
                "reasoning_tokens": 0,
                "tool_output_tokens": 0,
                "output_tokens_per_turn": [],
                "tool_output_tokens_per_turn": []
              },
              "total_tokens": 6
            },
            "error": {
              "code": "server_error",
              "message": "The model failed to generate a response."
            }
          }
        }"#]]
    .assert_eq(&pretty(&json!({"remote": remote, "local": local})));
}

/// What `ScriptedInference` answers `GenerateStream` with: a status before the
/// stream starts, or the stream's frames.
type ScriptedFrames = Result<Vec<Result<pb::GenerateResponse, Status>>, Status>;

/// A `vllm.Inference` that answers every `GenerateStream` with the same frames,
/// for worker statuses that the real worker does not produce on demand.
struct ScriptedInference(ScriptedFrames);

#[tonic::async_trait]
impl pb::inference_server::Inference for ScriptedInference {
    type GenerateStreamStream =
        futures::stream::Iter<std::vec::IntoIter<Result<pb::GenerateResponse, Status>>>;

    async fn generate(
        &self,
        _request: tonic::Request<pb::GenerateRequest>,
    ) -> Result<tonic::Response<pb::GenerateResponse>, Status> {
        Err(Status::unimplemented("GrpcLlm only calls GenerateStream"))
    }

    async fn generate_stream(
        &self,
        _request: tonic::Request<pb::GenerateRequest>,
    ) -> Result<tonic::Response<Self::GenerateStreamStream>, Status> {
        Ok(tonic::Response::new(futures::stream::iter(self.0.clone()?)))
    }
}

/// A serving worker with only `ScriptedInference`, and an HTTP frontend that
/// generates on it through `GrpcLlm`.
async fn scripted_worker_app(
    frames: ScriptedFrames,
) -> (axum::Router, tokio::task::JoinHandle<()>) {
    let (reporter, health) = health_reporter();
    reporter
        .set_service_status("vllm.Inference", tonic_health::ServingStatus::Serving)
        .await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind grpc listener");
    let address = listener.local_addr().expect("local addr");
    let incoming = futures::stream::unfold(listener, |listener| async move {
        Some((listener.accept().await.map(|(stream, _)| stream), listener))
    });
    let server_task = tokio::spawn(async move {
        let _reporter = reporter;
        TonicServer::builder()
            .add_service(health)
            .add_service(InferenceServer::new(ScriptedInference(frames)))
            .serve_with_incoming(incoming)
            .await
            .expect("grpc server");
    });
    let llm = GrpcLlm::from_url(format!("http://{address}"), NonZeroU32::new(1024).unwrap())
        .expect("worker url");
    wait_ready(&llm).await;
    (app_over(llm), server_task)
}

/// The worker's prompt frame for "hello", then one frame with the token "h".
fn prompt_and_h_frames() -> Vec<Result<pb::GenerateResponse, Status>> {
    vec![
        Ok(pb::GenerateResponse {
            prompt_info: Some(pb::PromptInfo {
                num_prompt_tokens: 5,
                token_ids: b"hello".map(u32::from).into(),
                ..Default::default()
            }),
            outputs: None,
        }),
        Ok(pb::GenerateResponse {
            prompt_info: None,
            outputs: Some(pb::SequenceOutput {
                num_tokens: 1,
                token_ids: vec![u32::from(b'h')],
                ..Default::default()
            }),
        }),
    ]
}

/// The HTTP status and the error's `type` and `param` for a Chat request with
/// `stream`, marking an error that came as an SSE event after a 200.
async fn chat_error(app: axum::Router, stream: bool) -> String {
    let body = json!({
        "model": "test-model",
        "messages": chat_messages(),
        "max_tokens": 8,
        "stream": stream,
    });
    let (status, json) = post_json(app, "/v1/chat/completions", &body).await;
    let (event, error) = match json.as_array() {
        Some(events) => ("event ", &events.last().expect("sse events")["error"]),
        None => ("", &json["error"]),
    };
    let kind = error["type"].as_str().expect("error type");
    format!("{} {event}{kind} param={}", status.as_u16(), error["param"])
}

/// How the frontend reports each worker status that arrives before the stream
/// starts or after the first token, to a non-streaming and a streaming
/// request. Chat stands in for every route: the mapping is route-independent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_maps_worker_status_to_http() {
    let codes = [
        Code::InvalidArgument,
        Code::OutOfRange,
        Code::FailedPrecondition,
        Code::Unavailable,
        Code::ResourceExhausted,
        Code::Internal,
        Code::Unknown,
        Code::DeadlineExceeded,
        Code::NotFound,
        Code::PermissionDenied,
    ];
    let mut lines = Vec::new();
    for code in codes {
        let status = Status::new(code, "worker status");
        let mid_stream = prompt_and_h_frames().into_iter().chain([Err(status.clone())]);
        for (when, frames) in [("before", Err(status)), ("mid", Ok(mid_stream.collect()))] {
            let (app, server_task) = scripted_worker_app(frames).await;
            lines.push(format!(
                "{code:?} {when}: {} | stream: {}",
                chat_error(app.clone(), false).await,
                chat_error(app, true).await,
            ));
            server_task.abort();
        }
    }

    // No worker listens on the port.
    let address = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("free port");
    let llm = GrpcLlm::from_url(format!("http://{address}"), NonZeroU32::new(1024).unwrap())
        .expect("worker url");
    let app = app_over(llm);
    lines.push(format!(
        "unreachable: {} | stream: {}",
        chat_error(app.clone(), false).await,
        chat_error(app, true).await,
    ));

    expect![[r#"
        InvalidArgument before: 400 BadRequestError param=null | stream: 400 BadRequestError param=null
        InvalidArgument mid: 400 BadRequestError param=null | stream: 200 event BadRequestError param=null
        OutOfRange before: 400 BadRequestError param=null | stream: 400 BadRequestError param=null
        OutOfRange mid: 400 BadRequestError param=null | stream: 200 event BadRequestError param=null
        FailedPrecondition before: 400 BadRequestError param=null | stream: 400 BadRequestError param=null
        FailedPrecondition mid: 400 BadRequestError param=null | stream: 200 event BadRequestError param=null
        Unavailable before: 503 ServiceUnavailableError param=null | stream: 503 ServiceUnavailableError param=null
        Unavailable mid: 503 ServiceUnavailableError param=null | stream: 200 event ServiceUnavailableError param=null
        ResourceExhausted before: 503 ServiceUnavailableError param=null | stream: 503 ServiceUnavailableError param=null
        ResourceExhausted mid: 503 ServiceUnavailableError param=null | stream: 200 event ServiceUnavailableError param=null
        Internal before: 500 InternalServerError param=null | stream: 500 InternalServerError param=null
        Internal mid: 500 InternalServerError param=null | stream: 200 event InternalServerError param=null
        Unknown before: 500 InternalServerError param=null | stream: 500 InternalServerError param=null
        Unknown mid: 500 InternalServerError param=null | stream: 200 event InternalServerError param=null
        DeadlineExceeded before: 500 InternalServerError param=null | stream: 500 InternalServerError param=null
        DeadlineExceeded mid: 500 InternalServerError param=null | stream: 200 event InternalServerError param=null
        NotFound before: 500 InternalServerError param=null | stream: 500 InternalServerError param=null
        NotFound mid: 500 InternalServerError param=null | stream: 200 event InternalServerError param=null
        PermissionDenied before: 500 InternalServerError param=null | stream: 500 InternalServerError param=null
        PermissionDenied mid: 500 InternalServerError param=null | stream: 200 event InternalServerError param=null
        unreachable: 503 ServiceUnavailableError param=null | stream: 503 ServiceUnavailableError param=null"#]].assert_eq(&lines.join("\n"));
}

/// What the frontend answers when a Chat request sets a field that `GrpcLlm`
/// does not forward. The worker fails every call, so a request that reaches it
/// shows up as a 500.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_rejects_unsupported_fields() {
    let (mut app, server_task) =
        scripted_worker_app(Err(Status::internal("the worker was called"))).await;
    let base = json!({"model": "test-model", "messages": chat_messages(), "max_tokens": 8});
    let with = |field: &str, value: serde_json::Value| {
        let mut body = base.clone();
        body[field] = value;
        body
    };
    let cases = [
        ("n", with("n", json!(2)), None),
        ("vllm_xargs", with("vllm_xargs", json!({"key": 1})), None),
        (
            "kv_transfer_params",
            with("kv_transfer_params", json!({"do_remote_decode": true})),
            None,
        ),
        (
            "X-data-parallel-rank",
            base.clone(),
            Some(("X-data-parallel-rank", "1")),
        ),
    ];
    let mut lines = Vec::new();
    for (name, body, header) in cases {
        let mut request = json_request("/v1/chat/completions", &body);
        if let Some((key, value)) = header {
            request.headers_mut().insert(key, value.parse().expect("header value"));
        }
        let response = app.call(request).await.expect("call app");
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
        let error = &json["error"];
        let kind = error["type"].as_str().expect("error type");
        lines.push(format!(
            "{name}: {} {kind} param={} {}",
            status.as_u16(),
            error["param"],
            error["message"],
        ));
    }
    server_task.abort();

    expect![[r#"
        n: 400 BadRequestError param="n > 1" "`n > 1` is not supported"
        vllm_xargs: 400 BadRequestError param="extra_args" "`extra_args` is not supported"
        kv_transfer_params: 400 BadRequestError param="extra_args" "`extra_args` is not supported"
        X-data-parallel-rank: 400 BadRequestError param="data_parallel_rank" "`data_parallel_rank` is not supported""#]].assert_eq(&lines.join("\n"));
}

/// A worker whose model is shorter than the frontend's limit rejects a prompt
/// that the frontend accepted. The frontend answers 400, before any stream.
///
/// A local engine reports `param: "input_tokens"`, which doesn't reach the
/// client over gRPC, and its message has no gRPC status prefix.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_worker_rejection_is_a_bad_request() {
    let ready = EngineCoreReadyResponse {
        max_model_len: 4,
        ..default_ready_response()
    };
    let (llm, server_task, engine_task) =
        remote_llm(FakeTextBackend::default(), ready, true, |_, _| {
            boxed_test_future(async {})
        })
        .await;
    let app = app_over(llm);
    let mut responses = Vec::new();
    for stream in [false, true] {
        let body = json!({
            "model": "test-model",
            "messages": chat_messages(),
            "max_tokens": 8,
            "stream": stream,
        });
        let (status, json) = post_json(app.clone(), "/v1/chat/completions", &body).await;
        responses.push(json!({"status": status.as_u16(), "body": json}));
    }
    finish_engine(engine_task).await;
    server_task.abort();

    expect![[r#"
        [
          {
            "status": 400,
            "body": {
              "error": {
                "message": "code: 'Client specified an invalid argument', message: \"This model's maximum context length is 4 tokens. However, your prompt contains 5 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt.\"",
                "type": "BadRequestError",
                "param": null,
                "code": 400
              }
            }
          },
          {
            "status": 400,
            "body": {
              "error": {
                "message": "code: 'Client specified an invalid argument', message: \"This model's maximum context length is 4 tokens. However, your prompt contains 5 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt.\"",
                "type": "BadRequestError",
                "param": null,
                "code": 400
              }
            }
          }
        ]"#]].assert_eq(&pretty(&json!(responses)));
}
