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

/// An engine error mid-stream reaches the frontend as an error finish with the
/// usage, as from a local engine, not as a failed stream.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_engine_error_finishes_with_usage() {
    let (llm, server_task, engine_task) =
        remote_llm(FakeTextBackend::default(), true, |dealer, push| {
            boxed_test_future(async move {
                let request = decode_add_request(&recv_engine_message(dealer).await);
                let outputs = vec![
                    (vec![u32::from(b'h')], None),
                    (vec![], Some(EngineCoreFinishReason::Error)),
                ];
                send_outputs(
                    push,
                    engine_outputs_for_request(&request.request_id, outputs),
                )
                .await;
            })
        })
        .await;
    let processor = TextRequestProcessor::new(Arc::new(FakeTextBackend::default()), 1024);
    let mut request = TextRequest::for_test();
    request.prompt = Prompt::Text("hello".to_string());
    let prepared = processor.prepare(request).expect("prepare request");

    let output = tokio::time::timeout(Duration::from_secs(10), async {
        llm.generate(prepared.generate_request).await?.collect_output().await
    })
    .await
    .expect("the worker ends the request")
    .expect("generate");

    expect![[r#"
        (
            [
                104,
            ],
            TokenUsage {
                prompt_token_count: 5,
                output_token_count: 1,
                prompt_cache_usage: PromptCacheUsage {
                    cached_token_count: 0,
                    cache_creation_token_count: 0,
                },
            },
            Error(
                None,
            ),
        )
    "#]]
    .assert_debug_eq(&(output.token_ids, output.usage, output.finish_reason));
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
