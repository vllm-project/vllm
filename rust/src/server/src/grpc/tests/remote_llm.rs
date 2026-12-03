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
use vllm_remote_llm::GrpcLlm;

use super::*;
use crate::config::ApiServerOptions;
use crate::routes::build_router;

/// The worker's gRPC server running `script` as its engine, and an HTTP
/// frontend that generates on it through `GrpcLlm`.
async fn remote_llm_app<F>(script: F) -> (axum::Router, tokio::task::JoinHandle<()>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let (inference, control, engine_health, engine_task) = setup_grpc_service_with_engine_script(
        b"engine-remote-llm",
        default_ready_response(),
        Arc::new(FakeTextBackend::default()),
        None,
        script,
    )
    .await;
    let (channel, server_task) = start_grpc_test_server(
        inference,
        control,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let llm = GrpcLlm::new(channel, NonZeroU32::new(1024).unwrap());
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
/// cache, which only the first output reports.
fn first_output_with_cached_tokens(request_id: &str) -> EngineCoreOutput {
    EngineCoreOutput {
        prefill_stats: Some(Box::new(PrefillStats {
            num_prompt_tokens: 5,
            num_cached_tokens: 2,
            num_local_cached_tokens: 2,
            ..Default::default()
        })),
        ..request_output(request_id, vec![b'h' as u32], None)
    }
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

/// A completion that the engine finishes reaches the client through the worker
/// and `GrpcLlm`, with the usage from the worker's terminal frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_serves_completions_through_the_worker() {
    let (app, server_task, engine_task) = remote_llm_app(|dealer, push| {
        boxed_test_future(async move {
            let request = decode_add_request(&recv_engine_message(dealer).await);
            assert_eq!(
                decode_prompt_token_ids(&request),
                Some(b"hello".map(u32::from).to_vec())
            );
            let request_id = &request.request_id;
            let outputs = RequestBatchOutputs {
                outputs: vec![
                    first_output_with_cached_tokens(request_id),
                    request_output(request_id, vec![b'i' as u32], None),
                    request_output(
                        request_id,
                        vec![b'!' as u32],
                        Some(EngineCoreFinishReason::Length),
                    ),
                ],
                ..Default::default()
            };
            send_outputs(push, outputs.into()).await;
        })
    })
    .await;

    let completion = post_completion(
        app,
        json!({"model": "test-model", "prompt": "hello", "max_tokens": 3}),
    )
    .await;

    expect![[r#"
        {
          "text": "hi!",
          "finish_reason": "length",
          "stop_reason": null,
          "usage": {
            "prompt_tokens": 5,
            "total_tokens": 8,
            "completion_tokens": 3,
            "prompt_tokens_details": {
              "cached_tokens": 2,
              "created_cache_tokens": 0
            },
            "completion_tokens_details": null
          }
        }"#]]
    .assert_eq(&completion);
    engine_task.await.expect("mock engine task");
    server_task.abort();
}

/// A stop string is matched in the frontend, which ends the stream before the
/// worker's terminal frame. The cached-token count still reaches the usage from
/// the prompt frame, and the cancellation aborts the request in the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn remote_llm_reports_cached_tokens_when_a_stop_string_ends_the_stream() {
    let (app, server_task, engine_task) = remote_llm_app(|dealer, push| {
        boxed_test_future(async move {
            let request_id = decode_add_request(&recv_engine_message(dealer).await).request_id;
            let outputs = RequestBatchOutputs {
                outputs: vec![
                    first_output_with_cached_tokens(&request_id),
                    request_output(&request_id, vec![b'i' as u32], None),
                ],
                ..Default::default()
            };
            send_outputs(push, outputs.into()).await;

            let abort = recv_engine_message(dealer).await;
            assert_eq!(abort[0].as_ref(), b"\x01");
            assert_eq!(
                decode_value(&abort[1]).expect("decode abort payload"),
                Value::Array(vec![Value::from(request_id)])
            );
        })
    })
    .await;

    let completion = post_completion(
        app,
        json!({"model": "test-model", "prompt": "hello", "max_tokens": 8, "stop": ["i"]}),
    )
    .await;

    expect![[r#"
        {
          "text": "h",
          "finish_reason": "stop",
          "stop_reason": "i",
          "usage": {
            "prompt_tokens": 5,
            "total_tokens": 7,
            "completion_tokens": 2,
            "prompt_tokens_details": {
              "cached_tokens": 2,
              "created_cache_tokens": 0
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
