// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::VecDeque;
use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use rmpv::Value;
use serde_json::json;
use serial_test::serial;
use tower::Service as _;
use vllm_engine_core_client::mock_engine::default_ready_response;
use vllm_engine_core_client::protocol::decode_value;
use vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse;
use vllm_engine_core_client::protocol::output::UtilityCallOutput;
use vllm_engine_core_client::protocol::utility::{EngineCoreUtilityRequest, UtilityOutput};
use vllm_engine_core_client::test_utils::decode_add_request;
use vllm_metrics::METRICS;

use crate::routes::tests::{
    MockEngineTask, boxed_test_future, metric_delta, metric_value, post_json, recv_engine_message,
    send_outputs, test_admin_app_with_engine_script, test_app, test_dev_mode_app_with_ready,
    utility_none_result, utility_outputs, utility_result_value,
};

async fn admin_app_with_utility_replies(
    calls: Vec<(serde_json::Value, serde_json::Value)>,
) -> (axum::Router, MockEngineTask) {
    test_admin_app_with_engine_script(move |dealer, push| {
        boxed_test_future(async move {
            for (args, reply) in calls {
                let frames = recv_engine_message(dealer).await;
                let request: EngineCoreUtilityRequest =
                    rmp_serde::from_slice(&frames[1]).expect("decode utility request");
                assert_eq!(request.method_name, "collective_rpc");
                assert_eq!(request.args, rmpv::ext::to_value(args).unwrap());
                let call_id = request.call_id.as_u64().expect("call id");
                send_outputs(push, utility_outputs(call_id, utility_result_value(reply))).await;
            }
        })
    })
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_checker_route_merges_worker_checksums_and_compares() {
    let conflict = "Weight checker requires a resident speculative draft model.";
    let (mut app, engine_task) = admin_app_with_utility_replies(vec![
        (
            json!(["compute_weight_checksums", null, ["target"], {}]),
            json!([{"tp0:a": "1"}, {"tp1:a": "2"}]),
        ),
        (
            json!(["weight_checker_conflict", null, ["both", false], {}]),
            json!([null, null]),
        ),
        (
            json!(["compute_weight_checksums", null, ["both"], {}]),
            json!([{"tp0:a": "1", "draft:tp0:a": "2"}]),
        ),
        (
            json!(["reset_weights", null, ["target"], {}]),
            json!([null]),
        ),
        (
            json!(["weight_checker_conflict", null, ["draft", true], {}]),
            json!([null]),
        ),
        (json!(["reset_weights", null, ["draft"], {}]), json!([null])),
        (
            json!(["weight_checker_conflict", null, ["both", true], {}]),
            json!([null, conflict]),
        ),
    ])
    .await;

    let (status, body) =
        post_json(&mut app, "/weight_checker", json!({"action": "checksum"})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"checksums": {"tp0:a": "1", "tp1:a": "2"}}));

    let baseline = json!({"tp0:a": "1", "draft:tp0:a": "9", "draft:tp2:a": "3"});
    let (status, body) = post_json(
        &mut app,
        "/weight_checker",
        json!({"action": "compare", "model": "both", "baseline": baseline}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({"match": false, "mismatches": ["draft:tp0:a", "draft:tp2:a"]})
    );

    for model in ["target", "draft"] {
        let request = json!({"action": "reset", "model": model});
        let (status, body) = post_json(&mut app, "/weight_checker", request).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, json!({"status": "reset"}));
    }

    let request = json!({"action": "reset", "model": "both"});
    let (status, body) = post_json(&mut app, "/weight_checker", request).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"]["message"], conflict);
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn finish_weight_update_compares_weights_against_baseline() {
    let conflict = "Weight checker requires a resident speculative draft model.";
    let (mut app, engine_task) = test_admin_app_with_engine_script(move |dealer, push| {
        boxed_test_future(async move {
            for (method, args, reply) in [
                ("finish_weight_update", json!([null]), json!(null)),
                (
                    "collective_rpc",
                    json!(["compute_weight_checksums", null, ["target"], {}]),
                    json!([{"tp0:a": "1"}]),
                ),
                (
                    "collective_rpc",
                    json!(["weight_checker_conflict", null, ["draft", false], {}]),
                    json!([null]),
                ),
                ("finish_weight_update", json!([null]), json!(null)),
                (
                    "collective_rpc",
                    json!(["compute_weight_checksums", null, ["draft"], {}]),
                    json!([{"draft:tp0:a": "2"}]),
                ),
                (
                    "collective_rpc",
                    json!(["weight_checker_conflict", null, ["both", false], {}]),
                    json!([null, conflict]),
                ),
            ] {
                let frames = recv_engine_message(dealer).await;
                let request: EngineCoreUtilityRequest =
                    rmp_serde::from_slice(&frames[1]).expect("decode utility request");
                assert_eq!(request.method_name, method);
                assert_eq!(request.args, rmpv::ext::to_value(args).unwrap());
                let call_id = request.call_id.as_u64().expect("call id");
                send_outputs(push, utility_outputs(call_id, utility_result_value(reply))).await;
            }
        })
    })
    .await;

    let (status, body) = post_json(
        &mut app,
        "/finish_weight_update",
        json!({"baseline": {"tp0:a": "9"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({"message": "Weight update finished", "match": false, "mismatches": ["tp0:a"]})
    );

    let (status, body) = post_json(
        &mut app,
        "/finish_weight_update",
        json!({"model": "draft", "baseline": {"draft:tp0:a": "2"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({"message": "Weight update finished", "match": true, "mismatches": []})
    );

    let (status, body) = post_json(
        &mut app,
        "/finish_weight_update",
        json!({"model": "both", "baseline": {"tp0:a": "1"}}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"]["message"], conflict);
    engine_task.abort_and_join().await;
}

/// The finish operation includes publishing the version, but not the baseline
/// comparison.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn finish_operation_metrics_exclude_the_baseline_checksums() {
    let metrics_before = METRICS.render().unwrap();
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            for (method, arg0, finishing, reply) in [
                ("finish_weight_update", "step-1", true, json!(null)),
                ("set_weight_version", "step-1", true, json!(null)),
                (
                    "collective_rpc",
                    "compute_weight_checksums",
                    false,
                    json!([{"tp0:a": "1"}]),
                ),
            ] {
                let frames = recv_engine_message(dealer).await;
                let request: EngineCoreUtilityRequest =
                    rmp_serde::from_slice(&frames[1]).expect("decode utility request");
                assert_eq!(request.method_name, method);
                assert_eq!(request.args[0], Value::from(arg0));
                let metrics = METRICS.render().unwrap();
                let labels = Some("operation=\"finish\"");
                assert_eq!(
                    metric_value(
                        &metrics,
                        "vllm:rl_weight_update_operations_in_flight",
                        labels
                    ),
                    Some(if finishing { 1.0 } else { 0.0 }),
                    "{method}"
                );
                assert_eq!(
                    metric_delta(
                        &metrics_before,
                        &metrics,
                        "vllm:rl_weight_update_operation_duration_seconds_count",
                        labels,
                    ),
                    if finishing { 0.0 } else { 1.0 },
                    "{method}"
                );
                let call_id = request.call_id.as_u64().expect("call id");
                send_outputs(push, utility_outputs(call_id, utility_result_value(reply))).await;
            }
        })
    })
    .await;

    let body = json!({"weight_version": "step-1", "baseline": {"tp0:a": "1"}});
    let (status, body) = post_json(&mut app, "/finish_weight_update", body).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    engine_task.await.expect("mock engine task");
}

/// Like FastAPI, every body field being optional makes the body optional too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn finish_weight_update_accepts_a_missing_empty_or_null_body() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            for _ in 0..4 {
                let frames = recv_engine_message(dealer).await;
                let request: EngineCoreUtilityRequest =
                    rmp_serde::from_slice(&frames[1]).expect("decode utility request");
                assert_eq!(request.method_name, "finish_weight_update");
                assert_eq!(request.args, rmpv::ext::to_value(json!([null])).unwrap());
                let call_id = request.call_id.as_u64().expect("call id");
                send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
            }
        })
    })
    .await;

    for (content_type, body) in [
        (None, ""),
        (Some("application/json"), ""),
        (Some("application/json"), "null"),
        (Some("application/json"), "{}"),
    ] {
        let mut request = Request::builder().method("POST").uri("/finish_weight_update");
        if let Some(content_type) = content_type {
            request = request.header("content-type", content_type);
        }
        let response = app
            .call(request.body(Body::from(body)).expect("build request"))
            .await
            .expect("call app");
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "{content_type:?} {body:?}"
        );
    }
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_checker_route_rejects_invalid_requests_before_engine_calls() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, _push| {
        boxed_test_future(async move {
            let message = recv_engine_message(dealer).await;
            panic!("invalid request reached engine: {message:?}");
        })
    })
    .await;
    for body in [
        json!({}),
        json!({"action": "frobnicate"}),
        json!({"action": "compare"}),
        json!({"action": "compare", "baseline": {"k": 1}}),
        json!({"action": "checksum", "model": "invalid"}),
        json!({"action": "checksum", "model": null}),
    ] {
        let (status, _) = post_json(&mut app, "/weight_checker", body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn pause_route_uses_python_compatible_default_query_values() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("pause_generation"));
            assert_eq!(
                array[3],
                Value::Array(vec![Value::from("abort"), Value::from(true)])
            );

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/pause")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");

    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "status": "paused" })
    );
}

/// `requests` encodes Python's `False` as `False`; the RL test helpers send it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn pause_route_accepts_python_spelled_bool_query_value() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("pause_generation"));
            assert_eq!(
                array[3],
                Value::Array(vec![Value::from("abort"), Value::from(false)])
            );

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/pause?mode=abort&clear_cache=False")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn pause_route_rejects_invalid_mode() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/pause?mode=banana")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "Bad Request");
    assert_eq!(json["error"]["param"], "query.mode");
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn resume_route_sends_no_args() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("resume_scheduler"));
            assert_eq!(array[3], Value::Array(Vec::new()));

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/resume")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");

    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "status": "resumed" })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn is_paused_route_returns_json_payload() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("is_scheduler_paused"));
            assert_eq!(array[3], Value::Array(Vec::new()));

            send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("GET")
                .uri("/is_paused")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");

    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "is_paused": true })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn abort_requests_route_returns_ok_for_well_formed_body() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/abort_requests")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"request_ids":["req-1","req-2"]}"#))
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({"status": "aborted", "aborted": 2})
    );
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn abort_requests_route_aborts_all_when_request_ids_missing() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    // Missing `request_ids` means "abort all in-flight requests"; with no
    // in-flight requests this is a no-op that still succeeds.
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/abort_requests")
                .header("content-type", "application/json")
                .body(Body::from(r#"{}"#))
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({"status": "aborted", "aborted": 0})
    );
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn abort_requests_route_rejects_malformed_json() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/abort_requests")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"request_ids": "#))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "Bad Request");
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn abort_requests_route_accepts_empty_id_list() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/abort_requests")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"request_ids":[]}"#))
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({"status": "aborted", "aborted": 0})
    );
    engine_task.abort_and_join().await;
}

/// Listed IDs, as a string or an array, count as listed, and only they are
/// aborted. Aborting all counts the engine requests in flight: both samples of
/// the remaining `n=2` request, but not those of the one already aborted, whose
/// response is still unread.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn abort_requests_route_reports_the_aborted_count() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, _push| {
        boxed_test_future(async move {
            let mut started = Vec::new();
            for _ in 0..4 {
                started.push(decode_add_request(&recv_engine_message(dealer).await).request_id);
            }
            for samples in started.chunks_mut(2) {
                let abort = recv_engine_message(dealer).await;
                assert_eq!(abort[0].as_ref(), b"\x01");
                let mut aborted: Vec<String> =
                    rmp_serde::from_slice(&abort[1]).expect("decode abort payload");
                aborted.sort();
                samples.sort();
                assert_eq!(aborted, samples);
            }
        })
    })
    .await;

    // Unread streaming responses, which keep their requests' streams open.
    let mut responses = Vec::new();
    for request_id in ["first", "second"] {
        let request = json!({
            "request_id": request_id,
            "token_ids": [11, 22],
            "stream": true,
            "sampling_params": {"n": 2, "max_tokens": 8},
        });
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/inference/v1/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(request.to_string()))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK);
        responses.push(response);
    }

    let mut outcomes = Vec::new();
    for body in [
        json!({"request_ids": ["unknown", "other"]}),
        json!({"request_ids": "generate-tokens-first"}),
        json!({"request_ids": null}),
        json!({}),
    ] {
        let (status, outcome) = post_json(&mut app, "/abort_requests", body.clone()).await;
        outcomes.push(format!("{body}: {status} {outcome}"));
    }
    expect_test::expect![[r#"
        [
            "{\"request_ids\":[\"unknown\",\"other\"]}: 200 OK {\"status\":\"aborted\",\"aborted\":2}",
            "{\"request_ids\":\"generate-tokens-first\"}: 200 OK {\"status\":\"aborted\",\"aborted\":1}",
            "{\"request_ids\":null}: 200 OK {\"status\":\"aborted\",\"aborted\":2}",
            "{}: 200 OK {\"status\":\"aborted\",\"aborted\":0}",
        ]
    "#]].assert_debug_eq(&outcomes);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_transfer_routes_support_the_http_training_lifecycle() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let mut calls = Vec::new();
            for _ in 0..18 {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);
                let payload = decode_value(&utility[1]).expect("decode utility");
                let array = payload.as_array().expect("utility array");
                let call_id = array[1].as_u64().expect("call id");
                let args: serde_json::Value =
                    rmpv::ext::from_value(array[3].clone()).expect("decode args");
                calls.push(format!("{} {args}", array[2].as_str().expect("method")));
                let result = if array[2] == Value::from("get_weight_version") {
                    utility_result_value("step-2")
                } else if array[3][0] == Value::from("staging_status") {
                    utility_result_value(vec![(true, None::<String>), (true, None)])
                } else if array[2] == Value::from("collective_rpc") {
                    utility_result_value(vec![(), ()])
                } else {
                    utility_none_result()
                };
                send_outputs(push, utility_outputs(call_id, result)).await;
            }
            expect_test::expect![[r#"
                [
                    "collective_rpc [\"init_weight_transfer_engine\",null,[],{\"init_info\":{\"master_address\":\"127.0.0.1\",\"master_port\":29500,\"rank_offset\":1,\"world_size\":3}}]",
                    "collective_rpc [\"stage_weights\",null,[],{\"update_info\":[{\"rank\":0,\"ipc_handles_pickled\":\"opaque-handle-0\"},{\"rank\":1,\"ipc_handles_pickled\":\"opaque-handle-1\"}]}]",
                    "collective_rpc [\"staging_status\",null,[],{}]",
                    "collective_rpc [\"staging_status\",null,[],{}]",
                    "collective_rpc [\"start_weight_update\",null,[],{}]",
                    "collective_rpc [\"update_weights\",null,[],{\"update_info\":{\"names\":[\"model.embed_tokens.weight\"],\"dtype_names\":[\"bfloat16\"],\"shapes\":[[32,16]],\"is_checkpoint_format\":true}}]",
                    "collective_rpc [\"update_weights\",null,[],{\"update_info\":[{\"rank\":0,\"ipc_handles_pickled\":\"opaque-handle-0\"},{\"rank\":1,\"ipc_handles_pickled\":\"opaque-handle-1\"}]}]",
                    "finish_weight_update [\"step-1\"]",
                    "set_weight_version [\"step-1\",true]",
                    "collective_rpc [\"staging_status\",null,[],{}]",
                    "collective_rpc [\"start_lora_weight_update\",null,[],{\"lora_name\":\"policy\",\"peft_config\":{\"r\":8}}]",
                    "finish_weight_update [null]",
                    "collective_rpc [\"staging_status\",null,[],{}]",
                    "collective_rpc [\"start_draft_weight_update\",null,[],{}]",
                    "finish_weight_update [null]",
                    "set_weight_version [\"step-2\"]",
                    "get_weight_version []",
                    "collective_rpc [\"shutdown_weight_transfer_engine\",null,[],{}]",
                ]
            "#]].assert_debug_eq(&calls);
        })
    })
    .await;
    let metrics_before = METRICS.render().unwrap();

    let mut responses = Vec::new();
    for (method, path, body) in [
        (
            "POST",
            "/init_weight_transfer_engine",
            Some(json!({
                "init_info": {"master_address": "127.0.0.1", "master_port": 29500,
                    "rank_offset": 1, "world_size": 3}
            })),
        ),
        (
            "POST",
            "/stage_weights",
            Some(json!({
                "update_info": [{"rank": 0, "ipc_handles_pickled": "opaque-handle-0"},
                    {"rank": 1, "ipc_handles_pickled": "opaque-handle-1"}]
            })),
        ),
        ("POST", "/start_weight_update", None),
        (
            "POST",
            "/update_weights",
            Some(json!({
                "update_info": {"names": ["model.embed_tokens.weight"],
                    "dtype_names": ["bfloat16"], "shapes": [[32, 16]],
                    "is_checkpoint_format": true}
            })),
        ),
        (
            "POST",
            "/update_weights",
            Some(json!({
                "update_info": [{"rank": 0, "ipc_handles_pickled": "opaque-handle-0"},
                    {"rank": 1, "ipc_handles_pickled": "opaque-handle-1"}]
            })),
        ),
        (
            "POST",
            "/finish_weight_update",
            Some(json!({"weight_version": "step-1"})),
        ),
        (
            "POST",
            "/start_lora_weight_update",
            Some(json!({"lora_name": "policy", "peft_config": {"r": 8}})),
        ),
        ("POST", "/finish_weight_update", None),
        ("POST", "/start_draft_weight_update", None),
        ("POST", "/finish_weight_update", None),
        (
            "POST",
            "/update_weight_version",
            Some(json!({"new_version": "step-2"})),
        ),
        ("GET", "/weight_info", None),
        ("POST", "/shutdown_weight_transfer_engine", None),
    ] {
        let mut request = Request::builder().method(method).uri(path);
        let body = match body {
            Some(body) => {
                request = request.header("content-type", "application/json");
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        let response =
            app.call(request.body(body).expect("build request")).await.expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        responses.push(
            serde_json::from_slice::<serde_json::Value>(&body)
                .expect("decode json")
                .to_string(),
        );
    }
    engine_task.await.expect("mock engine task");
    let metrics_after = METRICS.render().unwrap();
    for (operation, count) in [
        ("stage", 1.0),
        ("update", 2.0),
        ("finish", 3.0),
        ("shutdown", 1.0),
    ] {
        assert_eq!(
            metric_delta(
                &metrics_before,
                &metrics_after,
                "vllm:rl_weight_update_operation_duration_seconds_count",
                Some(&format!("operation=\"{operation}\"")),
            ),
            count
        );
        assert_eq!(
            metric_value(
                &metrics_after,
                "vllm:rl_weight_update_operations_in_flight",
                Some(&format!("operation=\"{operation}\"")),
            ),
            Some(0.0)
        );
    }
    expect_test::expect![[r#"
        [
            "{\"message\":\"Weight transfer initialized\"}",
            "{\"message\":\"Weights staged\"}",
            "{\"message\":\"Weight update started\"}",
            "{\"message\":\"Weights updated\"}",
            "{\"message\":\"Weights updated\"}",
            "{\"message\":\"Weight update finished\"}",
            "{\"message\":\"LoRA weight update started\"}",
            "{\"message\":\"Weight update finished\"}",
            "{\"message\":\"Draft weight update started\"}",
            "{\"message\":\"Weight update finished\"}",
            "{\"success\":true,\"new_version\":\"step-2\"}",
            "{\"weight_version\":\"step-2\"}",
            "{\"message\":\"Weight transfer shut down\"}",
        ]
    "#]]
    .assert_debug_eq(&responses);
}

/// The wait before `/start_weight_update` polls until every worker has
/// finished staging, and `/stage_weights` polls the same way. A failed stage
/// fails both, and the start then starts no worker.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_update_start_waits_for_staging_and_fails_after_a_failed_stage() {
    let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
    let script_calls = calls.clone();
    let (mut app, engine_task) = test_admin_app_with_engine_script(move |dealer, push| {
        boxed_test_future(async move {
            let failed: Vec<(bool, Option<String>)> = vec![
                (true, Some("RuntimeError('stage failed')".to_string())),
                (true, None),
            ];
            let mut staging_statuses = VecDeque::from([
                // The start finds a stage still in flight on one worker.
                vec![(false, None), (true, None)],
                vec![(true, None), (true, None)],
                // `/stage_weights` polls until its stage fails on one worker.
                vec![(false, None), (true, None)],
                failed.clone(),
                // The next start sees the failed stage.
                failed,
            ]);
            loop {
                let utility = recv_engine_message(dealer).await;
                let payload = decode_value(&utility[1]).expect("decode utility");
                let array = payload.as_array().expect("utility array");
                let (call_name, result) = if array[2] == Value::from("finish_weight_update") {
                    ("finish_weight_update".to_string(), utility_none_result())
                } else {
                    assert_eq!(array[2], Value::from("collective_rpc"));
                    let worker_method = array[3][0].as_str().expect("worker method").to_string();
                    let res = if worker_method == "staging_status" {
                        utility_result_value(staging_statuses.pop_front().expect("staging status"))
                    } else {
                        utility_result_value(vec![(), ()])
                    };
                    (worker_method, res)
                };
                script_calls.lock().unwrap().push(call_name);
                send_outputs(
                    push,
                    utility_outputs(array[1].as_u64().expect("call id"), result),
                )
                .await;
            }
        })
    })
    .await;

    let update_info = json!({"names": ["model.embed_tokens.weight"],
        "dtype_names": ["bfloat16"], "shapes": [[32, 16]]});
    let mut responses = Vec::new();
    for (uri, body) in [
        // Staging that `/stage_weights` does not wait for.
        (
            "/collective_rpc",
            json!({"method": "stage_weights", "kwargs": {"update_info": update_info}}),
        ),
        ("/start_weight_update", json!({})),
        ("/finish_weight_update", json!({})),
        ("/stage_weights", json!({"update_info": update_info})),
        ("/start_weight_update", json!({})),
    ] {
        let (status, body) = post_json(&mut app, uri, body).await;
        responses.push(format!("{uri}: {status} {body}"));
    }
    engine_task.abort_and_join().await;

    expect_test::expect![[r#"
        /collective_rpc: 200 OK {"results":[null,null]}
        /start_weight_update: 200 OK {"message":"Weight update started"}
        /finish_weight_update: 200 OK {"message":"Weight update finished"}
        /stage_weights: 500 Internal Server Error {"error":{"message":"failed to call stage_weights: stage_weights failed on 1 worker(s): RuntimeError('stage failed'). Call stage_weights again before the next update.","type":"InternalServerError","param":null,"code":500}}
        /start_weight_update: 500 Internal Server Error {"error":{"message":"failed to call start_weight_update: stage_weights failed on 1 worker(s): RuntimeError('stage failed'). Call stage_weights again before the next update.","type":"InternalServerError","param":null,"code":500}}"#]].assert_eq(&responses.join("\n"));
    expect_test::expect![[r#"
        [
            "stage_weights",
            "staging_status",
            "staging_status",
            "start_weight_update",
            "finish_weight_update",
            "stage_weights",
            "staging_status",
            "staging_status",
            "staging_status",
        ]
    "#]]
    .assert_debug_eq(&calls.lock().unwrap());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_transfer_routes_reject_invalid_payloads_before_engine_calls() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, _push| {
        boxed_test_future(async move {
            let message = recv_engine_message(dealer).await;
            panic!("invalid payload reached engine: {message:?}");
        })
    })
    .await;
    let metrics_before = METRICS.render().unwrap();

    for (path, body) in [
        ("/init_weight_transfer_engine", "{"),
        ("/init_weight_transfer_engine", "{}"),
        ("/init_weight_transfer_engine", r#"{"init_info":null}"#),
        ("/init_weight_transfer_engine", r#"{"init_info":[]}"#),
        ("/start_lora_weight_update", "{}"),
        ("/start_lora_weight_update", r#"{"lora_name":"policy"}"#),
        (
            "/start_lora_weight_update",
            r#"{"lora_name":"policy","peft_config":1}"#,
        ),
        ("/update_weights", "{"),
        ("/update_weights", "{}"),
        ("/update_weights", r#"{"update_info":null}"#),
        ("/update_weights", r#"{"update_info":1}"#),
        ("/update_weights", r#"{"update_info":[{},null]}"#),
        ("/stage_weights", "{}"),
        ("/stage_weights", r#"{"update_info":1}"#),
        ("/finish_weight_update", "{"),
        ("/finish_weight_update", r#"{"weight_version":1}"#),
        ("/finish_weight_update", r#"{"model":"invalid"}"#),
        ("/finish_weight_update", r#"{"model":null}"#),
        ("/update_weight_version", "{}"),
        ("/update_weight_version", r#"{"new_version":null}"#),
    ] {
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}: {body}");
    }
    let metrics_after = METRICS.render().unwrap();
    for operation in ["init", "stage", "start_lora", "update", "finish"] {
        assert_eq!(
            metric_delta(
                &metrics_before,
                &metrics_after,
                "vllm:rl_weight_update_operation_duration_seconds_count",
                Some(&format!("operation=\"{operation}\"")),
            ),
            0.0
        );
    }
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_transfer_routes_do_not_commit_version_when_finish_fails() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility");
            let array = payload.as_array().expect("utility array");
            assert_eq!(array[2], Value::from("finish_weight_update"));
            assert_eq!(array[3], Value::from(vec![Value::from("step-1")]));
            send_outputs(
                push,
                UtilityCallOutput {
                    output: UtilityOutput {
                        call_id: array[1].as_u64().expect("call id").into(),
                        failure_message: Some("weight reload failed".to_string()),
                        result: None,
                    },
                    ..Default::default()
                }
                .into(),
            )
            .await;
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility");
            let array = payload.as_array().expect("utility array");
            assert_eq!(array[2], Value::from("get_weight_version"));
            send_outputs(
                push,
                utility_outputs(
                    array[1].as_u64().expect("call id"),
                    utility_result_value("step-0"),
                ),
            )
            .await;
        })
    })
    .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/finish_weight_update")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"weight_version":"step-1"}"#))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let error: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert!(
        error["error"]["message"]
            .as_str()
            .expect("error message")
            .contains("weight reload failed")
    );

    let response = app
        .call(
            Request::builder()
                .uri("/weight_info")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({"weight_version": "step-0"})
    );
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn world_size_endpoint_is_dev_mode_only() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(
            Request::builder()
                .uri("/get_world_size")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn world_size_route_accepts_python_spelled_bool_query_value() {
    let ready = EngineCoreReadyResponse {
        world_size: 6,
        ..default_ready_response()
    };
    let (mut app, _engine_task) = test_dev_mode_app_with_ready(ready).await;
    let response = app
        .call(
            Request::builder()
                .uri("/get_world_size?include_dp=False")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "world_size": 6 })
    );
}
