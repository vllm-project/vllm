// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::Path;
use std::time::Duration;

use anyhow::{Context as _, Result, ensure};
use reqwest::Client;
use serde_json::{Value, json};
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};
use vllm_engine_core_client::EngineId;
use vllm_engine_core_client::protocol::encode_msgpack;
use vllm_engine_core_client::protocol::logprobs::{
    Logprobs, MaybeWireLogprobs, PositionLogprobs, TokenLogprob,
};
use vllm_engine_core_client::protocol::output::{
    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs, StopReason,
};
use vllm_engine_core_client::test_utils::{
    decode_add_request, decode_prompt_token_ids, setup_mock_engine_with_init,
    spawn_mock_engine_task,
};
use vllm_managed_engine::allocate_handshake_port;
use vllm_proto as pb;
use zeromq::{SocketRecv as _, SocketSend as _, ZmqMessage};

fn token_only_model() -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )?;
    Ok(dir)
}

fn serve(model: &Path, socket: &Path, alias: &str, args: &[&str]) -> Result<Child> {
    Ok(Command::new(env!("CARGO_BIN_EXE_vllm-rs"))
        .arg("serve")
        .arg(model)
        .arg("--uds")
        .arg(socket)
        .args(["--skip-tokenizer-init", "--served-model-name", alias])
        .args(args)
        .kill_on_drop(true)
        .spawn()?)
}

async fn wait_for_server(child: &mut Child, socket: &Path) -> Result<Client> {
    let client = Client::builder().unix_socket(socket.to_owned()).build()?;
    timeout(Duration::from_secs(15), async {
        loop {
            if let Some(status) = child.try_wait()? {
                anyhow::bail!("server exited during startup: {status}");
            }
            if client
                .get("http://localhost/health")
                .send()
                .await
                .is_ok_and(|response| response.status().is_success())
            {
                return Ok(client);
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .context("server did not become healthy")?
}

/// Logprobs of `token_ids`, each ranked 3rd behind token 99.
fn logprobs(token_ids: &[u32]) -> MaybeWireLogprobs {
    let entry = |token_id, logprob, rank| TokenLogprob {
        token_id,
        logprob,
        rank,
    };
    MaybeWireLogprobs::Direct(Logprobs {
        positions: token_ids
            .iter()
            .map(|&id| PositionLogprobs {
                entries: vec![entry(id, -1.5, 3), entry(99, -0.25, 1)],
            })
            .collect(),
    })
}

#[tokio::test]
async fn remote_completion_uses_worker_default_for_frontend_alias() -> Result<()> {
    let completion = remote_completion(
        [vec![17], vec![31, 42]],
        EngineCoreFinishReason::Length,
        None,
        None,
    )
    .await?;
    assert_eq!(completion["choices"][0]["token_ids"], json!([17, 31, 42]));
    assert_eq!(completion["choices"][0]["finish_reason"], "length");
    assert_eq!(
        completion["kv_transfer_params"],
        json!({"remote_block_ids": [u64::MAX]})
    );
    assert_eq!(
        completion["ec_transfer_params"],
        json!({"remote_mm_hashes": ["image-1"]})
    );
    assert_eq!(
        completion["choices"][0]["logprobs"]["top_logprobs"],
        json!([
            {"token_id:17": -1.5, "token_id:99": -0.25},
            {"token_id:31": -1.5, "token_id:99": -0.25},
            {"token_id:42": -1.5, "token_id:99": -0.25},
        ])
    );
    assert_eq!(
        completion["choices"][0]["prompt_logprobs"],
        json!([
            null,
            {
                "43": {"logprob": -1.5, "rank": 3, "decoded_token": ""},
                "99": {"logprob": -0.25, "rank": 1, "decoded_token": ""},
            },
        ])
    );
    Ok(())
}

#[tokio::test]
async fn remote_completion_forwards_repetition_detection_and_finish_reason() -> Result<()> {
    let completion = remote_completion(
        [vec![31], vec![31]],
        EngineCoreFinishReason::Repetition,
        Some(StopReason::Text("repetition_detected".into())),
        Some(json!({"max_pattern_size": 3, "min_pattern_size": 1, "min_count": 2})),
    )
    .await?;
    assert_eq!(completion["choices"][0]["token_ids"], json!([31, 31]));
    assert_eq!(completion["choices"][0]["finish_reason"], "repetition");
    assert_eq!(
        completion["choices"][0]["stop_reason"],
        "repetition_detected"
    );
    Ok(())
}

async fn remote_completion(
    [first_chunk, last_chunk]: [Vec<u32>; 2],
    finish_reason: EngineCoreFinishReason,
    stop_reason: Option<StopReason>,
    repetition_detection: Option<Value>,
) -> Result<Value> {
    let dir = token_only_model()?;
    let model = dir.path();
    // Model defaults that an explicit zero in the request must override.
    std::fs::write(
        model.join("generation_config.json"),
        r#"{"presence_penalty":1.5,"frequency_penalty":0.5}"#,
    )?;
    let worker_socket = model.join("worker.sock");
    let frontend_socket = model.join("frontend.sock");

    let grpc = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    let grpc_port = grpc.local_addr()?.port();
    let handshake_port = allocate_handshake_port("127.0.0.1")?;
    drop(grpc);
    let mut worker = serve(
        model,
        &worker_socket,
        "test-model",
        &[
            "--data-parallel-size-local",
            "0",
            "--handshake-port",
            &handshake_port.to_string(),
            "--grpc-port",
            &grpc_port.to_string(),
        ],
    )?;
    let expected_detection = repetition_detection.clone();
    let (stop_engine, engine) = spawn_mock_engine_task(
        format!("tcp://127.0.0.1:{handshake_port}"),
        EngineId::from_engine_index(0),
        move |dealer, push| {
            Box::pin(async move {
                let request = decode_add_request(&dealer.recv().await.unwrap().into_vec());
                assert_eq!(decode_prompt_token_ids(&request).unwrap(), [21, 43]);
                let sampling = request.sampling_params.unwrap();
                assert_eq!(sampling.seed, Some(9_007_199_254_740_993));
                assert_eq!(sampling.max_tokens, 3);
                assert_eq!(sampling.presence_penalty, 0.0);
                assert_eq!(sampling.frequency_penalty, 0.0);
                assert_eq!(
                    sampling.repetition_detection.map(|params| json!(params)),
                    expected_detection
                );
                assert_eq!(sampling.logprobs, Some(1));
                assert_eq!(sampling.prompt_logprobs, Some(1));
                assert_eq!(
                    serde_json::to_value(sampling.extra_args).unwrap(),
                    json!({
                        "example_extension": ["blue", u64::MAX, 1.0],
                        "kv_transfer_params": {"do_remote_decode": true},
                        "ec_transfer_params": {"do_remote_encode": true},
                    })
                );
                let outputs: EngineCoreOutputs = RequestBatchOutputs {
                    outputs: [
                        (first_chunk, None, None, Some(logprobs(&[43]))),
                        (last_chunk, Some(finish_reason), stop_reason, None),
                    ]
                    .into_iter()
                    .map(
                        |(
                            new_token_ids,
                            finish_reason,
                            stop_reason,
                            new_prompt_logprobs_tensors,
                        )| {
                            let finished = finish_reason.is_some();
                            EngineCoreOutput {
                                request_id: request.request_id.clone(),
                                new_logprobs: Some(logprobs(&new_token_ids)),
                                new_prompt_logprobs_tensors,
                                new_token_ids,
                                finish_reason,
                                stop_reason,
                                kv_transfer_params: finished
                                    .then(|| Box::new(json!({"remote_block_ids": [u64::MAX]}))),
                                ec_transfer_params: finished
                                    .then(|| Box::new(json!({"remote_mm_hashes": ["image-1"]}))),
                                ..Default::default()
                            }
                        },
                    )
                    .collect(),
                    ..Default::default()
                }
                .into();
                push.send(ZmqMessage::from(encode_msgpack(&outputs).unwrap())).await.unwrap();
            })
        },
    );
    wait_for_server(&mut worker, &worker_socket).await?;

    let mut frontend = serve(
        model,
        &frontend_socket,
        "chat",
        &[
            "--remote-generation-url",
            &format!("http://127.0.0.1:{grpc_port}"),
            "--max-model-len",
            "5",
        ],
    )?;
    let client = wait_for_server(&mut frontend, &frontend_socket).await?;
    let mut body = json!({
        "model": "chat",
        "prompt": [21, 43],
        "max_tokens": 4,
        "seed": 9_007_199_254_740_993_i64,
        "vllm_xargs": {"example_extension": ["blue", u64::MAX, 1.0]},
        "kv_transfer_params": {"do_remote_decode": true},
        "ec_transfer_params": {"do_remote_encode": true},
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "logprobs": 1,
        "prompt_logprobs": 1,
        "return_token_ids": true,
        "return_tokens_as_token_ids": true
    });
    if let Some(detection) = repetition_detection {
        body["repetition_detection"] = detection;
    }
    let response = client
        .post("http://localhost/v1/completions")
        .timeout(Duration::from_secs(10))
        .json(&body)
        .send()
        .await?;
    let status = response.status();
    let completion = response.json::<serde_json::Value>().await?;
    ensure!(status.is_success(), "{status}: {completion}");
    assert_eq!(
        completion["choices"][0]["prompt_token_ids"],
        json!([21, 43])
    );

    frontend.kill().await?;
    worker.kill().await?;
    drop(stop_engine);
    engine.await?;
    Ok(completion)
}

/// A remote engine is told to publish KV events to the frontend only when gRPC,
/// their only consumer, is enabled.
#[tokio::test]
async fn remote_engine_gets_kv_event_address_only_with_grpc() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model = dir.path();
    std::fs::write(
        model.join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )?;
    let socket = model.join("frontend.sock");

    for grpc_enabled in [false, true] {
        let handshake_port = allocate_handshake_port("127.0.0.1")?.to_string();
        let mut args = vec![
            "--data-parallel-size-local",
            "0",
            "--handshake-port",
            &handshake_port,
        ];
        let grpc_port;
        if grpc_enabled {
            let grpc = std::net::TcpListener::bind(("127.0.0.1", 0))?;
            grpc_port = grpc.local_addr()?.port().to_string();
            args.extend(["--grpc-port", &grpc_port]);
        }
        let mut frontend = serve(model, &socket, "test-model", &args)?;
        let (init, _dealer, _push) = timeout(
            Duration::from_secs(15),
            setup_mock_engine_with_init(
                format!("tcp://127.0.0.1:{handshake_port}"),
                EngineId::from_engine_index(0),
            ),
        )
        .await
        .context("engine handshake did not complete")?;
        assert_eq!(
            init.addresses.kv_events.as_deref(),
            grpc_enabled.then_some("tcp://*:0")
        );
        frontend.kill().await?;
    }
    Ok(())
}

struct RecordingWorker(
    tokio::sync::mpsc::UnboundedSender<(u32, String, tonic::metadata::MetadataMap)>,
);

#[tonic::async_trait]
impl pb::inference_server::Inference for RecordingWorker {
    type GenerateStreamStream = tokio_stream::Pending<Result<pb::GenerateResponse, tonic::Status>>;

    async fn generate(
        &self,
        _: tonic::Request<pb::GenerateRequest>,
    ) -> Result<tonic::Response<pb::GenerateResponse>, tonic::Status> {
        Err(tonic::Status::unimplemented("expected GenerateStream"))
    }

    async fn generate_stream(
        &self,
        request: tonic::Request<pb::GenerateRequest>,
    ) -> Result<tonic::Response<Self::GenerateStreamStream>, tonic::Status> {
        let (metadata, _, request) = request.into_parts();
        let Some(pb::generate_request::Prompt::TokenIds(prompt)) = request.prompt else {
            return Err(tonic::Status::invalid_argument("expected token IDs"));
        };
        self.0.send((prompt.ids[0], request.request_id, metadata)).unwrap();
        Ok(tonic::Response::new(tokio_stream::pending()))
    }
}

#[tokio::test]
async fn remote_generation_preserves_each_callers_routing_headers() -> Result<()> {
    let dir = token_only_model()?;
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    let url = format!("http://{}", listener.local_addr()?);
    let (record, mut calls) = tokio::sync::mpsc::unbounded_channel();
    let worker = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(pb::inference_server::InferenceServer::new(RecordingWorker(
                record,
            )))
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
    );

    let socket = dir.path().join("frontend.sock");
    let port = allocate_handshake_port("127.0.0.1")?;
    let mut frontend = serve(
        dir.path(),
        &socket,
        "chat",
        &[
            "--grpc-port",
            &port.to_string(),
            "--remote-generation-url",
            &url,
            "--max-model-len",
            "8",
            "--forward-request-header=X-Route",
            "--forward-request-header=x-route",
            "--forward-request-header=x-request-id",
        ],
    )?;
    let http = wait_for_server(&mut frontend, &socket).await?;
    let invalid = http
        .post("http://localhost/v1/messages")
        .header("x-route", "bad\tvalue")
        .send()
        .await?;
    assert_eq!(invalid.status(), 400);
    let error = invalid.json::<Value>().await?;
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(error["error"]["message"].as_str().unwrap().contains("x-route"));

    let mut grpc =
        pb::inference_client::InferenceClient::connect(format!("http://127.0.0.1:{port}")).await?;
    let batch = http
        .post("http://localhost/v1/completions")
        .header("x-request-id", "batch")
        .header("x-data-parallel-rank", "3")
        .header("x-route", "first")
        .header("x-route", "second")
        .header("x-unlisted", "private")
        .json(&json!({"model":"chat","prompt":[[21],[22]],"max_tokens":1}))
        .send();
    let mut rpc = tonic::Request::new(pb::GenerateRequest {
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: vec![23],
        })),
        response: Some(pb::ResponseOptions {
            output_text: Some(false),
            ..Default::default()
        }),
        ..Default::default()
    });
    rpc.metadata_mut().insert("x-request-id", "single".parse()?);
    rpc.metadata_mut().insert("x-unlisted", "private".parse()?);
    // Both callers stay in flight until the worker has seen all three submissions.
    let mut observed = Vec::new();
    tokio::select! {
        result = batch => anyhow::bail!("HTTP batch returned early: {result:?}"),
        result = grpc.generate(rpc) => anyhow::bail!("gRPC call returned early: {result:?}"),
        result = timeout(Duration::from_secs(15), async {
            for _ in 0..3 {
                observed.push(calls.recv().await.context("worker stopped")?);
            }
            anyhow::Ok(())
        }) => result.context("waiting for the worker to receive all prompts")??,
    }
    observed.sort_unstable_by_key(|(prompt, ..)| *prompt);
    assert_ne!(observed[0].1, observed[1].1, "batch RPC IDs must be unique");
    let expected = [
        (21, &["first", "second"][..], "batch", Some("3")),
        (22, &["first", "second"][..], "batch", Some("3")),
        (23, &[][..], "single", None),
    ];
    for ((prompt, _, headers), (expected_prompt, routes, request_id, rank)) in
        observed.into_iter().zip(expected)
    {
        assert_eq!(prompt, expected_prompt);
        let values: Vec<_> =
            headers.get_all("x-route").iter().map(|v| v.to_str().unwrap()).collect();
        assert_eq!(values, routes);
        assert_eq!(headers.get("x-request-id").unwrap(), request_id);
        assert_eq!(
            headers.get("x-data-parallel-rank").map(|v| v.to_str().unwrap()),
            rank
        );
        assert!(headers.get("x-unlisted").is_none());
    }
    frontend.kill().await?;
    worker.abort();
    Ok(())
}
