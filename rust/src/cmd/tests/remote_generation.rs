// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::Path;
use std::time::Duration;

use anyhow::{Context as _, Result, ensure};
use reqwest::Client;
use serde_json::json;
use tokio::process::{Child, Command};
use tokio::time::{sleep, timeout};
use vllm_engine_core_client::EngineId;
use vllm_engine_core_client::protocol::encode_msgpack;
use vllm_engine_core_client::protocol::output::{
    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
};
use vllm_engine_core_client::test_utils::{
    decode_add_request, decode_prompt_token_ids, spawn_mock_engine_task,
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

#[tokio::test]
async fn remote_completion_uses_worker_default_for_frontend_alias() -> Result<()> {
    let dir = token_only_model()?;
    let model = dir.path();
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
    let (stop_engine, engine) = spawn_mock_engine_task(
        format!("tcp://127.0.0.1:{handshake_port}"),
        EngineId::from_engine_index(0),
        |dealer, push| {
            Box::pin(async move {
                let request = decode_add_request(&dealer.recv().await.unwrap().into_vec());
                assert_eq!(decode_prompt_token_ids(&request).unwrap(), [21, 43]);
                let sampling = request.sampling_params.unwrap();
                assert_eq!(sampling.seed, Some(9_007_199_254_740_993));
                assert_eq!(sampling.max_tokens, 3);
                let outputs: EngineCoreOutputs = RequestBatchOutputs {
                    outputs: [
                        (vec![17], None),
                        (vec![31, 42], Some(EngineCoreFinishReason::Length)),
                    ]
                    .into_iter()
                    .map(|(new_token_ids, finish_reason)| EngineCoreOutput {
                        request_id: request.request_id.clone(),
                        new_token_ids,
                        finish_reason,
                        ..Default::default()
                    })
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
    let response = client
        .post("http://localhost/v1/completions")
        .timeout(Duration::from_secs(10))
        .json(&json!({
            "model": "chat",
            "prompt": [21, 43],
            "max_tokens": 4,
            "seed": 9_007_199_254_740_993_i64,
            "return_token_ids": true
        }))
        .send()
        .await?;
    let status = response.status();
    let completion = response.json::<serde_json::Value>().await?;
    ensure!(status.is_success(), "{status}: {completion}");
    assert_eq!(
        completion["choices"][0]["prompt_token_ids"],
        json!([21, 43])
    );
    assert_eq!(completion["choices"][0]["token_ids"], json!([17, 31, 42]));
    assert_eq!(completion["choices"][0]["finish_reason"], "length");

    frontend.kill().await?;
    worker.kill().await?;
    drop(stop_engine);
    engine.await?;
    Ok(())
}

struct RecordingWorker(tokio::sync::mpsc::UnboundedSender<(u32, tonic::metadata::MetadataMap)>);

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
        self.0.send((prompt.ids[0], metadata)).unwrap();
        Ok(tonic::Response::new(tokio_stream::pending()))
    }
}

#[tokio::test]
async fn remote_generation_preserves_each_callers_routing_headers() -> Result<()> {
    const FAIRNESS: &str = "x-llm-d-inference-fairness-id";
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
            "--forward-request-header",
            FAIRNESS,
            "--forward-request-header=X-Route",
            "--forward-request-header=x-route",
            "--forward-request-header",
            "x-request-id",
        ],
    )?;
    let http = wait_for_server(&mut frontend, &socket).await?;
    let mut grpc =
        pb::inference_client::InferenceClient::connect(format!("http://127.0.0.1:{port}")).await?;
    let batch = http
        .post("http://localhost/v1/completions")
        .header(FAIRNESS, "tenant-a")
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
    rpc.metadata_mut().insert(FAIRNESS, "tenant-b".parse()?);
    rpc.metadata_mut().insert("x-request-id", "original-id".parse()?);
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
    observed.sort_unstable_by_key(|(prompt, _)| *prompt);
    for ((prompt, headers), expected) in observed.into_iter().zip([21, 22, 23]) {
        assert_eq!(prompt, expected);
        if prompt == 23 {
            assert_eq!(headers.get(FAIRNESS).unwrap(), "tenant-b");
            assert_eq!(headers.get("x-request-id").unwrap(), "original-id");
            assert!(headers.get("x-route").is_none());
        } else {
            assert_eq!(headers.get(FAIRNESS).unwrap(), "tenant-a");
            let values: Vec<_> =
                headers.get_all("x-route").iter().map(|v| v.to_str().unwrap()).collect();
            assert_eq!(values, ["first", "second"]);
            assert!(headers.get("x-request-id").is_none());
        }
        assert!(headers.get("x-unlisted").is_none());
    }
    frontend.kill().await?;
    worker.abort();
    Ok(())
}
