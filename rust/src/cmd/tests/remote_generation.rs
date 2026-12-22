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
use zeromq::{SocketRecv as _, SocketSend as _, ZmqMessage};

use crate::common::ReservedPort;

mod common;

fn serve(model: &Path, socket: &Path, alias: &str, args: &[&str]) -> Result<Child> {
    Ok(Command::new(env!("CARGO_BIN_EXE_vllm-rs"))
        .arg("serve")
        .arg(model)
        .arg("--uds")
        .arg(socket)
        .args(["--skip-tokenizer-init", "--served-model-name", alias])
        .args(args)
        // Explicit defaults, which every mode accepts.
        .env("VLLM_SERVER_DEV_MODE", "0")
        .env("VLLM_LOG_STATS_INTERVAL", "10")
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
                "43": {"logprob": -1.5, "rank": 3, "decoded_token": null},
                "99": {"logprob": -0.25, "rank": 1, "decoded_token": null},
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
    let dir = tempfile::tempdir()?;
    let model = dir.path();
    std::fs::write(
        model.join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )?;
    // Model defaults that an explicit zero in the request must override.
    std::fs::write(
        model.join("generation_config.json"),
        r#"{"presence_penalty":1.5,"frequency_penalty":0.5}"#,
    )?;
    let worker_socket = model.join("worker.sock");
    let frontend_socket = model.join("frontend.sock");

    let grpc = ReservedPort::new()?;
    let handshake = ReservedPort::new()?;
    let mut worker = serve(
        model,
        &worker_socket,
        "test-model",
        &[
            "--data-parallel-size-local",
            "0",
            "--handshake-port",
            &handshake.port.to_string(),
            "--grpc-port",
            &grpc.port.to_string(),
        ],
    )?;
    let expected_detection = repetition_detection.clone();
    let (stop_engine, engine) = spawn_mock_engine_task(
        format!("tcp://127.0.0.1:{}", handshake.port),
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
            &format!("http://127.0.0.1:{}", grpc.port),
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

/// The worker owns the engine, so its arguments fail startup before the
/// frontend contacts it.
#[tokio::test]
async fn remote_frontend_rejects_engine_core_arguments() -> Result<()> {
    let worker = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    worker.set_nonblocking(true)?;
    let url = format!("http://{}", worker.local_addr()?);
    let output = Command::new(env!("CARGO_BIN_EXE_vllm-rs"))
        .args(["serve", "org/model", "--max-model-len", "64"])
        .args(["--remote-generation-url", &url])
        .args(["--lora-modules", "adapter=org/adapter"])
        .args(["--stream-interval", "2"])
        .env("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "1")
        .kill_on_drop(true)
        .output();
    let output = timeout(Duration::from_secs(15), output).await??;
    let logs = [output.stdout, output.stderr].concat();
    let logs = String::from_utf8_lossy(&logs);
    assert_eq!(output.status.code(), Some(1), "{logs}");
    for name in [
        "--lora-modules",
        "--stream-interval",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
    ] {
        assert!(logs.contains(name), "{name} is not named in: {logs}");
    }
    let connection = worker.accept().map_err(|error| error.kind());
    assert_eq!(
        connection.err(),
        Some(std::io::ErrorKind::WouldBlock),
        "the frontend contacted the worker"
    );
    Ok(())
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
        let handshake = ReservedPort::new()?;
        let handshake_port = handshake.port.to_string();
        let grpc = ReservedPort::new()?;
        let grpc_port = grpc.port.to_string();
        let mut args = vec![
            "--data-parallel-size-local",
            "0",
            "--handshake-port",
            &handshake_port,
        ];
        if grpc_enabled {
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
