// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `vllm-bench` stays a working spelling of `vllm-rs bench`.

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::TcpStream;
use std::process::{Command, Output};

use expect_test::{Expect, expect};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::task::spawn_blocking;

const VLLM_BENCH: &[&str] = &[env!("CARGO_BIN_EXE_vllm-bench")];
const VLLM_RS_BENCH_SERVE: &[&str] = &[env!("CARGO_BIN_EXE_vllm-rs"), "bench", "serve"];
const COMPARE_MISSING_FILES: &[&str] = &["--compare", "/missing/a.json", "/missing/b.json"];

fn command(program: &[&str], args: &[&str]) -> Command {
    let mut process = Command::new(program[0]);
    process.args(&program[1..]).args(args);
    process
}

fn run(program: &[&str], args: &[&str]) -> Output {
    command(program, args).output().unwrap()
}

/// Answer one completions request with a two-token stream, and return the
/// request body. Any other request gets a 404.
fn answer(mut stream: TcpStream) -> Option<Value> {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut head = String::new();
    while !head.ends_with("\r\n\r\n") {
        if reader.read_line(&mut head).unwrap() == 0 {
            return None;
        }
    }
    let content_length = (head.to_ascii_lowercase().lines())
        .find_map(|line| line.strip_prefix("content-length: ")?.parse().ok())
        .unwrap_or(0);
    let mut body = vec![0; content_length];
    reader.read_exact(&mut body).unwrap();
    if !head.starts_with("POST /v1/completions ") {
        let not_found = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        stream.write_all(not_found.as_bytes()).unwrap();
        return None;
    }
    let events = [
        json!({"choices": [{"index": 0, "text": "a"}]}),
        json!({"choices": [{"index": 0, "text": "b", "finish_reason": "length"}]}),
        json!({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}}),
    ];
    let events: String = events.iter().map(|event| format!("data: {event}\n\n")).collect();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
    write!(stream, "{head}{events}data: [DONE]\n\n").unwrap();
    Some(serde_json::from_slice(&body).unwrap())
}

/// Benchmark a scripted server with `program`, and return the bodies of the
/// requests it got and the result file.
async fn bench_scripted_server(program: &[&str]) -> (Vec<Value>, Value) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let mut process = command(
        program,
        &[
            "--base-url",
            &base_url,
            "--model=Qwen/Qwen3-0.6B",
            "--dataset-name=random",
            "--random-input-len=4",
            "--random-output-len=2",
            "--num-prompts=3",
            "--max-concurrency=1",
            "--seed=7",
            "--save-result",
            "--result-filename=result.json",
            "--result-dir",
            dir.path().to_str().unwrap(),
        ],
    );
    let mut benchmark = spawn_blocking(move || process.output().unwrap());

    // Serve until the benchmark exits.
    let mut requests = Vec::new();
    let output = loop {
        tokio::select! {
            output = &mut benchmark => break output.unwrap(),
            connection = listener.accept() => {
                let stream = connection.unwrap().0.into_std().unwrap();
                stream.set_nonblocking(false).unwrap();
                requests.extend(answer(stream));
            }
        }
    };
    assert!(output.status.success(), "{output:?}");
    // Requests are spawned together, so they arrive in any order.
    requests.sort_by_key(|request| request["prompt"].to_string());
    let result = std::fs::read(dir.path().join("result.json")).unwrap();
    (requests, serde_json::from_slice(&result).unwrap())
}

#[tokio::test]
async fn both_command_lines_run_the_same_online_benchmark() {
    let (legacy_requests, legacy) = bench_scripted_server(VLLM_BENCH).await;
    let (requests, result) = bench_scripted_server(VLLM_RS_BENCH_SERVE).await;
    assert!(!requests.is_empty());
    assert_eq!(legacy_requests, requests);
    for result in [legacy, result] {
        assert_eq!(result["completed"], 3);
        assert_eq!(result["total_output_tokens"], 6);
    }
}

#[test]
fn both_command_lines_exit_alike() {
    for program in [VLLM_BENCH, VLLM_RS_BENCH_SERVE] {
        let usage = run(program, &["--no-such-flag"]);
        assert_eq!(usage.status.code(), Some(2), "{usage:?}");

        let failure = run(program, COMPARE_MISSING_FILES);
        assert_eq!(failure.status.code(), Some(1), "{failure:?}");
        let stderr = String::from_utf8(failure.stderr).unwrap();
        assert_eq!(stderr.matches("/missing/a.json").count(), 1, "{stderr}");
    }

    // `vllm-bench` prints its error whatever the log filter.
    let failure = command(VLLM_BENCH, COMPARE_MISSING_FILES).env("RUST_LOG", "off").output();
    let failure = failure.unwrap();
    assert_eq!(failure.status.code(), Some(1), "{failure:?}");
    let stderr = String::from_utf8(failure.stderr).unwrap();
    assert!(stderr.starts_with("Error: Comparison failed\n"), "{stderr}");
    assert!(stderr.contains("/missing/a.json"), "{stderr}");
}

#[test]
fn legacy_binary_keeps_its_name() {
    let version = run(VLLM_BENCH, &["--version"]);
    assert!(version.status.success());
    assert!(version.stdout.starts_with(b"vllm-bench "), "{version:?}");

    let help = run(VLLM_BENCH, &["-h"]);
    assert!(help.status.success());
    let help = String::from_utf8(help.stdout).unwrap();
    assert!(help.contains("\nUsage: vllm-bench [OPTIONS]"), "{help}");
}

/// The offline benchmark checks its arguments before it launches an engine.
#[cfg(feature = "frontend")]
#[test]
fn both_command_lines_run_the_offline_benchmark() {
    let args = ["mm-processor", "--model=m", "--max-concurrency=0"];
    for program in [VLLM_BENCH, &VLLM_RS_BENCH_SERVE[..2]] {
        let output = run(program, &args);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("--max-concurrency must be greater than 0"),
            "{stderr}"
        );
    }
}

/// Run `vllm-rs bench check-serve` on `args`, with every log enabled, and
/// compare its stdout.
fn check_serve(args: &[&str], expected: &Expect) {
    let program = [env!("CARGO_BIN_EXE_vllm-rs"), "bench", "check-serve"];
    let output = command(&program, args).env("RUST_LOG", "trace").output().unwrap();
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    expected.assert_eq(std::str::from_utf8(&output.stdout).unwrap());
}

#[test]
fn check_serve_accepts_supported_arguments() {
    let supported = expect![[r#"
        {"supported":true}
    "#]];
    let cases: [&[&str]; 5] = [
        &[],
        // Nothing listens on this port, and the file does not exist.
        &[
            "--base-url=http://127.0.0.1:1",
            "--model",
            "no/such-model",
            "--dataset-name=sharegpt",
            "--dataset-path=/missing.json",
        ],
        &["--header", "a=b", "c=d", "--request-rate", "inf"],
        COMPARE_MISSING_FILES,
        &["--help"],
    ];
    for args in cases {
        check_serve(args, &supported);
    }
}

#[test]
fn check_serve_reports_unknown_flag() {
    check_serve(
        &["--model=m", "--plot-timeline"],
        &expect![[r#"
        {"supported":false,"reason":"unexpected argument '--plot-timeline' found"}
    "#]],
    );
}

#[test]
fn check_serve_reports_unknown_value() {
    check_serve(
        &["--backend", "openai-audio"],
        &expect![[r#"
        {"supported":false,"reason":"invalid value 'openai-audio' for '--backend <BACKEND>' [possible values: vllm, openai, openai-chat, openai-responses, openai-embeddings, openai-embeddings-chat, vllm-pooling, vllm-rerank]"}
    "#]],
    );
}

#[test]
fn check_serve_reports_invalid_configuration() {
    check_serve(
        &["--temperature=0", "--backend=vllm-pooling"],
        &expect![[r#"
        {"supported":false,"reason":"Configuration error: Sampling parameters are only supported by openai-compatible backends."}
    "#]],
    );
}
