// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `vllm-rs frontend --dry-run` as the Python launcher runs it: no inherited
//! sockets, no engine, the verdict on stdout.

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use expect_test::{Expect, expect};
use serde_json::{Value, json};

/// A local model directory with only a `config.json`, and no tokenizer.
fn model_without_tokenizer() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("create temp dir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )
    .expect("write config.json");
    dir
}

fn run_with_args_json(args_json: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_vllm-rs"))
        .args(["frontend", "--dry-run", "--args-json", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // A local model needs no network; make sure a regression cannot reach
        // the Hub instead.
        .env("HF_HUB_OFFLINE", "1")
        .spawn()
        .expect("run vllm-rs");
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(args_json.as_bytes())
        .expect("write args JSON");
    child.wait_with_output().expect("read vllm-rs output")
}

/// Run the dry run on `args`, with `model` as the model, and return its exit
/// code and stdout, with the model path replaced by `<model>`.
fn dry_run(model: &Path, mut args: Value) -> (Option<i32>, String) {
    let model = model.to_str().expect("utf-8 path");
    args["model_tag"] = model.into();
    let output = run_with_args_json(&args.to_string());
    let stdout = String::from_utf8(output.stdout).expect("utf-8 stdout");
    (output.status.code(), stdout.replace(model, "<model>"))
}

fn check(model: &Path, args: Value, expected: Expect) {
    let (code, stdout) = dry_run(model, args);
    assert_eq!(code, Some(0), "a verdict exits 0, got stdout {stdout:?}");
    expected.assert_eq(&stdout);
}

#[test]
fn dry_run_supports_loadable_model() {
    let model = model_without_tokenizer();
    check(
        model.path(),
        // A no-op argument logs a warning, which stays off stdout.
        json!({
            "skip_tokenizer_init": true,
            "api_server_count": 2,
            "api_key": ["test-key", "other-test-key"],
        }),
        expect![[r#"
            {"supported":true}
        "#]],
    );
}

#[test]
fn dry_run_reports_rejected_argument() {
    let model = model_without_tokenizer();
    check(
        model.path(),
        // No tokenizer either: the rejection comes before the model files load.
        json!({"middleware": ["my.middleware"]}),
        expect![[r#"
            {"supported":false,"reason":"--middleware: argument is not implemented in Rust frontend yet"}
        "#]],
    );
}

#[test]
fn dry_run_reports_invalid_configuration() {
    let model = model_without_tokenizer();
    check(
        model.path(),
        json!({"skip_tokenizer_init": true, "enable_log_outputs": true}),
        expect![[r#"
            {"supported":false,"reason":"invalid OpenAI frontend configuration: --enable-log-outputs requires --enable-log-requests"}
        "#]],
    );
}

#[test]
fn dry_run_reports_unloadable_model_files() {
    let model = model_without_tokenizer();
    check(
        model.path(),
        json!({}),
        expect![[r#"
            {"supported":false,"reason":"failed to create chat/text backends: tokenizer error: local model directory '<model>' does not contain a supported tokenizer file (tokenizer.json, tiktoken.model, or *.tiktoken)"}
        "#]],
    );
}

#[test]
fn dry_run_fails_on_malformed_args_json() {
    // A payload that is not a JSON object is a launcher bug, not a verdict.
    for args_json in ["", r#"[{"api_key":"test-key"}]"#] {
        let output = run_with_args_json(args_json);
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert!(!String::from_utf8_lossy(&output.stderr).contains("test-key"));
    }
}

#[test]
fn dry_run_fails_on_broken_command_line() {
    // A command line the launcher got wrong is a failure of the check too.
    let model = model_without_tokenizer();
    let output = Command::new(env!("CARGO_BIN_EXE_vllm-rs"))
        .args(["frontend", "--dry-run", "--no-such-flag", "--args-json"])
        .arg(json!({"model_tag": model.path()}).to_string())
        .output()
        .expect("run vllm-rs");
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
}
