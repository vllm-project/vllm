// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `vllm-rs frontend` takes its logging on the command line, outside
//! `--args-json`, so what reading `--args-json` logs already follows it.

use std::process::Command;

use serde_json::{Value, json};

/// Run `vllm-rs frontend` with `logging_config` and `args`, with descriptors
/// that are not open so a start fails once it uses them, and return the
/// records it logs.
fn frontend(logging_config: Value, mut args: Value) -> Vec<Value> {
    let model = tempfile::tempdir().expect("create temp dir");
    std::fs::write(
        model.path().join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )
    .expect("write config.json");
    args["model_tag"] = model.path().to_str().expect("utf-8 path").into();
    args["skip_tokenizer_init"] = true.into();
    let output = Command::new(env!("CARGO_BIN_EXE_vllm-rs"))
        .args(["frontend", "--listen-fd", "999999"])
        .args([
            "--input-listener-fd",
            "999998",
            "--output-listener-fd",
            "999997",
        ])
        .args(["--logging-config", &logging_config.to_string()])
        .args(["--args-json", &args.to_string()])
        .env("HF_HUB_OFFLINE", "1")
        // The logging flags alone decide what is logged.
        .env_remove("RUST_LOG")
        .env_remove("VLLM_LOGGING_LEVEL")
        .output()
        .expect("run vllm-rs");
    // A startup error, not a clap usage error (exit 2).
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("utf-8 stderr");
    stderr
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|_| panic!("not JSON: {line}")))
        .collect()
}

fn messages(records: &[Value], level: &str) -> Vec<String> {
    records
        .iter()
        .filter(|record| record["levelname"] == level)
        .map(|record| record["message"].as_str().expect("message").to_owned())
        .collect()
}

#[test]
fn args_json_rejection_follows_logging_flags() {
    let records = frontend(json!({"formatter": "json"}), json!({"tool_server": "demo"}));
    assert_eq!(
        messages(&records, "ERROR"),
        [
            "process failed with error: --tool-server: argument is not implemented in Rust frontend yet"
        ]
    );
}

#[test]
fn no_op_argument_warning_follows_logging_flags() {
    let warning = "argument 'api_server_count' currently has no effect in Rust frontend, ignoring";
    let records = frontend(json!({"formatter": "json"}), json!({"api_server_count": 2}));
    assert_eq!(messages(&records, "WARNING"), [warning]);

    let records = frontend(
        json!({"formatter": "json", "log_level": "ERROR"}),
        json!({"api_server_count": 2}),
    );
    assert_eq!(messages(&records, "WARNING"), Vec::<String>::new());
    assert_eq!(messages(&records, "ERROR").len(), 1);
}
