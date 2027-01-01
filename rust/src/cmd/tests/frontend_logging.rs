// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `vllm-rs frontend` takes its logging on the command line, outside
//! `--args-json`, so what reading `--args-json` logs already follows it.

use std::process::Command;

use serde_json::{Value, json};

/// Run `vllm-rs frontend` with `logging_config`, `args` and `envs`, with
/// descriptors that are not open so a start fails once it uses them, and
/// return its stdout and stderr.
fn run_frontend(logging_config: Value, mut args: Value, envs: &[(&str, &str)]) -> (String, String) {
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
        .env_remove("VLLM_LOGGING_STREAM")
        .env_remove("VLLM_LOGGING_PREFIX")
        .env("NO_COLOR", "1")
        .envs(envs.iter().copied())
        .output()
        .expect("run vllm-rs");
    // A startup error, not a clap usage error (exit 2).
    assert_eq!(output.status.code(), Some(1));
    let utf8 = |bytes| String::from_utf8(bytes).expect("utf-8 output");
    (utf8(output.stdout), utf8(output.stderr))
}

/// The JSON records `vllm-rs frontend` logs, on stdout by default.
fn frontend(logging_config: Value, args: Value) -> Vec<Value> {
    let (stdout, stderr) = run_frontend(logging_config, args, &[]);
    assert_eq!(stderr, "");
    stdout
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

#[test]
fn logs_follow_python_logging_stream_and_prefix() {
    let args = json!({"tool_server": "demo"});
    let envs = [
        ("VLLM_LOGGING_STREAM", "ext://sys.stderr"),
        ("VLLM_LOGGING_PREFIX", "[node0] "),
    ];
    let (stdout, stderr) = run_frontend(json!({}), args, &envs);
    assert_eq!(stdout, "");
    assert!(stderr.starts_with("[node0] (RustFrontend pid="), "{stderr}");
}

/// The variables are flags of every command, so a value no command implements
/// is a usage error rather than a silent default.
#[test]
fn unknown_logging_env_values_are_refused() {
    let commands: [&[&str]; 4] = [
        &["frontend", "--dry-run", "--args-json", "{}"],
        &["serve", "model"],
        &["render", "model"],
        &["bench", "serve"],
    ];
    let envs = [
        ("VLLM_LOGGING_LEVEL", "verbose"),
        ("VLLM_LOGGING_STREAM", "ext://sys.stdin"),
        ("VLLM_LOGGING_COLOR", "true"),
    ];
    for args in commands {
        for env in envs {
            let output = Command::new(env!("CARGO_BIN_EXE_vllm-rs"))
                .args(args)
                .envs([env])
                .output()
                .expect("run vllm-rs");
            assert_eq!(output.status.code(), Some(2), "{args:?} {env:?}");
            assert!(output.stdout.is_empty(), "{args:?} {env:?}");
        }
    }
}
