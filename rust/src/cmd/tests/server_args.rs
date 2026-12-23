// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `ServerArgs` as an application that serves its own `Llm` flattens it.

use clap::Parser;
use clap::error::ErrorKind;
use serde_json::{Value, json};
use vllm_cmd::{ListenerArgs, ServerArgs, StructuredOutputsConfig};
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_server::{HttpListenerMode, ServerConfig};

#[derive(Debug, Parser)]
struct App {
    #[command(flatten)]
    listeners: ListenerArgs,
    #[command(flatten)]
    server: ServerArgs,
}

impl App {
    fn parse_args(args: &[&str]) -> Result<Self, clap::Error> {
        Self::try_parse_from(["app", "org/model"].iter().chain(args))
    }

    fn config(&self) -> ServerConfig {
        self.server.server_config(
            self.listeners.http_listener_mode(),
            self.listeners.grpc_listener_mode(),
        )
    }
}

#[test]
fn converts_server_flags() {
    let config = App::parse_args(&[
        "--uds=/tmp/app.sock",
        "--grpc-port=50051",
        "--served-model-name=example",
        "--enable-scale-out",
        r#"--structured-outputs-config={"backend": "guidance"}"#,
    ])
    .unwrap()
    .config();
    assert_eq!(config.model, "org/model");
    assert_eq!(config.served_model_name, ["example"]);
    assert_eq!(
        config.structured_outputs_backend,
        StructuredOutputBackend::Guidance
    );
    assert!(config.api_server_options.enable_scale_out);
    assert!(!config.api_server_options.log_error_stack);
    // gRPC stays on loopback next to a Unix socket.
    assert_eq!(
        config.grpc_listener_mode,
        Some(HttpListenerMode::BindTcp {
            host: "127.0.0.1".to_string(),
            port: 50051,
        })
    );
}

#[test]
fn has_no_engine_core_flags() {
    for flag in [
        "--stream-interval=2",
        "--lora-modules=a=b",
        "--max-num-queued-reqs=1",
        "--disable-log-stats",
        "--disable-request-id-randomization=1",
        "--profiler-config={}",
        "--mm-processor-cache-type=shm",
        "--allow-runtime-lora-updating=1",
    ] {
        let error = App::parse_args(&[flag]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::UnknownArgument, "{flag}: {error}");
    }
}

/// `--server-dev-mode` is the hidden flag bound to `VLLM_SERVER_DEV_MODE`.
#[test]
fn dev_mode_sets_the_defaults_of_server_flags() {
    let options = |args: &[&str]| App::parse_args(args).unwrap().config().api_server_options;

    let defaults = options(&["--server-dev-mode=1"]);
    assert!(defaults.log_error_stack && defaults.enable_scale_out);

    let explicit = options(&[
        "--server-dev-mode=1",
        "--log-error-stack=false",
        "--enable-scale-out=false",
    ]);
    assert!(!explicit.log_error_stack && !explicit.enable_scale_out);
}

/// The server and the application's engine each read their part of the option.
#[test]
fn shares_structured_outputs_config_with_the_engine() {
    let app = App::parse_args(&[r#"--structured-outputs-config={
            "backend": "guidance",
            "disable_any_whitespace": true,
            "engine_option": {"depth": 3}
        }"#])
    .unwrap();
    assert_eq!(
        app.config().structured_outputs_backend,
        StructuredOutputBackend::Guidance
    );

    let config: StructuredOutputsConfig = app.server.structured_outputs_config.unwrap();
    assert_eq!(
        Value::Object(config.extra),
        json!({"disable_any_whitespace": true, "engine_option": {"depth": 3}})
    );
}

#[test]
fn rejects_invalid_structured_outputs_config() {
    for value in ["{", "[]", r#"{"backend": 1}"#, r#"{"backend": "unknown"}"#] {
        let error =
            App::parse_args(&[&format!("--structured-outputs-config={value}")]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ValueValidation, "{value}: {error}");
    }
}

/// An application may give the names of vLLM's engine flags to its own.
#[test]
fn leaves_engine_flag_names_to_the_application() {
    #[derive(Debug, Parser)]
    struct Engine {
        #[command(flatten)]
        server: ServerArgs,
        #[arg(long)]
        stream_interval: f32,
        #[arg(long)]
        lora_modules: String,
        #[arg(long)]
        config: String,
        #[arg(long)]
        max_model_len: u32,
    }

    let args = Engine::try_parse_from([
        "engine",
        "org/model",
        "--stream-interval=0.5",
        "--lora-modules=dir",
        "--config=engine.toml",
        "--max-model-len=64",
    ])
    .unwrap();
    assert_eq!(args.server.model.id, "org/model");
    assert_eq!(args.stream_interval, 0.5);
    assert_eq!(args.lora_modules, "dir");
    assert_eq!(args.config, "engine.toml");
    assert_eq!(args.max_model_len, 64);
}
