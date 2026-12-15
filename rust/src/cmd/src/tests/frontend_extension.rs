// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::super::*;

#[test]
fn serving_extension_receives_resolved_logging_config_and_shutdown() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "0",
        "--input-listener-fd",
        "1",
        "--output-listener-fd",
        "2",
        "--logging-config",
        r#"{"log_level":"ERROR"}"#,
        "--args-json",
        r#"{"model_tag":"unused","http_max_request_body_size":4096}"#,
    ])
    .unwrap();
    let result = run_cli("RustFrontend", cli, |log_level| {
        assert_eq!(log_level, LogLevel::Error);
        |server: Server, shutdown: CancellationToken| {
            assert_eq!(
                server.config().api_server_options.request_body_limit_bytes,
                Some(4096)
            );
            assert!(!shutdown.is_cancelled());
            bail!("extension refused startup")
        }
    });
    assert_eq!(result, ExitCode::FAILURE);
}

#[test]
fn dry_run_checks_engine_compatibility_without_initializing_extension() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--dry-run",
        "--args-json",
        r#"{"model_tag":"unused","middleware":["custom.middleware"]}"#,
    ])
    .unwrap();
    let result = run_cli::<fn(Server, CancellationToken) -> Result<Server>>(
        "RustFrontend",
        cli,
        |_log_level| panic!("dry run initialized the extension"),
    );
    assert_eq!(result, ExitCode::SUCCESS);
}
