// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::super::*;

#[tokio::test]
async fn extension_receives_resolved_config_before_server_start() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "0",
        "--input-listener-fd",
        "1",
        "--output-listener-fd",
        "2",
        "--args-json",
        r#"{"model_tag":"unused","http_max_request_body_size":4096}"#,
    ])
    .unwrap();
    let error = async_main(cli, |server, shutdown| {
        assert_eq!(
            server.config().api_server_options.request_body_limit_bytes,
            Some(4096)
        );
        assert!(!shutdown.is_cancelled());
        bail!("extension refused startup")
    })
    .await
    .unwrap_err();
    assert_eq!(error.as_report().to_string(), "extension refused startup");
}

#[tokio::test]
async fn dry_run_checks_engine_compatibility_without_loading_extension() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--dry-run",
        "--args-json",
        r#"{"model_tag":"unused","middleware":["custom.middleware"]}"#,
    ])
    .unwrap();
    async_main(cli, |_server, _shutdown| {
        panic!("dry run loaded the extension")
    })
    .await
    .unwrap();
}
