// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::net::TcpListener;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::time::Duration;

use anyhow::{Context as _, Result};
use tokio::process::Command;
use tokio::time::timeout;

fn serve(model: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_vllm-rs"));
    command
        .arg("serve")
        .arg(model)
        .arg("--python")
        .arg(model.join("missing-python"))
        .kill_on_drop(true);
    command
}

async fn startup_error(command: &mut Command) -> Result<String> {
    let output = timeout(Duration::from_secs(10), command.output())
        .await
        .context("server did not exit after startup failed")??;
    assert!(!output.status.success());
    Ok(String::from_utf8(output.stderr)?)
}

#[tokio::test]
async fn occupied_http_port_fails_before_starting_engine() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let error = startup_error(serve(dir.path()).args([
        "--host",
        "127.0.0.1",
        "--port",
        &listener.local_addr()?.port().to_string(),
    ]))
    .await?;
    assert!(
        error.contains("failed to bind listener for OpenAI server"),
        "{error}"
    );
    assert!(
        !error.contains("starting managed Python headless engine"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn failed_engine_start_releases_http_unix_socket() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let socket = dir.path().join("http.sock");
    let error = startup_error(serve(dir.path()).arg("--uds").arg(&socket)).await?;
    assert!(error.contains("failed to spawn managed engine"), "{error}");
    let _listener = UnixListener::bind(&socket)
        .context("Unix socket path should be reusable after engine startup fails")?;
    Ok(())
}

#[tokio::test]
async fn occupied_http_unix_socket_fails_before_starting_engine() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let socket = dir.path().join("http.sock");
    let _listener = UnixListener::bind(&socket)?;
    let error = startup_error(serve(dir.path()).arg("--uds").arg(&socket)).await?;
    assert!(
        error.contains("failed to bind listener for OpenAI server"),
        "{error}"
    );
    assert!(
        !error.contains("starting managed Python headless engine"),
        "{error}"
    );
    UnixStream::connect(&socket).context("existing Unix listener should remain reachable")?;
    Ok(())
}

#[tokio::test]
async fn headless_does_not_bind_http_port() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let error = startup_error(serve(dir.path()).args([
        "--headless",
        "--host",
        "127.0.0.1",
        "--port",
        &listener.local_addr()?.port().to_string(),
    ]))
    .await?;
    assert!(error.contains("failed to spawn managed engine"), "{error}");
    Ok(())
}
