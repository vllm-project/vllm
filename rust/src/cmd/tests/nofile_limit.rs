// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Reads `/proc`, so Linux only.
#![cfg(target_os = "linux")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::process::CommandExt as _;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn read_http_headers(stream: &mut TcpStream) -> std::io::Result<String> {
    let mut buf = Vec::with_capacity(256);
    let mut chunk = [0_u8; 256];
    loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "connection closed before response headers completed",
            ));
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            return Ok(String::from_utf8_lossy(&buf).into_owned());
        }
    }
}

fn send_health_check(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")?;
    let response = read_http_headers(stream)?;
    assert!(
        response.starts_with("HTTP/1.1 200 "),
        "expected HTTP 200 response, got: {response:?}"
    );
    Ok(())
}

fn wait_for_ready(child: &mut ChildGuard, addr: SocketAddr) {
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if let Some(status) = child.0.try_wait().expect("failed to poll child status") {
            panic!("vllm-rs exited prematurely with {status}");
        }
        if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(100)) {
            stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            stream.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
            if send_health_check(&mut stream).is_ok() {
                return;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("timed out waiting for vllm-rs at {addr}");
}

/// Read the soft `Max open files` limit of a running process.
fn soft_nofile_limit(pid: u32) -> u64 {
    let limits = std::fs::read_to_string(format!("/proc/{pid}/limits"))
        .expect("failed to read /proc/<pid>/limits");
    let line = limits
        .lines()
        .find(|line| line.starts_with("Max open files"))
        .expect("no `Max open files` row in /proc/<pid>/limits");
    line["Max open files".len()..]
        .split_whitespace()
        .next()
        .and_then(|soft| soft.parse().ok())
        .unwrap_or_else(|| panic!("unexpected `Max open files` row: {line:?}"))
}

fn open_fd_count(pid: u32) -> usize {
    std::fs::read_dir(format!("/proc/{pid}/fd"))
        .expect("failed to read /proc/<pid>/fd")
        .count()
}

/// Regression test for #68023: when `vllm-rs` starts with the typical Linux
/// default soft `RLIMIT_NOFILE=1024` (and a higher hard limit), it must raise
/// its soft limit like Python's `set_ulimit`, to 65535 within the hard limit,
/// so it can accept more than 1,024 concurrent connections without failing
/// `accept()` with `EMFILE`.
#[test]
fn render_raises_soft_nofile_above_1024_default() {
    const INITIAL_SOFT_LIMIT: u64 = 1024;

    let (_, hard_limit) = rlimit::Resource::NOFILE.get().expect("failed to get RLIMIT_NOFILE");
    if hard_limit <= INITIAL_SOFT_LIMIT {
        eprintln!("skipping test: RLIMIT_NOFILE hard limit ({hard_limit}) leaves nothing to raise");
        return;
    }

    let model_dir = tempfile::tempdir().expect("failed to create temp model dir");
    std::fs::write(
        model_dir.path().join("config.json"),
        r#"{"vocab_size": 128, "eos_token_id": [7, 9]}"#,
    )
    .expect("failed to write config.json");

    let port_probe = TcpListener::bind("127.0.0.1:0").expect("failed to bind ephemeral port");
    let addr = port_probe.local_addr().expect("failed to inspect port");
    drop(port_probe);

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vllm-rs"));
    cmd.args([
        "render",
        model_dir.path().to_str().expect("temp path is valid utf-8"),
        "--skip-tokenizer-init",
        "--host",
        "127.0.0.1",
        "--port",
        &addr.port().to_string(),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    // SAFETY: `rlimit::Resource::NOFILE.set` only invokes `setrlimit(2)` with no
    // heap allocations, so it is async-signal-safe in `pre_exec`.
    unsafe {
        cmd.pre_exec(move || rlimit::Resource::NOFILE.set(INITIAL_SOFT_LIMIT, hard_limit));
    }

    let mut child = ChildGuard(cmd.spawn().expect("failed to spawn vllm-rs render"));
    wait_for_ready(&mut child, addr);

    assert_eq!(soft_nofile_limit(child.0.id()), hard_limit.min(65535));
}

#[test]
fn grpc_accept_backs_off_at_nofile_limit() {
    const NOFILE_LIMIT: u64 = 64;

    let model_dir = tempfile::tempdir().expect("failed to create temp model dir");
    std::fs::write(
        model_dir.path().join("config.json"),
        r#"{"vocab_size": 128, "eos_token_id": [7, 9]}"#,
    )
    .expect("failed to write config.json");

    let http_probe = TcpListener::bind("127.0.0.1:0").expect("failed to bind HTTP port");
    let http_addr = http_probe.local_addr().expect("failed to inspect HTTP port");
    let grpc_probe = TcpListener::bind("127.0.0.1:0").expect("failed to bind gRPC port");
    let grpc_addr = grpc_probe.local_addr().expect("failed to inspect gRPC port");
    drop(http_probe);
    drop(grpc_probe);

    // Remote generation starts the real gRPC listener without launching an engine.
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_vllm-rs"));
    cmd.args([
        "serve",
        model_dir.path().to_str().expect("temp path is valid utf-8"),
        "--skip-tokenizer-init",
        "--remote-generation-url",
        "http://127.0.0.1:0",
        "--max-model-len",
        "128",
        "--host",
        "127.0.0.1",
        "--port",
        &http_addr.port().to_string(),
        "--grpc-port",
        &grpc_addr.port().to_string(),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    // SAFETY: `rlimit::Resource::NOFILE.set` only invokes `setrlimit(2)` with no
    // heap allocations, so it is async-signal-safe in `pre_exec`.
    unsafe {
        cmd.pre_exec(|| rlimit::Resource::NOFILE.set(NOFILE_LIMIT, NOFILE_LIMIT));
    }

    let mut child = ChildGuard(cmd.spawn().expect("failed to spawn vllm-rs serve"));
    wait_for_ready(&mut child, http_addr);
    assert_eq!(soft_nofile_limit(child.0.id()), NOFILE_LIMIT);
    let baseline_fd_count = open_fd_count(child.0.id());
    assert!(baseline_fd_count < NOFILE_LIMIT as usize);

    let mut connections = Vec::new();
    for _ in 0..256 {
        if let Ok(connection) = TcpStream::connect_timeout(&grpc_addr, Duration::from_millis(100)) {
            connections.push(connection);
        }
        if open_fd_count(child.0.id()) == NOFILE_LIMIT as usize {
            break;
        }
    }
    assert_eq!(
        open_fd_count(child.0.id()),
        NOFILE_LIMIT as usize,
        "gRPC connections did not exhaust the server's file descriptors"
    );

    // Leave a connection queued so accept must run with the descriptor table full.
    let mut queued = TcpStream::connect_timeout(&grpc_addr, Duration::from_secs(1))
        .expect("queue a gRPC connection at the limit");
    std::thread::sleep(Duration::from_millis(200));
    drop(connections);

    // The remote worker's health probe can also open a socket. Check the gRPC
    // server's HTTP/2 SETTINGS frame instead of inferring recovery from fd counts.
    queued.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut header = [0; 9];
    queued.read_exact(&mut header).expect("gRPC listener did not resume accepting");
    assert_eq!(header[3], 0x4, "expected HTTP/2 SETTINGS");
    drop(queued);

    let deadline = Instant::now() + Duration::from_secs(5);
    while open_fd_count(child.0.id()) > baseline_fd_count && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        open_fd_count(child.0.id()) <= baseline_fd_count,
        "gRPC connections were not released after descriptor pressure ended"
    );

    child.0.kill().expect("kill vllm-rs serve");
    child.0.wait().expect("wait for vllm-rs serve");
    let mut logs = String::new();
    child
        .0
        .stderr
        .take()
        .expect("capture vllm-rs stderr")
        .read_to_string(&mut logs)
        .expect("read vllm-rs stderr");
    let accept_errors = logs.matches("accept error: Too many open files").count();
    assert!(
        (1..=4).contains(&accept_errors),
        "expected backoff-limited gRPC accept errors, got {accept_errors}\n{logs}"
    );
}
