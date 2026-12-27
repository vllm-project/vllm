// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::io;
use std::net::TcpListener;
use std::process::{Command as StdCommand, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::time::interval;
use tracing::{info, warn};

const CHILD_POLL_INTERVAL: Duration = Duration::from_millis(200);
const MIN_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Engine flags whose values the startup log must not show, like Python's
/// `_SENSITIVE_ARG_FIELDS` (`vllm/entrypoints/common/startup.py`).
const SENSITIVE_FLAGS: [&str; 3] = ["--api-key", "--hf-token", "--watermark-config"];

/// Allocate one ephemeral TCP port for the managed headless-engine handshake on
/// the given host.
pub fn allocate_handshake_port(host: &str) -> Result<u16> {
    let listener = TcpListener::bind((host, 0))
        .with_context(|| format!("failed to allocate handshake port on {host}"))?;
    let port = listener
        .local_addr()
        .context("failed to inspect allocated handshake listener address")?
        .port();
    Ok(port)
}

/// Spawn configuration for one managed headless Python vLLM engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedEngineConfig {
    /// Python executable used to launch `vllm.entrypoints.cli.main`.
    pub python: String,
    /// Model identifier passed to `vllm ... serve <model>`.
    pub model: String,
    /// Host portion of the headless-engine handshake endpoint.
    pub handshake_host: String,
    /// Port portion of the headless-engine handshake endpoint.
    pub handshake_port: u16,
    /// Number of data parallel replicas across the whole deployment.
    ///
    /// The per-node replica count is forwarded separately in `python_args` as
    /// `--data-parallel-size-local`.
    pub data_parallel_size: usize,
    /// Handshake endpoint of the colocated frontend when it serves only this
    /// node's engines (hybrid or external DP LB). The engines then also
    /// handshake there for their input/output addresses, after fetching the
    /// coordinator and DP rendezvous from the frontend owning rank 0.
    pub client_handshake_address: Option<String>,
    /// Extra CLI arguments forwarded verbatim to Python vLLM.
    pub python_args: Vec<String>,
}

impl ManagedEngineConfig {
    /// Render the handshake address that the Rust frontend should dial.
    pub fn handshake_address(&self) -> String {
        format!("tcp://{}:{}", self.handshake_host, self.handshake_port)
    }

    /// Env vars every managed engine needs when serving the Rust frontend:
    /// `VLLM_USE_RUST_FRONTEND=1` tells Python vLLM which frontend serves it.
    pub fn rust_frontend_envs() -> Vec<(String, String)> {
        vec![("VLLM_USE_RUST_FRONTEND".to_string(), "1".to_string())]
    }

    /// Build the concrete Python command line for the managed headless engine.
    pub fn to_command(&self) -> StdCommand {
        let mut command = StdCommand::new(&self.python);
        command
            .arg("-m")
            .arg("vllm.entrypoints.cli.main")
            .arg("serve")
            .arg(&self.model)
            .arg("--headless")
            .arg("--data-parallel-address")
            .arg(&self.handshake_host)
            .arg("--data-parallel-rpc-port")
            .arg(self.handshake_port.to_string())
            .arg("--data-parallel-size")
            .arg(self.data_parallel_size.to_string())
            // Managed serve overrides these defaults, the first when it
            // configures a cache.
            .arg("--mm-processor-cache-gb")
            .arg("0")
            .arg("--no-mm-device-do-normalize");
        if let Some(client_handshake_address) = &self.client_handshake_address {
            command.arg("--headless-client-handshake-address").arg(client_handshake_address);
        }
        command.args(&self.python_args);
        command.envs(Self::rust_frontend_envs());
        command
    }
}

/// A copy of `command` for logging, with the values of [`SENSITIVE_FLAGS`]
/// replaced by `***`.
fn redacted_for_log(command: &StdCommand) -> StdCommand {
    let is_sensitive = |flag: &str| SENSITIVE_FLAGS.contains(&flag.replace('_', "-").as_str());
    let mut redacted = StdCommand::new(command.get_program());
    let mut redact_next = false;
    for arg in command.get_args() {
        let arg = arg.to_string_lossy();
        let arg = match arg.split_once('=') {
            Some((flag, _)) if is_sensitive(flag) => format!("{flag}=***"),
            // A bare flag (`--hf-token` without a token) is followed by the next flag.
            _ if redact_next && !arg.starts_with('-') => "***".to_string(),
            _ => arg.into_owned(),
        };
        redact_next = is_sensitive(&arg);
        redacted.arg(arg);
    }
    for (key, value) in command.get_envs() {
        if let Some(value) = value {
            redacted.env(key, value);
        }
    }
    redacted
}

/// RAII-style handle for one managed Python headless engine subprocess.
#[derive(Clone)]
pub struct ManagedEngineHandle {
    child: Arc<Mutex<ManagedChild>>,
    shutdown_started: Arc<AtomicBool>,
}

struct ManagedChild {
    process: Child,
    group: Option<u32>,
}

impl ManagedChild {
    fn cleanup_group(&mut self) -> Result<()> {
        if let Some(group) = self.group {
            process_group::kill(group)?;
            self.group = None;
        }
        Ok(())
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        if let Err(error) = self.cleanup_group() {
            warn!(%error, "failed to clean up managed engine process group");
        }
    }
}

impl ManagedEngineHandle {
    /// Spawn one managed Python headless engine and return a handle for
    /// monitoring it.
    pub async fn spawn(config: ManagedEngineConfig) -> Result<Self> {
        let command = config.to_command();
        info!(
            handshake_address = %config.handshake_address(),
            command = ?redacted_for_log(&command),
            "starting managed Python headless engine"
        );

        Self::spawn_command(command).await
    }

    /// Spawn one managed engine child in its own process group.
    async fn spawn_command(command: StdCommand) -> Result<Self> {
        let mut command = Command::from(command);
        command.stdin(Stdio::null()).stdout(Stdio::inherit()).stderr(Stdio::inherit());

        process_group::configure(&mut command);

        let child = command.spawn().with_context(|| {
            let program = command.as_std().get_program().to_string_lossy();
            format!("failed to spawn managed engine with `{program}`")
        })?;
        let group = child.id().expect("spawned engine has a process group");

        Ok(Self {
            child: Arc::new(Mutex::new(ManagedChild {
                process: child,
                group: Some(group),
            })),
            shutdown_started: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Poll whether the managed engine has exited yet.
    async fn try_wait(&self) -> Result<Option<ExitStatus>> {
        let mut child = self.child.lock().await;
        let status = child.process.try_wait().context("polling managed engine status")?;
        if status.is_some() {
            // Kill remaining workers as soon as the leader is reaped, before PGID reuse.
            child.cleanup_group()?;
        }
        Ok(status)
    }

    /// Wait until the managed engine exits.
    pub async fn wait_for_exit(&self) -> Result<ExitStatus> {
        let mut interval = interval(CHILD_POLL_INTERVAL);
        loop {
            interval.tick().await;
            if let Some(status) = self.try_wait().await? {
                return Ok(status);
            }
        }
    }

    /// Shut down the managed engine and wait for it to stop.
    ///
    /// SIGTERM goes only to the Python leader so workers can finish in-flight
    /// requests. The rest of the group is killed at the deadline or leader exit.
    pub async fn shutdown(&self, remaining: Duration) -> Result<()> {
        if self.shutdown_started.swap(true, Ordering::SeqCst) {
            return Ok(());
        }

        let pid = {
            let child = self.child.lock().await;
            let Some(pid) = child.group else {
                return Ok(());
            };
            terminate(pid)?;
            pid
        };

        let shutdown_timeout = remaining.max(MIN_SHUTDOWN_TIMEOUT);

        info!(
            pid,
            ?shutdown_timeout,
            "shutting down managed engine with SIGTERM"
        );
        match tokio::time::timeout(shutdown_timeout, self.wait_for_exit()).await {
            Ok(status) => {
                status?;
            }
            Err(_) => {
                info!(
                    pid,
                    "managed engine did not exit within timeout, sending SIGKILL"
                );
                let mut child = self.child.lock().await;
                child.cleanup_group()?;
                child.process.wait().await.context("reaping managed engine after SIGKILL")?;
            }
        }
        Ok(())
    }
}

/// Send SIGTERM to one process.
fn terminate(pid: u32) -> Result<()> {
    signal(pid as i32, libc::SIGTERM)
}

/// Deliver one signal to a process or, for a negative `target`, to the process
/// group of that id.
fn signal(target: i32, signal: i32) -> Result<()> {
    let rc = unsafe { libc::kill(target, signal) };
    if rc == 0 {
        return Ok(());
    }

    let error = io::Error::last_os_error();
    if matches!(error.raw_os_error(), Some(code) if code == libc::ESRCH) {
        return Ok(());
    }
    Err(error).with_context(|| {
        format!("failed to send signal {signal} to managed engine (kill target {target})")
    })
}

/// Process group helper functions for managing the Python subprocess and its
/// potential children in a platform-aware way.
mod process_group {
    use super::*;

    /// Place the Python child into its own process group so `serve` can tear
    /// down the whole subtree rather than just the immediate shell process.
    pub fn configure(command: &mut Command) {
        unsafe {
            command.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    /// Send SIGKILL to the managed Python process group.
    pub fn kill(pid: u32) -> Result<()> {
        signal(-(pid as i32), libc::SIGKILL)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;
    use std::time::{Duration, Instant};

    use expect_test::expect;

    use super::{
        MIN_SHUTDOWN_TIMEOUT, ManagedEngineConfig, ManagedEngineHandle, allocate_handshake_port,
        process_group, redacted_for_log,
    };

    struct KillGroupOnDrop(i32);

    impl Drop for KillGroupOnDrop {
        fn drop(&mut self) {
            process_group::kill(self.0 as u32).unwrap();
        }
    }

    #[test]
    fn command_snapshot() {
        let config = ManagedEngineConfig {
            python: "python3".to_string(),
            model: "Qwen/Qwen3-0.6B".to_string(),
            handshake_host: "127.0.0.1".to_string(),
            handshake_port: 62100,
            data_parallel_size: 4,
            client_handshake_address: None,
            python_args: vec![
                "--data-parallel-size-local".to_string(),
                "2".to_string(),
                "--data-parallel-start-rank".to_string(),
                "2".to_string(),
                "--dtype".to_string(),
                "float16".to_string(),
                "--max-model-len".to_string(),
                "512".to_string(),
            ],
        };
        let command = config.to_command();
        let args = command.get_args().collect::<Vec<_>>();

        expect![[r#"
            [
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                "Qwen/Qwen3-0.6B",
                "--headless",
                "--data-parallel-address",
                "127.0.0.1",
                "--data-parallel-rpc-port",
                "62100",
                "--data-parallel-size",
                "4",
                "--mm-processor-cache-gb",
                "0",
                "--no-mm-device-do-normalize",
                "--data-parallel-size-local",
                "2",
                "--data-parallel-start-rank",
                "2",
                "--dtype",
                "float16",
                "--max-model-len",
                "512",
            ]
        "#]]
        .assert_debug_eq(&args);

        let envs = command.get_envs().collect::<Vec<_>>();
        expect![[r#"
            [
                (
                    "VLLM_USE_RUST_FRONTEND",
                    Some(
                        "1",
                    ),
                ),
            ]
        "#]]
        .assert_debug_eq(&envs);
    }

    #[test]
    fn startup_log_redacts_sensitive_engine_args() {
        let config = ManagedEngineConfig {
            python: "python3".to_string(),
            model: "Qwen/Qwen3-0.6B".to_string(),
            handshake_host: "127.0.0.1".to_string(),
            handshake_port: 62100,
            data_parallel_size: 1,
            client_handshake_address: None,
            python_args: [
                "--hf-token",
                "hf_secret",
                "--api_key=sk-secret",
                "--hf-token",
                "--dtype",
                "float16",
            ]
            .map(str::to_string)
            .to_vec(),
        };
        let command = config.to_command();
        assert!(format!("{command:?}").contains("hf_secret"));

        expect![[r#"VLLM_USE_RUST_FRONTEND="1" "python3" "-m" "vllm.entrypoints.cli.main" "serve" "Qwen/Qwen3-0.6B" "--headless" "--data-parallel-address" "127.0.0.1" "--data-parallel-rpc-port" "62100" "--data-parallel-size" "1" "--mm-processor-cache-gb" "0" "--no-mm-device-do-normalize" "--hf-token" "***" "--api_key=***" "--hf-token" "--dtype" "float16""#]].assert_eq(&format!("{:?}", redacted_for_log(&command)));
    }

    #[tokio::test]
    async fn spawn_failure_names_only_the_program() {
        let config = ManagedEngineConfig {
            python: "/nonexistent/python3".to_string(),
            model: "Qwen/Qwen3-0.6B".to_string(),
            handshake_host: "127.0.0.1".to_string(),
            handshake_port: 62100,
            data_parallel_size: 1,
            client_handshake_address: None,
            python_args: ["--hf-token", "hf_secret"].map(str::to_string).to_vec(),
        };
        let Err(error) = ManagedEngineHandle::spawn(config).await else {
            panic!("spawning a missing program should fail");
        };

        expect!["failed to spawn managed engine with `/nonexistent/python3`: No such file or directory (os error 2)"]
            .assert_eq(&format!("{error:#}"));
    }

    #[test]
    fn allocate_handshake_port_failure_names_the_host() {
        let error = allocate_handshake_port("invalid host").unwrap_err();

        expect!["failed to allocate handshake port on invalid host"].assert_eq(&error.to_string());
    }

    #[test]
    fn rust_frontend_envs_include_rust_frontend_flag() {
        expect![[r#"
            [
                (
                    "VLLM_USE_RUST_FRONTEND",
                    "1",
                ),
            ]
        "#]]
        .assert_debug_eq(&ManagedEngineConfig::rust_frontend_envs());
    }

    #[test]
    fn allocate_handshake_port_returns_non_zero_port() {
        let port = allocate_handshake_port("127.0.0.1").unwrap();
        assert_ne!(port, 0);
    }

    async fn wait_for_file(path: &Path) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !path.exists() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {}",
                path.display()
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Wait for a script to write a pid file with `echo`, and return the pid.
    ///
    /// The shell creates the file before `echo` writes to it, so the file can
    /// exist while still empty; the trailing newline marks the pid as complete.
    async fn wait_for_pid(path: &Path) -> i32 {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(content) = fs::read_to_string(path)
                && let Some(pid) = content.strip_suffix('\n')
            {
                return pid.parse().unwrap();
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for a pid in {}",
                path.display()
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    async fn spawn_script(dir: &Path, script: &str) -> ManagedEngineHandle {
        let path = dir.join("child.sh");
        fs::write(&path, script).unwrap();
        let mut command = std::process::Command::new("sh");
        command.arg(&path).arg(dir);
        ManagedEngineHandle::spawn_command(command).await.unwrap()
    }

    fn process_alive(pid: i32) -> bool {
        if unsafe { libc::kill(pid, 0) } != 0 {
            return false;
        }
        // A zombie has been killed but not reaped yet; treat it as gone.
        let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return std::process::Command::new("ps")
                .args(["-o", "stat=", "-p", &pid.to_string()])
                .output()
                .is_ok_and(|output| {
                    output.status.success()
                        && !String::from_utf8_lossy(&output.stdout).trim_start().starts_with('Z')
                });
        };
        !matches!(stat.rsplit(") ").next(), Some(rest) if rest.starts_with('Z'))
    }

    async fn assert_process_exits(pid: i32) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while process_alive(pid) {
            assert!(Instant::now() < deadline, "descendant {pid} still alive");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    #[tokio::test]
    async fn shutdown_signals_only_launcher_and_reaps_process_group() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("grandchild.sh"),
            "#!/bin/sh\ntrap 'touch \"$1/grandchild-term\"' TERM\necho $$ > \"$1/grandchild.pid\"\nsleep 600\n",
        )
        .unwrap();
        let handle = spawn_script(
            dir.path(),
            "#!/bin/sh\ntrap 'touch \"$1/child-term\"; exit 0' TERM\nsh \"$1/grandchild.sh\" \"$1\" &\ntouch \"$1/child-ready\"\nwait\n",
        )
        .await;

        wait_for_file(&dir.path().join("child-ready")).await;
        let grandchild_pid = wait_for_pid(&dir.path().join("grandchild.pid")).await;

        handle.shutdown(Duration::from_secs(30)).await.unwrap();

        assert!(dir.path().join("child-term").exists());
        assert!(!dir.path().join("grandchild-term").exists());

        // The post-exit group SIGKILL reaps the grandchild; allow a brief
        // window for the zombie to be reaped.
        assert_process_exits(grandchild_pid).await;
    }

    #[tokio::test]
    async fn reaping_exited_leader_still_kills_the_group() {
        let dir = tempfile::tempdir().unwrap();
        let handle = spawn_script(
            dir.path(),
            "#!/bin/sh\nsleep 600 &\necho $! > \"$1/worker.pid\"\nwhile [ ! -e \"$1/exit\" ]; do sleep 0.05; done\n",
        )
        .await;
        let worker = wait_for_pid(&dir.path().join("worker.pid")).await;
        assert!(process_alive(worker));
        let leader = handle.child.lock().await.process.id().unwrap() as i32;
        let _cleanup = KillGroupOnDrop(leader);
        fs::write(dir.path().join("exit"), "").unwrap();

        assert!(handle.wait_for_exit().await.unwrap().success());
        assert_process_exits(worker).await;
    }

    #[tokio::test]
    async fn dropping_handle_kills_the_process_group() {
        let dir = tempfile::tempdir().unwrap();
        let handle = spawn_script(
            dir.path(),
            "#!/bin/sh\nsleep 600 &\necho $! > \"$1/worker.pid\"\ntouch \"$1/leader.pid\"\nwait\n",
        )
        .await;
        let worker = wait_for_pid(&dir.path().join("worker.pid")).await;
        let leader = handle.child.lock().await.process.id().unwrap() as i32;
        let _cleanup = KillGroupOnDrop(leader);

        drop(handle);

        assert_process_exits(leader).await;
        assert_process_exits(worker).await;
    }

    #[tokio::test]
    async fn wait_for_exit_reports_external_reaping_error() {
        let dir = tempfile::tempdir().unwrap();
        let handle = spawn_script(dir.path(), "#!/bin/sh\nexit 0\n").await;
        let pid = handle.child.lock().await.process.id().unwrap() as i32;
        let mut status = 0;
        assert_eq!(unsafe { libc::waitpid(pid, &mut status, 0) }, pid);

        let error = handle.wait_for_exit().await.unwrap_err();
        assert!(error.to_string().contains("polling managed engine status"));
    }

    #[tokio::test]
    async fn shutdown_kills_group_when_launcher_ignores_sigterm() {
        let dir = tempfile::tempdir().unwrap();
        let handle = spawn_script(
            dir.path(),
            "#!/bin/sh\ntrap '' TERM\ntouch \"$1/child-ready\"\nsleep 600\n",
        )
        .await;
        wait_for_file(&dir.path().join("child-ready")).await;

        let started = Instant::now();
        handle.shutdown(Duration::from_secs(1)).await.unwrap();
        let elapsed = started.elapsed();

        assert!(elapsed >= MIN_SHUTDOWN_TIMEOUT);
        assert!(elapsed < Duration::from_secs(15));
        assert!(handle.try_wait().await.unwrap().is_some());
    }
}
