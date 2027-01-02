// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Process setup: open-file limit, Tokio runtime, and shutdown signals.

use std::{env, io};

use anyhow::{Context as _, Result};
use tokio::runtime::Runtime;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

const TOKIO_WORKER_THREADS_ENV: &str = "TOKIO_WORKER_THREADS";
const DEFAULT_MAX_TOKIO_WORKER_THREADS: usize = 32;

/// Cap the default number of Tokio worker threads if the user did not
/// explicitly set `TOKIO_WORKER_THREADS` to avoid spawning too many threads on
/// machines with a large number of CPUs, which may lead to excessive context
/// switching and degraded performance.
fn tokio_worker_threads() -> Option<usize> {
    if env::var_os(TOKIO_WORKER_THREADS_ENV).is_some() {
        return None;
    }

    std::thread::available_parallelism()
        .map(|parallelism| {
            let available = parallelism.get();
            let worker_threads = available.min(DEFAULT_MAX_TOKIO_WORKER_THREADS);
            if worker_threads < available {
                info!(
                    available_parallelism = available,
                    capped_worker_threads = worker_threads,
                    "capping tokio worker threads, set {TOKIO_WORKER_THREADS_ENV} to override"
                );
            }
            worker_threads
        })
        .ok()
}

/// Build the multi-threaded Tokio runtime that serves the frontend, with at
/// most 32 worker threads unless `TOKIO_WORKER_THREADS` is set.
pub fn build_runtime() -> io::Result<Runtime> {
    let mut runtime = tokio::runtime::Builder::new_multi_thread();
    runtime.enable_all();
    if let Some(worker_threads) = tokio_worker_threads() {
        runtime.worker_threads(worker_threads);
    }
    runtime.build()
}

/// Run `main` to completion on a new runtime.
pub(crate) fn execute(main: impl Future<Output = Result<()>>) -> Result<()> {
    build_runtime().context("failed to build Tokio runtime")?.block_on(main)
}

/// Cancellation token tripped by Ctrl-C or SIGTERM.
pub fn shutdown_signal() -> CancellationToken {
    use tokio::signal::unix::{SignalKind, signal};

    let token = CancellationToken::new();
    let shutdown = token.clone();
    let mut sigint = signal(SignalKind::interrupt()).expect("failed to install SIGINT handler");
    let mut sigterm = signal(SignalKind::terminate()).expect("failed to install SIGTERM handler");

    tokio::spawn(async move {
        tokio::select! {
            _ = sigint.recv() => info!("received shutdown signal (Ctrl-C), shutting down..."),
            _ = sigterm.recv() => info!("received shutdown signal (SIGTERM), shutting down..."),
        }

        shutdown.cancel();
    });

    token
}

/// Cancellation token tripped by SIGUSR1, which the launcher sends before it
/// drains the engines and stops this frontend.
pub(crate) fn drain_signal() -> CancellationToken {
    use tokio::signal::unix::{SignalKind, signal};

    let token = CancellationToken::new();
    let drain = token.clone();
    let mut sigusr1 =
        signal(SignalKind::user_defined1()).expect("failed to install SIGUSR1 handler");

    tokio::spawn(async move {
        sigusr1.recv().await;
        info!("received drain signal (SIGUSR1), keeping the frontend up while the engines exit...");
        drain.cancel();
    });

    token
}

/// Open-file soft limit the API server raises to, as Python's `set_ulimit`.
///
/// Not the hard limit: the managed engine and its workers inherit it, and
/// Python runs them at this value unless the inherited soft limit is higher.
const TARGET_NOFILE_SOFT_LIMIT: u64 = 65535;

/// Raise the open-file soft limit (`RLIMIT_NOFILE`) to
/// 65535, as Python's `set_ulimit`, within the hard limit, so high-concurrency
/// serving does not hit `EMFILE` under a 1024 default. A higher soft limit is
/// kept.
pub fn raise_nofile_limit() {
    let prev_soft = match rlimit::Resource::NOFILE.get() {
        Ok((soft, _hard)) => soft,
        Err(error) => {
            warn!(%error, "failed to read open-file limit");
            return;
        }
    };
    match rlimit::increase_nofile_limit(TARGET_NOFILE_SOFT_LIMIT) {
        Ok(new) if new > prev_soft => {
            info!(
                previous = prev_soft,
                soft_limit = new,
                "raised open-file soft limit"
            );
        }
        Ok(_) => {}
        Err(error) => {
            warn!(%error, soft_limit = prev_soft, "failed to raise open-file soft limit");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    const SIGNAL_CHILD_ENV: &str = "VLLM_TEST_SHUTDOWN_SIGNAL_CHILD";
    const DRAIN_CHILD_ENV: &str = "VLLM_TEST_DRAIN_SIGNAL_CHILD";

    #[test]
    fn drain_signal_installs_handler_before_returning() {
        if env::var_os(DRAIN_CHILD_ENV).is_some() {
            let runtime =
                tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            let token = runtime.block_on(async { drain_signal() });
            assert_eq!(unsafe { libc::kill(libc::getpid(), libc::SIGUSR1) }, 0);
            runtime.block_on(async {
                tokio::time::timeout(Duration::from_secs(5), token.cancelled())
                    .await
                    .expect("drain signal did not cancel the token");
            });
            return;
        }

        let status = std::process::Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "process::tests::drain_signal_installs_handler_before_returning",
                "--nocapture",
            ])
            .env(DRAIN_CHILD_ENV, "1")
            .status()
            .unwrap();
        assert!(status.success(), "SIGUSR1 was not handled: {status}");
    }

    #[test]
    fn shutdown_signal_installs_handlers_before_returning() {
        if let Some(signum) = env::var_os(SIGNAL_CHILD_ENV) {
            let signum = signum.to_str().unwrap().parse::<i32>().unwrap();
            let runtime =
                tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            let token = runtime.block_on(async { shutdown_signal() });
            assert_eq!(unsafe { libc::kill(libc::getpid(), signum) }, 0);
            runtime.block_on(async {
                tokio::time::timeout(Duration::from_secs(5), token.cancelled())
                    .await
                    .expect("shutdown signal did not cancel the token");
            });
            return;
        }

        for signum in [libc::SIGINT, libc::SIGTERM] {
            let status = std::process::Command::new(env::current_exe().unwrap())
                .args([
                    "--exact",
                    "process::tests::shutdown_signal_installs_handlers_before_returning",
                    "--nocapture",
                ])
                .env(SIGNAL_CHILD_ENV, signum.to_string())
                .status()
                .unwrap();
            assert!(
                status.success(),
                "signal {signum} was not handled: {status}"
            );
        }
    }
}
