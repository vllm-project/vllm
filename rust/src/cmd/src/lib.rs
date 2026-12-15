// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Process runner for the vLLM Rust frontend and CLI.

mod cli;
mod dry_run;

use std::env;
use std::ffi::OsStr;
use std::process::{ExitCode, ExitStatus};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use thiserror_ext::AsReport as _;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};
use vllm_chat::ModelRegistry;
use vllm_managed_engine::ManagedEngineHandle;
use vllm_mm_cache::MmProcessorShmCache;
use vllm_remote_llm::GrpcLlm;
use vllm_server::{LlmSource, Server};
use vllm_tracing::LogLevel;

use crate::cli::{ArgsJsonError, BenchCommand, Cli, Command, frontend_ipc_handshake_address};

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

/// Reason that caused a managed `serve` session to stop.
#[derive(Debug)]
enum ShutdownReason {
    Signal,
    Server(anyhow::Error),
    EngineExited(ExitStatus),
}

/// Cancellation token tripped by Ctrl-C or SIGTERM.
fn shutdown_signal() -> CancellationToken {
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

/// Open-file soft limit the API server raises to, as Python's `set_ulimit`.
///
/// Not the hard limit: the managed engine and its workers inherit it, and
/// Python runs them at this value unless the inherited soft limit is higher.
const TARGET_NOFILE_SOFT_LIMIT: u64 = 65535;

/// Raise the open-file soft limit (`RLIMIT_NOFILE`) to
/// [`TARGET_NOFILE_SOFT_LIMIT`], within the hard limit, so high-concurrency
/// serving does not hit `EMFILE` under a 1024 default. A higher soft limit is
/// kept.
fn raise_nofile_limit() {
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

/// Run the `vllm-rs` command-line entrypoint.
pub fn run() -> ExitCode {
    run_with_frontend_extension(|_log_level| |server, _shutdown| Ok(server))
}

/// Run `vllm-rs`, configuring the Python-supervised frontend before it starts.
///
/// The initializer receives the resolved log level before the default tracing
/// subscriber is installed. It returns a callback that configures the server
/// with its resolved settings and shutdown token, for example by installing a
/// [`Server::router_extension`]. Neither callback runs for `frontend --dry-run`
/// or other subcommands.
pub fn run_with_frontend_extension<F>(initialize: impl FnOnce(LogLevel) -> F) -> ExitCode
where
    F: FnOnce(Server, CancellationToken) -> Result<Server>,
{
    let process_label =
        match env::args_os().nth(1).as_deref().and_then(OsStr::to_str).unwrap_or_default() {
            "bench" => "Bench",
            "serve" | "frontend" => "RustFrontend",
            _ => "Rust",
        };
    // Parsing warns about no-op arguments before `--log-level` is known.
    let cli = {
        let _guard = vllm_tracing::set_default_tracing(process_label, LogLevel::from_env());
        Cli::parse()
    };
    run_cli(process_label, cli, initialize)
}

fn run_cli<F>(process_label: &str, cli: Cli, initialize: impl FnOnce(LogLevel) -> F) -> ExitCode
where
    F: FnOnce(Server, CancellationToken) -> Result<Server>,
{
    let configure = matches!(&cli.command, Command::Frontend(args) if !args.dry_run)
        .then(|| initialize(cli.log_level()));
    vllm_tracing::init_tracing(process_label, cli.log_level(), cli.log_formatter());
    if matches!(
        cli.command,
        Command::Frontend(_) | Command::Serve(_) | Command::Render(_)
    ) {
        raise_nofile_limit();
    }

    let mut runtime = tokio::runtime::Builder::new_multi_thread();
    runtime.enable_all();
    if let Some(worker_threads) = tokio_worker_threads() {
        runtime.worker_threads(worker_threads);
    }

    let result = runtime
        .build()
        .context("failed to build Tokio runtime")
        .and_then(|runtime| runtime.block_on(async_main(cli, configure)));

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            error!("process failed with error: {:#?}", error.as_report());
            ExitCode::FAILURE
        }
    }
}

/// The model families `vllm-rs` serves.
fn model_registry() -> ModelRegistry {
    let mut registry = ModelRegistry::new();
    // TODO: assemble the families here once they move out of `vllm-chat`.
    registry.register(vllm_chat::register_builtin_models);
    registry
}

async fn async_main(
    cli: Cli,
    configure: Option<impl FnOnce(Server, CancellationToken) -> Result<Server>>,
) -> Result<()> {
    match cli.command {
        Command::Frontend(args) if args.dry_run => {
            let outcome = match args.into_config() {
                Ok(config) => config
                    .into_server(model_registry())
                    .dry_run()
                    .await
                    .map_err(|error| error.as_report().to_string()),
                Err(ArgsJsonError::Rejected(reason)) => Err(reason),
                // The launcher and this frontend disagree on the contract, so
                // the check itself broke.
                Err(error @ ArgsJsonError::Malformed(_)) => return Err(error.into()),
            };
            dry_run::report(outcome)
        }
        Command::Frontend(args) => {
            let mut server = args.into_config()?.into_server(model_registry());
            let shutdown = shutdown_signal();
            let _cancel_on_exit = shutdown.clone().drop_guard();
            if let Some(configure) = configure {
                server = configure(server, shutdown.clone())?;
            }
            server.serve(shutdown).await
        }
        Command::Bench(BenchCommand::Serve(bench_args)) => {
            vllm_bench::prepare_process();
            vllm_bench::run(bench_args).await
        }
        Command::Serve(args) => {
            args.check_mm_shm_cache_support().map_err(anyhow::Error::msg)?;
            let registry = model_registry();
            let server_config = args.to_server_config();
            if let Some(url) = &args.remote_generation_url {
                // Generation runs on a remote gRPC endpoint: no Python engine to
                // launch and no engine-core handshake, so serve over a `GrpcLlm`.
                let llm = GrpcLlm::from_url(url.clone(), args.remote_max_model_len()?)?;
                return Server::new(server_config, LlmSource::Provided(Box::new(llm)), registry)
                    .serve(shutdown_signal())
                    .await;
            }

            let topology = args.data_parallel_lb.resolve(&args.managed_engine, args.headless)?;
            let handshake_port = args.managed_engine.resolve_handshake_port()?;

            if args.managed_engine.data_parallel_size_local == Some(0) {
                if args.headless {
                    bail!("cannot combine `--headless` with `--data-parallel-size-local 0`");
                }

                let handshake_address = args.managed_engine.handshake_address(handshake_port);
                info!(
                    %handshake_address,
                    engine_count = args.managed_engine.data_parallel_size,
                    "running Rust frontend without a managed local Python engine"
                );
                let engine_core_config = args.to_engine_core_config(handshake_address, &topology);
                return Server::new(
                    server_config,
                    LlmSource::EngineCore(engine_core_config),
                    registry,
                )
                .serve(shutdown_signal())
                .await;
            }

            let shutdown_timeout = args.runtime.shutdown_timeout();
            // The frontend owning rank 0 hosts the deployment's handshake. In hybrid or
            // external DP LB, another node's frontend serves only its engines' second
            // handshake, on a local IPC endpoint.
            let client_handshake_address = (!args.headless
                && topology.frontend_engine_start_index() != 0)
                .then(frontend_ipc_handshake_address);
            let mm_cache_config = args.runtime.mm_shm_cache_config(&topology);
            let engine_config = args.to_managed_engine_config(
                handshake_port,
                &topology,
                client_handshake_address.clone(),
                mm_cache_config.as_ref(),
                &registry,
            );
            // The workers open the segment during startup.
            let mm_cache = mm_cache_config
                .map(MmProcessorShmCache::create)
                .transpose()
                .context("failed to create the shm multi-modal processor cache")?
                .map(Arc::new);
            let handshake_address =
                client_handshake_address.unwrap_or_else(|| engine_config.handshake_address());

            let shutdown = shutdown_signal();
            let engine = ManagedEngineHandle::spawn(engine_config)
                .await
                .context("failed to start managed Python headless engine")?;

            let mut serve_task = if args.headless {
                info!("running managed Python headless engine without Rust frontend");
                let shutdown = shutdown.clone();
                tokio::spawn(async move {
                    shutdown.cancelled().await;
                    Ok(())
                })
            } else {
                let engine_core_config = args.to_engine_core_config(handshake_address, &topology);
                let shutdown = shutdown.clone();
                tokio::spawn(async move {
                    let result = Server::new(
                        server_config,
                        LlmSource::EngineCore(engine_core_config),
                        registry,
                    )
                    .with_mm_processor_cache(mm_cache)
                    .serve(shutdown)
                    .await;
                    if result.is_ok() {
                        info!("OpenAI server shut down gracefully");
                    }
                    result
                })
            };

            let shutdown_reason = tokio::select! {
                biased;

                // Received shutdown signal via Ctrl-C or SIGTERM.
                _ = shutdown.cancelled() => ShutdownReason::Signal,

                // Engine process exited unexpectedly.
                status = engine.wait_for_exit() => {
                    let status = status?;
                    warn!(%status, "managed Python headless engine exited, shutting down...");
                    ShutdownReason::EngineExited(status)
                }

                // Serve task exited unexpectedly.
                serve_result = &mut serve_task => {
                    let serve_result = serve_result.context("serve task join failed")?;
                    match serve_result {
                        Ok(()) => ShutdownReason::Server(anyhow!("OpenAI server shut down unexpectedly without error")),
                        Err(error) => ShutdownReason::Server(error),
                    }
                }
            };
            // Regardless of the shutdown reason, broadcast shutdown signal here to ensure
            // that all serving tasks are notified.
            shutdown.cancel();
            let shutdown_deadline = Instant::now() + shutdown_timeout;

            // Wait for the API server to drain in-flight requests while the engine
            // keeps serving them, then stop the engine with the remaining budget, as
            // `vllm serve` does. Data parallel engines that drain on their own exit
            // one by one, and the first exit would fail the requests still running
            // on the others.
            let serve_result = if matches!(shutdown_reason, ShutdownReason::Server(_)) {
                Ok(())
            } else {
                serve_task.await.context("serve task join failed").and_then(|result| result)
            };
            let remaining = shutdown_deadline.saturating_duration_since(Instant::now());
            engine.shutdown(remaining).await?;
            info!("managed engine shut down gracefully");
            serve_result?;

            match shutdown_reason {
                ShutdownReason::Signal => Ok(()),
                ShutdownReason::Server(error) => {
                    Err(error.context("OpenAI server shut down unexpectedly"))
                }
                ShutdownReason::EngineExited(status) => Err(anyhow!(
                    "managed Python headless engine exited unexpectedly with status {status}"
                )),
            }
        }
        Command::Render(args) => {
            vllm_server::serve_render(args.into_config(), model_registry(), shutdown_signal()).await
        }
    }
}

#[cfg(test)]
mod tests {
    mod frontend_extension;

    use std::time::Duration;

    use super::*;

    const SIGNAL_CHILD_ENV: &str = "VLLM_TEST_SHUTDOWN_SIGNAL_CHILD";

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
                    "tests::shutdown_signal_installs_handlers_before_returning",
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
