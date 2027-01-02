// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The serving commands of `vllm-rs`: `frontend`, `serve` and `render`.

mod cli;
mod dry_run;

use std::process::ExitStatus;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use thiserror_ext::AsReport as _;
use tracing::{info, warn};
use vllm_chat::ModelRegistry;
use vllm_managed_engine::ManagedEngineHandle;
use vllm_mm_cache::MmProcessorShmCache;
use vllm_remote_llm::GrpcLlm;
use vllm_server::{LlmSource, Server};

use self::cli::{
    ArgsJsonError, FrontendArgs, RenderArgs, ServeArgs, frontend_ipc_handshake_address,
};
pub use self::cli::{FrontendCommand, ListenerArgs, ServerArgs, StructuredOutputsConfig};
use crate::process::{execute, raise_nofile_limit, shutdown_signal};

/// Reason that caused a managed `serve` session to stop.
#[derive(Debug)]
enum ShutdownReason {
    Signal,
    Server(anyhow::Error),
    EngineExited(ExitStatus),
}

/// The model families `vllm-rs` serves.
pub(crate) fn model_registry() -> ModelRegistry {
    let mut registry = ModelRegistry::new();
    // TODO: assemble the families here once they move out of `vllm-chat`.
    registry.register(vllm_chat::register_builtin_models);
    registry
}

impl FrontendCommand {
    /// Run this process's command: set up its logging and open-file limit, then
    /// run it on a new runtime.
    pub fn run(self, process_label: &str) -> Result<()> {
        vllm_tracing::init_tracing(
            process_label,
            self.log_level(),
            self.log_formatter(),
            self.log_stream(),
        );
        raise_nofile_limit();
        match self {
            Self::Frontend(args) => execute(run_frontend(args)),
            Self::Serve(args) => execute(run_serve(args)),
            Self::Render(args) => execute(run_render(args)),
        }
    }
}

/// Run the frontend as a Python-supervised worker, or only its startup checks
/// under `--dry-run`.
async fn run_frontend(args: FrontendArgs) -> Result<()> {
    if args.dry_run {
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
        return dry_run::report(outcome);
    }
    args.into_config()?.into_server(model_registry()).serve(shutdown_signal()).await
}

/// Launch the managed Python engine, unless generation runs elsewhere, and
/// serve the frontend over it.
async fn run_serve(args: ServeArgs) -> Result<()> {
    args.runtime
        .server
        .observability_config()
        .validate()
        .context("invalid observability configuration")?;
    args.check_mm_shm_cache_support().map_err(anyhow::Error::msg)?;
    let registry = model_registry();
    let server_config = args.to_server_config();
    if let Some(url) = &args.remote_generation_url {
        // Generation runs on a remote gRPC endpoint: no Python engine to
        // launch and no engine-core handshake, so serve over a `GrpcLlm`.
        let llm = GrpcLlm::from_url(url.clone(), args.remote_max_model_len()?)
            .context("invalid `--remote-generation-url`")?;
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

    let shutdown_timeout = args.runtime.server.shutdown_timeout();
    // The frontend owning rank 0 hosts the deployment's handshake. In hybrid or
    // external DP LB, another node's frontend serves only its engines' second
    // handshake, on a local IPC endpoint.
    let client_handshake_address = (!args.headless && topology.frontend_engine_start_index() != 0)
        .then(frontend_ipc_handshake_address);
    let mm_cache_config = args.runtime.mm_processor_cache.config(&topology);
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
        ShutdownReason::Server(error) => Err(error.context("OpenAI server shut down unexpectedly")),
        ShutdownReason::EngineExited(status) => Err(anyhow!(
            "managed Python headless engine exited unexpectedly with status {status}"
        )),
    }
}

/// Serve engine-free request rendering.
async fn run_render(args: RenderArgs) -> Result<()> {
    vllm_server::serve_render(args.into_config(), model_registry(), shutdown_signal()).await
}
