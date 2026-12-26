// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use anyhow::{Context, Result, bail};
use clap::Parser;
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use tracing::{error, info};
use vllm_engine_core_client::EngineId;
use vllm_engine_core_client::mock_engine::{
    MockEngineConfig, MockEngineSockets, connect_to_frontend,
};

pub mod engine;
pub mod io;

/// Standalone engine-core protocol emulator for frontend stress testing.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "vllm-mock-engine",
    about = "Run a mock vLLM headless engine for Rust frontend stress testing."
)]
pub struct Opt {
    /// Frontend-owned ZMQ handshake address.
    #[arg(long, default_value = "tcp://127.0.0.1:29550")]
    pub handshake_address: String,

    /// Number of mock engine identities to register with the frontend.
    #[arg(long, default_value_t = 1)]
    pub engine_count: usize,

    /// Number of accepted output tokens included in each EngineCoreOutput.
    #[arg(long, default_value_t = 1)]
    pub output_token_chunk_size: usize,

    /// Random token IDs are sampled uniformly from 0..vocab_size.
    #[arg(long, default_value_t = 32_000)]
    pub vocab_size: u32,

    /// Base seed for deterministic random token generation.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,

    /// Log a summary line for each request.
    #[arg(long)]
    pub log_requests: bool,

    /// K31 DPLB smoke: report a KV pool of this many blocks (handshake
    /// `num_gpu_blocks` = N + 1 for the null block) and per-step scheduler
    /// stats whose `kv_cache_usage` is 1 - free / N, with each active request
    /// holding ceil((prompt + generated) / block size) + land blocks. 0 = off
    /// (no scheduler stats, as before).
    #[arg(long, default_value_t = 0)]
    pub k31_kv_blocks: u64,

    /// K31 DPLB smoke: block size in tokens for `--k31-kv-blocks`.
    #[arg(long, default_value_t = 11264)]
    pub k31_kv_block_size: u64,

    /// K31 DPLB smoke: fixed blocks per active request for `--k31-kv-blocks`.
    #[arg(long, default_value_t = 8)]
    pub k31_kv_land: u64,

    /// K31 DPLB smoke: pace engine steps at this many milliseconds (0 = as
    /// fast as the loop runs, as before).
    #[arg(long, default_value_t = 0)]
    pub k31_step_ms: u64,

    /// K31 D-GATE smoke: a request's KV blocks are allocated this long after
    /// it arrives (before that it holds no blocks and emits no output; its
    /// first output comes the step after the allocation), as a PD decode
    /// engine waiting on a remote KV push.
    #[arg(long, default_value_t = 0)]
    pub k31_alloc_delay_ms: u64,

    /// K31 D-GATE smoke: every n-th request (by its seed) is allocated after
    /// `--k31-alloc-slow-ms` instead (0 = never): the late-allocation tail that
    /// a time-hold ledger leaks on.
    #[arg(long, default_value_t = 0)]
    pub k31_alloc_slow_every: u64,

    #[arg(long, default_value_t = 0)]
    pub k31_alloc_slow_ms: u64,

    /// K31 D-GATE smoke: list newly allocated request ids in each step's
    /// scheduler stats (`k31_alloc_ids`), as the engine's VLLM_K31_DGATE_ACK=1.
    #[arg(long, default_value_t = false)]
    pub k31_alloc_ack: bool,
}

/// Run one mock engine until shutdown or transport failure.
async fn run_engine(engine_index: usize, opt: Opt, shutdown: CancellationToken) -> Result<()> {
    let engine_index =
        u16::try_from(engine_index).context("mock engine index exceeds two-byte identity limit")?;
    let engine_id = EngineId::from_engine_index(engine_index);
    let mut config = MockEngineConfig::default();
    if opt.k31_kv_blocks > 0 {
        config.ready_response.num_gpu_blocks = opt.k31_kv_blocks + 1;
        config.ready_response.block_size = opt.k31_kv_block_size;
    }
    let MockEngineSockets { data_sockets, .. } =
        connect_to_frontend(&opt.handshake_address, engine_id, config)
            .await
            .with_context(|| format!("mock engine {engine_index} failed to connect to frontend"))?;

    info!(engine_index, "mock engine connected to frontend");

    let (input_tx, input_rx) = mpsc::unbounded_channel();
    let (output_tx, output_rx) = mpsc::channel(64);

    // IO loop: dealer -> input_tx, output_rx -> push
    let mut io_loop = tokio::spawn(io::run_io_loop(
        data_sockets,
        input_tx,
        output_rx,
        shutdown.clone(),
    ));
    // Engine loop: input_rx -> engine logic -> output_tx
    let mut engine_loop = tokio::spawn(engine::run_engine_loop(
        u32::from(engine_index),
        opt,
        input_rx,
        output_tx,
        shutdown.clone(),
    ));

    tokio::select! {
        biased;
        _ = shutdown.cancelled() => {
            io_loop.abort();
            engine_loop.abort();
            io_loop.await.ok();
            engine_loop.await.ok();
        }

        result = &mut io_loop => {
            error!(engine_index, "mock engine IO loop exited unexpectedly");
            engine_loop.abort();
            engine_loop.await.ok();
            result??;
        }
        result = &mut engine_loop => {
            error!(engine_index, "mock engine loop exited unexpectedly");
            io_loop.abort();
            io_loop.await.ok();
            result??;
        }
    }

    info!(engine_index, "mock engine shut down");
    Ok(())
}

/// Run all requested mock engines until cancellation or one engine task fails.
pub async fn run(opt: Opt, shutdown: CancellationToken) -> Result<()> {
    info!(?opt, "starting mock engine");

    let mut engines = JoinSet::new();
    for engine_index in 0..opt.engine_count {
        engines.spawn(run_engine(engine_index, opt.clone(), shutdown.clone()));
    }

    tokio::select! {
        biased;
        _ = shutdown.cancelled() => {
            engines.abort_all();
            while engines.join_next().await.is_some() {}
            Ok(())
        }

        joined = engines.join_next() => {
            match joined {
                Some(Ok(Ok(()))) => bail!("mock engine exited unexpectedly"),
                Some(Ok(Err(error))) => Err(error),
                Some(Err(error)) => Err(error).context("mock engine task join failed"),
                None => Ok(()),
            }
        }
    }
}

#[cfg(test)]
mod tests;
