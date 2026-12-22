// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::Context;
use clap::Parser;
use vllm_tracing::{LogFormatter, LogLevel};

#[derive(Parser)]
#[command(
    name = "vllm-bench",
    about = "Benchmark online serving throughput and offline multimodal preprocessing",
    version = vllm_build_info::version()
)]
struct Cli {
    #[command(flatten)]
    args: vllm_bench::BenchServeArgs,

    /// Optional subcommand; absent by default for the online serving benchmark.
    #[cfg(feature = "mm-processor")]
    #[command(subcommand)]
    command: Option<Command>,
}

#[cfg(feature = "mm-processor")]
#[derive(clap::Subcommand)]
enum Command {
    /// Offline multimodal preprocessing latency benchmark.
    MmProcessor(vllm_bench::MmProcessorArgs),
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    vllm_bench::prepare_process();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("Failed to build tokio runtime")?;

    #[cfg(feature = "mm-processor")]
    if let Some(Command::MmProcessor(args)) = cli.command {
        let (timing_layer, timing_stats) = vllm_chat::mm_timing_layer();
        vllm_tracing::init_tracing_with("Bench", LogLevel::from_env(), timing_layer);
        return runtime.block_on(vllm_bench::run_mm_processor(args, timing_stats));
    }

    vllm_tracing::init_tracing("Bench", LogLevel::from_env(), LogFormatter::Text);
    runtime.block_on(vllm_bench::run(cli.args))
}
