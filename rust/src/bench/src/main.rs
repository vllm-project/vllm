// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::Context;
use clap::{CommandFactory, Parser, Subcommand};
use vllm_tracing::{LogFormatter, LogLevel, LogStream};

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
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Offline multimodal preprocessing latency benchmark.
    #[command(infer_long_args = false)]
    MmProcessor(vllm_bench::MmProcessorArgs),
}

fn main() -> anyhow::Result<()> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    let cli = Cli::try_parse_from(&args).unwrap_or_else(|err| {
        let is_mm_processor = args
            .get(1)
            .and_then(|arg| arg.to_str())
            .is_some_and(|arg| arg == "mm-processor");
        let err = if is_mm_processor {
            err
        } else {
            vllm_bench::enrich_ambiguous_long_arg_error(&Cli::command(), err)
        };
        err.exit()
    });
    vllm_bench::prepare_process();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("Failed to build tokio runtime")?;

    match cli.command {
        Some(Command::MmProcessor(args)) => {
            let (timing_layer, timing_stats) = vllm_chat::mm_timing_layer();
            vllm_tracing::init_tracing_with("Bench", LogLevel::from_env(), timing_layer);
            runtime.block_on(vllm_bench::run_mm_processor(args, timing_stats))
        }
        None => {
            vllm_tracing::init_tracing(
                "Bench",
                LogLevel::from_env(),
                LogFormatter::Text,
                LogStream::from_env(),
            );
            runtime.block_on(vllm_bench::run(cli.args))
        }
    }
}
