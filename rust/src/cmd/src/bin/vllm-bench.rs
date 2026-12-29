// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `vllm-bench`: the command line that predates `vllm-rs bench`. Without a
//! subcommand it is `vllm-rs bench serve`.

use clap::Parser;
use vllm_cmd::BenchCommand;

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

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
    #[cfg(feature = "frontend")]
    #[command(subcommand)]
    command: Option<Command>,
}

#[cfg(feature = "frontend")]
#[derive(clap::Subcommand)]
enum Command {
    /// Offline multimodal preprocessing latency benchmark.
    MmProcessor(vllm_bench::MmProcessorArgs),
}

// Returns the error rather than logging it, so that `RUST_LOG` cannot hide it.
fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    #[cfg(feature = "frontend")]
    if let Some(Command::MmProcessor(args)) = cli.command {
        return BenchCommand::MmProcessor(args).run();
    }
    BenchCommand::Serve(cli.args).run()
}
