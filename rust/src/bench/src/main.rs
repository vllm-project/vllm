// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::Context;
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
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
    MmProcessor(vllm_bench::MmProcessorArgs),
}

fn parse_cli(args: &[std::ffi::OsString]) -> Result<Cli, clap::Error> {
    let is_mm_processor = args
        .get(1)
        .and_then(|arg| arg.to_str())
        .is_some_and(|arg| arg == "mm-processor");
    let mut cmd = Cli::command();
    if !is_mm_processor {
        cmd = cmd.infer_long_args(true);
    }
    let matches = cmd.try_get_matches_from_mut(args).map_err(|err| {
        if is_mm_processor {
            err
        } else {
            vllm_bench::enrich_ambiguous_long_arg_error(&cmd, err)
        }
    })?;
    Cli::from_arg_matches(&matches)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    let cli = parse_cli(&args).unwrap_or_else(|err| err.exit());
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

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::*;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        let args: Vec<OsString> = args.iter().map(OsString::from).collect();
        parse_cli(&args)
    }

    fn parse_err(args: &[&str]) -> clap::Error {
        parse(args).err().expect("expected CLI parse error")
    }

    #[test]
    fn bench_serve_expands_unambiguous_long_flag_prefixes() {
        let cli = parse(&["vllm-bench", "--num-promp", "5"]).unwrap();
        assert!(cli.command.is_none());
        assert_eq!(cli.args.num_prompts, 5);
    }

    #[test]
    fn bench_serve_reports_ambiguous_long_flag_prefixes() {
        let err = parse_err(&["vllm-bench", "--random-"]);
        assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument);
        let msg = err.to_string();
        assert!(
            msg.contains("ambiguous option: --random- could match"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn mm_processor_does_not_infer_long_args() {
        let err = parse_err(&[
            "vllm-bench",
            "mm-processor",
            "--model",
            "foo",
            "--num-promp",
            "5",
        ]);
        assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument);
        let msg = err.to_string();
        assert!(
            !msg.contains("ambiguous option"),
            "unexpected ambiguity error for mm-processor: {msg}"
        );
    }

    #[test]
    fn mm_processor_does_not_enrich_ambiguous_long_arg_error() {
        let err = parse_err(&["vllm-bench", "mm-processor", "--model", "foo", "--random-"]);
        assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument);
        let msg = err.to_string();
        assert!(
            !msg.contains("ambiguous option"),
            "unexpected ambiguity error for mm-processor: {msg}"
        );
    }
}
