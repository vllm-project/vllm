// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The benchmark commands, behind both `vllm-rs bench` and `vllm-bench`.

use std::ffi::OsString;

use anyhow::Result;
use clap::Subcommand;
use thiserror_ext::AsReport as _;
use vllm_tracing::{LogFormatter, LogLevel};

use crate::command::{Cli, Command};
use crate::process::execute;
use crate::verdict;

const PROCESS_LABEL: &str = "Bench";

/// Supported benchmark commands.
#[derive(Debug, Subcommand)]
#[allow(
    clippy::large_enum_variant,
    reason = "parsed once per process, so boxing the arguments would only burden callers"
)]
pub enum BenchCommand {
    /// Benchmark online serving throughput.
    Serve(vllm_bench::BenchServeArgs),
    /// Print whether `serve` supports the given arguments, as JSON, without
    /// running them.
    #[command(disable_help_flag = true)]
    CheckServe {
        /// The arguments of `serve`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<OsString>,
    },
    /// Offline multimodal preprocessing latency benchmark.
    #[cfg(feature = "frontend")]
    MmProcessor(vllm_bench::MmProcessorArgs),
}

impl BenchCommand {
    /// Run the benchmark as this process's command: set up its logging and
    /// open-file limit, then run it on a new runtime. The caller reports the
    /// error.
    pub fn run(self) -> Result<()> {
        match self {
            Self::Serve(args) => {
                vllm_tracing::init_tracing(PROCESS_LABEL, LogLevel::from_env(), LogFormatter::Text);
                vllm_bench::prepare_process();
                execute(vllm_bench::run(args))
            }
            Self::CheckServe { args } => verdict::report(check_serve(args)),
            #[cfg(feature = "frontend")]
            Self::MmProcessor(args) => {
                // Collects the per-stage timings from the pipeline's spans.
                let (timing_layer, timing_stats) = vllm_chat::mm_timing_layer();
                vllm_tracing::init_tracing_with(PROCESS_LABEL, LogLevel::from_env(), timing_layer);
                vllm_bench::prepare_process();
                execute(vllm_bench::run_mm_processor(args, timing_stats))
            }
        }
    }
}

/// Check the arguments of `serve`, and return why they are rejected.
///
/// They go through the top-level parser, so they are read exactly as
/// `vllm-rs bench serve` reads them.
fn check_serve(args: Vec<OsString>) -> Result<(), String> {
    let argv = ["vllm-rs", "bench", "serve"].into_iter().map(OsString::from).chain(args);
    match Cli::try_parse_from(argv) {
        Ok(Cli {
            command: Command::Bench(BenchCommand::Serve(args)),
        }) => vllm_bench::check(&args).map_err(|error| error.as_report().to_string()),
        Ok(_) => unreachable!("`bench serve` parses as itself"),
        // `--help` prints and exits successfully.
        Err(error) if !error.use_stderr() => Ok(()),
        Err(error) => Err(usage_error_summary(&error)),
    }
}

/// The first paragraph of a clap error, on one line: what is wrong, without the
/// tips and the usage.
fn usage_error_summary(error: &clap::Error) -> String {
    let error = error.to_string();
    let summary = error.split("\n\n").next().unwrap_or_default();
    let summary = summary.strip_prefix("error: ").unwrap_or(summary);
    summary.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_serve_args_parse_without_managed_engine_repartition() {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--backend",
            "openai-chat",
            "--request-rate",
            "inf",
        ])
        .unwrap();

        let Command::Bench(BenchCommand::Serve(args)) = cli.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(args.backend, vllm_bench::BackendKind::OpenaiChat);
        assert!(args.request_rate.is_infinite());
    }
}
