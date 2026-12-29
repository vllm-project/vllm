// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The benchmark commands, behind both `vllm-rs bench` and `vllm-bench`.

use anyhow::Result;
use clap::Subcommand;
use vllm_tracing::{LogFormatter, LogLevel, LogStream};

use crate::process::execute;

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
                vllm_tracing::init_tracing(
                    PROCESS_LABEL,
                    LogLevel::from_env(),
                    LogFormatter::Text,
                    LogStream::from_env(),
                );
                vllm_bench::prepare_process();
                execute(vllm_bench::run(args))
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::{Cli, Command};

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
