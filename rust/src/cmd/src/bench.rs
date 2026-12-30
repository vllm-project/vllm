// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The benchmark commands of `vllm-rs`.

use anyhow::Result;
use clap::Subcommand;
use vllm_tracing::{LogFormatter, LogLevel, LogStream};

use crate::process::execute;

/// Supported benchmark commands.
#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Benchmark online serving throughput.
    Serve(vllm_bench::BenchServeArgs),
}

impl BenchCommand {
    /// Run the benchmark as this process's command: set up its logging and
    /// open-file limit, then run it on a new runtime.
    pub fn run(self) -> Result<()> {
        match self {
            Self::Serve(args) => {
                vllm_tracing::init_tracing(
                    "Bench",
                    LogLevel::from_env(),
                    LogFormatter::Text,
                    LogStream::from_env(),
                );
                vllm_bench::prepare_process();
                execute(vllm_bench::run(args))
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
