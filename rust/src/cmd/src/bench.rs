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
    #[command(infer_long_args = true)]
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

    #[test]
    fn bench_serve_expands_unambiguous_long_flag_prefixes() {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--num-promp",
            "5",
            "--request-rat=10",
            "--profile",
            "--multi-turn",
            "--tokenizer",
            "org/tok",
        ])
        .unwrap();

        let Command::Bench(BenchCommand::Serve(args)) = cli.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(args.num_prompts, 5);
        assert_eq!(args.request_rate, 10.0);
        assert!(args.profile);
        assert!(args.multi_turn);
        assert_eq!(args.tokenizer.as_deref(), Some("org/tok"));
    }

    #[test]
    fn bench_serve_rejects_ambiguous_long_flag_prefix() {
        let err = Cli::try_parse_from(["vllm-rs", "bench", "serve", "--random-"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument);
        let msg = err.to_string();
        assert!(
            msg.contains("ambiguous option: --random- could match"),
            "unexpected error message: {msg}"
        );
        assert!(
            msg.contains("--random-input-len"),
            "missing candidate: {msg}"
        );
        assert!(
            msg.contains("--random-output-len"),
            "missing candidate: {msg}"
        );
    }

    #[test]
    fn non_bench_serve_subcommands_do_not_infer_long_args() {
        let err =
            Cli::try_parse_from(["vllm-rs", "render", "org/model", "--por", "8080"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::UnknownArgument);

        let cli = Cli::try_parse_from(["vllm-rs", "serve", "org/model", "--por", "8080"]).unwrap();
        let Command::Frontend(crate::frontend::FrontendCommand::Serve(serve)) = cli.command else {
            panic!("expected serve args");
        };
        assert_eq!(serve.listeners.port, 8000);
        assert_eq!(serve.managed_engine.python_args, vec!["--por", "8080"]);
    }
}
