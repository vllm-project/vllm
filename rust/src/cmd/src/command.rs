// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The top-level command line of `vllm-rs`.

use std::ffi::OsString;

use clap::{CommandFactory, Parser, Subcommand};
use vllm_managed_engine::cli::repartition_managed_engine_args;

use crate::bench::BenchCommand;
use crate::frontend::FrontendCommand;

/// Top-level parser for the `vllm-rs` binary.
#[derive(Debug, Parser)]
#[command(
    name = "vllm-rs",
    about = "Rust frontend and managed-engine CLI for vLLM.",
    version = vllm_build_info::version()
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

impl Cli {
    pub fn parse() -> Self {
        Self::try_parse_from(std::env::args_os()).unwrap_or_else(|error| error.exit())
    }

    pub fn try_parse_from<I, T>(itr: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString>,
    {
        let args: Vec<OsString> = itr.into_iter().map(Into::into).collect();
        // `serve` forwards the arguments it does not own to Python.
        let (original_args, args) = (
            args.clone(),
            repartition_managed_engine_args::<Self>(&args, Some("serve"))?,
        );
        let cli = <Self as Parser>::try_parse_from(&args).map_err(|err| {
            if is_bench_serve_invocation(&args) {
                let cmd = Self::command();
                if let Some(serve_cmd) = cmd
                    .find_subcommand("bench")
                    .and_then(|bench| bench.find_subcommand("serve"))
                {
                    return vllm_bench::enrich_ambiguous_long_arg_error(serve_cmd, err);
                }
            }
            err
        })?;
        if let Command::Frontend(command) = &cli.command {
            command.debug_cli(&original_args, &args);
        }
        Ok(cli)
    }
}

fn is_bench_serve_invocation(args: &[OsString]) -> bool {
    matches!(
        (
            args.get(1).and_then(|arg| arg.to_str()),
            args.get(2).and_then(|arg| arg.to_str()),
        ),
        (Some("bench"), Some("serve"))
    )
}

/// Supported top-level CLI commands.
#[derive(Debug, Subcommand)]
#[allow(
    clippy::large_enum_variant,
    reason = "parsed once per process, so boxing the arguments would only burden callers"
)]
pub enum Command {
    #[command(flatten)]
    Frontend(FrontendCommand),
    /// Run vLLM benchmarks.
    #[command(subcommand)]
    Bench(BenchCommand),
}
