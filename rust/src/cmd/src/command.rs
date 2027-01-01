// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The top-level command line of `vllm-rs`.

use std::ffi::OsString;

use clap::{Parser, Subcommand};
use vllm_managed_engine::cli::repartition_managed_engine_args;
use vllm_tracing::LogConfig;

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
        let cli = <Self as Parser>::try_parse_from(&args)?;
        if let Command::Frontend(command) = &cli.command {
            command.debug_cli(&original_args, &args);
        }
        Ok(cli)
    }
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
    Bench {
        /// Logging of this process.
        #[command(flatten)]
        logging: LogConfig,
        #[command(subcommand)]
        command: BenchCommand,
    },
}
