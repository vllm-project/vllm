// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The `vllm-rs` command line, and the parts of it that another Rust
//! application can embed.
//!
//! An application that serves its own `Llm` flattens `ServerArgs` and
//! `ListenerArgs` into its own parser to take the server flags of
//! `vllm-rs serve`, and converts them with `ServerArgs::server_config`. See
//! `examples/provided_llm.rs`. That needs only the `frontend` feature; `bench`
//! adds the benchmark client.

// With one of the features, `Command` has a single variant.
#![cfg_attr(
    not(all(feature = "frontend", feature = "bench")),
    allow(irrefutable_let_patterns)
)]

#[cfg(not(any(feature = "frontend", feature = "bench")))]
compile_error!("`vllm-cmd` requires the `frontend` or `bench` feature");

#[cfg(feature = "bench")]
mod bench;
mod command;
#[cfg(feature = "frontend")]
mod frontend;
mod process;
mod verdict;

use std::env;
use std::ffi::OsStr;
use std::process::ExitCode;

use thiserror_ext::AsReport as _;
use tracing::error;
use vllm_tracing::LogLevel;

#[cfg(feature = "bench")]
pub use crate::bench::BenchCommand;
use crate::command::{Cli, Command};
#[cfg(feature = "frontend")]
pub use crate::frontend::{ListenerArgs, ServerArgs, StructuredOutputsConfig};
pub use crate::process::{build_runtime, raise_nofile_limit, shutdown_signal};

/// Run the `vllm-rs` command line of this process.
pub fn run() -> ExitCode {
    let process_label =
        match env::args_os().nth(1).as_deref().and_then(OsStr::to_str).unwrap_or_default() {
            "bench" => "Bench",
            "serve" | "frontend" => "RustFrontend",
            _ => "Rust",
        };
    // Parsing warns about no-op arguments before `--log-level` is known.
    let cli = {
        let _guard = vllm_tracing::set_default_tracing(process_label, LogLevel::from_env());
        Cli::parse()
    };

    let result: anyhow::Result<()> = match cli.command {
        #[cfg(feature = "frontend")]
        Command::Frontend(command) => command.run(process_label),
        #[cfg(feature = "bench")]
        Command::Bench(command) => command.run(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            error!("process failed with error: {:#?}", error.as_report());
            ExitCode::FAILURE
        }
    }
}
