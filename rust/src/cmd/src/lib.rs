// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The `vllm-rs` command line, and the parts of it that another Rust
//! application can embed.
//!
//! An application that serves its own [`Llm`](vllm_server::LlmSource::Provided)
//! flattens [`ServerArgs`] and [`ListenerArgs`] into its own parser to take the
//! server flags of `vllm-rs serve`, and converts them with
//! [`ServerArgs::server_config`]. See `examples/provided_llm.rs`.

mod bench;
mod command;
mod frontend;
mod process;

use std::env;
use std::ffi::OsStr;
use std::process::ExitCode;

use thiserror_ext::AsReport as _;
use tracing::error;
use vllm_tracing::LogLevel;

use crate::command::{Cli, Command};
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

    let result = match cli.command {
        Command::Frontend(command) => command.run(process_label),
        Command::Bench(command) => command.run(),
    };
    let exit_code = match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            error!("process failed with error: {:#?}", error.as_report());
            ExitCode::FAILURE
        }
    };
    vllm_tracing::flush_tracing();
    exit_code
}
