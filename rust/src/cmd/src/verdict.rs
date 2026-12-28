// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The verdict of `vllm-rs frontend --dry-run` and `vllm-rs bench check-serve`,
//! which Python reads to choose an implementation.

use std::io::Write as _;

use anyhow::{Context as _, Result};
use serde::Serialize;

/// Whether the command supports the arguments, and if not, why.
///
/// Printed as one JSON object on stdout, and the process exits 0 either way:
/// a nonzero exit means the check itself broke.
#[derive(Debug, Serialize)]
struct Verdict<'a> {
    supported: bool,
    /// The error that rejected the arguments, on one line.
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'a str>,
}

/// Print the verdict for the outcome of the checks, `Err` holding the error that
/// rejected the arguments.
pub fn report(outcome: Result<(), String>) -> Result<()> {
    let verdict = Verdict {
        supported: outcome.is_ok(),
        reason: outcome.as_ref().err().map(String::as_str),
    };
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer(&mut stdout, &verdict).context("failed to print the verdict")?;
    writeln!(stdout).context("failed to print the verdict")
}
