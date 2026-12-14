// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The verdict of `vllm-rs frontend --dry-run`, which the Python launcher reads
//! to choose a frontend.

use std::io::Write as _;

use anyhow::{Context as _, Result};
use serde::Serialize;

/// Whether this frontend can serve the arguments, and if not, why.
///
/// Printed as one JSON object on stdout, and the process exits 0 either way:
/// a nonzero exit means the check itself broke.
#[derive(Debug, Serialize)]
struct Verdict<'a> {
    supported: bool,
    /// The startup error, on one line.
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'a str>,
}

/// Print the verdict for the outcome of the startup checks, `Err` holding the
/// error that rejected the arguments.
pub fn report(outcome: Result<(), String>) -> Result<()> {
    let verdict = Verdict {
        supported: outcome.is_ok(),
        reason: outcome.as_ref().err().map(String::as_str),
    };
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer(&mut stdout, &verdict).context("failed to print the dry-run verdict")?;
    writeln!(stdout).context("failed to print the dry-run verdict")
}
