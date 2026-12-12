// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The verdict of `vllm-rs frontend --dry-run`, which the Python launcher reads
//! to choose a frontend.

use std::io::Write as _;

use anyhow::{Context as _, Result};
use serde::Serialize;
use vllm_server::DryRunExtraSupport;

/// Whether this frontend can serve the arguments, extra supported features when
/// supported, and otherwise why not.
///
/// Printed as one JSON object on stdout, and the process exits 0 either way:
/// a nonzero exit means the check itself broke.
#[derive(Debug, Serialize)]
struct Verdict<'a> {
    supported: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    extra_support: Option<DryRunExtraSupport>,
    /// The startup error, on one line.
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'a str>,
}

/// Print the verdict for the outcome of the startup checks, `Err` holding the
/// error that rejected the arguments.
pub fn report(outcome: Result<DryRunExtraSupport, String>) -> Result<()> {
    let (supported, extra_support, reason) = match outcome {
        Ok(extra_support) => (true, Some(extra_support), None),
        Err(ref reason) => (false, None, Some(reason.as_str())),
    };
    let verdict = Verdict {
        supported,
        extra_support,
        reason,
    };
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer(&mut stdout, &verdict).context("failed to print the dry-run verdict")?;
    writeln!(stdout).context("failed to print the dry-run verdict")
}
