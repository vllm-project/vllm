// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::{Path, PathBuf};

use fs_err as fs;
use serde::de::DeserializeOwned;

pub use json5::Error as CheckpointJsonError;

/// Failure of [`read_checkpoint_json`].
#[derive(Debug, thiserror::Error)]
pub enum ReadCheckpointJsonError {
    /// Reading the file failed; the `fs-err` error names the path.
    #[error(transparent)]
    Read(std::io::Error),
    #[error("failed to parse {}", .path.display())]
    Parse {
        path: PathBuf,
        source: CheckpointJsonError,
    },
}

/// Parse a JSON file shipped with a model checkpoint, such as `config.json`,
/// `tokenizer_config.json`, a processor config, or `chat_template.json`.
///
/// Python reads these files with `json`, which accepts bare `NaN`, `Infinity`,
/// and `-Infinity` (some Mamba configs set `"time_step_limit": [0.0, Infinity]`),
/// so they are parsed with `json5` instead of `serde_json`. Read into a
/// `serde_json::Value`, such a number becomes `null`. JSON that is not a
/// checkpoint file, such as request bodies and model output, stays on
/// `serde_json`.
pub fn parse_checkpoint_json<T: DeserializeOwned>(text: &str) -> Result<T, CheckpointJsonError> {
    json5::from_str(text)
}

/// Read a JSON file shipped with a model checkpoint and parse it with
/// [`parse_checkpoint_json`].
pub fn read_checkpoint_json<T: DeserializeOwned>(
    path: &Path,
) -> Result<T, ReadCheckpointJsonError> {
    let text = fs::read_to_string(path).map_err(ReadCheckpointJsonError::Read)?;
    parse_checkpoint_json(&text).map_err(|source| ReadCheckpointJsonError::Parse {
        path: path.to_owned(),
        source,
    })
}
