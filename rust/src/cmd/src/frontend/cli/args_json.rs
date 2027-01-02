// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `vllm-rs frontend --args-json`: the arguments the Python launcher passes as
//! one JSON object, which are an internal contract between Python and Rust.
//!
//! Users never write the JSON, so a rejection names each argument as the user
//! set it, and a value that is not a JSON object is reported as a vLLM bug.

use std::fmt::Write as _;

use clap::Args as _;
use serde::de::DeserializeOwned;
use serde_json::{Map, Number, Value, value::RawValue};
use serde_path_to_error::Segment;

use super::SharedRuntimeArgs;
use super::unsupported::warn_noops;

/// Why the `--args-json` object cannot start the frontend.
#[derive(Debug, thiserror::Error)]
pub enum ArgsJsonError {
    /// An argument in the object the Rust frontend does not accept, such as
    /// one it does not implement, named as the user set it. A value of the
    /// wrong type is one too: the launcher tests catch those.
    #[error("{0}")]
    Rejected(String),
    /// The value is not a JSON object, so the Python launcher and the Rust
    /// frontend disagree on the contract itself.
    #[error(
        "the Python launcher passed `--args-json` the Rust frontend cannot read, which is a vLLM \
         bug: {0}"
    )]
    Malformed(String),
}

/// Read the `--args-json` object `value`.
pub(crate) fn parse_runtime_args_json(value: &str) -> Result<SharedRuntimeArgs, ArgsJsonError> {
    // --args-json is parsed with serde, so clap's env support does not run for
    // the Python-supervised frontend path; Python passes the settings it
    // resolves from the environment instead.
    let mut parsed: Value = serde_json::from_str(value)
        .map_err(|error| ArgsJsonError::Malformed(format!("invalid JSON: {error}")))?;
    if let Some(rate) = parsed.get_mut("video_pruning_rate").filter(|rate| rate.is_number()) {
        // Keep Python's rate bits without changing number parsing for the
        // rest of the server. A rounded rate can change a prompt reservation.
        #[derive(serde::Deserialize)]
        struct RawPruningRate<'a> {
            #[serde(borrow)]
            video_pruning_rate: &'a RawValue,
        }
        let raw: RawPruningRate<'_> = serde_json::from_str(value)
            .map_err(|error| ArgsJsonError::Rejected(format!("--video-pruning-rate: {error}")))?;
        let exact = raw
            .video_pruning_rate
            .get()
            .parse::<f64>()
            .ok()
            .and_then(Number::from_f64)
            .ok_or_else(|| {
                ArgsJsonError::Rejected("--video-pruning-rate: expected a finite number".into())
            })?;
        *rate = Value::Number(exact);
    }
    let Some(object) = parsed.as_object() else {
        return Err(ArgsJsonError::Malformed(format!(
            "expected a JSON object, got `{parsed}`"
        )));
    };
    // Each group reads its own arguments from the one object. Flattening them
    // into a single struct would lose the paths of their errors.
    let args = SharedRuntimeArgs {
        server: read_group(&parsed, object)?,
        engine_core: read_group(&parsed, object)?,
        mm_processor_cache: read_group(&parsed, object)?,
        unsupported: read_group(&parsed, object)?,
    };
    warn_noops::<SharedRuntimeArgs>(object);
    Ok(args)
}

/// Read the arguments of the group `T` from the `--args-json` object.
fn read_group<T: DeserializeOwned>(
    value: &Value,
    object: &Map<String, Value>,
) -> Result<T, ArgsJsonError> {
    // From the parsed value rather than the string, so an error carries no
    // position in a JSON object the user never wrote.
    serde_path_to_error::deserialize(value).map_err(|error| {
        let (name, error) = match argument_path(error.path()) {
            Some(name) => (name, error.into_inner()),
            None => match failing_key::<T>(object) {
                Some((key, error)) => (argument_name(&key), error),
                None => return ArgsJsonError::Rejected(error.into_inner().to_string()),
            },
        };
        ArgsJsonError::Rejected(format!("{name}: {error}"))
    })
}

/// The top-level key of the `--args-json` object that fails to deserialize,
/// with its error, for an error serde reports without a path: inside a
/// `#[serde(flatten)]` group of `T`, serde loses it.
///
/// Every field but `model_tag` has a default, and serde checks each field on
/// its own, so each key is deserialized alone next to `model_tag`.
fn failing_key<T: DeserializeOwned>(
    object: &Map<String, Value>,
) -> Option<(String, serde_json::Error)> {
    let model_tag = object.get_key_value("model_tag")?;
    // `model_tag` goes first, since every other key is checked next to it.
    let others = object.iter().filter(|&(key, _)| key != "model_tag");
    std::iter::once(model_tag).chain(others).find_map(|(key, field)| {
        let alone = Map::from_iter([
            (model_tag.0.clone(), model_tag.1.clone()),
            (key.clone(), field.clone()),
        ]);
        let error = serde_json::from_value::<T>(Value::Object(alone)).err()?;
        Some((key.clone(), error))
    })
}

/// The argument at the serde error path `path`, named as the user set it,
/// with the rest of the path in Python's dotted form
/// (`--structured-outputs-config.backend`) up to where serde lost track of it,
/// such as an enum map key. `None` unless the path starts at a top-level key.
fn argument_path(path: &serde_path_to_error::Path) -> Option<String> {
    let mut segments = path.iter();
    let Some(Segment::Map { key }) = segments.next() else {
        return None;
    };
    let mut name = argument_name(key);
    for segment in segments {
        match segment {
            Segment::Seq { index } => write!(name, "[{index}]"),
            Segment::Map { key } => write!(name, ".{key}"),
            Segment::Enum { variant } => write!(name, ".{variant}"),
            Segment::Unknown => break,
        }
        .expect("writing to a String cannot fail");
    }
    Some(name)
}

/// The [`SharedRuntimeArgs`] argument `key`, named as the user set it: a hidden
/// argument by the environment variable bound to it, a `vllm serve` flag
/// bound to one by both, and any other flag by itself.
fn argument_name(key: &str) -> String {
    let flag = format!("--{}", key.replace('_', "-"));
    let cmd = SharedRuntimeArgs::augment_args(clap::Command::new("vllm-rs"));
    let Some(arg) = cmd.get_arguments().find(|arg| arg.get_id() == key) else {
        return flag;
    };
    match arg.get_env() {
        None => flag,
        Some(env) if arg.is_hide_set() => env.to_string_lossy().into_owned(),
        Some(env) => format!("{flag} / {}", env.to_string_lossy()),
    }
}
