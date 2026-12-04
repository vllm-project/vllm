// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Hugging Face Hub client settings read from the environment.
//!
//! hf-hub reads no environment variables, so this module resolves the ones
//! `huggingface_hub` honors for the endpoint, cache directory, and token.
//! TODO: `XDG_CACHE_HOME` and `HF_TOKEN_PATH` are not read yet.

use std::path::PathBuf;

use hf_hub::{HFClient, HFResult};

use super::HfToken;

/// Build a Hub client for `HF_ENDPOINT` and the cache directory. Like
/// `huggingface_hub`, an explicit token wins over [`hub_token`].
pub fn hub_client(token: Option<&HfToken>) -> HFResult<HFClient> {
    let mut builder = HFClient::builder().cache_dir(hub_cache_dir());
    if let Some(endpoint) = non_empty_var("HF_ENDPOINT") {
        builder = builder.endpoint(endpoint);
    }
    if let Some(token) = token.map(|HfToken(token)| token.clone()).or_else(hub_token) {
        builder = builder.token(token);
    }
    builder.build()
}

/// Like `huggingface_hub`, `HF_TOKEN` wins over the stored login token.
pub fn hub_token() -> Option<String> {
    non_empty_var("HF_TOKEN").or_else(|| {
        let token = std::fs::read_to_string(hf_home().join("token")).ok()?;
        Some(token.trim().to_string()).filter(|token| !token.is_empty())
    })
}

/// `HF_HUB_CACHE`, otherwise `$HF_HOME/hub`.
fn hub_cache_dir() -> PathBuf {
    non_empty_var("HF_HUB_CACHE").map_or_else(|| hf_home().join("hub"), PathBuf::from)
}

/// `HF_HOME`, otherwise `~/.cache/huggingface`.
fn hf_home() -> PathBuf {
    non_empty_var("HF_HOME").map_or_else(
        || std::env::home_dir().unwrap_or_default().join(".cache/huggingface"),
        PathBuf::from,
    )
}

fn non_empty_var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}
