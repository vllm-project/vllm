// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::PathBuf;

use hf_hub::{HFClient, HFRepository, RepoTypeModel, split_id};

/// A Hub model repo cached under `HF_HUB_CACHE`, otherwise `$HF_HOME/hub`, like
/// `vllm_text::backend::hf::hub_client`, which this crate sits below.
pub fn hub_model(model_id: &str) -> HFRepository<RepoTypeModel> {
    let cache_dir = std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).unwrap_or_else(|| {
        std::env::var_os("HF_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::home_dir().unwrap_or_default().join(".cache/huggingface"))
            .join("hub")
    });
    let (owner, name) = split_id(model_id);
    HFClient::builder()
        .cache_dir(cache_dir)
        .build()
        .expect("build hf-hub client")
        .model(owner, name)
}
