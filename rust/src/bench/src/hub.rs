// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::PathBuf;

use hf_hub::{HFRepository, RepoTypeAny, split_id};
use thiserror_ext::AsReport as _;

/// A handle to a HuggingFace Hub repo, downloading via hf-hub's on-disk cache.
pub struct HubRepo {
    repo: HFRepository<RepoTypeAny>,
    revision: Option<String>,
}

impl HubRepo {
    pub fn model(model_id: String) -> Result<Self, String> {
        Self::new(RepoTypeAny::Model, &model_id, None)
    }

    pub fn dataset(repo_id: String) -> Result<Self, String> {
        Self::new(RepoTypeAny::Dataset, &repo_id, None)
    }

    pub fn dataset_with_revision(repo_id: String, revision: String) -> Result<Self, String> {
        Self::new(RepoTypeAny::Dataset, &repo_id, Some(revision))
    }

    fn new(
        repo_type: RepoTypeAny,
        repo_id: &str,
        revision: Option<String>,
    ) -> Result<Self, String> {
        let client = vllm_text::backend::hf::hub_client(None)
            .map_err(|e| format!("Failed to init HF API: {}", e.as_report()))?;
        let (owner, name) = split_id(repo_id);
        Ok(Self {
            repo: client.repository(repo_type, owner, name),
            revision,
        })
    }

    /// Download (or fetch from cache) a single file from the repo.
    /// Auth is handled by hf-hub via HF_TOKEN / the cached login token.
    pub async fn get(&self, filename: &str) -> Result<PathBuf, String> {
        self.repo
            .download_file()
            .filename(filename)
            .maybe_revision(self.revision.clone())
            .send()
            .await
            .map_err(|e| e.to_report_string())
    }

    /// List all file paths in the repo at its revision.
    pub async fn list_files(&self) -> Result<Vec<String>, String> {
        let info = self
            .repo
            .info()
            .maybe_revision(self.revision.clone())
            .send()
            .await
            .map_err(|e| e.to_report_string())?;
        Ok(info.siblings().into_iter().flatten().map(|s| s.rfilename.clone()).collect())
    }
}
