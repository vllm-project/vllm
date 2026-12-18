// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context as _;
use fs_err as fs;
use hf_hub::api::tokio::{Api, ApiBuilder, ApiError, ApiRepo, Progress};
use hf_hub::{Cache, Repo, RepoType};
use serde::Serialize;
use thiserror_ext::AsReport as _;
use tokio::sync::{Notify, OnceCell};
use tracing::warn;

use super::HfOverrides;
use super::config::{
    HfTokenizerConfig, load_tokenizer_config, mistral_params_to_config, tekken_eos_token_id,
};
use crate::error::{Error, Result};

const HF_TOKEN_ENV: &str = "HF_TOKEN";

/// The tokenizer source selected for a model.
#[derive(Debug, Clone)]
pub enum TokenizerSource {
    /// Path to `tokenizer.json` in HuggingFace format.
    HuggingFace(PathBuf),
    /// Path to `tiktoken.model` or `*.tiktoken` file for tiktoken-based models.
    Tiktoken(PathBuf),
    /// Path to `tekken.json` (Mistral native tokenizer format), used only when the
    /// model has no `tokenizer.json`.
    Tekken(PathBuf),
}

impl TokenizerSource {
    pub fn path(&self) -> &Path {
        match self {
            Self::HuggingFace(path) | Self::Tiktoken(path) | Self::Tekken(path) => path,
        }
    }
}

/// A local model directory or a Hugging Face repo at a revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelSource {
    /// Hugging Face repo id or local directory.
    pub id: String,
    /// Revision on the Hugging Face Hub (branch, tag, or commit SHA).
    pub revision: Option<String>,
}

/// A Hugging Face Hub access token (`--hf-token`). `Debug` redacts it.
#[derive(Clone, PartialEq, Eq)]
pub struct HfToken(pub String);

impl std::fmt::Debug for HfToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HfToken(<redacted>)")
    }
}

/// Where each group of model files is read from, matching Python's
/// `ModelConfig`: the tokenizer files and the chat template follow
/// `--tokenizer`, `config.json` and `generation_config.json` follow
/// `--hf-config-path`, and the multimodal processor configs follow the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFileSources {
    pub model: ModelSource,
    /// Source of the tokenizer files and the chat template, or `None` for `model`.
    pub tokenizer: Option<ModelSource>,
    /// Source of `config.json` and `generation_config.json`, or `None` for
    /// `model`. When set, it must provide `config.json`.
    pub hf_config: Option<ModelSource>,
    /// Resolve no tokenizer-side files (tokenizer, tokenizer config, chat
    /// template), like Python's `skip_tokenizer_init`. `tokenizer` is ignored.
    pub skip_tokenizer_init: bool,
    /// Token sent on Hub requests in place of `HF_TOKEN` and the stored login
    /// token, or `None` for those.
    pub hf_token: Option<HfToken>,
}

/// Concrete tokenizer/config file locations resolved for one HF model id.
#[derive(Debug, Clone)]
pub struct ResolvedModelFiles {
    /// The selected tokenizer source for this model, or `None` with
    /// [`ModelFileSources::skip_tokenizer_init`].
    pub tokenizer: Option<TokenizerSource>,
    pub tokenizer_config_path: Option<PathBuf>,
    pub generation_config_path: Option<PathBuf>,
    pub preprocessor_config_path: Option<PathBuf>,
    /// Video-specific preprocessor config, when provided by the model repo.
    pub video_preprocessor_config_path: Option<PathBuf>,
    /// Combined processor config, which may embed a `video_processor` section.
    pub processor_config_path: Option<PathBuf>,
    pub chat_template_path: Option<PathBuf>,
    pub config_path: Option<PathBuf>,
    /// Keep a patched config alive across clones and backend ownership.
    config_temp_path: Option<Arc<tempfile::TempPath>>,
}

impl ResolvedModelFiles {
    /// Materialize a merge-patched config owned by these resolved model files.
    pub fn apply_overrides(&mut self, overrides: &HfOverrides) -> Result<()> {
        if overrides.is_empty() {
            return Ok(());
        }
        let path = materialize_config(self.config_path.as_deref(), overrides).map_err(|error| {
            Error::Tokenizer(format!(
                "failed to materialize HF overrides: {}",
                error.as_report()
            ))
        })?;
        self.config_path = Some(path.to_path_buf());
        self.config_temp_path = Some(Arc::new(path));
        Ok(())
    }

    /// Resolve tokenizer/config files from a local model directory first when
    /// `model_id` points to one, otherwise consult the local HF cache and
    /// finally the Hub.
    pub async fn new(model_id: &str, revision: Option<&str>) -> Result<Self> {
        Self::from_sources(&ModelFileSources {
            model: ModelSource {
                id: model_id.to_string(),
                revision: revision.map(str::to_string),
            },
            tokenizer: None,
            hf_config: None,
            skip_tokenizer_init: false,
            hf_token: None,
        })
        .await
    }

    /// Resolve each group of files from its source in `sources`.
    pub async fn from_sources(sources: &ModelFileSources) -> Result<Self> {
        let ModelFileSources {
            model,
            tokenizer,
            hf_config,
            skip_tokenizer_init,
            hf_token,
        } = sources;
        let hf_token = hf_token.as_ref();
        // Under `HF_HUB_OFFLINE`, a cached model snapshot must contain the files that
        // only the model provides.
        let model_required = match (tokenizer, hf_config) {
            (None, _) if !*skip_tokenizer_init => RequiredFile::Tokenizer,
            (_, None) => RequiredFile::Config,
            (_, Some(_)) => RequiredFile::Nothing,
        };
        let model_files = SourceFiles::open(model, model_required, hf_token).await?;
        // Under `skip_tokenizer_init` no tokenizer-side file is read: not the
        // tokenizer, its config, or the chat template.
        let (tokenizer, tokenizer_config_path, chat_template_path) = if *skip_tokenizer_init {
            (None, None, None)
        } else {
            let tokenizer_files = match tokenizer {
                Some(source) => {
                    Some(SourceFiles::open(source, RequiredFile::Tokenizer, hf_token).await?)
                }
                None => None,
            };
            let tokenizer_files = tokenizer_files.as_ref().unwrap_or(&model_files);
            let tokenizer_config_path =
                tokenizer_files.get_optional("tokenizer_config.json").await?;
            let tokenizer_config = load_tokenizer_config(tokenizer_config_path.as_deref())?;
            (
                Some(tokenizer_files.tokenizer(&tokenizer_config).await?),
                tokenizer_config_path,
                tokenizer_files.chat_template().await?,
            )
        };
        let config_files = match hf_config {
            Some(source) => Some(SourceFiles::open(source, RequiredFile::Config, hf_token).await?),
            None => None,
        };
        let config_files = config_files.as_ref().unwrap_or(&model_files);

        let config_path = config_files.get_required("config.json").await?;
        if config_path.is_none()
            && let Some(source) = hf_config
        {
            return Err(Error::Tokenizer(format!(
                "config source '{}' at revision '{}' does not contain config.json{}",
                source.id,
                source.revision.as_deref().unwrap_or("main"),
                config_files.listing_failure().map_or_else(String::new, |error| format!(
                    " in its cached snapshot, and listing it on the Hub failed: {error}"
                )),
            )));
        }

        // A Mistral-native checkpoint has `params.json` and no `config.json`: derive the
        // HF-shaped config from it, like Python's `config_format="mistral"`.
        let mut config_path = config_path;
        let mut config_temp_path = None;
        if config_path.is_none()
            && hf_config.is_none()
            && let Some(params_path) = model_files.get_required("params.json").await?
        {
            let tekken_path = model_files.get_required("tekken.json").await?;
            let temp = materialize_mistral_config(&params_path, tekken_path.as_deref())
                .map_err(|error| Error::Tokenizer(error.as_report().to_string()))?;
            config_path = Some(temp.to_path_buf());
            config_temp_path = Some(Arc::new(temp));
        }

        Ok(Self {
            tokenizer,
            tokenizer_config_path,
            generation_config_path: config_files.get_optional("generation_config.json").await?,
            preprocessor_config_path: model_files.get_optional("preprocessor_config.json").await?,
            video_preprocessor_config_path: model_files
                .get_optional("video_preprocessor_config.json")
                .await?,
            processor_config_path: model_files.get_optional("processor_config.json").await?,
            chat_template_path,
            config_path,
            config_temp_path,
        })
    }
}

fn materialize_config(
    path: Option<&Path>,
    overrides: &HfOverrides,
) -> anyhow::Result<tempfile::TempPath> {
    let mut config = match path {
        Some(path) => {
            let config: serde_json::Value = serde_json::from_slice(&fs::read(path)?)
                .with_context(|| format!("failed to parse {}", path.display()))?;
            anyhow::ensure!(
                config.is_object(),
                "HF model config {} must be a JSON object",
                path.display()
            );
            config
        }
        None => serde_json::json!({}),
    };
    overrides.apply(&mut config);
    write_temp_config(&config, "patched")
}

/// Build an HF-shaped config from a Mistral-native `params.json` (and the EOS id in
/// the `tekken.json` beside it) and write it to a temp file.
fn materialize_mistral_config(
    params_path: &Path,
    tekken_path: Option<&Path>,
) -> anyhow::Result<tempfile::TempPath> {
    let params: serde_json::Value = serde_json::from_slice(&fs::read(params_path)?)
        .with_context(|| format!("failed to parse {}", params_path.display()))?;
    let eos_token_id = tekken_path.map(tekken_eos_token_id).transpose()?.flatten();
    let config = mistral_params_to_config(&params, eos_token_id)
        .with_context(|| format!("invalid {}", params_path.display()))?;
    write_temp_config(&config, "Mistral")
}

fn write_temp_config(config: &serde_json::Value, kind: &str) -> anyhow::Result<tempfile::TempPath> {
    let file = tempfile::Builder::new()
        .prefix("vllm-rs-hf-config-")
        .suffix(".json")
        .tempfile()
        .with_context(|| format!("failed to create the {kind} HF model config"))?;
    serde_json::to_writer(file.as_file(), config).with_context(|| {
        format!(
            "failed to write the {kind} HF model config {}",
            file.path().display()
        )
    })?;
    Ok(file.into_temp_path())
}

/// The file a cached snapshot must contain to be used for a source under
/// `HF_HUB_OFFLINE`.
#[derive(Debug, Clone, Copy)]
enum RequiredFile {
    Tokenizer,
    Config,
    Nothing,
}

impl std::fmt::Display for RequiredFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Tokenizer => "supported tokenizer",
            Self::Config => "config.json or params.json",
            Self::Nothing => "snapshot",
        })
    }
}

/// Whether a load can do without a file the Hub lists but fails to serve while a
/// snapshot is cached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Need {
    /// The load reads the file, so the failure fails the load.
    Required,
    /// The file is treated as absent, as transformers treats optional files on
    /// connection errors.
    Optional,
}

/// Model files of one source, read from disk or downloaded from the Hub on demand.
enum SourceFiles {
    /// A local model directory.
    Dir(PathBuf),
    /// A Hub repo, read from its cached snapshot first.
    Hub(Box<HubFiles>),
}

/// A Hub repo resolved per file, like `huggingface_hub`: a file in the cached
/// snapshot is used as is, a `.no_exist` marker means the commit lacks it, and
/// any other file is looked up in the repo listing and downloaded. Caches are
/// often partial, e.g. Python's `AutoTokenizer` caches no `generation_config.json`.
struct HubFiles {
    model_id: String,
    cache: Cache,
    /// The repo at the cached commit when `snapshot` is set, so files fetched
    /// later come from the same commit; otherwise at the requested revision.
    repo: Repo,
    /// The cached snapshot directory of `repo`.
    snapshot: Option<PathBuf>,
    /// `HF_HUB_OFFLINE`: files missing from the snapshot are absent.
    offline: bool,
    hf_token: Option<HfToken>,
    /// Fetched at most once, on the first file the cache cannot answer. The failure,
    /// as a report, when listing failed and the cached snapshot stands in for it.
    listing: OnceCell<std::result::Result<RepoListing, String>>,
}

/// The files of a Hub repo at one commit.
struct RepoListing {
    repo: ApiRepo,
    commit: String,
    siblings: BTreeSet<String>,
}

impl SourceFiles {
    /// Open a local model directory when `source` points to one, otherwise the
    /// Hub repo, read from its cached snapshot first. Under `HF_HUB_OFFLINE`,
    /// the cached snapshot must contain `required`.
    async fn open(
        source: &ModelSource,
        required: RequiredFile,
        hf_token: Option<&HfToken>,
    ) -> Result<Self> {
        let model_id = source.id.as_str();
        if Path::new(model_id).is_dir() {
            return Ok(Self::Dir(PathBuf::from(model_id)));
        }
        let repo = Repo::with_revision(
            model_id.to_string(),
            RepoType::Model,
            source.revision.as_deref().unwrap_or("main").to_string(),
        );
        // TODO: Let hf-hub read HF_HUB_CACHE after upgrading to 1.0.
        let cache = std::env::var_os("HF_HUB_CACHE")
            .map(|path| Cache::new(path.into()))
            .unwrap_or_else(Cache::from_env);
        let commit = cached_commit(&cache, &repo);
        let cached = commit.is_some();
        let offline = is_hf_hub_offline();
        let files = Self::Hub(Box::new(HubFiles {
            model_id: model_id.to_string(),
            snapshot: commit.as_ref().map(|commit| cache.repo(repo.clone()).pointer_path(commit)),
            repo: match commit {
                Some(commit) => Repo::with_revision(model_id.to_string(), RepoType::Model, commit),
                None => repo.clone(),
            },
            cache: cache.clone(),
            offline,
            hf_token: hf_token.cloned(),
            listing: OnceCell::new(),
        }));
        if offline && (!cached || !files.contains(required).await?) {
            return Err(Error::Tokenizer(format!(
                "model '{model_id}' at revision '{}' has no {required} in cache '{}' \
                 and HF_HUB_OFFLINE is enabled",
                repo.revision(),
                cache.path().display(),
            )));
        }
        Ok(files)
    }

    /// Return the path of `filename`, or `None` when the source lacks it. A failed
    /// download fails the load.
    async fn get_required(&self, filename: &str) -> Result<Option<PathBuf>> {
        self.get(filename, Need::Required).await
    }

    /// Like [`Self::get_required`], but a file the Hub fails to serve while a snapshot
    /// is cached counts as absent.
    async fn get_optional(&self, filename: &str) -> Result<Option<PathBuf>> {
        self.get(filename, Need::Optional).await
    }

    async fn get(&self, filename: &str, need: Need) -> Result<Option<PathBuf>> {
        match self {
            Self::Dir(dir) => Ok(local_file_if_exists(dir, filename)),
            Self::Hub(hub) => hub.get(filename, need).await,
        }
    }

    /// Find a file without a fixed name: the first at the source root whose name
    /// matches `predicate`.
    async fn find(&self, predicate: impl Fn(&str) -> bool, need: Need) -> Result<Option<PathBuf>> {
        match self {
            Self::Dir(dir) => Ok(find_in_dir(dir, predicate)),
            Self::Hub(hub) => hub.find(predicate, need).await,
        }
    }

    /// Why listing the Hub failed when the cached snapshot stood in for it, so files
    /// the snapshot lacks were treated as absent.
    fn listing_failure(&self) -> Option<&str> {
        match self {
            Self::Dir(_) => None,
            Self::Hub(hub) => hub.listing_error(),
        }
    }

    /// Return whether this source provides `required`.
    async fn contains(&self, required: RequiredFile) -> Result<bool> {
        Ok(match required {
            RequiredFile::Tokenizer => self.tokenizer_file().await?.is_some(),
            RequiredFile::Config => {
                self.get_required("config.json").await?.is_some()
                    || self.get_required("params.json").await?.is_some()
            }
            RequiredFile::Nothing => true,
        })
    }

    /// Find the tokenizer file: `tokenizer.json`, `tekken.json`, or a tiktoken file.
    ///
    /// `tokenizer.json` comes first: current Mistral releases ship one that encodes like
    /// `tekken.json` and carries the control tokens the chat template renders, while newer
    /// `tekken.json` files can outgrow the `tekken` crate. The `tokenizer.json` of some older
    /// Mistral models (Small 3/3.1) has a known pre-tokenizer regex bug that produces slightly
    /// different token IDs; that is accepted.
    async fn tokenizer_file(&self) -> Result<Option<PathBuf>> {
        for filename in ["tokenizer.json", "tekken.json"] {
            if let Some(path) = self.get_required(filename).await? {
                return Ok(Some(path));
            }
        }
        self.tiktoken_file().await
    }

    /// Find a tiktoken model file at the source root: `tiktoken.model`, or else a
    /// `*.tiktoken` file. The tiktoken tokenizer reads the configs beside it.
    async fn tiktoken_file(&self) -> Result<Option<PathBuf>> {
        if let Some(path) = self.get_required("tiktoken.model").await? {
            return Ok(Some(path));
        }
        self.find(|name| name.ends_with(".tiktoken"), Need::Required).await
    }

    /// Select the tokenizer source from the files found by [`Self::tokenizer_file`].
    ///
    /// Selection order for a `tokenizer.json` or tiktoken file:
    /// 1. File extension — `.tiktoken` / `tiktoken.model` files use tiktoken from BPE data.
    /// 2. `tokenizer_class` in `tokenizer_config.json` — classes containing "Tiktoken" (case-
    ///    insensitive) trigger tiktoken loading from a BPE file at the root, beside
    ///    `tokenizer.json` and the configs the tiktoken tokenizer reads next to it.
    /// 3. Default — `tokenizer.json` in HuggingFace format.
    async fn tokenizer(&self, tokenizer_config: &HfTokenizerConfig) -> Result<TokenizerSource> {
        let Some(tokenizer_path) = self.tokenizer_file().await? else {
            return Err(Error::Tokenizer(match self {
                Self::Dir(dir) => format!(
                    "local model directory '{}' does not contain a supported tokenizer file \
                     (tokenizer.json, tiktoken.model, or *.tiktoken)",
                    dir.display()
                ),
                Self::Hub(hub) => format!(
                    "model '{}' does not expose a supported tokenizer file \
                     (tokenizer.json, tiktoken.model, or *.tiktoken) {}",
                    hub.model_id,
                    hub.listing_error().map_or_else(
                        || "on Hugging Face".to_string(),
                        |error| format!(
                            "in its cached snapshot, and listing it on the Hub failed: {error}"
                        ),
                    ),
                ),
            }));
        };
        if tokenizer_path.ends_with("tekken.json") {
            return Ok(TokenizerSource::Tekken(tokenizer_path));
        }
        if is_tiktoken_file(&tokenizer_path) {
            return Ok(TokenizerSource::Tiktoken(tokenizer_path));
        }
        if tokenizer_config
            .tokenizer_class
            .as_deref()
            .is_some_and(|cls| cls.to_ascii_lowercase().contains("tiktoken"))
            && let Some(tiktoken_path) = self.tiktoken_file().await?
        {
            return Ok(TokenizerSource::Tiktoken(tiktoken_path));
        }
        Ok(TokenizerSource::HuggingFace(tokenizer_path))
    }

    /// Find the dedicated chat template file, if any.
    async fn chat_template(&self) -> Result<Option<PathBuf>> {
        for filename in ["chat_template.json", "chat_template.jinja"] {
            if let Some(path) = self.get_optional(filename).await? {
                return Ok(Some(path));
            }
        }
        // Chat templates are sometimes stored as dedicated .jinja files rather than as
        // a fixed-name config entry. `find` only selects a root-level template, keeping
        // auxiliary tokenizer templates in subdirectories separate.
        self.find(|name| name.ends_with(".jinja"), Need::Optional).await
    }
}

impl HubFiles {
    async fn get(&self, filename: &str, need: Need) -> Result<Option<PathBuf>> {
        if let Some(snapshot) = &self.snapshot {
            if let Some(path) = local_file_if_exists(snapshot, filename) {
                return Ok(Some(path));
            }
            if self.offline || self.no_exist_dir(self.repo.revision()).join(filename).is_file() {
                return Ok(None);
            }
        }
        let Some(listing) = self.listing().await? else {
            return Ok(None);
        };
        if listing.siblings.contains(filename) {
            let error = match self.download(listing, filename).await {
                Ok(path) => return Ok(Some(path)),
                Err(error) => Error::Tokenizer(format!(
                    "failed to download '{filename}' for model '{}' at commit '{}': {}",
                    self.model_id,
                    listing.commit,
                    error.as_report()
                )),
            };
            // As when listing fails, the cached snapshot stands in for the Hub for a file
            // the load can do without. Nothing proved the file absent, so no marker is
            // written.
            if self.snapshot.is_some() && need == Need::Optional {
                warn!("{}, so the file is treated as absent", error.as_report());
                return Ok(None);
            }
            return Err(error);
        }
        // Like `huggingface_hub`, cache the absence so later loads skip the listing.
        let dir = self.no_exist_dir(&listing.commit);
        if let Err(error) =
            fs::create_dir_all(&dir).and_then(|()| fs::File::create(dir.join(filename)))
        {
            warn!(
                "failed to record that model '{}' has no '{filename}' in the HF cache, \
                 so later loads will query the Hub again: {}",
                self.model_id,
                error.as_report()
            );
        }
        Ok(None)
    }

    async fn find(&self, predicate: impl Fn(&str) -> bool, need: Need) -> Result<Option<PathBuf>> {
        // A snapshot scan misses files never downloaded. Use the listing once this load
        // needed it anyway; otherwise trust the scan rather than query the Hub on every
        // load for a file most repos lack.
        let listing = match &self.snapshot {
            Some(_) => self.listing.get().and_then(|listing| listing.as_ref().ok()),
            None => self.listing().await?,
        };
        let filename = match listing {
            Some(listing) => listing
                .siblings
                .iter()
                .find(|name| !name.contains('/') && predicate(name))
                .cloned(),
            None => self.snapshot.as_deref().and_then(|snapshot| {
                snapshot_root_files(snapshot).into_iter().find(|name| predicate(name))
            }),
        };
        match filename {
            Some(filename) => self.get(&filename, need).await,
            None => Ok(None),
        }
    }

    /// The repo listing, or `None` when listing fails but a snapshot is cached. Files
    /// missing from the snapshot are then absent, as transformers treats optional files
    /// on connection errors, and the load works without the Hub as a full snapshot does.
    async fn listing(&self) -> Result<Option<&RepoListing>> {
        self.listing
            .get_or_try_init(|| async {
                let api = build_api(&self.cache, self.hf_token.as_ref()).map_err(|error| {
                    Error::Tokenizer(format!(
                        "failed to set up the Hugging Face Hub client for model '{}': {}",
                        self.model_id,
                        error.as_report()
                    ))
                })?;
                let repo = api.repo(self.repo.clone());
                let info = if self.snapshot.is_some() {
                    // The hf-hub client sets no response timeout. Bound the request so a
                    // Hub that accepts but never answers cannot hang a load the cache serves.
                    let timeout = metadata_timeout();
                    tokio::time::timeout(timeout, repo.info())
                        .await
                        .map_err(|_| anyhow::anyhow!("no response within {timeout:?}"))
                        .and_then(|info| info.map_err(anyhow::Error::from))
                } else {
                    repo.info().await.map_err(anyhow::Error::from)
                };
                let info = match info {
                    Ok(info) => info,
                    Err(error) if self.snapshot.is_some() => {
                        warn!(
                            "failed to list model '{}' on the Hub, so files missing from its \
                             cached snapshot are treated as absent: {}",
                            self.model_id,
                            error.as_report()
                        );
                        return Ok(Err(error.to_report_string()));
                    }
                    Err(error) => {
                        return Err(Error::Tokenizer(format!(
                            "failed to fetch model '{}' at revision '{}': {}",
                            self.model_id,
                            self.repo.revision(),
                            error.as_report()
                        )));
                    }
                };
                Ok(Ok(RepoListing {
                    repo,
                    commit: info.sha,
                    siblings: info.siblings.into_iter().map(|sibling| sibling.rfilename).collect(),
                }))
            })
            .await
            .map(|listing| listing.as_ref().ok())
    }

    /// Why the repo listing failed, when the cached snapshot stood in for it.
    fn listing_error(&self) -> Option<&str> {
        self.listing.get()?.as_ref().err().map(String::as_str)
    }

    /// Download `filename`, which `listing` holds, at the listed commit.
    ///
    /// While another process downloads the same file, hf-hub gives up on its lock after
    /// 5 s. Like `huggingface_hub`, keep waiting instead: the lock is released once that
    /// process finishes or dies.
    async fn download(&self, listing: &RepoListing, filename: &str) -> anyhow::Result<PathBuf> {
        loop {
            match self.download_once(listing, filename).await {
                Err(error)
                    if matches!(error.downcast_ref(), Some(ApiError::LockAcquisition(_))) =>
                {
                    warn!(
                        "another process is downloading '{filename}' for model '{}', waiting \
                         for it: {}",
                        self.model_id,
                        error.as_report()
                    );
                }
                result => return result,
            }
        }
    }

    async fn download_once(
        &self,
        listing: &RepoListing,
        filename: &str,
    ) -> anyhow::Result<PathBuf> {
        if self.snapshot.is_none() {
            return Ok(listing.repo.get(filename).await?);
        }
        // As for the listing, bound the file's metadata request so a stalled Hub fails
        // here. hf-hub reports the transfer's start after that request and before it
        // spawns chunk tasks, which dropping the download would orphan, so the deadline
        // ends there and the body transfer stays unbounded, as on a load without a cache.
        let started = Arc::new(Notify::new());
        let download =
            listing.repo.download_with_progress(filename, TransferStarted(started.clone()));
        tokio::pin!(download);
        let timeout = metadata_timeout();
        tokio::select! {
            result = &mut download => return Ok(result?),
            () = started.notified() => {}
            () = tokio::time::sleep(timeout) => anyhow::bail!("no response within {timeout:?}"),
        }
        Ok(download.await?)
    }

    /// The directory of markers `huggingface_hub` reads as "`commit` has no `<file>`".
    fn no_exist_dir(&self, commit: &str) -> PathBuf {
        self.cache.path().join(self.repo.folder_name()).join(".no_exist").join(commit)
    }
}

/// Signals when hf-hub starts a download's body transfer.
#[derive(Clone)]
struct TransferStarted(Arc<Notify>);

impl Progress for TransferStarted {
    async fn init(&mut self, _size: usize, _filename: &str) {
        self.0.notify_one();
    }

    async fn update(&mut self, _size: usize) {}

    async fn finish(&mut self) {}
}

/// How long a cached load waits for a Hub metadata request (the listing, or a file's
/// request before its transfer starts), like `huggingface_hub`: `HF_HUB_ETAG_TIMEOUT` seconds, 10 when
/// unset or 0.
fn metadata_timeout() -> Duration {
    Duration::from_secs(
        std::env::var("HF_HUB_ETAG_TIMEOUT")
            .ok()
            .and_then(|secs| secs.parse().ok())
            .filter(|&secs| secs != 0)
            .unwrap_or(10),
    )
}

/// Resolve the commit of `repo`'s revision whose snapshot is cached.
fn cached_commit(cache: &Cache, repo: &Repo) -> Option<String> {
    // hf-hub 0.5 looks up refs even for commit SHAs; Python caches have no such ref.
    let commit = if repo.revision().len() == 40
        && repo.revision().bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        repo.revision().to_string()
    } else {
        let ref_path = cache.path().join(repo.folder_name()).join("refs").join(repo.revision());
        std::fs::read_to_string(ref_path).ok()?
    };
    cache.repo(repo.clone()).pointer_path(&commit).is_dir().then_some(commit)
}

fn is_hf_hub_offline() -> bool {
    std::env::var("HF_HUB_OFFLINE").is_ok_and(|value| {
        matches!(
            value.to_ascii_uppercase().as_str(),
            "1" | "ON" | "YES" | "TRUE"
        )
    })
}

/// Like `huggingface_hub`, an explicit token wins over `HF_TOKEN`, which wins
/// over the stored login token that `ApiBuilder::from_env` reads.
fn build_api(cache: &Cache, hf_token: Option<&HfToken>) -> anyhow::Result<Api> {
    let mut builder =
        ApiBuilder::from_env().with_cache_dir(cache.path().clone()).with_progress(true);
    let token = match hf_token {
        Some(HfToken(token)) => Some(token.clone()),
        None => std::env::var(HF_TOKEN_ENV).ok().filter(|token| !token.is_empty()),
    };
    if let Some(token) = token {
        builder = builder.with_token(Some(token));
    }
    Ok(builder.build()?)
}

fn local_file_if_exists(dir: &Path, filename: &str) -> Option<PathBuf> {
    let path = dir.join(filename);
    path.is_file().then_some(path)
}

/// Find a file directly in `dir` whose name matches `predicate`.
fn find_in_dir(dir: &Path, predicate: impl Fn(&str) -> bool) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .find(|path| path.file_name().and_then(|name| name.to_str()).is_some_and(&predicate))
}

/// The file names at the root of a snapshot directory, in the order of the repo listing.
fn snapshot_root_files(snapshot: &Path) -> BTreeSet<String> {
    std::fs::read_dir(snapshot)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|file_type| !file_type.is_dir()))
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect()
}

/// Returns `true` if `path` points to a tiktoken-format file (by name).
pub(super) fn is_tiktoken_file(path: &std::path::Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name == "tiktoken.model" || name.ends_with(".tiktoken"))
}

#[cfg(test)]
mod tests;
