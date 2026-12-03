// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use hf_hub::api::tokio::{Api, ApiBuilder, ApiRepo, Progress};
use hf_hub::{Cache, Repo, RepoType};
use serde::Serialize;
use thiserror_ext::AsReport as _;
use tokio::sync::{Notify, OnceCell};
use tracing::warn;

use super::HfOverrides;
use super::config::{HfTokenizerConfig, load_tokenizer_config};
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
                tokenizer_files.get("tokenizer_config.json", Need::Optional).await?;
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

        let config_path = config_files.get("config.json", Need::Required).await?;
        if config_path.is_none()
            && let Some(source) = hf_config
        {
            return Err(Error::Tokenizer(format!(
                "config source '{}' at revision '{}' does not contain config.json",
                source.id,
                source.revision.as_deref().unwrap_or("main"),
            )));
        }

        Ok(Self {
            tokenizer,
            tokenizer_config_path,
            generation_config_path: config_files
                .get("generation_config.json", Need::Optional)
                .await?,
            preprocessor_config_path: model_files
                .get("preprocessor_config.json", Need::Optional)
                .await?,
            video_preprocessor_config_path: model_files
                .get("video_preprocessor_config.json", Need::Optional)
                .await?,
            processor_config_path: model_files.get("processor_config.json", Need::Optional).await?,
            chat_template_path,
            config_path,
            config_temp_path: None,
        })
    }
}

fn materialize_config(
    path: Option<&Path>,
    overrides: &HfOverrides,
) -> anyhow::Result<tempfile::TempPath> {
    let mut config: serde_json::Value = match path {
        Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
        None => serde_json::json!({}),
    };
    anyhow::ensure!(config.is_object(), "HF model config must be a JSON object");
    overrides.apply(&mut config);
    let file = tempfile::Builder::new()
        .prefix("vllm-rs-hf-config-")
        .suffix(".json")
        .tempfile()?;
    serde_json::to_writer(file.as_file(), &config)?;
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
            Self::Config => "config.json",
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
    /// Fetched at most once, on the first file the cache cannot answer. `None`
    /// when listing failed and the cached snapshot stands in for it.
    listing: OnceCell<Option<RepoListing>>,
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

    /// Return the path of `filename`, or `None` when the source lacks it.
    async fn get(&self, filename: &str, need: Need) -> Result<Option<PathBuf>> {
        match self {
            Self::Dir(dir) => Ok(local_file_if_exists(dir, filename)),
            Self::Hub(hub) => hub.get(filename, need).await,
        }
    }

    /// Find a file without a fixed name: the first whose path relative to the source
    /// matches `predicate`.
    async fn find(&self, predicate: impl Fn(&str) -> bool, need: Need) -> Result<Option<PathBuf>> {
        match self {
            Self::Dir(dir) => Ok(find_in_dir(dir, predicate)),
            Self::Hub(hub) => hub.find(predicate, need).await,
        }
    }

    /// Return whether this source provides `required`.
    async fn contains(&self, required: RequiredFile) -> Result<bool> {
        Ok(match required {
            RequiredFile::Tokenizer => self.tokenizer_file().await?.is_some(),
            RequiredFile::Config => self.get("config.json", Need::Required).await?.is_some(),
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
            if let Some(path) = self.get(filename, Need::Required).await? {
                return Ok(Some(path));
            }
        }
        self.tiktoken_file(|name| name.ends_with(".tiktoken")).await
    }

    /// Find a tiktoken model file: `tiktoken.model`, or else a `*.tiktoken` file whose
    /// path relative to the source matches `bpe_file`.
    async fn tiktoken_file(&self, bpe_file: impl Fn(&str) -> bool) -> Result<Option<PathBuf>> {
        if let Some(path) = self.get("tiktoken.model", Need::Required).await? {
            return Ok(Some(path));
        }
        self.find(bpe_file, Need::Required).await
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
                     (tokenizer.json, tiktoken.model, or *.tiktoken) on Hugging Face",
                    hub.model_id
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
            && let Some(tiktoken_path) = self
                .tiktoken_file(|name| !name.contains('/') && name.ends_with(".tiktoken"))
                .await?
        {
            return Ok(TokenizerSource::Tiktoken(tiktoken_path));
        }
        Ok(TokenizerSource::HuggingFace(tokenizer_path))
    }

    /// Find the dedicated chat template file, if any.
    async fn chat_template(&self) -> Result<Option<PathBuf>> {
        for filename in ["chat_template.json", "chat_template.jinja"] {
            if let Some(path) = self.get(filename, Need::Optional).await? {
                return Ok(Some(path));
            }
        }
        // Chat templates are sometimes stored as dedicated .jinja files rather than as
        // a fixed-name config entry. Select a root-level template, keeping auxiliary
        // tokenizer templates separate.
        self.find(
            |name| !name.contains('/') && name.ends_with(".jinja"),
            Need::Optional,
        )
        .await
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
                    "failed to download '{filename}' for model '{}': {}",
                    self.model_id,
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
            std::fs::create_dir_all(&dir).and_then(|()| std::fs::File::create(dir.join(filename)))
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
            Some(_) => self.listing.get().and_then(Option::as_ref),
            None => self.listing().await?,
        };
        let filename = match listing {
            Some(listing) => listing.siblings.iter().find(|name| predicate(name)).cloned(),
            None => self.snapshot.as_deref().and_then(|snapshot| {
                snapshot_files(snapshot).into_iter().find(|name| predicate(name))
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
                let api = build_api(&self.cache, self.hf_token.as_ref())
                    .map_err(|error| Error::Tokenizer(error.to_report_string()))?;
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
                        return Ok(None);
                    }
                    Err(error) => {
                        return Err(Error::Tokenizer(format!(
                            "failed to fetch model '{}': {}",
                            self.model_id,
                            error.as_report()
                        )));
                    }
                };
                Ok(Some(RepoListing {
                    repo,
                    commit: info.sha,
                    siblings: info.siblings.into_iter().map(|sibling| sibling.rfilename).collect(),
                }))
            })
            .await
            .map(Option::as_ref)
    }

    /// Download `filename`, which `listing` holds, at the listed commit.
    async fn download(&self, listing: &RepoListing, filename: &str) -> anyhow::Result<PathBuf> {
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

/// The files under a snapshot directory as paths relative to it, in the form and
/// order of the repo listing.
fn snapshot_files(snapshot: &Path) -> BTreeSet<String> {
    let mut files = BTreeSet::new();
    let mut dirs = vec![PathBuf::new()];
    while let Some(dir) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(snapshot.join(&dir)) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = dir.join(entry.file_name());
            if entry.file_type().is_ok_and(|file_type| file_type.is_dir()) {
                dirs.push(path);
            } else if let Some(path) = path.to_str() {
                files.insert(path.to_string());
            }
        }
    }
    files
}

/// Returns `true` if `path` points to a tiktoken-format file (by name).
pub(super) fn is_tiktoken_file(path: &std::path::Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| name == "tiktoken.model" || name.ends_with(".tiktoken"))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::io::{BufRead as _, BufReader, Write as _};
    use std::net::TcpListener;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use expect_test::expect;
    use serde_json::json;
    use tempfile::tempdir;
    use thiserror_ext::AsReport as _;
    use vllm_tokenizer::{TiktokenTokenizer, Tokenizer};

    use super::{HfToken, ModelFileSources, ModelSource, ResolvedModelFiles, TokenizerSource};

    fn source(id: impl AsRef<std::ffi::OsStr>, revision: Option<&str>) -> ModelSource {
        ModelSource {
            id: id.as_ref().to_str().unwrap().to_string(),
            revision: revision.map(str::to_string),
        }
    }

    #[tokio::test]
    async fn overrides_keep_configs_alive_across_clones_and_isolate_instances() {
        let source = tempdir().unwrap();
        let original = r#"{"vocab_size":10}"#;
        fs::write(source.path().join("config.json"), original).unwrap();
        fs::write(source.path().join("tokenizer.json"), "{}").unwrap();
        let mut first =
            ResolvedModelFiles::new(source.path().to_str().unwrap(), None).await.unwrap();
        let patch = serde_json::from_value(serde_json::json!({"vocab_size":20})).unwrap();
        first.apply_overrides(&patch).unwrap();
        let first_path = first.config_path.clone().unwrap();

        let mut second = first.clone();
        second.apply_overrides(&patch).unwrap();
        let second_path = second.config_path.clone().unwrap();
        assert_ne!(first_path, second_path);

        let retained = first.clone();
        drop(first);
        assert!(first_path.exists());
        drop(second);
        assert!(!second_path.exists());
        assert!(first_path.exists());
        drop(retained);
        assert!(!first_path.exists());
        assert_eq!(
            fs::read_to_string(source.path().join("config.json")).unwrap(),
            original
        );
    }

    #[tokio::test]
    async fn resolved_model_files_prefers_absolute_local_model_dir() {
        let dir = tempdir().expect("create temp dir");
        fs::write(dir.path().join("tokenizer.json"), "{}").expect("write tokenizer");
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"tokenizer_class":"TokenizersBackend"}"#,
        )
        .expect("write tokenizer config");
        fs::write(dir.path().join("config.json"), "{}").expect("write config");

        let files = ResolvedModelFiles::new(dir.path().to_str().expect("utf8 path"), None)
            .await
            .expect("resolve local model files");

        match files.tokenizer.expect("tokenizer resolved") {
            TokenizerSource::HuggingFace(path) => {
                assert_eq!(path, dir.path().join("tokenizer.json"));
            }
            other => panic!("expected HuggingFace tokenizer, got {other:?}"),
        }
        assert_eq!(files.config_path, Some(dir.path().join("config.json")));
        assert_eq!(
            files.tokenizer_config_path,
            Some(dir.path().join("tokenizer_config.json"))
        );
    }

    #[tokio::test]
    async fn resolved_model_files_prefer_tokenizer_json_over_tekken() {
        let both = tempdir().unwrap();
        let tekken_only = tempdir().unwrap();
        for dir in [&both, &tekken_only] {
            fs::write(dir.path().join("tekken.json"), "{}").unwrap();
            fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
        }
        fs::write(both.path().join("tokenizer.json"), "{}").unwrap();

        let resolve = |dir: &std::path::Path| {
            let dir = dir.to_str().unwrap().to_owned();
            async move { ResolvedModelFiles::new(&dir, None).await.unwrap().tokenizer }
        };
        match resolve(both.path()).await {
            Some(TokenizerSource::HuggingFace(path)) => {
                assert_eq!(path, both.path().join("tokenizer.json"));
            }
            other => panic!("expected HuggingFace tokenizer, got {other:?}"),
        }
        match resolve(tekken_only.path()).await {
            Some(TokenizerSource::Tekken(path)) => {
                assert_eq!(path, tekken_only.path().join("tekken.json"));
            }
            other => panic!("expected Tekken tokenizer, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn resolved_model_files_read_each_group_from_its_source() {
        let dirs = ["model", "tokenizer", "config"].map(|_| tempdir().unwrap());
        for dir in &dirs {
            for file in [
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "config.json",
                "generation_config.json",
                "preprocessor_config.json",
                "video_preprocessor_config.json",
                "processor_config.json",
            ] {
                fs::write(dir.path().join(file), "{}").unwrap();
            }
        }
        let [model, tokenizer, config] = &dirs;

        let files = ResolvedModelFiles::from_sources(&ModelFileSources {
            model: source(model.path(), None),
            tokenizer: Some(source(tokenizer.path(), None)),
            hf_config: Some(source(config.path(), None)),
            skip_tokenizer_init: false,
            hf_token: None,
        })
        .await
        .unwrap();

        let origin = |path: Option<&std::path::Path>| {
            let dir = path.unwrap().parent().unwrap();
            ["model", "tokenizer", "config"][dirs.iter().position(|d| d.path() == dir).unwrap()]
        };
        let origins = [
            (
                "tokenizer",
                files.tokenizer.as_ref().map(TokenizerSource::path),
            ),
            ("tokenizer_config", files.tokenizer_config_path.as_deref()),
            ("chat_template", files.chat_template_path.as_deref()),
            ("config", files.config_path.as_deref()),
            ("generation_config", files.generation_config_path.as_deref()),
            (
                "preprocessor_config",
                files.preprocessor_config_path.as_deref(),
            ),
            (
                "video_preprocessor_config",
                files.video_preprocessor_config_path.as_deref(),
            ),
            ("processor_config", files.processor_config_path.as_deref()),
        ]
        .map(|(name, path)| format!("{name}: {}\n", origin(path)))
        .concat();
        expect_test::expect![[r#"
            tokenizer: tokenizer
            tokenizer_config: tokenizer
            chat_template: tokenizer
            config: config
            generation_config: config
            preprocessor_config: model
            video_preprocessor_config: model
            processor_config: model
        "#]]
        .assert_eq(&origins);
    }

    #[tokio::test]
    async fn model_without_tokenizer_resolves_with_tokenizer_and_config_sources() {
        let model = tempdir().unwrap();
        fs::write(model.path().join("model.gguf"), "").unwrap();
        let tokenizer = tempdir().unwrap();
        fs::write(tokenizer.path().join("tokenizer.json"), "{}").unwrap();
        fs::write(tokenizer.path().join("config.json"), "{}").unwrap();

        let error =
            ResolvedModelFiles::new(model.path().to_str().unwrap(), None).await.unwrap_err();
        let message = thiserror_ext::AsReport::as_report(&error).to_string();
        assert!(
            message.contains("does not contain a supported tokenizer file"),
            "{message}"
        );

        let files = ResolvedModelFiles::from_sources(&ModelFileSources {
            model: source(model.path(), None),
            tokenizer: Some(source(tokenizer.path(), None)),
            hf_config: Some(source(tokenizer.path(), None)),
            skip_tokenizer_init: false,
            hf_token: None,
        })
        .await
        .unwrap();
        assert_eq!(
            files.tokenizer.unwrap().path(),
            tokenizer.path().join("tokenizer.json")
        );
        assert_eq!(
            files.config_path,
            Some(tokenizer.path().join("config.json"))
        );
    }

    #[tokio::test]
    async fn only_explicit_config_source_requires_config_json() {
        let model = tempdir().unwrap();
        fs::write(model.path().join("tokenizer.json"), "{}").unwrap();
        let files = ResolvedModelFiles::new(model.path().to_str().unwrap(), None).await.unwrap();
        assert_eq!(files.config_path, None);

        let error = ResolvedModelFiles::from_sources(&ModelFileSources {
            model: source(model.path(), None),
            tokenizer: None,
            hf_config: Some(source(model.path(), Some("release"))),
            skip_tokenizer_init: false,
            hf_token: None,
        })
        .await
        .unwrap_err();
        let message = thiserror_ext::AsReport::as_report(&error).to_string();
        assert!(
            message.contains("at revision 'release' does not contain config.json"),
            "{message}"
        );
    }

    #[test]
    fn cached_commit_respects_branch_tag_and_commit_revisions() {
        let dir = tempdir().unwrap();
        let cache = hf_hub::Cache::new(dir.path().to_path_buf());
        let model = "test/model";
        let main_sha = "a".repeat(40);
        let pinned_sha = "b".repeat(40);
        for (revision, sha) in [("main", &main_sha), ("release/v1", &pinned_sha)] {
            let repo =
                hf_hub::Repo::with_revision(model.into(), hf_hub::RepoType::Model, revision.into());
            cache.repo(repo.clone()).create_ref(sha).unwrap();
            let snapshot = dir.path().join(repo.folder_name()).join("snapshots").join(sha);
            fs::create_dir_all(&snapshot).unwrap();
        }
        for (revision, expected_sha) in [
            ("main", Some(&main_sha)),
            ("release/v1", Some(&pinned_sha)),
            (pinned_sha.as_str(), Some(&pinned_sha)),
            ("missing", None),
        ] {
            let repo =
                hf_hub::Repo::with_revision(model.into(), hf_hub::RepoType::Model, revision.into());
            assert_eq!(super::cached_commit(&cache, &repo).as_ref(), expected_sha);
        }
    }

    #[tokio::test]
    async fn offline_resolution_uses_hub_cache_and_reports_cache_misses() {
        const CHILD: &str = "VLLM_TEST_HF_OFFLINE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let files = ResolvedModelFiles::new("test/model", Some("release")).await.unwrap();
            let cache = PathBuf::from(std::env::var_os("HF_HUB_CACHE").unwrap());
            assert_eq!(
                files.tokenizer.as_ref().unwrap().path(),
                cache.join("models--test--model/snapshots/commit/tokenizer.json")
            );
            let error = ResolvedModelFiles::new("test/model", Some("missing")).await.unwrap_err();
            let message = thiserror_ext::AsReport::as_report(&error).to_string();
            assert!(message.contains("HF_HUB_OFFLINE is enabled"), "{message}");
            assert!(message.contains("revision 'missing'"), "{message}");

            // A weights-only snapshot serves the model once tokenizer and config come from elsewhere.
            let sources = ModelFileSources {
                model: source("test/weights", Some("release")),
                tokenizer: Some(source("test/model", Some("release"))),
                hf_config: Some(source("test/config", Some("release"))),
                skip_tokenizer_init: false,
                hf_token: None,
            };
            let files = ResolvedModelFiles::from_sources(&sources).await.unwrap();
            assert_eq!(
                files.tokenizer.as_ref().unwrap().path(),
                cache.join("models--test--model/snapshots/commit/tokenizer.json")
            );
            assert_eq!(
                files.config_path,
                Some(cache.join("models--test--config/snapshots/commit/config.json"))
            );
            let error = ResolvedModelFiles::from_sources(&ModelFileSources {
                hf_config: Some(source("test/model", Some("release"))),
                ..sources
            })
            .await
            .unwrap_err();
            let message = thiserror_ext::AsReport::as_report(&error).to_string();
            assert!(message.contains("has no config.json in cache"), "{message}");
            return;
        }

        // Isolate environment variables from other tests and Tokio worker threads.
        let dir = tempdir().unwrap();
        let cache = dir.path().join("hub-cache");
        for (repo, file) in [
            ("models--test--model", "tokenizer.json"),
            ("models--test--weights", "model.gguf"),
            ("models--test--config", "config.json"),
        ] {
            let repo = cache.join(repo);
            fs::create_dir_all(repo.join("refs")).unwrap();
            fs::create_dir_all(repo.join("snapshots/commit")).unwrap();
            fs::write(repo.join("refs/release"), "commit").unwrap();
            fs::write(repo.join("snapshots/commit").join(file), "{}").unwrap();
        }
        for value in ["1", "ON", "yes", "True"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "backend::hf::model_files::tests::offline_resolution_uses_hub_cache_and_reports_cache_misses", "--nocapture"])
                .env(CHILD, "1")
                .env("HF_HOME", dir.path().join("hf-home"))
                .env("HF_HUB_CACHE", &cache)
                .env("HF_HUB_OFFLINE", value)
                .env("HF_ENDPOINT", "http://127.0.0.1:1")
                .output().unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    /// The commit the mock Hub serves `test/model` at.
    const COMMIT: &str = "cccccccccccccccccccccccccccccccccccccccc";
    const HUB_CHILD: &str = "VLLM_TEST_HUB_CHILD";

    /// Write a snapshot of `test/model` at [`COMMIT`] holding `files` to the HF cache
    /// under `dir`, referenced by `refs/main`, and return the repo's cache directory.
    fn hub_cache(dir: &Path, files: &[&str]) -> PathBuf {
        let repo_cache = dir.join("hub-cache/models--test--model");
        fs::create_dir_all(repo_cache.join("refs")).unwrap();
        fs::write(repo_cache.join("refs/main"), COMMIT).unwrap();
        for file in files {
            let path = repo_cache.join("snapshots").join(COMMIT).join(file);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, "{}").unwrap();
        }
        repo_cache
    }

    /// The `.no_exist` markers recorded for [`COMMIT`].
    fn markers(repo_cache: &Path) -> Vec<String> {
        let Ok(entries) = fs::read_dir(repo_cache.join(".no_exist").join(COMMIT)) else {
            return Vec::new();
        };
        let mut markers = entries
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        markers.sort();
        markers
    }

    /// How the mock Hub fails requests for a listed file.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Fault {
        /// Answer 503.
        Unavailable,
        /// Accept the request and never answer.
        Stall,
    }

    /// A Hub serving `test/model` at `main` and [`COMMIT`] that counts each request.
    struct MockHub {
        endpoint: String,
        requests: Arc<Mutex<BTreeMap<String, usize>>>,
    }

    impl MockHub {
        /// Serve `siblings`, each holding `{}`, and fail requests for the files in `faults`.
        fn serve(
            siblings: &'static [&'static str],
            faults: &'static [(&'static str, Fault)],
        ) -> Self {
            let siblings_json = siblings.iter().map(|name| json!({ "rfilename": name }));
            let listing =
                json!({ "sha": COMMIT, "siblings": siblings_json.collect::<Vec<_>>() }).to_string();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let requests = Arc::<Mutex<BTreeMap<String, usize>>>::default();
            std::thread::spawn({
                let requests = requests.clone();
                move || {
                    let mut stalled = Vec::new();
                    for stream in listener.incoming() {
                        let stream = stream.unwrap();
                        let mut reader = BufReader::new(&stream);
                        let mut request_line = String::new();
                        reader.read_line(&mut request_line).unwrap();
                        loop {
                            let mut line = String::new();
                            reader.read_line(&mut line).unwrap();
                            if line.trim_end().is_empty() {
                                break;
                            }
                        }
                        let path =
                            request_line.split(' ').nth(1).unwrap().replace(COMMIT, "<commit>");
                        *requests.lock().unwrap().entry(path.clone()).or_default() += 1;
                        let revisions = ["main", "<commit>"];
                        let file = revisions
                            .iter()
                            .find_map(|revision| {
                                path.strip_prefix(&format!("/test/model/resolve/{revision}/"))
                            })
                            .filter(|file| siblings.contains(file));
                        let fault = file.and_then(|file| {
                            faults.iter().find(|(name, _)| *name == file).map(|(_, fault)| *fault)
                        });
                        if fault == Some(Fault::Stall) {
                            stalled.push(stream);
                            continue;
                        }
                        let (status, headers, body) = if revisions.iter().any(|revision| {
                            path == format!("/api/models/test/model/revision/{revision}")
                        }) {
                            ("200 OK", String::new(), listing.as_str())
                        } else {
                            match file {
                                Some(_) if fault == Some(Fault::Unavailable) => {
                                    ("503 Service Unavailable", String::new(), "")
                                }
                                Some(file) => (
                                    "200 OK",
                                    format!(
                                        "etag: \"{}\"\r\nx-repo-commit: {COMMIT}\r\n\
                                         content-range: bytes 0-1/2\r\n",
                                        file.replace('/', "-")
                                    ),
                                    "{}",
                                ),
                                None => ("404 Not Found", String::new(), ""),
                            }
                        };
                        let response = format!(
                            "HTTP/1.1 {status}\r\n{headers}content-length: {}\r\n\
                             connection: close\r\n\r\n{body}",
                            body.len()
                        );
                        (&stream).write_all(response.as_bytes()).unwrap();
                    }
                }
            });
            Self { endpoint, requests }
        }

        /// Take the requests counted so far, by path with the commit as `<commit>`.
        fn take_requests(&self) -> BTreeMap<String, usize> {
            std::mem::take(&mut self.requests.lock().unwrap())
        }
    }

    /// Resolve `test/model` once in a child process of test `test`, which must start
    /// with [`hub_child`], with the HF cache under `dir` and the Hub at `endpoint`.
    /// Return the files the child resolved.
    fn resolve_in_child(test: &str, dir: &Path, endpoint: &str, envs: &[(&str, &str)]) -> String {
        // Isolate environment variables from other tests and Tokio worker threads.
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!("backend::hf::model_files::tests::{test}"),
                "--nocapture",
            ])
            .env(HUB_CHILD, "1")
            .env("HF_HOME", dir.join("hf-home"))
            .env("HF_HUB_CACHE", dir.join("hub-cache"))
            .env("HF_ENDPOINT", endpoint)
            .env_remove("HF_TOKEN")
            .env_remove("HF_HUB_OFFLINE")
            // Reach the mock Hub directly under a proxy configured for the test run.
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost")
            .envs(envs.iter().copied())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        stdout
            .lines()
            .filter_map(|line| line.strip_prefix("resolved: "))
            .map(|line| format!("{line}\n"))
            .collect()
    }

    /// In a child process of [`resolve_in_child`], resolve `test/model` and print the
    /// files found, relative to the snapshot at [`COMMIT`], or the error. Return whether
    /// this is one.
    async fn hub_child() -> bool {
        if std::env::var_os(HUB_CHILD).is_none() {
            return false;
        }
        // Fail rather than hang on a Hub that never answers.
        let files = tokio::time::timeout(
            Duration::from_secs(30),
            ResolvedModelFiles::new("test/model", None),
        )
        .await
        .unwrap();
        let files = match files {
            Ok(files) => files,
            Err(error) => {
                println!("resolved: error: {}", error.as_report());
                return true;
            }
        };
        let snapshot = PathBuf::from(std::env::var_os("HF_HUB_CACHE").unwrap())
            .join("models--test--model/snapshots")
            .join(COMMIT);
        let resolved = [
            (
                "tokenizer",
                files.tokenizer.as_ref().map(TokenizerSource::path),
            ),
            ("tokenizer_config", files.tokenizer_config_path.as_deref()),
            ("chat_template", files.chat_template_path.as_deref()),
            ("config", files.config_path.as_deref()),
            ("generation_config", files.generation_config_path.as_deref()),
            (
                "preprocessor_config",
                files.preprocessor_config_path.as_deref(),
            ),
            (
                "video_preprocessor_config",
                files.video_preprocessor_config_path.as_deref(),
            ),
            ("processor_config", files.processor_config_path.as_deref()),
        ]
        .into_iter()
        .filter_map(|(field, path)| Some((field, path?.strip_prefix(&snapshot).unwrap())));
        for (field, path) in resolved {
            println!("resolved: {field}: {}", path.display());
        }
        true
    }

    #[tokio::test]
    async fn partial_hub_cache_fetches_missing_files_at_the_cached_commit() {
        if hub_child().await {
            return;
        }
        // A cache as Python's `AutoTokenizer` leaves it: the snapshot lacks
        // `tokenizer_config.json` and `generation_config.json`, with a `.no_exist`
        // marker for a file it probed.
        let dir = tempdir().unwrap();
        let repo_cache = hub_cache(dir.path(), &["tokenizer.json", "config.json"]);
        let no_exist = repo_cache.join(".no_exist").join(COMMIT);
        fs::create_dir_all(&no_exist).unwrap();
        fs::write(no_exist.join("chat_template.jinja"), "").unwrap();
        let hub = MockHub::serve(
            &[
                "audio_tokenizer/chat_template.jinja",
                "config.json",
                "generation_config.json",
                "model.safetensors",
                "template.jinja",
                "tokenizer.json",
                "tokenizer_config.json",
            ],
            &[],
        );
        let resolve = || {
            resolve_in_child(
                "partial_hub_cache_fetches_missing_files_at_the_cached_commit",
                dir.path(),
                &hub.endpoint,
                &[],
            )
        };

        // The first load lists the repo once, downloads each missing file from the
        // cached commit, and records the files the listing proves absent.
        let resolved = resolve();
        expect![[r#"
            tokenizer: tokenizer.json
            tokenizer_config: tokenizer_config.json
            chat_template: template.jinja
            config: config.json
            generation_config: generation_config.json
        "#]]
        .assert_eq(&resolved);
        expect![[r#"
            {
                "/api/models/test/model/revision/<commit>": 1,
                "/test/model/resolve/<commit>/generation_config.json": 2,
                "/test/model/resolve/<commit>/template.jinja": 2,
                "/test/model/resolve/<commit>/tokenizer_config.json": 2,
            }
        "#]]
        .assert_debug_eq(&hub.take_requests());
        expect![[r#"
            [
                "chat_template.jinja",
                "chat_template.json",
                "preprocessor_config.json",
                "processor_config.json",
                "video_preprocessor_config.json",
            ]
        "#]]
        .assert_debug_eq(&markers(&repo_cache));
        // The second load is answered by the cache alone.
        assert_eq!(resolve(), resolved);
        assert_eq!(hub.take_requests(), BTreeMap::new());
    }

    #[tokio::test]
    async fn hub_tiktoken_file_in_a_subdirectory_resolves_from_the_cache() {
        if hub_child().await {
            return;
        }
        let dir = tempdir().unwrap();
        let hub = MockHub::serve(&["config.json", "vocab/model.tiktoken"], &[]);
        let resolve = || {
            resolve_in_child(
                "hub_tiktoken_file_in_a_subdirectory_resolves_from_the_cache",
                dir.path(),
                &hub.endpoint,
                &[],
            )
        };

        // A cold load finds the tiktoken file through the listing, and the cached load
        // finds it in the snapshot.
        let resolved = resolve();
        expect![[r#"
            tokenizer: vocab/model.tiktoken
            config: config.json
        "#]]
        .assert_eq(&resolved);
        expect![[r#"
            {
                "/api/models/test/model/revision/main": 1,
                "/test/model/resolve/main/config.json": 2,
                "/test/model/resolve/main/vocab/model.tiktoken": 2,
            }
        "#]]
        .assert_debug_eq(&hub.take_requests());
        assert_eq!(resolve(), resolved);
        assert_eq!(hub.take_requests(), BTreeMap::new());
    }

    #[tokio::test]
    async fn hub_listing_selects_a_cached_file_without_downloading_it() {
        if hub_child().await {
            return;
        }
        let dir = tempdir().unwrap();
        let files = &[
            "config.json",
            "template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
        ];
        hub_cache(dir.path(), files);
        let hub = MockHub::serve(files, &[]);

        // The missing `chat_template.json` makes the load list the repo, and the listing
        // then selects `template.jinja`, which the snapshot already holds. No download
        // precedes it, so hf-hub has no `refs/<commit>` that would find it in the cache.
        expect![[r#"
            tokenizer: tokenizer.json
            tokenizer_config: tokenizer_config.json
            chat_template: template.jinja
            config: config.json
        "#]]
        .assert_eq(&resolve_in_child(
            "hub_listing_selects_a_cached_file_without_downloading_it",
            dir.path(),
            &hub.endpoint,
            &[],
        ));
        expect![[r#"
            {
                "/api/models/test/model/revision/<commit>": 1,
            }
        "#]]
        .assert_debug_eq(&hub.take_requests());
    }

    #[tokio::test]
    async fn partial_hub_cache_treats_a_failed_optional_download_as_absent() {
        if hub_child().await {
            return;
        }
        let dir = tempdir().unwrap();
        let repo_cache = hub_cache(dir.path(), &["tokenizer.json", "config.json"]);
        let hub = MockHub::serve(
            &["config.json", "generation_config.json", "tokenizer.json"],
            &[("generation_config.json", Fault::Unavailable)],
        );

        expect![[r#"
            tokenizer: tokenizer.json
            config: config.json
        "#]]
        .assert_eq(&resolve_in_child(
            "partial_hub_cache_treats_a_failed_optional_download_as_absent",
            dir.path(),
            &hub.endpoint,
            &[],
        ));
        expect![[r#"
            {
                "/api/models/test/model/revision/<commit>": 1,
                "/test/model/resolve/<commit>/generation_config.json": 1,
            }
        "#]]
        .assert_debug_eq(&hub.take_requests());
        // Nothing proved `generation_config.json` absent, so it gets no marker.
        expect![[r#"
            [
                "chat_template.jinja",
                "chat_template.json",
                "preprocessor_config.json",
                "processor_config.json",
                "tokenizer_config.json",
                "video_preprocessor_config.json",
            ]
        "#]]
        .assert_debug_eq(&markers(&repo_cache));
    }

    #[tokio::test]
    async fn partial_hub_cache_treats_a_stalled_optional_file_as_absent() {
        if hub_child().await {
            return;
        }
        let dir = tempdir().unwrap();
        let repo_cache = hub_cache(dir.path(), &["tokenizer.json", "config.json"]);
        // The Hub answers the listing but never answers for `generation_config.json`.
        let hub = MockHub::serve(
            &["config.json", "generation_config.json", "tokenizer.json"],
            &[("generation_config.json", Fault::Stall)],
        );

        expect![[r#"
            tokenizer: tokenizer.json
            config: config.json
        "#]]
        .assert_eq(&resolve_in_child(
            "partial_hub_cache_treats_a_stalled_optional_file_as_absent",
            dir.path(),
            &hub.endpoint,
            &[("HF_HUB_ETAG_TIMEOUT", "1")],
        ));
        expect![[r#"
            {
                "/api/models/test/model/revision/<commit>": 1,
                "/test/model/resolve/<commit>/generation_config.json": 1,
            }
        "#]]
        .assert_debug_eq(&hub.take_requests());
        assert!(!markers(&repo_cache).contains(&"generation_config.json".to_string()));
    }

    #[tokio::test]
    async fn partial_hub_cache_fails_when_the_listed_tokenizer_fails_to_download() {
        if hub_child().await {
            return;
        }
        // Without the failure the load would select `tokenizer.json`, so it must not fall
        // back to the cached `tekken.json`.
        let dir = tempdir().unwrap();
        hub_cache(dir.path(), &["tekken.json", "config.json"]);
        let hub = MockHub::serve(
            &["config.json", "tekken.json", "tokenizer.json"],
            &[("tokenizer.json", Fault::Unavailable)],
        );

        let resolved = resolve_in_child(
            "partial_hub_cache_fails_when_the_listed_tokenizer_fails_to_download",
            dir.path(),
            &hub.endpoint,
            &[],
        );
        assert!(
            resolved.contains("failed to download 'tokenizer.json' for model 'test/model'"),
            "{resolved}"
        );
    }

    #[tokio::test]
    async fn hub_tiktoken_tokenizer_class_ignores_a_nested_bpe_file() {
        if hub_child().await {
            return;
        }
        // A tiktoken `tokenizer_class` loads a BPE file beside `tokenizer.json`, not one
        // in a subdirectory.
        let dir = tempdir().unwrap();
        let files = &[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab/model.tiktoken",
        ];
        let repo_cache = hub_cache(dir.path(), files);
        fs::write(
            repo_cache.join("snapshots").join(COMMIT).join("tokenizer_config.json"),
            r#"{"tokenizer_class": "TikTokenTokenizer"}"#,
        )
        .unwrap();
        let hub = MockHub::serve(files, &[]);
        let resolve = || {
            resolve_in_child(
                "hub_tiktoken_tokenizer_class_ignores_a_nested_bpe_file",
                dir.path(),
                &hub.endpoint,
                &[],
            )
        };

        // The first load finds no root BPE file in the listing, and the second, answered
        // by the cache alone, finds none in the snapshot.
        let resolved = resolve();
        expect![[r#"
            tokenizer: tokenizer.json
            tokenizer_config: tokenizer_config.json
            config: config.json
        "#]]
        .assert_eq(&resolved);
        expect![[r#"
            {
                "/api/models/test/model/revision/<commit>": 1,
            }
        "#]]
        .assert_debug_eq(&hub.take_requests());
        assert_eq!(resolve(), resolved);
        assert_eq!(hub.take_requests(), BTreeMap::new());
    }

    #[tokio::test]
    async fn partial_hub_cache_loads_when_the_hub_is_unreachable() {
        if hub_child().await {
            return;
        }
        let dir = tempdir().unwrap();
        let repo_cache = hub_cache(dir.path(), &["tokenizer.json", "config.json"]);
        // A Hub that refuses connections, and one that accepts them (the kernel completes
        // the handshake) but never responds.
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        for endpoint in [
            "http://127.0.0.1:1".to_string(),
            format!("http://{}", silent.local_addr().unwrap()),
        ] {
            let resolved = resolve_in_child(
                "partial_hub_cache_loads_when_the_hub_is_unreachable",
                dir.path(),
                &endpoint,
                &[("HF_HUB_ETAG_TIMEOUT", "1")],
            );
            assert_eq!(resolved, "tokenizer: tokenizer.json\nconfig: config.json\n");
        }
        // Nothing proved the files absent, so no `.no_exist` marker was written.
        assert!(!repo_cache.join(".no_exist").exists());
    }

    #[tokio::test]
    async fn hub_requests_send_hf_token_over_the_environment_token() {
        const CHILD: &str = "VLLM_TEST_HF_TOKEN_CHILD";
        if std::env::var_os(CHILD).is_some() {
            for hf_token in [Some(HfToken("flag-token".to_string())), None] {
                // The mock Hub answers 404, so resolution fails after the request.
                let result = ResolvedModelFiles::from_sources(&ModelFileSources {
                    model: source("test/model", None),
                    tokenizer: None,
                    hf_config: None,
                    skip_tokenizer_init: false,
                    hf_token,
                })
                .await;
                assert!(result.is_err());
            }
            return;
        }

        // Record the `Authorization` header of each Hub request.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let hub = std::thread::spawn(move || {
            (0..2)
                .map(|_| {
                    let (stream, _) = listener.accept().unwrap();
                    let mut reader = std::io::BufReader::new(&stream);
                    let mut authorization = None;
                    loop {
                        let mut line = String::new();
                        std::io::BufRead::read_line(&mut reader, &mut line).unwrap();
                        let line = line.trim_end();
                        if line.is_empty() {
                            break;
                        }
                        if let Some((name, value)) = line.split_once(':')
                            && name.eq_ignore_ascii_case("authorization")
                        {
                            authorization = Some(value.trim().to_string());
                        }
                    }
                    std::io::Write::write_all(
                        &mut &stream,
                        b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    )
                    .unwrap();
                    authorization
                })
                .collect::<Vec<_>>()
        });

        // Isolate environment variables from other tests and Tokio worker threads.
        let dir = tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "backend::hf::model_files::tests::hub_requests_send_hf_token_over_the_environment_token", "--nocapture"])
            .env(CHILD, "1")
            .env("HF_HOME", dir.path())
            .env("HF_ENDPOINT", &endpoint)
            .env("HF_TOKEN", "env-token")
            .env_remove("HF_HUB_CACHE")
            .env_remove("HF_HUB_OFFLINE")
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            hub.join().unwrap(),
            [
                Some("Bearer flag-token".to_string()),
                Some("Bearer env-token".to_string())
            ]
        );
    }

    #[tokio::test]
    #[ignore = "too slow for CI and requires network access to Hugging Face"]
    async fn tiktoken_real_kimi_k25_tokenizer_files_load_and_handle_special_tokens() {
        let files = ResolvedModelFiles::new("moonshotai/Kimi-K2.5", None)
            .await
            .expect("resolve real Kimi K2.5 model files");

        let tokenizer_path = match &files.tokenizer {
            Some(TokenizerSource::Tiktoken(path)) => path.clone(),
            other => panic!("expected tiktoken tokenizer source, got {other:?}"),
        };

        for backend in [
            TiktokenTokenizer::new_riptoken(&tokenizer_path).expect("load riptoken backend"),
            TiktokenTokenizer::new_tiktoken_rs(&tokenizer_path).expect("load tiktoken-rs backend"),
        ] {
            let think_id = backend.token_to_id("<think>").expect("resolve <think>");
            let end_think_id = backend.token_to_id("</think>").expect("resolve </think>");
            let tool_section_id = backend
                .token_to_id("<|tool_calls_section_begin|>")
                .expect("resolve tool call section marker");
            let contraction_heavy_text =
                "I'm sure it's fine, but I can't say I'd trust that it's what we'd ship.";
            let contraction_heavy_ids = backend.encode(contraction_heavy_text, false).unwrap();

            assert_eq!(
                (think_id, end_think_id, tool_section_id),
                (163606, 163607, 163595)
            );
            assert_eq!(backend.decode(&[think_id], true).unwrap(), "<think>");
            assert_eq!(backend.decode(&[end_think_id], true).unwrap(), "</think>");
            assert_eq!(
                backend.decode(&[tool_section_id], true).unwrap(),
                "<|tool_calls_section_begin|>"
            );

            // This demonstrates that we're using Kimi's custom BPE pattern.
            // With CL100K this will be 23 tokens instead.
            assert_eq!(
                contraction_heavy_ids,
                vec![
                    17172, 3287, 4643, 8201, 11, 996, 374, 8971, 3637, 20020, 8173, 473, 4643,
                    1573, 56229, 13922, 13,
                ]
            );
            assert_eq!(contraction_heavy_ids.len(), 17);
            assert_eq!(
                backend.decode(&contraction_heavy_ids, false).unwrap(),
                contraction_heavy_text
            );

            // Special-looking text that is not actually registered should fail gracefully.
            assert_eq!(backend.token_to_id("◁think▷"), None);
            assert_eq!(backend.token_to_id("<|definitely_not_registered|>"), None);
        }
    }
}
