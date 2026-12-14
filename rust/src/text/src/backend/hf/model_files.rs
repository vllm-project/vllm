// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use hf_hub::api::tokio::{Api, ApiBuilder, ApiError, ApiRepo, Progress};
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
    model_files: Arc<SourceFiles>,
    tokenizer_files: Option<Arc<SourceFiles>>,
    /// `--tokenizer` under `skip_tokenizer_init`, which loads nothing from it.
    /// Only the render fingerprint opens it.
    skipped_tokenizer: Option<(ModelSource, Option<HfToken>)>,
    config_files: Option<Arc<SourceFiles>>,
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
        let model_files = Arc::new(SourceFiles::open(model, model_required, hf_token).await?);
        // Under `skip_tokenizer_init` no tokenizer-side file is read: not the
        // tokenizer, its config, or the chat template.
        let tokenizer_files = match tokenizer {
            Some(source) if !*skip_tokenizer_init => Some(Arc::new(
                SourceFiles::open(source, RequiredFile::Tokenizer, hf_token).await?,
            )),
            _ => None,
        };
        let (tokenizer, tokenizer_config_path, chat_template_path) = if *skip_tokenizer_init {
            (None, None, None)
        } else {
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
            Some(source) => Some(Arc::new(
                SourceFiles::open(source, RequiredFile::Config, hf_token).await?,
            )),
            None => None,
        };
        let config_source = config_files.as_ref().unwrap_or(&model_files);

        let config_path = config_source.get_required("config.json").await?;
        if config_path.is_none()
            && let Some(source) = hf_config
        {
            return Err(Error::Tokenizer(format!(
                "config source '{}' at revision '{}' does not contain config.json{}",
                source.id,
                source.revision.as_deref().unwrap_or("main"),
                config_source.listing_failure().map_or_else(String::new, |error| format!(
                    " in its cached snapshot, and listing it on the Hub failed: {error}"
                )),
            )));
        }

        Ok(Self {
            tokenizer,
            tokenizer_config_path,
            generation_config_path: config_source.get_optional("generation_config.json").await?,
            preprocessor_config_path: model_files.get_optional("preprocessor_config.json").await?,
            video_preprocessor_config_path: model_files
                .get_optional("video_preprocessor_config.json")
                .await?,
            processor_config_path: model_files.get_optional("processor_config.json").await?,
            chat_template_path,
            config_path,
            config_temp_path: None,
            model_files,
            tokenizer_files,
            skipped_tokenizer: sources
                .tokenizer
                .clone()
                .filter(|_| *skip_tokenizer_init)
                .map(|source| (source, hf_token.cloned())),
            config_files,
        })
    }

    /// Resolve the fixed inventory of files that a render fingerprint hashes.
    ///
    /// The loader only materializes the files it needs. A fingerprint includes
    /// every file of the shared inventory that the source provides, so that
    /// independent frontends compare the same inputs. A file the Hub lists but
    /// fails to serve is an error, not an absent file.
    pub async fn fingerprint_files(&self) -> Result<BTreeMap<String, Option<PathBuf>>> {
        const TOKENIZER_FILES: &[&str] = &[
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "vocab.txt",
            "tokenizer.model",
            "spiece.model",
            "sentencepiece.bpe.model",
            "spm.model",
            "tekken.json",
            "tiktoken.model",
            "chat_template.jinja",
            "chat_template.json",
        ];
        const CONFIG_FILES: &[&str] = &["config.json", "params.json"];
        const PROCESSOR_FILES: &[&str] = &[
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "processor_config.json",
        ];

        let skipped_tokenizer_files = match &self.skipped_tokenizer {
            Some((source, hf_token)) => {
                Some(SourceFiles::open(source, RequiredFile::Nothing, hf_token.as_ref()).await?)
            }
            None => None,
        };
        let tokenizer_files = (self.tokenizer_files.as_deref())
            .or(skipped_tokenizer_files.as_ref())
            .unwrap_or(&self.model_files);
        let config_files = self.config_files.as_deref().unwrap_or(&self.model_files);

        let mut files = BTreeMap::new();
        add_fingerprint_files(&mut files, tokenizer_files, TOKENIZER_FILES).await?;
        add_fingerprint_files(&mut files, config_files, CONFIG_FILES).await?;
        add_fingerprint_files(&mut files, &self.model_files, PROCESSOR_FILES).await?;
        let extra_files = tokenizer_files.fingerprint_extra_files().await?;
        add_fingerprint_files(
            &mut files,
            tokenizer_files,
            &extra_files.iter().map(String::as_str).collect::<Vec<_>>(),
        )
        .await?;
        Ok(files)
    }
}

async fn add_fingerprint_files(
    files: &mut BTreeMap<String, Option<PathBuf>>,
    source: &SourceFiles,
    names: &[&str],
) -> Result<()> {
    for name in names {
        files.insert((*name).to_string(), source.get_required(name).await?);
    }
    Ok(())
}

/// Whether a render fingerprint hashes `name` although its name is not fixed:
/// a versioned SentencePiece model, a tiktoken file, or a chat template.
fn is_fingerprint_extra_file(name: &str) -> bool {
    let root_file = !name.contains('/');
    (root_file
        && (name.strip_prefix("tokenizer.model.v").is_some_and(|suffix| {
            !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit())
        }) || name.ends_with(".tiktoken")
            || (name.ends_with(".jinja") && name != "chat_template.jinja")))
        || (name.starts_with("additional_chat_templates/") && name.ends_with(".jinja"))
}

/// The files in `dir` that [`is_fingerprint_extra_file`] selects.
fn fingerprint_extra_files_in_dir(dir: &Path) -> Result<BTreeSet<String>> {
    let list = |dir: &Path, prefix: &str| -> Result<Vec<String>> {
        let failed = |error: std::io::Error| {
            Error::Tokenizer(format!("failed to list {}: {error}", dir.display()))
        };
        let mut names = Vec::new();
        for entry in std::fs::read_dir(dir).map_err(failed)? {
            let entry = entry.map_err(failed)?;
            if entry.path().is_file()
                && let Some(name) = entry.file_name().to_str()
            {
                names.push(format!("{prefix}{name}"));
            }
        }
        Ok(names)
    };
    let mut names = list(dir, "")?;
    let additional_templates = dir.join("additional_chat_templates");
    if additional_templates.is_dir() {
        names.extend(list(&additional_templates, "additional_chat_templates/")?);
    }
    Ok(names.into_iter().filter(|name| is_fingerprint_extra_file(name)).collect())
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
#[derive(Debug)]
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
#[derive(Debug)]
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
#[derive(Debug)]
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

    /// The files without a fixed name that a render fingerprint hashes. A Hub
    /// repo is listed, so a partial snapshot names the same files as a full
    /// one; the snapshot stands in when the Hub is offline or fails to list.
    async fn fingerprint_extra_files(&self) -> Result<BTreeSet<String>> {
        match self {
            Self::Dir(dir) => fingerprint_extra_files_in_dir(dir),
            Self::Hub(hub) => {
                let listing = if hub.offline {
                    None
                } else {
                    hub.listing().await?
                };
                match (listing, &hub.snapshot) {
                    (Some(listing), _) => Ok((listing.siblings.iter())
                        .filter(|name| is_fingerprint_extra_file(name))
                        .cloned()
                        .collect()),
                    (None, Some(snapshot)) => fingerprint_extra_files_in_dir(snapshot),
                    (None, None) => Ok(BTreeSet::new()),
                }
            }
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
            RequiredFile::Config => self.get_required("config.json").await?.is_some(),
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
                        return Ok(Err(error.to_report_string()));
                    }
                    Err(error) => {
                        return Err(Error::Tokenizer(format!(
                            "failed to fetch model '{}': {}",
                            self.model_id,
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
