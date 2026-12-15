// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Chat-layer multimodal media preparation.
//!
//! This module owns the multimodal path for chat requests: it extracts media
//! parts from structured chat messages, fetches them, preprocesses them
//! through the model family's `dynamo-multimodal` processor, expands rendered
//! prompt placeholders after tokenization, and builds the engine-facing
//! `MmFeatures` payload.
//!
//! Raw media stays above `vllm-text`; this module lowers it into token IDs and
//! opaque tensor payloads before the request is handed to text generation.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io::Cursor;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dynamo_multimodal::MmError;
use dynamo_multimodal::image::decode::DecodeLimits;
use dynamo_multimodal::processor::{
    DecodedMedia, Geometry, MmFamilyProcessor, Modality, ProcessedItem, Tensor, TensorData,
    TextEncoder,
};
use dynamo_multimodal::registry::{MediaSettings, ModalitySettings};
use dynamo_multimodal::video::VideoOptions;
use itertools::Either;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{Instrument as _, warn};
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::{
    MmFeatureSpec, MmFeatures, MmKwargsItem, PlaceholderRange,
};
use vllm_engine_core_client::protocol::tensor::WireTensor;
use vllm_mm_cache::{MmCacheEntry, MmProcessorShmCache};
use vllm_text::Prompt;
use vllm_text::tokenizer::{DynTokenizer, Tokenizer};
use vllm_tokenizer::parse_checkpoint_json;

use crate::error::{Error, Result, bail_multimodal, multimodal};
use crate::renderer::{MediaPartSource, RenderedPrompt};
use crate::request::{ChatContent, ChatContentPart, ChatMessage, ChatRequest};

mod cache;
mod input;
pub(crate) mod kwargs;
mod media;
pub(crate) mod models;
pub(crate) mod preprocessed;
mod registry;
mod resample;
#[cfg(test)]
pub(crate) mod tests;
mod timing;
mod video;

pub use self::input::{ImageDetail, MediaContentPart, MultimodalInput};
use self::kwargs::{Batch, ItemKwargs};
pub use self::media::SAMPLE_FPS;
use self::media::{Fetcher, MediaItem};
use self::models::Checkpoint;
pub(crate) use self::models::register_builtin;
pub use self::registry::MultimodalRegistry;
use self::timing::MM_STAGE_TARGET;
pub use self::timing::{mm_request_span, mm_timing_layer};
use self::video::FrameSampler;

/// SHM sender with the layout facts owned by each cached media entry.
pub type MmProcessorCache = MmProcessorShmCache<MmCacheItem>;

/// One request's pins on the [`MmProcessorCache`] items its media uses.
pub type MmCachePins = vllm_mm_cache::MmCachePins<MmCacheItem>;

/// One prepared media item as the SHM processor cache takes and returns it.
///
/// The item goes to SHM, and the engine receives an address item in its
/// place. The writer keeps the item's layout facts and its `keep_on_cpu`
/// fields, and the address item carries those fields too, so the frontend can
/// still return them (gRPC `prompt_media`). The engine replaces the whole
/// address item with the cached one.
#[derive(Clone, Debug)]
pub struct MmCacheItem {
    pub data: MmKwargsItem,
    pub layout: LayoutStub,
}

/// What the family's prompt layout reads of a processed item, kept so a
/// cached item still expands its placeholder; its tensors stay in the cache.
#[derive(Clone, Debug)]
pub struct LayoutStub {
    modality: Modality,
    feature_token_count: usize,
    geometry: Option<Geometry>,
}

impl LayoutStub {
    /// The layout facts of one image of `feature_token_count` feature tokens.
    pub fn image(feature_token_count: usize) -> Self {
        Self {
            modality: Modality::Image,
            feature_token_count,
            geometry: None,
        }
    }

    fn of(item: &ProcessedItem) -> Self {
        Self {
            modality: item.modality,
            feature_token_count: item.feature_token_count,
            geometry: item.geometry.clone(),
        }
    }

    fn item(&self) -> ProcessedItem {
        ProcessedItem {
            modality: self.modality,
            feature_token_count: self.feature_token_count,
            feature: Tensor {
                shape: Vec::new(),
                data: TensorData::F32(Vec::new()),
            },
            aux: Vec::new(),
            geometry: self.geometry.clone(),
        }
    }
}

/// What the writer keeps beside an item's SHM payload.
#[derive(Clone, Debug)]
pub struct MmCacheLocal {
    layout: LayoutStub,
    cpu_fields: MmKwargsItem,
}

impl MmCacheEntry for MmCacheItem {
    type Local = MmCacheLocal;
}

impl From<MmCacheItem> for (MmKwargsItem, MmCacheLocal) {
    fn from(MmCacheItem { data, layout }: MmCacheItem) -> Self {
        let cpu_fields = data
            .iter()
            .filter(|(_, elem)| elem.field.keep_on_cpu())
            .map(|(key, elem)| (key.clone(), elem.clone()))
            .collect();
        (data, MmCacheLocal { layout, cpu_fields })
    }
}

impl From<(MmKwargsItem, MmCacheLocal)> for MmCacheItem {
    fn from((mut data, local): (MmKwargsItem, MmCacheLocal)) -> Self {
        // An item sent inline already has these fields.
        for (key, elem) in local.cpu_fields {
            data.entry(key).or_insert(elem);
        }
        Self {
            data,
            layout: local.layout,
        }
    }
}

/// Which media sources a request may name besides inline data.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct MediaAccess {
    /// Hosts media URLs may name, every redirect hop included, private or
    /// loopback ones too; `None` is any public host.
    pub allowed_domains: Option<Vec<String>>,
    /// Directory whose files `file:` URLs may name; `None` refuses every
    /// `file:` URL.
    pub allowed_local_media_path: Option<PathBuf>,
}

/// Resolved multimodal support for one loaded model.
#[derive(Clone)]
pub struct MultimodalModelInfo {
    tokenizer: DynTokenizer,
    processor: Arc<dyn MmFamilyProcessor>,
    kwargs: ItemKwargs,
    /// The image placeholder id when the family's layout reads image `k` as
    /// the id `-k`: the prompt carries `-k` through layout, and the expanded
    /// prompt carries the placeholder id at each feature position.
    image_tag: Option<i32>,
    /// The sample rate the family takes audio at; decoded audio is resampled
    /// to it.
    audio_rate: Option<u32>,
    /// See [`kwargs::DmmRow::keeps_alpha`].
    keeps_alpha: bool,
    /// How the family picks a video's frames, when a lane serves its video.
    video_frames: Option<FrameSampler>,
    /// The template placeholder token of each modality a lane serves.
    placeholders: HashMap<MmModality, String>,
    /// Modalities the engine accepts for this checkpoint but no lane above
    /// serves, so requests carrying them name the Rust frontend.
    unserved_modalities: Vec<MmModality>,
    fetcher: Arc<Fetcher>,
    /// Maximum number of input items allowed per prompt for each modality:
    /// the `--limit-mm-per-prompt` count, else the model's default, else 999.
    item_limits: HashMap<MmModality, usize>,
}

/// Per-modality item-count limits configured by `--limit-mm-per-prompt`.
///
/// Modalities absent from the map default to the model's default count, else
/// 999 items.
pub type MmLimitPerPrompt = HashMap<MmModality, MmLimitSpec>;

pub use vllm_engine_core_client::protocol::multimodal::MmModality;

/// One modality's limit, in either of the two shapes Python accepts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    untagged,
    expecting = "an item count, or an object with an optional `count` field"
)]
pub enum MmLimitSpec {
    /// Legacy form: `"image": 16`
    Count(usize),

    /// Configurable form:
    /// `"video": {"count": 1, "num_frames": 32}`
    Options {
        /// Absent means the default limit, matching an absent modality.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,

        /// Preserve Python-owned options for forwarding. Never interpreted
        /// here: they size the engine's dummy-profiling encoder cache, which
        /// has no Rust counterpart.
        #[serde(flatten)]
        extra: BTreeMap<String, serde_json::Value>,
    },
}

impl MmLimitSpec {
    /// The configured item count, or `None` when the default limit applies.
    pub fn count(&self) -> Option<usize> {
        match self {
            Self::Count(count) => Some(*count),
            Self::Options { count, .. } => *count,
        }
    }
}

/// Model-repo config file locations consumed by multimodal support.
#[derive(Debug, Default, Clone, Copy)]
pub struct MultimodalConfigFiles<'a> {
    pub config: Option<&'a Path>,
    /// Shared preprocessor config (`preprocessor_config.json`), consumed by
    /// image/audio processors and used as the video fallback.
    pub preprocessor_config: Option<&'a Path>,
    /// Video-specific preprocessor config (`video_preprocessor_config.json`).
    pub video_preprocessor_config: Option<&'a Path>,
    /// Combined processor config (`processor_config.json`), whose modality
    /// sections take precedence over legacy standalone files.
    pub processor_config: Option<&'a Path>,
    /// `tokenizer.json`.
    pub tokenizer: Option<&'a Path>,
    pub tokenizer_config: Option<&'a Path>,
}

/// Load a modality's section from the combined processor config, falling back
/// to its legacy standalone file. The config stays JSON until startup options
/// are merged in, so they use the checkpoint's own key names.
fn load_preprocessor_config(
    dedicated_path: Option<&Path>,
    dedicated_name: &str,
    processor_config_path: Option<&Path>,
    processor_section: &str,
) -> Result<Option<serde_json::Map<String, Value>>> {
    if let Some(path) = processor_config_path {
        let text = fs::read_to_string(path)
            .map_err(|error| multimodal!("failed to read processor_config.json: {error}"))?;
        let value: serde_json::Value = parse_checkpoint_json(&text)
            .map_err(|error| multimodal!("failed to parse processor_config.json: {error}"))?;
        if let Some(processor) = value.get(processor_section).filter(|value| !value.is_null()) {
            let config = serde_json::from_value(processor.clone()).map_err(|error| {
                multimodal!(
                    "failed to parse {processor_section} from processor_config.json: {error}"
                )
            })?;
            return Ok(Some(config));
        }
    }
    let Some(path) = dedicated_path else {
        return Ok(None);
    };
    let text = fs::read_to_string(path)
        .map_err(|error| multimodal!("failed to read {dedicated_name}: {error}"))?;
    let config = parse_checkpoint_json(&text)
        .map_err(|error| multimodal!("failed to parse {dedicated_name}: {error}"))?;
    Ok(Some(config))
}

/// Merge startup options into a modality's checkpoint processor config.
fn resolve_processor_config_overrides(
    checkpoint: serde_json::Map<String, Value>,
    kwargs: &HashMap<String, Value>,
    scope: &str,
) -> Result<Value> {
    if kwargs.get("text_kwargs").is_some_and(|value| {
        !value.is_null() && !value.as_object().is_some_and(|values| values.is_empty())
    }) {
        bail_multimodal!("mm_processor_kwargs.text_kwargs is not supported");
    }
    let flat = kwargs
        .iter()
        .filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "images_kwargs" | "videos_kwargs" | "audio_kwargs" | "text_kwargs"
            )
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<serde_json::Map<_, _>>();
    let mut effective = Value::Object(checkpoint);
    merge_processor_config(&mut effective, &Value::Object(flat));
    if let Some(scoped) = kwargs.get(scope).filter(|value| !value.is_null()) {
        if !scoped.is_object() {
            bail_multimodal!("mm_processor_kwargs.{scope} must be an object");
        }
        merge_processor_config(&mut effective, scoped);
    }
    Ok(effective)
}

/// Recursively merge mappings; other values replace the checkpoint value.
fn merge_processor_config(config: &mut Value, overrides: &Value) {
    if let (Value::Object(config), Value::Object(overrides)) = (&mut *config, overrides) {
        for (key, value) in overrides {
            merge_processor_config(config.entry(key.clone()).or_insert(Value::Null), value);
        }
    } else {
        *config = overrides.clone();
    }
}

/// Whether `--limit-mm-per-prompt` disables `modality` altogether.
fn limited_to_zero(limit_mm_per_prompt: &MmLimitPerPrompt, modality: MmModality) -> bool {
    limit_mm_per_prompt.get(&modality).and_then(MmLimitSpec::count) == Some(0)
}

/// A resolved family and how this frontend serves it.
struct Family {
    processor: Arc<dyn MmFamilyProcessor>,
    kwargs: ItemKwargs,
    /// The template placeholder token of each modality it takes (image, video,
    /// audio).
    placeholders: [Option<String>; 3],
    /// See [`MultimodalModelInfo::image_tag`].
    image_tag: Option<i32>,
    /// See [`MultimodalModelInfo::audio_rate`].
    audio_rate: Option<u32>,
    /// See [`kwargs::DmmRow::keeps_alpha`].
    keeps_alpha: bool,
    /// See [`MultimodalModelInfo::video_frames`].
    video_frames: Option<FrameSampler>,
}

impl MultimodalModelInfo {
    /// Load and resolve multimodal support from model files.
    ///
    /// Families implemented here are consulted first, then dynamo-multimodal
    /// resolves the family from the checkpoint directory. Returns `Ok(None)`
    /// for a text-only model: no family and no media preprocessor config (or
    /// every modality limited to 0). A model whose media the engine accepts
    /// but the frontend can serve none of is an error, so it fails at launch
    /// instead of rejecting every media request. A modality the family takes
    /// but no lane serves is warned about and rejected per request. File
    /// read/parse failures are errors too.
    pub fn from_paths(
        model_id: String,
        model_type: Option<String>,
        files: MultimodalConfigFiles<'_>,
        tokenizer: DynTokenizer,
        limit_mm_per_prompt: MmLimitPerPrompt,
        mm_processor_kwargs: &HashMap<String, serde_json::Value>,
        media_access: &MediaAccess,
        registry: &MultimodalRegistry,
    ) -> Result<Option<Self>> {
        let config = match files.config {
            Some(path) => {
                let text = fs::read_to_string(path)
                    .map_err(|error| multimodal!("failed to read config.json: {error}"))?;
                parse_checkpoint_json(&text)
                    .map_err(|error| multimodal!("failed to parse config.json: {error}"))?
            }
            None => serde_json::Value::Object(Default::default()),
        };
        let image_config = load_preprocessor_config(
            files.preprocessor_config,
            "preprocessor_config.json",
            files.processor_config,
            "image_processor",
        )?;
        let video_config = load_preprocessor_config(
            files.video_preprocessor_config,
            "video_preprocessor_config.json",
            files.processor_config,
            "video_processor",
        )?;
        let audio_config = load_preprocessor_config(
            files.preprocessor_config,
            "preprocessor_config.json",
            files.processor_config,
            "feature_extractor",
        )?;
        let has_media_config =
            image_config.is_some() || video_config.is_some() || audio_config.is_some();
        let model_type = model_type.unwrap_or_default();
        // The engine takes a modality whose token id the config, or a config
        // directly inside it, names.
        let declared = MODALITIES.map(|modality| {
            let key = format!("{}_token_id", modality.as_str());
            let names = |config: &Value| config.get(&key).is_some_and(|id| !id.is_null());
            names(&config) || config.as_object().is_some_and(|fields| fields.values().any(names))
        });
        let sampling_rate = (audio_config.as_ref())
            .and_then(|config| config.get("sampling_rate")?.as_u64()?.try_into().ok());

        let image_processor = (image_config.clone())
            .map(|config| {
                resolve_processor_config_overrides(config, mm_processor_kwargs, "images_kwargs")
            })
            .transpose()?;
        let video_processor = (video_config.or(image_config))
            .map(|config| {
                resolve_processor_config_overrides(config, mm_processor_kwargs, "videos_kwargs")
            })
            .transpose()?;
        let token_id = |token: &str| tokenizer.token_to_id(token);
        let token = |id: u32| tokenizer.id_to_token(id);
        let checkpoint = Checkpoint {
            model_type: registry.resolve_alias(&model_type),
            config: &config,
            image_processor: image_processor.as_ref(),
            video_processor: video_processor.as_ref(),
            token_id: &token_id,
            token: &token,
        };
        let mut family = None;
        for local in registry.local_families() {
            if let Some(found) = (local.build)(&checkpoint)? {
                family = Some(Family {
                    processor: found.processor,
                    kwargs: Arc::new(local.kwargs),
                    placeholders: found.placeholders,
                    image_tag: None,
                    audio_rate: None,
                    keeps_alpha: false,
                    video_frames: found.video_frames,
                });
                break;
            }
        }
        let mut refusal = None;
        // A family may need only config.json, which declares its modalities.
        let names_media = has_media_config || declared.contains(&true);
        if family.is_none()
            && let Some(dir) = checkpoint_dir(&files, names_media)
                .map_err(|error| multimodal!("failed to link the model files: {error}"))?
        {
            let dir = dir.as_ref().either(|dir| *dir, tempfile::TempDir::path);
            let mut settings = dmm_media_settings(&files, mm_processor_kwargs)?;
            let patch = kwargs::dmm_spec_patch(&model_type);
            for modality in [
                &mut settings.image,
                &mut settings.video,
                &mut settings.audio,
            ] {
                modality.spec_patch = patch.clone();
            }
            match resolve_dmm_family(dir, &tokenizer, sampling_rate, &settings) {
                Ok(found) => family = found,
                Err(error) => refusal = Some(error),
            }
        }
        let Some(family) = family else {
            // Every limit at 0 is Python's `--language-model-only`.
            let media_disabled = [MmModality::Image, MmModality::Video, MmModality::Audio]
                .into_iter()
                .all(|modality| limited_to_zero(&limit_mm_per_prompt, modality));
            if has_media_config && !media_disabled {
                return Err(Error::MultimodalModelUnsupported {
                    model_id,
                    model_type,
                    source: refusal,
                });
            }
            return Ok(None);
        };
        Self::new(
            model_id,
            &model_type,
            tokenizer,
            family,
            declared,
            limit_mm_per_prompt,
            media_access,
            registry,
        )
    }

    /// Resolve multimodal support for a model's family.
    fn new(
        model_id: String,
        model_type: &str,
        tokenizer: DynTokenizer,
        family: Family,
        declared: [bool; 3],
        limit_mm_per_prompt: MmLimitPerPrompt,
        media_access: &MediaAccess,
        registry: &MultimodalRegistry,
    ) -> Result<Option<Self>> {
        // The engine accepts the modalities the family takes or the config
        // declares, except those limited to 0.
        let capabilities = family.processor.capabilities();
        let mut placeholders = HashMap::new();
        let mut unserved_modalities = Vec::new();
        let mut served = false;
        for ((modality, token), declared) in
            MODALITIES.into_iter().zip(family.placeholders).zip(declared)
        {
            if !capabilities.supports(dmm_modality(modality)) && !declared {
                continue;
            }
            let limited = limited_to_zero(&limit_mm_per_prompt, modality);
            match token {
                Some(token) => {
                    served |= !limited;
                    placeholders.insert(modality, token);
                }
                None if !limited => unserved_modalities.push(modality),
                None => {}
            }
        }
        if !served && !unserved_modalities.is_empty() {
            return Err(Error::MultimodalModelUnsupported {
                model_id,
                model_type: model_type.to_owned(),
                source: None,
            });
        }
        for modality in &unserved_modalities {
            warn!(
                model_id,
                "the Rust frontend does not support `{modality}` input for this model, and \
                 requests carrying it will be rejected; pass --limit-mm-per-prompt \
                 '{{\"{modality}\": 0}}' to disable it, or set VLLM_USE_RUST_FRONTEND=0 to use \
                 the Python frontend",
                modality = modality.as_str(),
            );
        }
        if placeholders.is_empty() {
            warn!(
                model_id,
                model_type,
                "no multimodal modality resolved; disabling multimodal support for this model"
            );
            return Ok(None);
        }

        let fetcher = Arc::new(Fetcher::new(media_access)?);

        let item_limits = MODALITIES
            .into_iter()
            .map(|modality| {
                let limit = (limit_mm_per_prompt.get(&modality))
                    .and_then(MmLimitSpec::count)
                    .or_else(|| registry.default_item_limit(model_type, modality))
                    .unwrap_or(DEFAULT_MM_ITEMS_PER_PROMPT);
                (modality, limit)
            })
            .collect();

        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        if let Err(error) = dynamo_multimodal::execution::init_pool(threads) {
            warn!(%error, "failed to start the multimodal preprocessing pool");
        }

        Ok(Some(Self {
            tokenizer,
            processor: family.processor,
            kwargs: family.kwargs,
            image_tag: family.image_tag,
            audio_rate: family.audio_rate,
            keeps_alpha: family.keeps_alpha,
            video_frames: family.video_frames,
            placeholders,
            unserved_modalities,
            fetcher,
            item_limits,
        }))
    }

    /// The error for a request carrying `modality`, which no lane serves.
    fn unsupported_modality(&self, modality: MmModality) -> Error {
        if self.unserved_modalities.contains(&modality) {
            Error::RustFrontendUnsupportedModality {
                modality: modality.as_str(),
            }
        } else {
            Error::UnsupportedModality {
                modality: modality.as_str().to_owned(),
            }
        }
    }

    /// Refuse a request carrying media of a modality no lane serves but the
    /// model declares, before a renderer refuses it as content it cannot place.
    pub(crate) fn refuse_unserved_media(&self, request: &ChatRequest) -> Result<()> {
        if self.unserved_modalities.is_empty() {
            return Ok(());
        }
        let unserved = (request_media_parts(request).filter_map(ChatContentPart::modality))
            .find(|modality| self.unserved_modalities.contains(modality));
        unserved.map_or(Ok(()), |modality| Err(self.unsupported_modality(modality)))
    }

    /// Return the template-visible placeholder token for one modality, when
    /// this model supports it.
    ///
    /// The HF renderer uses these tokens while flattening media content in
    /// string content format.
    pub fn placeholder_token(&self, modality: MmModality) -> Option<&str> {
        self.placeholders.get(&modality).map(String::as_str)
    }
}

const MODALITIES: [MmModality; 3] = [MmModality::Image, MmModality::Video, MmModality::Audio];

/// The directory dynamo-multimodal reads the checkpoint files from: the one
/// that holds them all under the names it reads and no other file under those
/// names, else a directory of links to them, which `--hf-config-path`,
/// `--hf-overrides` and `--tokenizer` may need. The links go in a directory
/// only its owner may enter, and only for a checkpoint that `names_media`, so
/// a text-only model starts without a writable temp dir.
fn checkpoint_dir<'a>(
    files: &MultimodalConfigFiles<'a>,
    names_media: bool,
) -> std::io::Result<Option<Either<&'a Path, tempfile::TempDir>>> {
    let named = [
        ("config.json", files.config),
        ("preprocessor_config.json", files.preprocessor_config),
        (
            "video_preprocessor_config.json",
            files.video_preprocessor_config,
        ),
        ("processor_config.json", files.processor_config),
        ("tokenizer.json", files.tokenizer),
        ("tokenizer_config.json", files.tokenizer_config),
        ("params.json", None),
    ];
    if let Some(dir) = files.config.and_then(Path::parent)
        && (named.into_iter()).all(|(name, path)| match path {
            Some(path) => path == dir.join(name),
            None => (std::fs::symlink_metadata(dir.join(name)))
                .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
        })
    {
        return Ok(Some(Either::Left(dir)));
    }
    if files.config.is_none() || !names_media {
        return Ok(None);
    }
    let links = (tempfile::Builder::new())
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir()?;
    for (name, path) in named {
        if let Some(path) = path {
            std::os::unix::fs::symlink(path.canonicalize()?, links.path().join(name))?;
        }
    }
    Ok(Some(Either::Right(links)))
}

/// `--mm-processor-kwargs` as merge patches on the processor config of each
/// modality, which dynamo-multimodal refuses on a file it does not read. Every
/// modality takes the same patches, so one spec serves them all.
fn dmm_media_settings(
    files: &MultimodalConfigFiles<'_>,
    kwargs: &HashMap<String, Value>,
) -> Result<MediaSettings> {
    if kwargs.is_empty() {
        return Ok(MediaSettings::default());
    }
    if kwargs.get("audio_kwargs").is_some_and(|value| {
        !value.is_null() && !value.as_object().is_some_and(|values| values.is_empty())
    }) {
        bail_multimodal!("mm_processor_kwargs.audio_kwargs is not supported");
    }
    let video_file = match files.video_preprocessor_config {
        Some(_) => "video_preprocessor_config.json",
        None => "preprocessor_config.json",
    };
    let mut patches = Vec::with_capacity(2);
    for (section, file, scope) in [
        (
            "image_processor",
            "preprocessor_config.json",
            "images_kwargs",
        ),
        ("video_processor", video_file, "videos_kwargs"),
    ] {
        let patch = resolve_processor_config_overrides(Default::default(), kwargs, scope)?;
        let in_sections = load_preprocessor_config(None, file, files.processor_config, section)?;
        patches.push(match in_sections {
            Some(_) => (
                "processor_config.json",
                serde_json::json!({ section: patch }),
            ),
            None => (file, patch),
        });
    }
    let shared = patches[0].0 == patches[1].0;
    let mut config_patches = BTreeMap::<String, Value>::new();
    for (file, patch) in patches {
        // dynamo-multimodal refuses even an empty patch on a file it does not read.
        if !shared && patch.as_object().is_some_and(|patch| patch.is_empty()) {
            continue;
        }
        match config_patches.get_mut(file) {
            None => drop(config_patches.insert(file.to_owned(), patch)),
            Some(Value::Object(sections)) if file == "processor_config.json" => sections.extend(
                patch.as_object().into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())),
            ),
            Some(existing) if *existing == patch => {}
            Some(_) => bail_multimodal!(
                "mm_processor_kwargs.videos_kwargs differs from images_kwargs, but this model reads its video and image processor configs from one file"
            ),
        }
    }
    let modality = ModalitySettings {
        config_patches,
        ..ModalitySettings::default()
    };
    Ok(MediaSettings {
        image: modality.clone(),
        video: modality.clone(),
        audio: modality,
    })
}

/// The dynamo-multimodal family of a checkpoint directory under `settings`,
/// `None` when this frontend does not serve the family it resolves, or
/// dynamo-multimodal's refusal.
fn resolve_dmm_family(
    dir: &Path,
    tokenizer: &DynTokenizer,
    sampling_rate: Option<u32>,
    settings: &MediaSettings,
) -> dynamo_multimodal::Result<Option<Family>> {
    let specs = settings.specs(dir);
    let defaults = MediaSettings::default().specs(dir);
    let (mut served, mut refused) = (None, None);
    for (spec, default) in [specs.image, specs.video, specs.audio].into_iter().zip([
        defaults.image,
        defaults.video,
        defaults.audio,
    ]) {
        match spec {
            Ok(spec) => drop(served.get_or_insert(spec)),
            // A patch that a served modality refuses fails the launch instead of
            // turning that modality off.
            Err(error) if default.is_ok() => return Err(error),
            Err(error) => drop(refused.get_or_insert(error)),
        }
    }
    let spec = match (served, refused) {
        (Some(served), _) => served.spec,
        (None, Some(error)) => return Err(error),
        (None, None) => unreachable!("three modality specs"),
    };
    let Some(row) = kwargs::dmm_family(&spec, sampling_rate) else {
        return Ok(None);
    };
    let processor: Arc<dyn MmFamilyProcessor> =
        Arc::from(dynamo_multimodal::registry::build_processor(spec)?);
    Ok(Some(Family {
        kwargs: (row.kwargs).unwrap_or_else(|| kwargs::engine_fields(Arc::clone(&processor))),
        processor,
        placeholders: (row.placeholders)
            .map(|id| id.and_then(|id| tokenizer.id_to_token(id as u32))),
        image_tag: row.placeholders[0].filter(|_| row.tags_images),
        audio_rate: row.audio_rate,
        keeps_alpha: row.keeps_alpha,
        video_frames: row.video_frames,
    }))
}

fn dmm_modality(modality: MmModality) -> Modality {
    match modality {
        MmModality::Image => Modality::Image,
        MmModality::Video => Modality::Video,
        MmModality::Audio => Modality::Audio,
    }
}

/// The frontend tokenizer as dynamo-multimodal's text encoder.
struct PromptText<'a>(&'a dyn Tokenizer);

impl TextEncoder for PromptText<'_> {
    fn encode(&self, text: &str) -> dynamo_multimodal::Result<Vec<i32>> {
        let ids =
            (self.0.encode(text, false)).map_err(|error| MmError::internal(error.to_string()))?;
        Ok(ids.into_iter().map(|id| id as i32).collect())
    }

    fn decode(&self, ids: &[i32]) -> dynamo_multimodal::Result<String> {
        let ids = ids.iter().map(|&id| id as u32).collect::<Vec<_>>();
        (self.0.decode(&ids, false)).map_err(|error| MmError::internal(error.to_string()))
    }
}

/// Finalize a rendered chat prompt into text-generation input.
///
/// Text-only requests pass through unchanged as `Prompt::Text`. Multimodal
/// requests are tokenized in chat, their media placeholders are expanded, and
/// preprocessed media features are attached for engine-core transport.
pub(crate) async fn finalize_rendered_prompt(
    request: &ChatRequest,
    rendered: RenderedPrompt,
    info: Option<&MultimodalModelInfo>,
    model_dtype: ModelDtype,
    mm_cache: Option<&MmCachePins>,
) -> Result<(Prompt, Option<MmFeatures>)> {
    let media_parts = extract_media_parts(request, rendered.media_order.as_deref())?;
    if media_parts.is_empty() {
        return Ok((rendered.prompt, None));
    }
    let info = info.ok_or(Error::UnsupportedMultimodalRenderer)?;
    let mut prompt_token_ids = match rendered.prompt {
        Prompt::Text(prompt) => (info.tokenizer.encode(&prompt, request.add_special_tokens))
            .map_err(|error| multimodal!("{error}"))?,
        Prompt::TokenIds(token_ids) => token_ids,
    };
    let prepared = info
        .prepare_multimodal(media_parts, &mut prompt_token_ids, model_dtype, mm_cache)
        .instrument(mm_request_span(&request.request_id))
        .await?;

    Ok((Prompt::TokenIds(prompt_token_ids), Some(prepared)))
}

/// Resolve media parts in the placeholder order reported by the renderer.
fn extract_media_parts(
    request: &ChatRequest,
    media_order: Option<&[MediaPartSource]>,
) -> Result<Vec<MediaContentPart>> {
    let parts = match media_order {
        // Resolve exactly the sources selected by the renderer, in placeholder order.
        Some(media_order) => Either::Left(media_order.iter().map(|source| -> Result<_> {
            let message = request.messages.get(source.message_index).ok_or_else(|| {
                multimodal!(
                    "renderer reported missing chat message {} for multimodal content",
                    source.message_index
                )
            })?;
            let content = match message {
                ChatMessage::System { content }
                | ChatMessage::Developer { content, .. }
                | ChatMessage::User { content }
                | ChatMessage::ToolResponse { content, .. }
                | ChatMessage::Custom { content, .. } => content,
                ChatMessage::Assistant { .. } => {
                    bail_multimodal!("renderer reported multimodal assistant content")
                }
            };
            let ChatContent::Parts(parts) = content else {
                bail_multimodal!("renderer reported multimodal content in a text-only chat message")
            };
            let part = parts.get(source.content_part_index).ok_or_else(|| {
                multimodal!(
                    "renderer reported missing content part {} in chat message {}",
                    source.content_part_index,
                    source.message_index
                )
            })?;
            Ok(part)
        })),
        // Fall back to all media in request message and content-part order (e.g. Jinja).
        None => Either::Right(request_media_parts(request).map(Ok)),
    };
    parts
        .map(|part| match part? {
            ChatContentPart::Text { .. } | ChatContentPart::ToolReference { .. } => {
                bail_multimodal!("renderer reported a non-media part as multimodal content")
            }
            ChatContentPart::ImageUrl {
                image_url,
                detail,
                uuid,
            } => Ok(MediaContentPart::ImageUrl {
                url: Arc::new(image_url.clone()),
                detail: *detail,
                uuid: uuid.clone(),
                max_long_side_pixel: None,
            }),
            ChatContentPart::VideoUrl { video_url, uuid } => Ok(MediaContentPart::VideoUrl {
                url: Arc::new(video_url.clone()),
                uuid: uuid.clone(),
                fps: None,
                num_frames: None,
                max_long_side_pixel: None,
            }),
            ChatContentPart::InputAudio { data, format, uuid } => {
                let url = if data.is_empty() && uuid.is_some() {
                    String::new()
                } else {
                    input_audio_data_url(data, *format)
                };
                Ok(MediaContentPart::AudioUrl {
                    url: Arc::new(url),
                    uuid: uuid.clone(),
                })
            }
            ChatContentPart::AudioUrl { audio_url, uuid } => Ok(MediaContentPart::AudioUrl {
                url: Arc::new(audio_url.clone()),
                uuid: uuid.clone(),
            }),
        })
        .collect()
}

/// The media parts of `request`, in message and content-part order.
fn request_media_parts(request: &ChatRequest) -> impl Iterator<Item = &ChatContentPart> {
    request.messages.iter().flat_map(|message| {
        let content = match message {
            ChatMessage::System { content }
            | ChatMessage::Developer { content, .. }
            | ChatMessage::User { content }
            | ChatMessage::ToolResponse { content, .. }
            | ChatMessage::Custom { content, .. } => Some(content),
            ChatMessage::Assistant { .. } => None,
        };
        match content {
            Some(ChatContent::Parts(parts)) => parts.as_slice(),
            _ => &[],
        }
        .iter()
        .filter(|part| part.modality().is_some())
    })
}

/// Container format of an `input_audio` content block. Serde takes OpenAI's
/// lowercase names, as the HTTP schema does; `FromStr` ignores case.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, strum::EnumString, strum::Display,
)]
#[serde(rename_all = "lowercase")]
#[strum(serialize_all = "lowercase", ascii_case_insensitive)]
pub enum InputAudioFormat {
    Wav,
    Mp3,
}

/// Wrap OpenAI base64 audio in a data URL the media fetcher decodes.
fn input_audio_data_url(data: &str, format: Option<InputAudioFormat>) -> String {
    let mime_type = match format {
        Some(InputAudioFormat::Wav) => "audio/wav",
        Some(InputAudioFormat::Mp3) => "audio/mpeg",
        None => "application/octet-stream",
    };
    format!("data:{mime_type};base64,{data}")
}

/// The modality a content part counts against, or `None` for plain text.
///
/// Embedding inputs share their base modality's budget rather than getting one
/// of their own, matching Python's `modality.replace("_embeds", "")` in
/// `vllm/renderers/chat_utils.py`.
fn media_part_limit_modality(part: &MediaContentPart) -> Option<MmModality> {
    match part {
        MediaContentPart::Text { .. } => None,
        MediaContentPart::ImageUrl { .. }
        | MediaContentPart::ImageBase64 { .. }
        | MediaContentPart::ImageData { .. }
        | MediaContentPart::ImageEmbeds { .. } => Some(MmModality::Image),
        MediaContentPart::AudioUrl { .. }
        | MediaContentPart::AudioBase64 { .. }
        | MediaContentPart::AudioData { .. } => Some(MmModality::Audio),
        MediaContentPart::VideoUrl { .. } | MediaContentPart::VideoData { .. } => {
            Some(MmModality::Video)
        }
    }
}

/// Default per-modality item limit applied when `--limit-mm-per-prompt` does
/// not specify a count for a modality. Matches the Python frontend's default.
const DEFAULT_MM_ITEMS_PER_PROMPT: usize = 999;

impl MultimodalModelInfo {
    /// Reject requests exceeding `--limit-mm-per-prompt`'s configured
    /// per-modality item count, before any fetch/decode work is spent on them.
    ///
    /// Modalities without a configured count default to the model's default
    /// count, else 999 items.
    fn validate_mm_limits(&self, media_parts: &[MediaContentPart]) -> Result<()> {
        self.validate_modality_limits(media_parts.iter().filter_map(media_part_limit_modality))
    }

    fn validate_modality_limits(
        &self,
        modalities: impl IntoIterator<Item = MmModality>,
    ) -> Result<()> {
        let mut counts: HashMap<MmModality, usize> = HashMap::new();
        for modality in modalities {
            *counts.entry(modality).or_default() += 1;
        }

        for (modality, count) in counts {
            let limit = self.item_limits[&modality];
            if count > limit {
                return Err(Error::MmLimitExceeded {
                    modality: modality.as_str().to_string(),
                    limit,
                });
            }
        }

        Ok(())
    }

    /// Validate inline storage, batching, and placeholder ranges, then check
    /// this model's supported modalities and item-count limits.
    ///
    /// `prompt_len` must include all expanded multimodal placeholders.
    pub(crate) fn prepare_preprocessed(
        &self,
        mut features: MmFeatures,
        prompt_len: usize,
    ) -> Result<MmFeatures> {
        preprocessed::validate_features(&mut features, prompt_len)?;
        for feature in &features {
            if !self.placeholders.contains_key(&feature.modality) {
                return Err(self.unsupported_modality(feature.modality));
            }
        }
        self.validate_modality_limits(features.iter().map(|feature| feature.modality))?;
        Ok(features)
    }

    /// Prepare raw media placed after already-expanded `features` and append
    /// its features.
    ///
    /// Only the prompt tokens after the last range in `features` are expanded,
    /// so the runs before it are left as they are, like Python's `/generate`
    /// with both `features` and `content_parts`. `features` must lie within
    /// `prompt_token_ids`, as [`Self::prepare_preprocessed`] checks.
    pub(crate) async fn append_multimodal(
        &self,
        features: &mut MmFeatures,
        media_parts: Vec<MediaContentPart>,
        prompt_token_ids: &mut Vec<u32>,
        model_dtype: ModelDtype,
        mm_cache: Option<&MmCachePins>,
    ) -> Result<()> {
        let start = features
            .iter()
            .map(|feature| feature.mm_position.offset + feature.mm_position.length)
            .max()
            .unwrap_or(0);
        // Item limits count every item of the prompt, not each input kind alone.
        self.validate_modality_limits(
            features
                .iter()
                .map(|feature| feature.modality)
                .chain(media_parts.iter().filter_map(media_part_limit_modality)),
        )?;

        let mut tail = prompt_token_ids.split_off(start);
        let prepared = self.prepare_multimodal(media_parts, &mut tail, model_dtype, mm_cache).await;
        prompt_token_ids.append(&mut tail);
        let appended = prepared.map_err(|source| match start {
            0 => source,
            offset => Error::MediaAfterPreprocessed {
                offset,
                source: Box::new(source),
            },
        })?;

        preprocessed::validate_batching(features.iter().chain(&appended))?;

        features.extend(appended.into_iter().map(|mut feature| {
            feature.mm_position.offset += start;
            feature
        }));
        Ok(())
    }

    /// Run media fetch, per-modality preprocessing, prompt expansion, and
    /// feature build.
    ///
    /// `prompt_token_ids` is mutated in place because placeholder expansion
    /// changes both the final prompt and the offsets recorded in
    /// `PlaceholderRange`.
    ///
    /// `mm_cache` is the shm processor cache for a request the engine will
    /// read: cached media skips preprocessing and is sent as its shm address.
    /// Without it, every item is preprocessed and sent inline.
    pub(crate) async fn prepare_multimodal(
        &self,
        media_parts: Vec<MediaContentPart>,
        prompt_token_ids: &mut Vec<u32>,
        model_dtype: ModelDtype,
        mm_cache: Option<&MmCachePins>,
    ) -> Result<MmFeatures> {
        if media_parts.is_empty() {
            return Ok(Vec::new());
        }
        self.prepare_multimodal_timed(media_parts, prompt_token_ids, model_dtype, mm_cache)
            .await
    }

    /// Timed body of [`Self::prepare_multimodal`]; each stage is a `tracing`
    /// span aggregated per request by the `vllm-tracing` timing layer.
    #[tracing::instrument(
        name = "mm_stage",
        target = MM_STAGE_TARGET,
        skip_all,
        fields(stage = "preprocessor_total")
    )]
    async fn prepare_multimodal_timed(
        &self,
        media_parts: Vec<MediaContentPart>,
        prompt_token_ids: &mut Vec<u32>,
        model_dtype: ModelDtype,
        mm_cache: Option<&MmCachePins>,
    ) -> Result<MmFeatures> {
        self.validate_mm_limits(&media_parts)?;
        for modality in media_parts.iter().filter_map(media_part_limit_modality) {
            if !self.placeholders.contains_key(&modality) {
                return Err(self.unsupported_modality(modality));
            }
        }
        let items = (self.fetcher.fetch_all(media_parts, |key| {
            mm_cache.is_some_and(|cache| cache.is_cached(key))
        }))
        .instrument(tracing::info_span!(target: MM_STAGE_TARGET, "mm_stage", stage = "media_fetch"))
        .await?;
        let input_ids = prompt_token_ids.iter().map(|&id| id as i32).collect::<Vec<_>>();

        let modalities = items.iter().map(|item| item.modality).collect::<Vec<_>>();
        let mut queues = HashMap::<MmModality, VecDeque<_>>::new();
        let mut by_modality = HashMap::<MmModality, Vec<MediaItem>>::new();
        for item in items {
            by_modality.entry(item.modality).or_default().push(item);
        }
        for modality in MODALITIES {
            let Some(items) = by_modality.remove(&modality) else {
                continue;
            };
            let keys = items.iter().map(|item| item.key.clone()).collect::<Vec<_>>();
            let stage = match modality {
                MmModality::Image => "preprocess_image",
                MmModality::Video => "preprocess_video",
                MmModality::Audio => "preprocess_audio",
            };
            let entries = cache::prepare_media(items, mm_cache, async |misses| {
                self.preprocess(modality, misses, &input_ids, model_dtype).await
            })
            .instrument(tracing::info_span!(target: MM_STAGE_TARGET, "mm_stage", stage))
            .await?;
            queues.insert(modality, keys.into_iter().zip(entries).collect());
        }

        let text = PromptText(self.tokenizer.as_ref());
        let mut input_ids = self
            .processor
            .rewrite_prompt(
                &input_ids,
                &modalities.iter().map(|&m| dmm_modality(m)).collect::<Vec<_>>(),
                &text,
            )?
            .unwrap_or(input_ids);
        if let Some(tag) = self.image_tag {
            for (k, id) in (1..).zip(input_ids.iter_mut().filter(|id| **id == tag)) {
                *id = -k;
            }
        }
        // The family's layout takes items in placeholder order, which only a
        // prompt mixing modalities can tell apart from request order.
        let order = if queues.len() > 1 {
            (self.processor.placeholder_modalities(&input_ids)?.into_iter())
                .map(|modality| match modality {
                    Modality::Video => MmModality::Video,
                    Modality::Audio => MmModality::Audio,
                    _ => MmModality::Image,
                })
                .collect()
        } else {
            modalities
        };
        let mut ordered = Vec::with_capacity(order.len());
        for modality in order {
            let item = queues.get_mut(&modality).and_then(|queue| queue.pop_front());
            ordered.push((modality, item.ok_or_else(|| missing_items(modality, 1))?));
        }
        if let Some((&modality, queue)) = queues.iter().find(|(_, queue)| !queue.is_empty()) {
            return Err(missing_items(modality, queue.len()));
        }

        let _expansion =
            tracing::info_span!(target: MM_STAGE_TARGET, "mm_stage", stage = "prompt_expansion")
                .entered();
        let items = ordered.iter().map(|(_, (_, entry))| entry.layout.item()).collect::<Vec<_>>();
        let counts = items.iter().map(|item| item.feature_token_count).collect::<Vec<_>>();
        let layout = self.processor.layout_with_text(&input_ids, &items, &text)?;
        let expanded = dynamo_multimodal::token_layout::apply_layout(
            &input_ids,
            &layout,
            &counts,
            usize::MAX,
        )?;
        *prompt_token_ids = (expanded.input_ids.iter())
            .map(|&id| match self.image_tag {
                Some(tag) if id < 0 => tag as u32,
                _ => id as u32,
            })
            .collect();

        let mut features = Vec::with_capacity(ordered.len());
        for ((modality, (key, entry)), (start, end), feature_ranges) in
            itertools::izip!(ordered, expanded.offsets, expanded.feature_ranges)
        {
            let (offset, length) = (start as usize, (end - start) as usize + 1);
            let mut mask = vec![false; length];
            for range in feature_ranges {
                mask[(range.start - start) as usize..(range.end - start) as usize].fill(true);
            }
            let is_embed = WireTensor::from_bool(vec![length], mask).map_err(Error::Multimodal)?;
            features.push(MmFeatureSpec {
                data: Some(entry.data),
                modality,
                identifier: key.clone(),
                mm_position: PlaceholderRange {
                    offset,
                    length,
                    is_embed: Some(is_embed),
                },
                mm_hash: Some(key),
                is_metadata_only: false,
            });
        }
        Ok(features)
    }

    /// Decode and preprocess one modality's cache misses as one batch, and
    /// build each item's engine kwargs.
    async fn preprocess(
        &self,
        modality: MmModality,
        mut misses: Vec<MediaItem>,
        input_ids: &[i32],
        model_dtype: ModelDtype,
    ) -> Result<Vec<MmCacheItem>> {
        let mut media = Vec::with_capacity(misses.len());
        for item in &mut misses {
            let bytes = self.fetcher.bytes(item).await?;
            media.push(match (modality, &self.video_frames) {
                (MmModality::Video, Some(sample)) => {
                    let options = VideoOptions {
                        fps: item.fps,
                        num_frames: item.num_frames,
                        ..VideoOptions::default()
                    };
                    Either::Left(video::decode(bytes, Arc::clone(sample), options).await?)
                }
                _ => Either::Right(bytes),
            });
        }
        let processor = Arc::clone(&self.processor);
        let kwargs = Arc::clone(&self.kwargs);
        let (audio_rate, keeps_alpha) = (self.audio_rate, self.keeps_alpha);
        let input_ids = input_ids.to_vec();
        tokio::task::spawn_blocking(move || {
            let decoded = (media.into_iter())
                .map(|media| {
                    media.either(Ok, |bytes| {
                        decode(
                            processor.as_ref(),
                            modality,
                            &bytes,
                            audio_rate,
                            keeps_alpha,
                        )
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let items = processor.process_items(&input_ids, &decoded)?;
            drop(decoded);
            let layouts = items.iter().map(LayoutStub::of).collect::<Vec<_>>();
            let mut batch = Batch {
                items,
                dtype: match modality {
                    MmModality::Audio => ModelDtype::Float32,
                    _ => model_dtype,
                },
            };
            (layouts.into_iter().enumerate())
                .map(|(index, layout)| {
                    Ok(MmCacheItem {
                        data: kwargs(&mut batch, index)?,
                        layout,
                    })
                })
                .collect()
        })
        .await
        .map_err(|error| multimodal!("media preprocessing task failed: {error}"))?
    }
}

/// The error for media items the prompt has no placeholder for.
fn missing_items(modality: MmModality, remaining: usize) -> Error {
    Error::MissingMultimodalPlaceholder {
        modality: modality.as_str(),
        remaining,
    }
}

/// The most pixels a decoded image may have: Python's default
/// `VLLM_MAX_IMAGE_PIXELS`.
const MAX_IMAGE_PIXELS: usize = 178_956_970;

/// The most bytes an image's decoded pixels may take: the image crate's
/// default allocation limit.
const MAX_DECODED_IMAGE_BYTES: u64 = 512 << 20;

const IMAGE_DECODE_LIMITS: DecodeLimits = DecodeLimits {
    max_width: None,
    max_height: None,
    max_pixels: Some(MAX_IMAGE_PIXELS),
};

/// Decode one item's bytes with the family's decode policy. Python's image
/// loader composites transparent pixels over white (`rgba_background_color`)
/// unless the family keeps the alpha channel.
fn decode(
    processor: &dyn MmFamilyProcessor,
    modality: MmModality,
    bytes: &[u8],
    audio_rate: Option<u32>,
    keeps_alpha: bool,
) -> Result<DecodedMedia> {
    match modality {
        MmModality::Image => {
            let Some(mut decoder) = (!keeps_alpha).then(|| alpha_decoder(bytes)).flatten() else {
                return Ok(processor.decode_image(bytes, &IMAGE_DECODE_LIMITS)?);
            };
            let (width, height) = image::ImageDecoder::dimensions(&decoder);
            if width as usize * height as usize > MAX_IMAGE_PIXELS {
                return Err(MmError::limit_exceeded(format!(
                    "image {width}x{height} exceeds decode limits {IMAGE_DECODE_LIMITS:?}"
                ))
                .into());
            }
            // Unlike `ImageReader::decode`, `from_decoder` allocates the decoded
            // buffer without reserving it against the allocation limit.
            let mut limits = image::Limits::default();
            limits.max_alloc = Some(MAX_DECODED_IMAGE_BYTES);
            (limits.reserve(image::ImageDecoder::total_bytes(&decoder)))
                .and_then(|()| image::ImageDecoder::set_limits(&mut decoder, limits))
                .map_err(|error| {
                    MmError::limit_exceeded(format!("image {width}x{height}: {error}"))
                })?;
            let rgba = (image::DynamicImage::from_decoder(decoder))
                .map_err(|error| MmError::invalid_input_with_source("cannot decode image", error))?
                .into_rgba8();
            let (width, height) = (rgba.width() as usize, rgba.height() as usize);
            let rgb = (rgba.as_raw().chunks_exact(4))
                .flat_map(|pixel| {
                    let alpha = u32::from(pixel[3]);
                    let white = 255 * (255 - alpha) + 127;
                    [0, 1, 2]
                        .map(|channel| ((u32::from(pixel[channel]) * alpha + white) / 255) as u8)
                })
                .collect();
            Ok(DecodedMedia::Image { rgb, height, width })
        }
        MmModality::Audio => {
            let limits = dynamo_multimodal::audio::decode::DecodeLimits::default();
            let decoded = dynamo_multimodal::audio::decode::decode(bytes, &limits)?;
            let (
                DecodedMedia::Audio {
                    samples,
                    sample_rate,
                    channels,
                },
                Some(rate),
            ) = (&decoded, audio_rate)
            else {
                return Ok(decoded);
            };
            let mono = dynamo_multimodal::audio::to_mono(samples, *sample_rate, *channels)?;
            Ok(DecodedMedia::Audio {
                samples: resample::bandlimited_resample(
                    &mono,
                    *sample_rate as usize,
                    rate as usize,
                )?,
                sample_rate: rate,
                channels: 1,
            })
        }
        MmModality::Video => Err(multimodal!("video decoding is not supported")),
    }
}

/// The decoder of encoded image bytes whose header carries an alpha channel.
fn alpha_decoder(bytes: &[u8]) -> Option<impl image::ImageDecoder + '_> {
    (image::ImageReader::new(Cursor::new(bytes)).with_guessed_format().ok())
        .and_then(|reader| reader.into_decoder().ok())
        .filter(|decoder| image::ImageDecoder::color_type(decoder).has_alpha())
}
