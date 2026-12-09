// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Chat-layer multimodal media preparation.
//!
//! This module owns the multimodal path for chat requests: it extracts media
//! parts from structured chat messages, fetches and preprocesses them through
//! `llm-multimodal`, expands rendered prompt placeholders after tokenization,
//! and builds the engine-facing `MmFeatures` payload.
//!
//! Raw media stays above `vllm-text`; this module lowers it into token IDs and
//! opaque tensor payloads before the request is handed to text generation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use itertools::{Either, izip};
use llm_multimodal::registry::ModelRegistryError;
#[cfg(test)]
use llm_multimodal::{AudioClip, VideoClip};
use llm_multimodal::{
    AudioPreProcessor, EncoderFieldLayouts, FieldLayout, FrameSampling, MediaConnector,
    MediaConnectorConfig, MediaContentPart, MediaItemInfo, Modality, ModelMetadata,
    ModelProcessorSpec, PreProcessorConfig, PreprocessedEncoderInputs, PromptReplacement,
    Tokenizer as TokenResolver, TransparencyPolicy, VisionPreProcessor, VisionPreprocessingContext,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror_ext::AsReport as _;
use tracing::{Instrument as _, warn};
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::{MmFeatureSpec, MmFeatures, MmKwargsItem};
use vllm_mm_cache::{MmCacheEntry, MmProcessorShmCache};
use vllm_text::Prompt;
use vllm_text::tokenizer::{DynTokenizer, Tokenizer};
use vllm_tokenizer::parse_checkpoint_json;

use crate::error::{Error, Result, bail_multimodal, multimodal};
use crate::renderer::{MediaPartSource, RenderedPrompt};
use crate::request::{ChatContent, ChatContentPart, ChatMessage, ChatRequest};

mod audio;
mod cache;
mod expand;
mod image;
mod input;
mod item;
mod models;
pub(crate) mod preprocessed;
mod registry;
mod tensor;
mod timing;
mod tracker;
mod video;

use self::expand::expand_prompt_token_ids;
pub use self::input::MultimodalInput;
pub(crate) use self::models::register_builtin;
pub use self::registry::MultimodalRegistry;
use self::timing::MM_STAGE_TARGET;
pub use self::timing::{mm_request_span, mm_timing_layer};
use self::tracker::{AsyncMultiModalTracker, RawMediaInput, TrackedRawMedia};

/// SHM sender with the prompt replacement owned by each cached media entry.
pub type MmProcessorCache = MmProcessorShmCache<MmCacheItem>;

/// One prepared media item as the SHM processor cache takes and returns it.
///
/// The item goes to SHM, and the engine receives an address item in its
/// place. The writer keeps the prompt replacement and the item's
/// `keep_on_cpu` fields, and the address item carries those fields too, so
/// the frontend can still return them (gRPC `prompt_media`). The engine
/// replaces the whole address item with the cached one.
#[derive(Debug)]
pub struct MmCacheItem {
    pub data: MmKwargsItem,
    pub replacement: Arc<PromptReplacement>,
}

/// What the writer keeps beside an item's SHM payload.
#[derive(Clone, Debug)]
pub struct MmCacheLocal {
    replacement: Arc<PromptReplacement>,
    cpu_fields: MmKwargsItem,
}

impl MmCacheEntry for MmCacheItem {
    type Local = MmCacheLocal;
}

impl From<MmCacheItem> for (MmKwargsItem, MmCacheLocal) {
    fn from(MmCacheItem { data, replacement }: MmCacheItem) -> Self {
        let cpu_fields = data
            .iter()
            .filter(|(_, elem)| elem.field.keep_on_cpu())
            .map(|(key, elem)| (key.clone(), elem.clone()))
            .collect();
        (
            data,
            MmCacheLocal {
                replacement,
                cpu_fields,
            },
        )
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
            replacement: local.replacement,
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
    context: MultimodalModelContext,
    /// Rendered placeholder marker IDs for all resolved modalities.
    placeholder_token_ids: Vec<u32>,
    image: Option<VisionModalitySupport>,
    video: Option<VisionModalitySupport>,
    audio: Option<AudioModalitySupport>,
    /// Modalities the engine accepts for this checkpoint but no lane above
    /// serves, so requests carrying them name the Rust frontend.
    unserved_modalities: Vec<MmModality>,
    media_connector: Arc<MediaConnector>,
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

/// Model metadata and tokenizer access shared by all multimodal specs.
#[derive(Clone)]
struct MultimodalModelContext {
    model_id: String,
    model_type: Option<String>,
    config: serde_json::Value,
    tokenizer: TokenizerResolver,
}

impl MultimodalModelContext {
    fn metadata(&self) -> ModelMetadata<'_> {
        ModelMetadata {
            model_id: &self.model_id,
            tokenizer: &self.tokenizer,
            config: &self.config,
        }
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        self.tokenizer.0.as_ref()
    }

    /// Resolve a static model processor spec for one loaded model.
    ///
    /// Specs in `registry` are consulted before the `llm-multimodal` registry.
    fn resolve_model_spec(
        &self,
        registry: &MultimodalRegistry,
    ) -> Option<&'static dyn ModelProcessorSpec> {
        registry.lookup_spec(&self.metadata())
    }

    /// Build a vision preprocessor for one loaded model and modality.
    fn resolve_vision_processor(
        &self,
        model_spec: &'static dyn ModelProcessorSpec,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> Result<Option<Arc<dyn VisionPreProcessor>>> {
        match model_spec.vision_processor(&self.config, preprocessor_config, modality) {
            Ok(processor) => Ok(Some(Arc::from(processor))),
            Err(ModelRegistryError::UnsupportedModality { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Resolve an audio preprocessor for one loaded model.
    fn resolve_audio_processor(
        &self,
        model_spec: &'static dyn ModelProcessorSpec,
        preprocessor_config: &PreProcessorConfig,
    ) -> Result<Option<Arc<dyn AudioPreProcessor>>> {
        Ok(model_spec.audio_processor(&self.config, preprocessor_config)?.map(Arc::from))
    }
}

/// Static model-specific tensor-layout behavior for one modality.
#[derive(Clone)]
struct ResolvedMultimodalSpec {
    raw: &'static dyn ModelProcessorSpec,
    modality: Modality,
    field_layouts: EncoderFieldLayouts,
    keep_on_cpu_keys: HashSet<String>,
    /// Spec-declared wire key for the primary encoder input tensor, when it
    /// differs from the per-modality default (e.g. `"patches"` for
    /// DeepSeek-V4.1 images).
    encoder_input_key: Option<String>,
}

impl ResolvedMultimodalSpec {
    fn new(raw: &'static dyn ModelProcessorSpec, modality: Modality) -> Self {
        Self {
            raw,
            modality,
            field_layouts: raw.encoder_field_layouts_for(modality),
            keep_on_cpu_keys: raw.keep_on_cpu_keys_for(modality).into_iter().collect(),
            encoder_input_key: raw.encoder_input_key_for(modality),
        }
    }

    fn primary_key(&self) -> &str {
        // Models whose forward path reads the primary tensor under a
        // model-specific kwarg name (e.g. MuseSpark's `images` / `videos` /
        // `input_features`) declare it in the spec; everything else keeps the
        // per-modality convention.
        if let Some(key) = &self.encoder_input_key {
            return key;
        }
        match self.modality {
            Modality::Image => image::IMAGE_PRIMARY_KEY,
            Modality::Video => video::VIDEO_PRIMARY_KEY,
            Modality::Audio => audio::AUDIO_PRIMARY_KEY,
            Modality::ImageEmbeds => unreachable!("image embeds use no encoder preprocessor"),
        }
    }

    fn field_layout_for(&self, key: &str) -> Option<&FieldLayout> {
        if key == self.primary_key() {
            Some(&self.field_layouts.encoder_input)
        } else {
            self.field_layouts.model_specific.get(key)
        }
    }

    fn prompt_replacements_for(
        &self,
        context: &MultimodalModelContext,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> Result<Vec<PromptReplacement>> {
        Ok(self
            .raw
            .prompt_replacements_for(&context.metadata(), preprocessed, self.modality)?)
    }

    /// Lower a preprocessed image or audio batch into aligned prompt replacements and engine items.
    fn build_batch(
        &self,
        context: &MultimodalModelContext,
        preprocessed: PreprocessedEncoderInputs,
        hashes: Vec<String>,
        float_dtype: ModelDtype,
    ) -> Result<(Vec<PromptReplacement>, Vec<PreparedItem>)> {
        let replacements = self.prompt_replacements_for(context, &preprocessed)?;
        if replacements.len() != hashes.len() {
            bail_multimodal!(
                "number of {} prompt replacements {} does not match number of media items {}",
                self.modality,
                replacements.len(),
                hashes.len()
            );
        }
        Ok((
            replacements,
            item::build_batched_items(self, preprocessed, hashes, float_dtype)?,
        ))
    }

    /// Prompt replacements given the media items' decoder-side facts (e.g.
    /// how a video's frames were sampled) and the config the modality was
    /// preprocessed with. Specs without a media-aware hook ignore both and
    /// behave exactly like [`Self::prompt_replacements_for`].
    fn prompt_replacements_with_media(
        &self,
        context: &MultimodalModelContext,
        preprocessed: &PreprocessedEncoderInputs,
        media: &[MediaItemInfo],
        preprocessor_config: &PreProcessorConfig,
    ) -> Result<Vec<PromptReplacement>> {
        Ok(self.raw.prompt_replacements_with_media(
            &context.metadata(),
            preprocessed,
            self.modality,
            media,
            preprocessor_config,
        )?)
    }
}

/// Resolved placeholder tokens for one modality.
#[derive(Debug, Clone)]
struct ResolvedPlaceholder {
    token: String,
    /// The token IDs emitted for `token` in the rendered prompt.
    marker_token_ids: Vec<u32>,
    /// The model-declared embed token ID marked in `is_embed` masks.
    embed_token_id: u32,
}

impl ResolvedPlaceholder {
    fn resolve(
        raw: &'static dyn ModelProcessorSpec,
        context: &MultimodalModelContext,
        modality: Modality,
    ) -> Result<Self> {
        let metadata = context.metadata();
        let token = raw.placeholder_token_for(&metadata, modality)?;
        // This is the rendered prompt marker. It may be ordinary text that
        // encodes to multiple tokens, while `placeholder_token_id_for()` is
        // the model's replacement vision/patch token ID.
        let marker_token_ids = context
            .tokenizer()
            .token_to_id(&token)
            .map(|token_id| vec![token_id])
            .or_else(|| context.tokenizer().encode(&token, false).ok())
            .filter(|token_ids| !token_ids.is_empty())
            .ok_or_else(|| multimodal!("placeholder `{token}` could not be tokenized"))?;
        let embed_token_id = raw.placeholder_token_id_for(&metadata, modality)? as u32;

        Ok(Self {
            token,
            marker_token_ids,
            embed_token_id,
        })
    }
}

/// Model-owned vision preprocessor plus resolved placeholder tokens and
/// the model's shared tensor-layout spec.
#[derive(Clone)]
struct VisionModalitySupport {
    spec: ResolvedMultimodalSpec,
    placeholder: ResolvedPlaceholder,
    /// Built by the spec with this modality's preprocessor config resolved
    /// into it; reused across requests.
    processor: Arc<dyn VisionPreProcessor>,
    /// The modality's preprocessor config, consulted per request by the
    /// video sampling policy and media-aware prompt replacements.
    config: PreProcessorConfig,
}

/// Model-owned audio preprocessor plus the resolved model contract for its output.
#[derive(Clone)]
struct AudioModalitySupport {
    spec: ResolvedMultimodalSpec,
    placeholder: ResolvedPlaceholder,
    processor: Arc<dyn AudioPreProcessor>,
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
}

/// A modality's processor config as the checkpoint writes it, kept as JSON
/// until startup options are merged in, so they use the checkpoint's own key
/// names (`resample`, not the parsed config's `resampling`).
#[derive(Debug, Clone, Default)]
struct CheckpointProcessorConfig {
    /// Where the config came from, for parse errors.
    source: String,
    config: serde_json::Map<String, Value>,
}

/// Load a modality's section from the combined processor config, falling back
/// to its legacy standalone file.
fn load_preprocessor_config(
    dedicated_path: Option<&Path>,
    dedicated_name: &str,
    processor_config_path: Option<&Path>,
    processor_section: &str,
) -> Result<Option<CheckpointProcessorConfig>> {
    if let Some(path) = processor_config_path {
        let text = fs::read_to_string(path)
            .map_err(|error| multimodal!("failed to read processor_config.json: {error}"))?;
        let value: serde_json::Value = parse_checkpoint_json(&text)
            .map_err(|error| multimodal!("failed to parse processor_config.json: {error}"))?;
        if let Some(processor) = value.get(processor_section).filter(|value| !value.is_null()) {
            let source = format!("{processor_section} from processor_config.json");
            let config = serde_json::from_value(processor.clone())
                .map_err(|error| multimodal!("failed to parse {source}: {error}"))?;
            return Ok(Some(CheckpointProcessorConfig { source, config }));
        }
    }
    let Some(path) = dedicated_path else {
        return Ok(None);
    };
    let text = fs::read_to_string(path)
        .map_err(|error| multimodal!("failed to read {dedicated_name}: {error}"))?;
    let config = parse_checkpoint_json(&text)
        .map_err(|error| multimodal!("failed to parse {dedicated_name}: {error}"))?;
    Ok(Some(CheckpointProcessorConfig {
        source: dedicated_name.to_owned(),
        config,
    }))
}

/// Resolve startup options into an effective config.
fn resolve_processor_config_overrides(
    checkpoint: CheckpointProcessorConfig,
    kwargs: &HashMap<String, Value>,
    scope: &str,
) -> Result<PreProcessorConfig> {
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
    let mut effective = Value::Object(checkpoint.config);
    merge_processor_config(&mut effective, &Value::Object(flat));
    if let Some(scoped) = kwargs.get(scope).filter(|value| !value.is_null()) {
        if !scoped.is_object() {
            bail_multimodal!("mm_processor_kwargs.{scope} must be an object");
        }
        merge_processor_config(&mut effective, scoped);
    }
    PreProcessorConfig::from_value(effective)
        .map_err(|error| multimodal!("failed to parse {}: {error}", checkpoint.source))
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

/// One modality's preprocessed output, ready for the shared expansion and
/// feature-assembly tail.
struct PreparedMedia {
    modality: Modality,
    placeholder: ResolvedPlaceholder,
    /// One replacement per media item, in request order.
    replacements: Vec<Arc<PromptReplacement>>,
    /// One entry per media item, aligned with `replacements`.
    items: Vec<PreparedItem>,
}

impl PreparedMedia {
    fn from_preprocessed(
        modality: Modality,
        placeholder: ResolvedPlaceholder,
        replacements: Vec<PromptReplacement>,
        items: Vec<PreparedItem>,
    ) -> Self {
        Self {
            modality,
            placeholder,
            replacements: replacements.into_iter().map(Arc::new).collect(),
            items,
        }
    }
}

/// One media item's complete engine kwargs plus identity metadata.
#[derive(Clone)]
struct PreparedItem {
    data: MmKwargsItem,
    mm_hash: String,
}

impl MultimodalModelInfo {
    /// Load and resolve multimodal support from model files.
    ///
    /// Returns `Ok(None)` for a text-only model: no registered model spec and
    /// no media preprocessor config (or every modality limited to 0), or a
    /// spec that declares no modality for this checkpoint. A model whose media
    /// the engine accepts but the frontend can serve none of (media
    /// preprocessor config but no registered spec, or no declared modality
    /// resolving) is an error, so it fails at launch instead of rejecting
    /// every media request. A declared modality that does not resolve while
    /// another does is warned about and rejected per request. File read/parse
    /// failures are errors too.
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
        let preprocessor_config = image_config.unwrap_or_default();
        let video_preprocessor_config = video_config.unwrap_or_else(|| preprocessor_config.clone());
        let audio_preprocessor_config = audio_config.unwrap_or_else(|| preprocessor_config.clone());

        let context = MultimodalModelContext {
            model_id,
            model_type,
            config,
            tokenizer: TokenizerResolver(tokenizer),
        };

        let Some(model_spec) = context.resolve_model_spec(registry) else {
            // Every limit at 0 is Python's `--language-model-only`.
            let media_disabled = [MmModality::Image, MmModality::Video, MmModality::Audio]
                .into_iter()
                .all(|modality| limited_to_zero(&limit_mm_per_prompt, modality));
            if has_media_config && !media_disabled {
                return Err(Error::MultimodalModelUnsupported {
                    model_id: context.model_id,
                    model_type: context.model_type.unwrap_or_default(),
                });
            }
            return Ok(None);
        };

        Self::from_loaded(
            context,
            model_spec,
            resolve_processor_config_overrides(
                preprocessor_config,
                mm_processor_kwargs,
                "images_kwargs",
            )?,
            resolve_processor_config_overrides(
                video_preprocessor_config,
                mm_processor_kwargs,
                "videos_kwargs",
            )?,
            resolve_processor_config_overrides(
                audio_preprocessor_config,
                mm_processor_kwargs,
                "audio_kwargs",
            )?,
            limit_mm_per_prompt,
            media_access,
            registry,
        )
    }

    /// Resolve multimodal support from an assembled context and parsed
    /// preprocessor configs.
    fn from_loaded(
        context: MultimodalModelContext,
        model_spec: &'static dyn ModelProcessorSpec,
        preprocessor_config: PreProcessorConfig,
        video_preprocessor_config: PreProcessorConfig,
        audio_preprocessor_config: PreProcessorConfig,
        limit_mm_per_prompt: MmLimitPerPrompt,
        media_access: &MediaAccess,
        registry: &MultimodalRegistry,
    ) -> Result<Option<Self>> {
        let (image, video) = Self::resolve_vision_lanes(
            &context,
            model_spec,
            preprocessor_config,
            video_preprocessor_config,
        )?;
        let audio = Self::resolve_audio_lane(&context, model_spec, &audio_preprocessor_config)?;

        // The engine accepts the modalities the spec declares for this
        // checkpoint (read from its config), except those limited to 0.
        let mut served = false;
        let mut unserved_modalities = Vec::new();
        for modality in model_spec.modality_limits(&context.metadata())?.into_keys() {
            let (resolved, modality) = match modality {
                Modality::Image => (image.is_some(), MmModality::Image),
                Modality::Video => (video.is_some(), MmModality::Video),
                Modality::Audio => (audio.is_some(), MmModality::Audio),
                Modality::ImageEmbeds => continue,
            };
            if limited_to_zero(&limit_mm_per_prompt, modality) {
                continue;
            }
            if resolved {
                served = true;
            } else {
                unserved_modalities.push(modality);
            }
        }
        if !served && !unserved_modalities.is_empty() {
            return Err(Error::MultimodalModelUnsupported {
                model_id: context.model_id,
                model_type: context.model_type.unwrap_or_default(),
            });
        }
        for modality in &unserved_modalities {
            warn!(
                model_id = context.model_id,
                "the Rust frontend does not support `{modality}` input for this model, and \
                 requests carrying it will be rejected; pass --limit-mm-per-prompt \
                 '{{\"{modality}\": 0}}' to disable it, or set VLLM_USE_RUST_FRONTEND=0 to use \
                 the Python frontend",
                modality = modality.as_str(),
            );
        }

        if image.is_none() && video.is_none() && audio.is_none() {
            warn!(
                model_id = context.model_id,
                model_type = context.model_type,
                "no multimodal modality resolved; disabling multimodal support for this model"
            );
            return Ok(None);
        }

        if let Some(path) = &media_access.allowed_local_media_path
            && !path.is_dir()
        {
            bail_multimodal!(
                "--allowed-local-media-path {} is not an existing directory",
                path.display()
            );
        }
        // Hosts the operator listed may be private or loopback, as in Python.
        let allowed_domains =
            llm_multimodal::effective_allowed_domains(media_access.allowed_domains.as_deref());
        let media_connector = Arc::new(new_media_connector(MediaConnectorConfig {
            allow_private_hosts: allowed_domains.is_some(),
            allowed_domains,
            allowed_local_media_path: media_access.allowed_local_media_path.clone(),
            ..MediaConnectorConfig::default()
        })?);

        let placeholder_token_ids = [
            image.as_ref().map(|support| support.placeholder.marker_token_ids.as_slice()),
            video.as_ref().map(|support| support.placeholder.marker_token_ids.as_slice()),
            audio.as_ref().map(|support| support.placeholder.marker_token_ids.as_slice()),
        ]
        .into_iter()
        .flatten()
        .flatten()
        .copied()
        .collect();

        let item_limits = [MmModality::Image, MmModality::Video, MmModality::Audio]
            .into_iter()
            .map(|modality| {
                let limit = (limit_mm_per_prompt.get(&modality))
                    .and_then(MmLimitSpec::count)
                    .or_else(|| registry.default_item_limit(&context.metadata(), modality))
                    .unwrap_or(DEFAULT_MM_ITEMS_PER_PROMPT);
                (modality, limit)
            })
            .collect();

        Ok(Some(Self {
            context,
            placeholder_token_ids,
            image,
            video,
            audio,
            unserved_modalities,
            media_connector,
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

    /// Resolve the spec-backed vision lanes (image and video).
    ///
    /// A lane whose placeholder or vision processor does not resolve is
    /// disabled here; [`Self::from_loaded`] decides whether that is an error.
    /// Processor construction errors propagate to model loading.
    fn resolve_vision_lanes(
        context: &MultimodalModelContext,
        raw_spec: &'static dyn ModelProcessorSpec,
        preprocessor_config: PreProcessorConfig,
        video_preprocessor_config: PreProcessorConfig,
    ) -> Result<(Option<VisionModalitySupport>, Option<VisionModalitySupport>)> {
        // Warn and disable the modality if the placeholder resolution fails.
        let resolve_placeholder =
            |modality: Modality| match ResolvedPlaceholder::resolve(raw_spec, context, modality) {
                Ok(placeholder) => Some(placeholder),
                Err(error) => {
                    warn!(
                        model_id = context.model_id,
                        %modality,
                        error = %error.as_report(),
                        "placeholder tokens did not resolve; disabling this modality for this model"
                    );
                    None
                }
            };

        let image = if let Some(placeholder) = resolve_placeholder(Modality::Image) {
            context
                .resolve_vision_processor(raw_spec, &preprocessor_config, Modality::Image)?
                .map(|processor| VisionModalitySupport {
                    spec: ResolvedMultimodalSpec::new(raw_spec, Modality::Image),
                    placeholder,
                    processor,
                    config: preprocessor_config,
                })
        } else {
            None
        };

        let video = if let Some(placeholder) = resolve_placeholder(Modality::Video) {
            // Placeholder expansion attributes marker sequences to modalities,
            // so a marker shared with the image modality is ambiguous.
            let image_marker = image.as_ref().map(|image| &image.placeholder.marker_token_ids);
            if image_marker == Some(&placeholder.marker_token_ids) {
                warn!(
                    model_id = context.model_id,
                    token = placeholder.token,
                    "video placeholder token collides with the image placeholder; disabling video support for this model"
                );
                None
            } else {
                context
                    .resolve_vision_processor(
                        raw_spec,
                        &video_preprocessor_config,
                        Modality::Video,
                    )?
                    .map(|processor| VisionModalitySupport {
                        spec: ResolvedMultimodalSpec::new(raw_spec, Modality::Video),
                        placeholder,
                        processor,
                        config: video_preprocessor_config,
                    })
            }
        } else {
            None
        };

        Ok((image, video))
    }

    /// Resolve a spec-backed audio lane when the model advertises audio support.
    fn resolve_audio_lane(
        context: &MultimodalModelContext,
        raw_spec: &'static dyn ModelProcessorSpec,
        preprocessor_config: &PreProcessorConfig,
    ) -> Result<Option<AudioModalitySupport>> {
        if !raw_spec.modality_limits(&context.metadata())?.contains_key(&Modality::Audio) {
            return Ok(None);
        }

        let Some(processor) = context.resolve_audio_processor(raw_spec, preprocessor_config)?
        else {
            warn!(
                model_id = context.model_id,
                model_spec = raw_spec.name(),
                "model spec does not provide an audio processor; disabling audio support for this model"
            );
            return Ok(None);
        };
        Ok(Some(AudioModalitySupport {
            spec: ResolvedMultimodalSpec::new(raw_spec, Modality::Audio),
            placeholder: ResolvedPlaceholder::resolve(raw_spec, context, Modality::Audio)?,
            processor,
        }))
    }

    /// Return the template-visible placeholder token for one modality, when
    /// this model supports it.
    ///
    /// The HF renderer uses these tokens while flattening media content in
    /// string content format.
    pub fn placeholder_token(&self, modality: Modality) -> Option<&str> {
        match modality {
            Modality::Image => self.image.as_ref()?.placeholder.token.as_str().into(),
            Modality::Video => self.video.as_ref()?.placeholder.token.as_str().into(),
            Modality::Audio => self.audio.as_ref()?.placeholder.token.as_str().into(),
            Modality::ImageEmbeds => None,
        }
    }

    /// Rewrite the text a chat template writes for each media item to the
    /// modality's placeholder token, for specs that declare one (Nemotron's
    /// `<video>`). Such text cannot be matched as a multi-token marker: its
    /// tokens depend on the text around it. Like Python, at most one
    /// occurrence per item is rewritten.
    fn rewrite_rendered_markers(
        &self,
        mut prompt: String,
        media_parts: &[MediaContentPart],
    ) -> String {
        let lanes = [
            (
                self.image.as_ref().map(|support| (&support.spec, &support.placeholder)),
                MmModality::Image,
            ),
            (
                self.video.as_ref().map(|support| (&support.spec, &support.placeholder)),
                MmModality::Video,
            ),
            (
                self.audio.as_ref().map(|support| (&support.spec, &support.placeholder)),
                MmModality::Audio,
            ),
        ];
        for (lane, modality) in lanes {
            let Some((spec, placeholder)) = lane else {
                continue;
            };
            let Some(marker) = spec.raw.rendered_marker_for(spec.modality) else {
                continue;
            };
            let items = media_parts
                .iter()
                .filter(|part| media_part_limit_modality(part) == Some(modality))
                .count();
            prompt = prompt.replacen(marker, &placeholder.token, items);
        }
        prompt
    }

    fn rewrite_tokenized_markers(
        &self,
        token_ids: &mut Vec<u32>,
        media_parts: &[MediaContentPart],
    ) -> Result<()> {
        let specs = [
            self.image.as_ref().map(|support| &support.spec),
            self.video.as_ref().map(|support| &support.spec),
            self.audio.as_ref().map(|support| &support.spec),
        ];
        if !specs
            .into_iter()
            .flatten()
            .any(|spec| spec.raw.rendered_marker_for(spec.modality).is_some())
        {
            return Ok(());
        }

        let tokenizer = self.context.tokenizer();
        let prompt = tokenizer.decode(token_ids, false).map_err(|error| multimodal!("{error}"))?;
        let rewritten = self.rewrite_rendered_markers(prompt.clone(), media_parts);
        if rewritten != prompt {
            *token_ids =
                tokenizer.encode(&rewritten, false).map_err(|error| multimodal!("{error}"))?;
        }
        Ok(())
    }

    fn vision_preprocessing_context(
        &self,
        prompt_token_ids: &[u32],
        max_model_len: Option<usize>,
    ) -> VisionPreprocessingContext {
        let text_prompt_length = prompt_token_ids
            .iter()
            .filter(|token_id| !self.placeholder_token_ids.contains(token_id))
            .count();
        VisionPreprocessingContext {
            token_budget: max_model_len.map(|limit| limit.saturating_sub(text_prompt_length)),
        }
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
    max_model_len: Option<usize>,
    mm_cache: Option<&MmProcessorCache>,
) -> Result<(Prompt, Option<MmFeatures>)> {
    let media_parts = extract_media_parts(request, rendered.media_order.as_deref())?;
    if media_parts.is_empty() {
        return Ok((rendered.prompt, None));
    }
    let info = info.ok_or(Error::UnsupportedMultimodalRenderer)?;
    let mut prompt_token_ids = match rendered.prompt {
        Prompt::Text(prompt) => info
            .context
            .tokenizer()
            .encode(
                &info.rewrite_rendered_markers(prompt, &media_parts),
                request.add_special_tokens,
            )
            .map_err(|error| multimodal!("{error}"))?,
        Prompt::TokenIds(token_ids) => token_ids,
    };
    let prepared = info
        .prepare_multimodal(
            media_parts,
            &mut prompt_token_ids,
            model_dtype,
            max_model_len,
            mm_cache,
        )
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
        None => Either::Right(request.messages.iter().flat_map(|message| {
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
            .filter(|part| part.is_multimodal())
            .map(Ok)
        })),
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

fn new_media_connector(config: MediaConnectorConfig) -> Result<MediaConnector> {
    Ok(MediaConnector::new(
        // The connector finishes the build (forcing its redirect policy
        // and DNS resolver). llm-multimodal enables no reqwest TLS
        // backend; this workspace's `native-tls` feature provides it.
        reqwest_0_13::Client::builder().user_agent(format!("vLLM/{}", vllm_build_info::VERSION)),
        config,
    )?)
}

/// Wrap OpenAI base64 audio in a data URL consumed by `MediaConnector`.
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
            let supported = match feature.modality {
                MmModality::Image => self.image.is_some(),
                MmModality::Video => self.video.is_some(),
                MmModality::Audio => self.audio.is_some(),
            };
            if !supported {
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
        max_model_len: Option<usize>,
        mm_cache: Option<&MmProcessorCache>,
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
        // The expanded prefix takes up context the new media cannot use.
        let prepared = async {
            self.rewrite_tokenized_markers(&mut tail, &media_parts)?;
            self.prepare_multimodal(
                media_parts,
                &mut tail,
                model_dtype,
                max_model_len.map(|limit| limit.saturating_sub(start)),
                mm_cache,
            )
            .await
        }
        .await;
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
    /// `max_model_len`, when known, is the token budget image processors may
    /// size the prompt's images by, less its text tokens. The expanded
    /// prompt's length is validated against `max_model_len` downstream, when
    /// text generation resolves the request's max tokens.
    ///
    /// `mm_cache` is the shm processor cache for a request the engine will
    /// read: cached media skips preprocessing and is sent as its shm address.
    /// Without it, every item is preprocessed and sent inline.
    pub(crate) async fn prepare_multimodal(
        &self,
        media_parts: Vec<MediaContentPart>,
        prompt_token_ids: &mut Vec<u32>,
        model_dtype: ModelDtype,
        max_model_len: Option<usize>,
        mm_cache: Option<&MmProcessorCache>,
    ) -> Result<MmFeatures> {
        if media_parts.is_empty() {
            return Ok(Vec::new());
        }
        self.prepare_multimodal_timed(
            media_parts,
            prompt_token_ids,
            model_dtype,
            max_model_len,
            mm_cache,
        )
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
        max_model_len: Option<usize>,
        mm_cache: Option<&MmProcessorCache>,
    ) -> Result<MmFeatures> {
        let media_parts_len = media_parts.len();
        self.validate_mm_limits(&media_parts)?;
        let vision_context = self.vision_preprocessing_context(prompt_token_ids, max_model_len);
        let fetched = self.fetch_raw_media(media_parts, mm_cache).await?;

        let mut prepared = Vec::new();
        if !fetched.images.is_empty() {
            prepared.push(
                self.prepare_images(fetched.images, model_dtype, vision_context, mm_cache)
                    .await?,
            );
        }
        if !fetched.videos.is_empty() {
            prepared.push(self.prepare_videos(fetched.videos, model_dtype, mm_cache).await?);
        }
        if !fetched.audios.is_empty() {
            prepared.push(self.prepare_audios(fetched.audios, mm_cache).await?);
        }

        let mut ranges = expand_prompt_token_ids(prompt_token_ids, &prepared)?;

        let mut features = Vec::with_capacity(media_parts_len);
        for media in prepared {
            let media_ranges = ranges.remove(&media.modality).unwrap_or_default();
            if media_ranges.len() != media.items.len() {
                bail_multimodal!(
                    "number of expanded `{}` placeholders {} does not match number of media items {}",
                    media.modality,
                    media_ranges.len(),
                    media.items.len()
                );
            }
            for (item, range) in izip!(media.items, media_ranges) {
                features.push(MmFeatureSpec {
                    data: Some(item.data),
                    modality: match media.modality {
                        Modality::Image | Modality::ImageEmbeds => MmModality::Image,
                        Modality::Video => MmModality::Video,
                        Modality::Audio => MmModality::Audio,
                    },
                    identifier: item.mm_hash.clone(),
                    mm_position: range,
                    mm_hash: Some(item.mm_hash),
                    is_metadata_only: false,
                });
            }
        }
        // Mirror the Python frontend (`argsort_mm_positions`): features are
        // ordered by their placeholder position in the prompt.
        features.sort_by_key(|feature| feature.mm_position.offset);

        if features.len() != media_parts_len {
            bail_multimodal!(
                "number of built multimodal features {} does not match number of media parts {}",
                features.len(),
                media_parts_len
            );
        }
        Ok(features)
    }

    /// The resolved video spec's sampling policy for the media tracker: how
    /// the connector picks a clip's frames, and the frame rate a request
    /// without `fps` is sampled at — both read from the video preprocessor
    /// config where the model's reference processor reads them (e.g.
    /// GLM-5.3-Flash keeps 32 evenly-spread frames and resamples at the
    /// configured `fps`). `None` when the model has no video lane; the
    /// tracker then keeps its connector defaults.
    fn video_sampling_policy(&self) -> Option<(FrameSampling, Option<f64>)> {
        let video = self.video.as_ref()?;
        let config = &video.config;
        Some((
            video.spec.raw.video_frame_sampling_with(config),
            video.spec.raw.default_video_sample_fps_with(config),
        ))
    }

    /// Fetch raw media bytes concurrently without decoding, skipping fetch for
    /// warm UUID cache hits and rejecting missing UUID-only references.
    #[tracing::instrument(
        name = "mm_stage",
        target = MM_STAGE_TARGET,
        skip_all,
        fields(stage = "media_fetch")
    )]
    async fn fetch_raw_media(
        &self,
        mut media_parts: Vec<MediaContentPart>,
        mm_cache: Option<&MmProcessorCache>,
    ) -> Result<TrackedRawMedia> {
        // Python's image loader composites transparent pixels over white
        // (`rgba_background_color`), except for a processor that handles the
        // alpha channel itself (Kimi-K3, whose Python renderer keeps it).
        let transparency = match &self.image {
            Some(image) if image.processor.keeps_alpha() => TransparencyPolicy::KeepAlpha,
            _ => TransparencyPolicy::CompositeOverWhite,
        };
        let video_sampling_policy = self.video_sampling_policy();
        let mut tracker = AsyncMultiModalTracker::new(Arc::clone(&self.media_connector))
            .with_image_transparency(transparency);
        if let Some((sampling, default_fps)) = video_sampling_policy {
            tracker = tracker
                .with_video_frame_sampling(sampling)
                .with_default_video_sample_fps(default_fps);
        }
        let video_sampling = video_sampling_policy.map(|(sampling, _)| sampling);
        for part in &mut media_parts {
            if let Some(modality) = media_part_limit_modality(part) {
                let supported = match modality {
                    MmModality::Image => self.image.is_some(),
                    MmModality::Video => self.video.is_some(),
                    MmModality::Audio => self.audio.is_some(),
                };
                if !supported {
                    return Err(self.unsupported_modality(modality));
                }
            }
            apply_video_fps(part, video_sampling)?;
        }
        tracker
            .fetch_all(media_parts, |modality, key| {
                self.mm_cache_for(modality, mm_cache).is_some_and(|cache| cache.is_cached(key))
            })
            .await
    }
}

/// Check a video part's requested sampling rate against the model's frame
/// sampling, and scope a client uuid by the rate: as in Python, the uuid alone
/// does not identify frames sampled at a per-request rate.
fn apply_video_fps(part: &mut MediaContentPart, sampling: Option<FrameSampling>) -> Result<()> {
    let MediaContentPart::VideoUrl {
        uuid,
        fps: Some(fps),
        ..
    } = part
    else {
        return Ok(());
    };
    if let Some(FrameSampling::UpTo { .. }) = sampling {
        return Err(Error::UnsupportedMultimodalContent(
            "video fps for a model that samples a fixed number of frames",
        ));
    }
    if let Some(uuid) = uuid {
        *uuid = format!("{uuid}@fps={fps}");
    }
    Ok(())
}

/// Adapter from the frontend tokenizer trait to `llm-multimodal`.
#[derive(Clone)]
struct TokenizerResolver(DynTokenizer);

impl TokenResolver for TokenizerResolver {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.0.id_to_token(id)
    }

    fn encode_text(&self, text: &str) -> Option<Vec<u32>> {
        self.0.encode(text, false).ok()
    }
}

#[cfg(test)]
mod tests;
