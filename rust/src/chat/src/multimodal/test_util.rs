// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Multimodal test helpers and internals for the spec tests of model crates,
//! behind the `test-util` feature. Not a stable API.

use std::collections::HashMap;
use std::sync::Arc;

use llm_multimodal::registry::Tokenizer as TokenResolver;
use llm_multimodal::{
    AudioClip, FrameSampling, ImageSize, MediaContentPart, Modality, ModelMetadata,
    ModelProcessorSpec, PreProcessorConfig, PreprocessedEncoderInputs, PromptReplacement,
    VideoClip,
};
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::{MmFeatures, MmKwargsItem, PlaceholderRange};
use vllm_text::tokenizer::{DynTokenizer, Tokenizer};

use super::{
    MmModality, MultimodalModelContext, MultimodalModelInfo, MultimodalRegistry, PreparedMedia,
    ResolvedMultimodalSpec, TokenizerResolver, expand, item,
};
use crate::error::Result;

/// Ported from `llm-multimodal`'s `registry::test_helpers`, which is
/// `pub(super)` there and cannot be imported.
pub struct TestTokenizer {
    vocab: HashMap<String, u32>,
}

impl TestTokenizer {
    pub fn new(pairs: &[(&str, u32)]) -> Self {
        let vocab = pairs.iter().map(|(token, id)| ((*token).to_string(), *id)).collect();
        Self { vocab }
    }
}

impl TokenResolver for TestTokenizer {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.vocab.iter().find(|&(_, &v)| v == id).map(|(k, _)| k.clone())
    }

    fn encode_text(&self, _text: &str) -> Option<Vec<u32>> {
        Some(Vec::new())
    }
}

pub fn test_preprocessed_with_tokens(
    item_sizes: &[ImageSize],
    feature_token_counts: &[usize],
) -> PreprocessedEncoderInputs {
    let sizes: Vec<(u32, u32)> = item_sizes.iter().map(|s| (s.height, s.width)).collect();
    PreprocessedEncoderInputs {
        encoder_input: ndarray::ArrayD::zeros(vec![1, 3, 336, 336]).into(),
        feature_token_counts: feature_token_counts.to_vec(),
        item_sizes: sizes,
        model_specific: HashMap::new(),
    }
}

/// One modality's preprocessed media.
pub struct Prepared {
    /// One replacement per media item, in request order.
    pub replacements: Vec<Arc<PromptReplacement>>,
    /// One entry per media item, aligned with `replacements`.
    pub items: Vec<PreparedItem>,
    media: PreparedMedia,
}

impl From<PreparedMedia> for Prepared {
    fn from(media: PreparedMedia) -> Self {
        Self {
            replacements: media.replacements.clone(),
            items: media.items.iter().map(PreparedItem::from).collect(),
            media,
        }
    }
}

/// One media item's engine kwargs.
pub struct PreparedItem {
    pub data: MmKwargsItem,
}

impl From<&super::PreparedItem> for PreparedItem {
    fn from(item: &super::PreparedItem) -> Self {
        Self {
            data: item.data.clone(),
        }
    }
}

/// Resolve the spec for `metadata` through `registry`.
pub fn lookup_spec(
    registry: &MultimodalRegistry,
    metadata: &ModelMetadata<'_>,
) -> Option<&'static dyn ModelProcessorSpec> {
    registry.lookup_spec(metadata)
}

/// Resolve multimodal support for a test checkpoint as model loading does,
/// with default preprocessor configs and no `--limit-mm-per-prompt`.
pub fn test_info(
    registry: &MultimodalRegistry,
    model_type: &str,
    config: serde_json::Value,
    tokenizer: DynTokenizer,
) -> MultimodalModelInfo {
    let context = MultimodalModelContext {
        model_id: format!("{model_type}-test"),
        model_type: Some(model_type.to_string()),
        config,
        tokenizer: TokenizerResolver(tokenizer),
    };
    let model_spec = context.resolve_model_spec(registry).expect("model spec should resolve");
    MultimodalModelInfo::from_loaded(
        context,
        model_spec,
        PreProcessorConfig::default(),
        PreProcessorConfig::default(),
        PreProcessorConfig::default(),
        HashMap::new(),
        &Default::default(),
        registry,
    )
    .unwrap()
    .unwrap_or_else(|| panic!("{model_type} multimodal support should resolve"))
}

/// The model metadata the specs of `info` see.
pub fn metadata(info: &MultimodalModelInfo) -> ModelMetadata<'_> {
    info.context.metadata()
}

/// The tokenizer `info` was resolved with.
pub fn tokenizer(info: &MultimodalModelInfo) -> &dyn Tokenizer {
    info.context.tokenizer()
}

/// The frame sampling and default sample rate of the video lane of `info`.
pub fn video_sampling_policy(info: &MultimodalModelInfo) -> Option<(FrameSampling, Option<f64>)> {
    info.video_sampling_policy()
}

/// The resolved support of one modality lane.
#[derive(Debug)]
pub struct ModalitySupport<'a> {
    /// The token IDs of the rendered placeholder marker.
    pub marker_token_ids: &'a [u32],
    /// The embed token ID marked in `is_embed` masks.
    pub embed_token_id: u32,
    /// The engine kwarg name of the primary encoder input.
    pub primary_key: &'a str,
    /// The vision preprocessor's model name; `None` for audio.
    pub processor_name: Option<&'a str>,
}

/// The resolved support of `modality` in `info`, or `None` when no lane
/// serves it.
pub fn modality_support(
    info: &MultimodalModelInfo,
    modality: Modality,
) -> Option<ModalitySupport<'_>> {
    fn vision(support: &super::VisionModalitySupport) -> ModalitySupport<'_> {
        ModalitySupport {
            marker_token_ids: &support.placeholder.marker_token_ids,
            embed_token_id: support.placeholder.embed_token_id,
            primary_key: support.spec.primary_key(),
            processor_name: Some(support.processor.model_name()),
        }
    }
    match modality {
        Modality::Image => info.image.as_ref().map(vision),
        Modality::Video => info.video.as_ref().map(vision),
        Modality::Audio => info.audio.as_ref().map(|support| ModalitySupport {
            marker_token_ids: &support.placeholder.marker_token_ids,
            embed_token_id: support.placeholder.embed_token_id,
            primary_key: support.spec.primary_key(),
            processor_name: None,
        }),
        Modality::ImageEmbeds => None,
    }
}

/// Fetch, preprocess, and expand `media_parts` into `prompt_token_ids`,
/// without a context length or processor cache.
pub async fn prepare_multimodal(
    info: &MultimodalModelInfo,
    media_parts: Vec<MediaContentPart>,
    prompt_token_ids: &mut Vec<u32>,
    model_dtype: ModelDtype,
) -> Result<MmFeatures> {
    info.prepare_multimodal(media_parts, prompt_token_ids, model_dtype, None, None)
        .await
}

/// Preprocess decoded video clips one by one, without a processor cache.
pub async fn prepare_videos(
    info: &MultimodalModelInfo,
    clips: Vec<Arc<VideoClip>>,
    model_dtype: ModelDtype,
) -> Result<Prepared> {
    let support = info
        .video
        .as_ref()
        .ok_or_else(|| info.unsupported_modality(MmModality::Video))?;
    let (mut replacements, mut items) = (Vec::new(), Vec::new());
    for (index, clip) in clips.into_iter().enumerate() {
        let (replacement, item) = info
            .preprocess_video_item(support, clip, format!("video-{index}"), model_dtype)
            .await?;
        replacements.push(replacement);
        items.push(item);
    }
    Ok(PreparedMedia::from_preprocessed(
        Modality::Video,
        support.placeholder.clone(),
        replacements,
        items,
    )
    .into())
}

/// Preprocess decoded audio clips as one batch, without a processor cache.
pub async fn prepare_audios(
    info: &MultimodalModelInfo,
    clips: Vec<Arc<AudioClip>>,
) -> Result<Prepared> {
    let support = info
        .audio
        .as_ref()
        .ok_or_else(|| info.unsupported_modality(MmModality::Audio))?;
    let hashes = (0..clips.len()).map(|index| format!("audio-{index}")).collect();
    let preprocessed = info.preprocess_audios(support, &clips).await?;
    let (replacements, items) =
        support
            .spec
            .build_batch(&info.context, preprocessed, hashes, ModelDtype::Float32)?;
    Ok(PreparedMedia::from_preprocessed(
        Modality::Audio,
        support.placeholder.clone(),
        replacements,
        items,
    )
    .into())
}

/// Expand each prepared modality's placeholder markers in `prompt_token_ids`.
pub fn expand_prompt_token_ids(
    prompt_token_ids: &mut Vec<u32>,
    prepared: &[Prepared],
) -> Result<HashMap<Modality, Vec<PlaceholderRange>>> {
    let media = prepared.iter().map(|prepared| prepared.media.clone()).collect::<Vec<_>>();
    expand::expand_prompt_token_ids(prompt_token_ids, &media)
}

/// Split one batch of `spec`'s preprocessed `modality` tensors into engine
/// kwargs per media item.
pub fn build_batched_items(
    spec: &'static dyn ModelProcessorSpec,
    modality: Modality,
    preprocessed: PreprocessedEncoderInputs,
    mm_hashes: Vec<String>,
    float_dtype: ModelDtype,
) -> Result<Vec<PreparedItem>> {
    let items = item::build_batched_items(
        &ResolvedMultimodalSpec::new(spec, modality),
        preprocessed,
        mm_hashes,
        float_dtype,
    )?;
    Ok(items.iter().map(PreparedItem::from).collect())
}
