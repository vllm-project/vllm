// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! What processes a model's media, and what is the same whichever backend does.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use itertools::izip;
use llm_multimodal::{MediaConnector, MediaContentPart};
use tracing::info;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::{MmFeatures, MmModality, PlaceholderRange};
use vllm_llm::EncodedMedia;
use vllm_text::tokenizer::DynTokenizer;

use super::tracker::AsyncMultiModalTracker;
use super::{
    MediaAccess, MmCachePins, MmLimitPerPrompt, MultimodalConfigFiles, MultimodalModelInfo,
    MultimodalRegistry, RawMediaAtPlaceholder, media_connector, media_part_limit_modality,
    preprocessed,
};
use crate::error::{
    Error, Result, bail_invalid_preprocessed_multimodal, bail_multimodal, multimodal,
};

/// Processes the media of one loaded model. A backend must only implement
/// [`Self::modalities`] and [`Self::process`]; the other methods have defaults
/// built on them, for a backend to replace with cheaper ones.
#[async_trait::async_trait]
pub trait MmProcessor: Send + Sync {
    /// The modalities the model takes here.
    fn modalities(&self) -> &HashMap<MmModality, ModalitySupport>;

    /// Process a request's media and expand their markers in its prompt.
    async fn process(&self, request: MmRequest<'_>, dtype: ModelDtype) -> Result<ProcessedPrompt>;

    /// Expand the markers as [`Self::process`] does, without the features.
    async fn layout(&self, request: MmRequest<'_>) -> Result<PromptLayout> {
        layout_by_processing(self, request).await
    }

    /// Process media whose markers the caller has already expanded in the
    /// prompt, and check them against the backend's own expansion. Returns one
    /// feature per item, in order. The default expects an item to expand the
    /// same whatever surrounds its marker.
    async fn process_at_placeholders(
        &self,
        request: PlacedRequest<'_>,
        dtype: ModelDtype,
    ) -> Result<MmFeatures> {
        process_placed_by_expanding(self, request, dtype).await
    }

    /// The error for media of a modality missing from [`Self::modalities`].
    fn unsupported_modality(&self, modality: MmModality) -> Error {
        Error::UnsupportedModality {
            modality: modality.as_str().to_owned(),
        }
    }
}

/// A library that processes media. [`MultimodalRegistry::register_backend`]
/// adds one.
pub trait MmBackend: Send + Sync {
    fn name(&self) -> &'static str;

    /// The processor of `model`, or `None` to leave it to the next backend.
    fn load(&self, model: &MmModel<'_>) -> Result<Option<Arc<dyn MmProcessor>>>;
}

/// The model a backend loads a processor for.
pub struct MmModel<'a> {
    pub model_id: &'a str,
    pub model_type: Option<&'a str>,
    pub files: MultimodalConfigFiles<'a>,
    pub tokenizer: DynTokenizer,
    pub limit_mm_per_prompt: &'a MmLimitPerPrompt,
    pub mm_processor_kwargs: &'a HashMap<String, serde_json::Value>,
    /// Fetches media under the operator's access rules.
    pub connector: Arc<MediaConnector>,
}

/// How a model takes one modality.
#[derive(Clone, Debug)]
pub struct ModalitySupport {
    /// The marker of one item, which the chat template writes.
    pub placeholder: String,
    /// What some templates write instead, to be rewritten to `placeholder`.
    /// Its tokens may depend on the text around it.
    pub rendered_marker: Option<String>,
    /// The tokens of the marker in a rendered prompt.
    pub marker_token_ids: Vec<u32>,
    /// Tokenize the text before, between and after the items as separate
    /// prompts, each with its own special tokens. For at most one modality.
    pub splits_prompt: bool,
    /// Most items per prompt.
    pub limit: usize,
}

/// A prompt with one marker per media item, and the items.
pub struct MmRequest<'a> {
    pub prompt_token_ids: Vec<u32>,
    pub media: Vec<MediaContentPart>,
    /// The length the expanded prompt should keep within, text included, which
    /// some models size images by.
    pub max_model_len: Option<usize>,
    /// The shm processor cache of the engine that will read the features.
    pub mm_cache: Option<&'a MmCachePins>,
}

/// A prompt the caller has expanded, and the media at their placeholders.
pub struct PlacedRequest<'a> {
    pub prompt_token_ids: &'a [u32],
    pub media: Vec<RawMediaAtPlaceholder>,
    /// Tokens the media may take together.
    pub token_budget: Option<usize>,
    pub mm_cache: Option<&'a MmCachePins>,
}

/// An expanded prompt with its features, in prompt order.
pub struct ProcessedPrompt {
    pub prompt_token_ids: Vec<u32>,
    pub features: MmFeatures,
}

/// An expanded prompt and where its media are, in prompt order.
#[derive(Debug, PartialEq)]
pub struct PromptLayout {
    pub prompt_token_ids: Vec<u32>,
    pub items: Vec<ItemLayout>,
}

#[derive(Debug, PartialEq)]
pub struct ItemLayout {
    pub modality: MmModality,
    /// The key of the feature. A worker checks the one a remote frontend sends,
    /// so every backend must derive it alike.
    pub mm_hash: String,
    pub range: PlaceholderRange,
}

/// The default [`MmProcessor::layout`].
pub(super) async fn layout_by_processing<P: MmProcessor + ?Sized>(
    processor: &P,
    request: MmRequest<'_>,
) -> Result<PromptLayout> {
    // The dtype only decides how the dropped tensors are written.
    let processed = processor.process(request, ModelDtype::Float32).await?;
    let items = processed.features.into_iter().map(|feature| ItemLayout {
        modality: feature.modality,
        mm_hash: feature.mm_hash.unwrap_or(feature.identifier),
        range: feature.mm_position,
    });
    Ok(PromptLayout {
        prompt_token_ids: processed.prompt_token_ids,
        items: items.collect(),
    })
}

/// The default [`MmProcessor::process_at_placeholders`]: process the items in a
/// prompt of their markers alone, and compare what each expands to.
async fn process_placed_by_expanding<P: MmProcessor + ?Sized>(
    processor: &P,
    request: PlacedRequest<'_>,
    dtype: ModelDtype,
) -> Result<MmFeatures> {
    let mut prompt = Vec::new();
    let mut media = Vec::with_capacity(request.media.len());
    let mut declared = Vec::with_capacity(request.media.len());
    for item in request.media {
        let modality = media_part_limit_modality(&item.part)
            .ok_or_else(|| multimodal!("media item without a payload"))?;
        let support = (processor.modalities().get(&modality))
            .ok_or_else(|| processor.unsupported_modality(modality))?;
        prompt.extend_from_slice(&support.marker_token_ids);
        media.push(item.part);
        declared.push((modality, item.offset, item.length, item.expected_mm_hash));
    }
    let mut processed = processor
        .process(
            MmRequest {
                prompt_token_ids: prompt,
                media,
                max_model_len: request.token_budget,
                mm_cache: request.mm_cache,
            },
            dtype,
        )
        .await?;
    if processed.features.len() != declared.len() {
        bail_multimodal!(
            "{} features for {} media items",
            processed.features.len(),
            declared.len()
        );
    }
    for (index, (feature, (modality, offset, length, mm_hash))) in
        izip!(&mut processed.features, declared).enumerate()
    {
        let kind = modality.as_str();
        if let Some(expected) = mm_hash
            && feature.mm_hash.as_deref() != Some(&expected)
        {
            bail_invalid_preprocessed_multimodal!(
                "{kind} placeholder[{index}] mm_hash mismatch: wire declared `{expected}`, worker computed `{}`",
                feature.mm_hash.as_deref().unwrap_or_default()
            );
        }
        let own = &mut feature.mm_position;
        if length != own.length {
            bail_invalid_preprocessed_multimodal!(
                "{kind} placeholder[{index}] length {length} does not match expected {}",
                own.length
            );
        }
        if request.prompt_token_ids[offset..offset + length]
            != processed.prompt_token_ids[own.offset..own.offset + own.length]
        {
            bail_invalid_preprocessed_multimodal!(
                "{kind} placeholder[{index}] prompt token_ids at [{offset}..{}) do not match the model's expansion",
                offset + length
            );
        }
        own.offset = offset;
    }
    Ok(processed.features)
}

/// A loaded model's media path: limits, fetching, and what each kind of
/// request takes from the processor.
#[derive(Clone)]
pub struct MmSupport {
    pub(crate) processor: Arc<dyn MmProcessor>,
    pub(crate) connector: Arc<MediaConnector>,
    pub(crate) tokenizer: DynTokenizer,
}

impl MmSupport {
    /// The media path of a model, from the first registered backend that serves
    /// it, else `llm-multimodal`. `None` for a text-only model.
    pub fn load(
        model_id: String,
        model_type: Option<String>,
        files: MultimodalConfigFiles<'_>,
        tokenizer: DynTokenizer,
        limit_mm_per_prompt: MmLimitPerPrompt,
        mm_processor_kwargs: &HashMap<String, serde_json::Value>,
        media_access: &MediaAccess,
        registry: &MultimodalRegistry,
    ) -> Result<Option<Self>> {
        if !registry.backends.is_empty() {
            let model = MmModel {
                model_id: &model_id,
                model_type: model_type.as_deref(),
                files,
                tokenizer: tokenizer.clone(),
                limit_mm_per_prompt: &limit_mm_per_prompt,
                mm_processor_kwargs,
                connector: media_connector(media_access)?,
            };
            for backend in &registry.backends {
                if let Some(processor) = backend.load(&model)? {
                    info!(backend = backend.name(), "loaded multimodal processor");
                    return Ok(Some(Self {
                        processor,
                        connector: model.connector,
                        tokenizer,
                    }));
                }
            }
        }
        let info = MultimodalModelInfo::from_paths(
            model_id,
            model_type,
            files,
            tokenizer,
            limit_mm_per_prompt,
            mm_processor_kwargs,
            media_access,
            registry,
        )?;
        Ok(info.map(MultimodalModelInfo::into_support))
    }

    pub fn placeholder_token(&self, modality: MmModality) -> Option<&str> {
        Some(&self.processor.modalities().get(&modality)?.placeholder)
    }

    /// Tokenize a rendered prompt, leaving the marker tokens of its media for
    /// placeholder expansion.
    pub(crate) fn encode(
        &self,
        prompt: String,
        media: &[MediaContentPart],
        add_special_tokens: bool,
    ) -> Result<Vec<u32>> {
        let prompt = self.rewrite_rendered_markers(prompt, media);
        let encode = |text: &str, add_special_tokens| {
            (self.tokenizer.encode(text, add_special_tokens))
                .map_err(|error| multimodal!("{error}"))
        };
        let mut modalities = self.processor.modalities().values();
        let Some(split) = modalities.find(|support| support.splits_prompt) else {
            return encode(&prompt, add_special_tokens);
        };

        // Expansion replaces the first marker of each item, so a later one is text.
        let pieces = prompt.splitn(media.len() + 1, &split.placeholder);
        let mut token_ids = Vec::new();
        for (index, text) in pieces.enumerate() {
            if index > 0 {
                token_ids.extend(&split.marker_token_ids);
            }
            token_ids.extend(encode(text, true)?);
        }
        Ok(token_ids)
    }

    /// Rewrite the text a template writes for media to their markers, at most
    /// one occurrence per item, as Python does.
    pub(super) fn rewrite_rendered_markers(
        &self,
        mut prompt: String,
        media: &[MediaContentPart],
    ) -> String {
        for modality in [MmModality::Image, MmModality::Video, MmModality::Audio] {
            let Some(support) = self.processor.modalities().get(&modality) else {
                continue;
            };
            if let Some(marker) = &support.rendered_marker {
                let items = media
                    .iter()
                    .filter(|part| media_part_limit_modality(part) == Some(modality))
                    .count();
                prompt = prompt.replacen(marker, &support.placeholder, items);
            }
        }
        prompt
    }

    /// Reject items of modalities the model does not take, and more items of
    /// one than it may take, before any is fetched.
    pub(super) fn check_items(&self, items: impl IntoIterator<Item = MmModality>) -> Result<()> {
        let mut counts = HashMap::<MmModality, usize>::new();
        for modality in items {
            *counts.entry(modality).or_default() += 1;
        }
        for (modality, count) in counts {
            let support = (self.processor.modalities().get(&modality))
                .ok_or_else(|| self.processor.unsupported_modality(modality))?;
            if count > support.limit {
                return Err(Error::MmLimitExceeded {
                    modality: modality.as_str().to_owned(),
                    limit: support.limit,
                });
            }
        }
        Ok(())
    }

    /// Features for an engine this process talks to.
    pub(crate) async fn prepare(
        &self,
        request: MmRequest<'_>,
        dtype: ModelDtype,
    ) -> Result<ProcessedPrompt> {
        let count = request.media.len();
        self.check_items(request.media.iter().filter_map(media_part_limit_modality))?;
        let processed = self.processor.process(request, dtype).await?;
        if processed.features.len() != count {
            bail_multimodal!(
                "number of built multimodal features {} does not match number of media parts {count}",
                processed.features.len(),
            );
        }
        Ok(processed)
    }

    /// Encoded media for a remote worker, their markers expanded.
    pub(crate) async fn prepare_encoded(
        &self,
        request: MmRequest<'_>,
    ) -> Result<(Vec<u32>, Vec<EncodedMedia>)> {
        self.check_items(request.media.iter().filter_map(media_part_limit_modality))?;
        let keys = request
            .media
            .iter()
            .map(encoded_media_key)
            .collect::<Result<Vec<(MmModality, Option<String>)>>>()?;
        let fetched = AsyncMultiModalTracker::new(Arc::clone(&self.connector))
            .fetch_encoded(request.media)
            .await?;
        // The worker gets the bytes alone, so they are all the layout goes by.
        let media =
            izip!(&fetched, &keys).map(|(bytes, (modality, _))| encoded_part(*modality, bytes));
        let layout = self
            .processor
            .layout(MmRequest {
                media: media.collect(),
                ..request
            })
            .await?;
        if layout.items.len() != fetched.len() {
            bail_multimodal!(
                "number of expanded media placeholders {} does not match number of media items {}",
                layout.items.len(),
                fetched.len()
            );
        }
        // The layout is in prompt order, the media in request order: the two
        // agree within a modality.
        let mut waiting = HashMap::<MmModality, VecDeque<_>>::new();
        for (bytes, (modality, uuid)) in izip!(fetched, keys) {
            waiting.entry(modality).or_default().push_back((bytes, uuid));
        }
        let encoded = layout.items.into_iter().map(|item| {
            let (bytes, uuid) =
                waiting.get_mut(&item.modality).and_then(VecDeque::pop_front).ok_or_else(|| {
                    multimodal!("a placeholder without its {} item", item.modality.as_str())
                })?;
            Ok(EncodedMedia {
                modality: item.modality,
                bytes,
                uuid,
                mm_hash: item.mm_hash,
                offset: item.range.offset,
                length: item.range.length,
            })
        });
        Ok((layout.prompt_token_ids, encoded.collect::<Result<_>>()?))
    }

    /// Check features the caller preprocessed. `prompt_len` includes all
    /// expanded placeholders.
    pub(crate) fn prepare_preprocessed(
        &self,
        mut features: MmFeatures,
        prompt_len: usize,
    ) -> Result<MmFeatures> {
        preprocessed::validate_features(&mut features, prompt_len)?;
        self.check_items(features.iter().map(|feature| feature.modality))?;
        Ok(features)
    }

    /// Process media whose markers follow the already expanded `features`, and
    /// append their features. The prompt before them is left as it is.
    pub(crate) async fn append_unexpanded(
        &self,
        features: &mut MmFeatures,
        media: Vec<MediaContentPart>,
        prompt_token_ids: &mut Vec<u32>,
        dtype: ModelDtype,
        max_model_len: Option<usize>,
        mm_cache: Option<&MmCachePins>,
    ) -> Result<()> {
        let start = features
            .iter()
            .map(|feature| feature.mm_position.offset + feature.mm_position.length)
            .max()
            .unwrap_or(0);
        // Limits count every item of the prompt, not each input kind alone.
        self.check_items(
            features
                .iter()
                .map(|feature| feature.modality)
                .chain(media.iter().filter_map(media_part_limit_modality)),
        )?;
        let tail = prompt_token_ids.split_off(start);
        let appended = async {
            let tail = self.rewrite_tokenized_markers(tail, &media)?;
            self.prepare(
                MmRequest {
                    prompt_token_ids: tail,
                    media,
                    // The expanded prefix takes up context the media cannot use.
                    max_model_len: max_model_len.map(|limit| limit.saturating_sub(start)),
                    mm_cache,
                },
                dtype,
            )
            .await
        }
        .await
        .map_err(|source| match start {
            0 => source,
            offset => Error::MediaAfterPreprocessed {
                offset,
                source: Box::new(source),
            },
        })?;
        prompt_token_ids.extend(appended.prompt_token_ids);
        preprocessed::validate_batching(features.iter().chain(&appended.features))?;
        features.extend(appended.features.into_iter().map(|mut feature| {
            feature.mm_position.offset += start;
            feature
        }));
        Ok(())
    }

    pub(super) fn rewrite_tokenized_markers(
        &self,
        token_ids: Vec<u32>,
        media: &[MediaContentPart],
    ) -> Result<Vec<u32>> {
        let rewrites = |support: &ModalitySupport| support.rendered_marker.is_some();
        if !self.processor.modalities().values().any(rewrites) {
            return Ok(token_ids);
        }
        let prompt = self
            .tokenizer
            .decode(&token_ids, false)
            .map_err(|error| multimodal!("{error}"))?;
        let rewritten = self.rewrite_rendered_markers(prompt.clone(), media);
        if rewritten == prompt {
            return Ok(token_ids);
        }
        self.tokenizer.encode(&rewritten, false).map_err(|error| multimodal!("{error}"))
    }

    /// Process media whose placeholders the caller has expanded anywhere in
    /// the prompt, and merge their features into `features`.
    pub(crate) async fn append_at_placeholders(
        &self,
        features: &mut MmFeatures,
        media: Vec<RawMediaAtPlaceholder>,
        prompt_token_ids: &[u32],
        dtype: ModelDtype,
        max_model_len: Option<usize>,
        mm_cache: Option<&MmCachePins>,
    ) -> Result<()> {
        if media.is_empty() {
            return Ok(());
        }
        let mut media_tokens: usize =
            features.iter().map(|feature| feature.mm_position.length).sum();
        for (index, item) in media.iter().enumerate() {
            let modality = media_part_limit_modality(&item.part).ok_or_else(|| {
                Error::InvalidPreprocessedMultimodal {
                    message: "media item with a placeholder must carry a media payload".to_owned(),
                }
            })?;
            // A uuid keys the item in place of the hash of its bytes, so a warm
            // cache would serve it without the bytes `mm_hash` identifies.
            if item.expected_mm_hash.is_some() && part_uuid(&item.part).is_some() {
                bail_invalid_preprocessed_multimodal!(
                    "{} placeholder[{index}] cannot carry both mm_hash and uuid",
                    modality.as_str()
                );
            }
            preprocessed::validate_placeholder_span(
                modality,
                item.offset,
                item.length,
                prompt_token_ids.len(),
            )?;
            media_tokens = media_tokens.saturating_add(item.length);
        }
        self.check_items(
            features
                .iter()
                .map(|feature| feature.modality)
                .chain(media.iter().filter_map(|item| media_part_limit_modality(&item.part))),
        )?;
        let text_tokens = prompt_token_ids.len().saturating_sub(media_tokens);
        let appended = self
            .processor
            .process_at_placeholders(
                PlacedRequest {
                    prompt_token_ids,
                    media,
                    token_budget: max_model_len.map(|limit| limit.saturating_sub(text_tokens)),
                    mm_cache,
                },
                dtype,
            )
            .await?;
        preprocessed::validate_batching(features.iter().chain(&appended))?;
        features.extend(appended);
        features.sort_by_key(|feature| feature.mm_position.offset);
        preprocessed::validate_overlaps(features)
    }
}

fn part_uuid(part: &MediaContentPart) -> Option<&String> {
    match part {
        MediaContentPart::Text { .. } => None,
        MediaContentPart::ImageUrl { uuid, .. }
        | MediaContentPart::ImageBase64 { uuid, .. }
        | MediaContentPart::ImageData { uuid, .. }
        | MediaContentPart::ImageEmbeds { uuid, .. }
        | MediaContentPart::VideoUrl { uuid, .. }
        | MediaContentPart::VideoData { uuid, .. }
        | MediaContentPart::AudioUrl { uuid, .. }
        | MediaContentPart::AudioBase64 { uuid, .. }
        | MediaContentPart::AudioData { uuid, .. } => uuid.as_ref(),
    }
}

/// The modality and the caller's uuid of an item a remote worker preprocesses,
/// which must need no more than its encoded bytes.
fn encoded_media_key(part: &MediaContentPart) -> Result<(MmModality, Option<String>)> {
    let option = match part {
        MediaContentPart::ImageUrl {
            max_long_side_pixel: Some(_),
            ..
        }
        | MediaContentPart::ImageBase64 {
            max_long_side_pixel: Some(_),
            ..
        }
        | MediaContentPart::VideoUrl {
            max_long_side_pixel: Some(_),
            ..
        } => Some("max_long_side_pixel with a remote worker"),
        MediaContentPart::VideoUrl { fps: Some(_), .. } => Some("video fps with a remote worker"),
        MediaContentPart::ImageEmbeds { .. } => Some("image_embeds"),
        _ => None,
    };
    if let Some(option) = option {
        return Err(Error::UnsupportedMultimodalContent(option));
    }
    let modality = media_part_limit_modality(part)
        .ok_or_else(|| multimodal!("media item without a payload"))?;
    Ok((modality, part_uuid(part).cloned()))
}

fn encoded_part(modality: MmModality, bytes: &[u8]) -> MediaContentPart {
    let (data, mime_type, uuid) = (bytes.to_vec(), None, None);
    match modality {
        MmModality::Image => MediaContentPart::ImageData {
            data,
            mime_type,
            uuid,
            detail: None,
        },
        MmModality::Video => MediaContentPart::VideoData {
            data,
            mime_type,
            uuid,
        },
        MmModality::Audio => MediaContentPart::AudioData {
            data,
            mime_type,
            uuid,
        },
    }
}
