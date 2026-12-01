// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Request-scoped raw-media tracker with warm-UUID skip-fetch.
//!
//! Unlike `llm_multimodal::AsyncMultiModalTracker` (which fetches and decodes
//! eagerly per pushed part), this tracker collects raw bytes lazily at
//! `finalize()` time so warm UUID hits skip network I/O and missing UUID-only
//! references fail fast before any fetch starts.

use std::future::Future;
use std::sync::Arc;

use llm_multimodal::tracker::{MAX_SAMPLE_FPS, MIN_SAMPLE_FPS};
use llm_multimodal::{
    AudioSource, FetchSourceKind, FrameSampling, ImageDetail, ImageFetchConfig, ImageSource,
    MediaConnector, MediaConnectorError, MediaContentPart, MediaSource, Modality, MultiModalError,
    RawMedia, TransparencyPolicy, VideoFetchConfig, VideoSource,
};

use crate::error::{Result, bail_mm_uuid_reference};

/// Encoded media payload ready for decoding on cache miss, or a warm-UUID
/// reference whose fetch is deferred until a miss actually occurs.
pub(super) enum RawMediaInput<S, Cfg = ()> {
    Fetched(RawMedia<S>, Cfg),
    Deferred {
        source: Option<MediaSource>,
        cfg: Cfg,
        modality_index: usize,
    },
}

impl<S, Cfg> RawMediaInput<S, Cfg> {
    pub(super) async fn resolve_bytes<Fut>(
        self,
        modality: Modality,
        fetch: impl FnOnce(MediaSource) -> Fut,
    ) -> Result<(RawMedia<S>, Cfg)>
    where
        Fut: Future<Output = std::result::Result<RawMedia<S>, MediaConnectorError>>,
    {
        match self {
            Self::Fetched(raw, cfg) => Ok((raw, cfg)),
            Self::Deferred {
                source: Some(source),
                cfg,
                ..
            } => Ok((fetch(source).await?, cfg)),
            Self::Deferred {
                source: None,
                modality_index,
                ..
            } => bail_mm_uuid_reference!(
                "Cache miss for {modality} at index {modality_index} but data is not provided."
            ),
        }
    }
}

/// Request-scoped fetched raw media, split per modality with tagged cache keys
/// (`uuid:{uuid}` or `content:{hash}`) preserved in request order.
#[derive(Default)]
pub(super) struct TrackedRawMedia {
    pub(super) images: Vec<(RawMediaInput<ImageSource, ImageFetchConfig>, String)>,
    pub(super) videos: Vec<(RawMediaInput<VideoSource, VideoFetchConfig>, String)>,
    pub(super) audios: Vec<(RawMediaInput<AudioSource>, String)>,
}

/// Request-scoped raw-media tracker decoupling raw byte acquisition from
/// decoding and multimodal cache ownership.
pub(super) struct AsyncMultiModalTracker<F = fn(Modality, &str) -> bool> {
    connector: Arc<MediaConnector>,
    image_transparency: TransparencyPolicy,
    video_frame_sampling: FrameSampling,
    default_video_sample_fps: Option<f64>,
    is_cached: F,
    image_plans: Vec<(FetchPlan, ImageFetchConfig)>,
    video_plans: Vec<(FetchPlan, VideoFetchConfig)>,
    audio_plans: Vec<(FetchPlan, ())>,
    image_count: usize,
    video_count: usize,
    audio_count: usize,
    missing_without_data: Vec<(Modality, Vec<usize>)>,
}

impl AsyncMultiModalTracker {
    pub(super) fn new(connector: Arc<MediaConnector>) -> Self {
        Self {
            connector,
            image_transparency: TransparencyPolicy::CompositeOverWhite,
            video_frame_sampling: FrameSampling::default(),
            default_video_sample_fps: None,
            is_cached: |_, _| false,
            image_plans: Vec::new(),
            video_plans: Vec::new(),
            audio_plans: Vec::new(),
            image_count: 0,
            video_count: 0,
            audio_count: 0,
            missing_without_data: Vec::new(),
        }
    }
}

impl<F: Fn(Modality, &str) -> bool> AsyncMultiModalTracker<F> {
    pub(super) fn with_image_transparency(mut self, transparency: TransparencyPolicy) -> Self {
        self.image_transparency = transparency;
        self
    }

    pub(super) fn with_video_frame_sampling(mut self, sampling: FrameSampling) -> Self {
        self.video_frame_sampling = sampling;
        self
    }

    pub(super) fn with_default_video_sample_fps(mut self, fps: Option<f64>) -> Self {
        self.default_video_sample_fps = fps;
        self
    }

    pub(super) fn with_is_cached<G: Fn(Modality, &str) -> bool>(
        self,
        is_cached: G,
    ) -> AsyncMultiModalTracker<G> {
        AsyncMultiModalTracker {
            connector: self.connector,
            image_transparency: self.image_transparency,
            video_frame_sampling: self.video_frame_sampling,
            default_video_sample_fps: self.default_video_sample_fps,
            is_cached,
            image_plans: self.image_plans,
            video_plans: self.video_plans,
            audio_plans: self.audio_plans,
            image_count: self.image_count,
            video_count: self.video_count,
            audio_count: self.audio_count,
            missing_without_data: self.missing_without_data,
        }
    }

    pub(super) fn push_part(&mut self, part: MediaContentPart) -> Result<()> {
        enum PartCfg {
            Image(ImageFetchConfig),
            Video(VideoFetchConfig),
            Audio,
        }

        let img_cfg = |detail: Option<ImageDetail>, max_long_side_pixel| ImageFetchConfig {
            detail: detail.unwrap_or_default(),
            max_long_side_pixel,
            transparency: self.image_transparency,
        };
        let (source, uuid, cfg) = match part {
            MediaContentPart::Text { .. } => return Ok(()),
            MediaContentPart::ImageEmbeds { .. } => {
                return Err(MultiModalError::UnsupportedContent("image_embeds").into());
            }
            MediaContentPart::ImageUrl {
                url,
                detail,
                uuid,
                max_long_side_pixel,
            } => (
                url_source(url),
                uuid,
                PartCfg::Image(img_cfg(detail, max_long_side_pixel)),
            ),
            MediaContentPart::ImageBase64 {
                media_type,
                data,
                detail,
                uuid,
                max_long_side_pixel,
            } => (
                MediaSource::Base64 { media_type, data },
                uuid,
                PartCfg::Image(img_cfg(detail, max_long_side_pixel)),
            ),
            MediaContentPart::ImageData {
                data, detail, uuid, ..
            } => (
                MediaSource::InlineBytes(data),
                uuid,
                PartCfg::Image(img_cfg(detail, None)),
            ),
            MediaContentPart::VideoUrl {
                url,
                uuid,
                fps,
                max_long_side_pixel,
            } => (
                url_source(url),
                uuid,
                PartCfg::Video(video_fetch_config(
                    self.video_frame_sampling,
                    fps.or(self.default_video_sample_fps),
                    max_long_side_pixel,
                )?),
            ),
            MediaContentPart::VideoData { data, uuid, .. } => (
                MediaSource::InlineBytes(data),
                uuid,
                PartCfg::Video(video_fetch_config(
                    self.video_frame_sampling,
                    self.default_video_sample_fps,
                    None,
                )?),
            ),
            MediaContentPart::AudioUrl { url, uuid } => (url_source(url), uuid, PartCfg::Audio),
            MediaContentPart::AudioBase64 {
                media_type,
                data,
                uuid,
            } => (
                MediaSource::Base64 { media_type, data },
                uuid,
                PartCfg::Audio,
            ),
            MediaContentPart::AudioData { data, uuid, .. } => {
                (MediaSource::InlineBytes(data), uuid, PartCfg::Audio)
            }
        };

        let (modality, counter) = match &cfg {
            PartCfg::Image(_) => (Modality::Image, &mut self.image_count),
            PartCfg::Video(_) => (Modality::Video, &mut self.video_count),
            PartCfg::Audio => (Modality::Audio, &mut self.audio_count),
        };
        let modality_index = *counter;
        *counter += 1;

        let has_content = match &source {
            MediaSource::Url(s) | MediaSource::DataUrl(s) => !s.is_empty(),
            MediaSource::Base64 { data, .. } => !data.is_empty(),
            MediaSource::InlineBytes(bytes) => !bytes.is_empty(),
            MediaSource::File(_) => true,
        };
        let plan = match uuid {
            Some(uuid) => {
                let key = format!("uuid:{uuid}");
                if (self.is_cached)(modality, &key) {
                    FetchPlan::Deferred(has_content.then_some(source), modality_index, key)
                } else if !has_content {
                    match self.missing_without_data.iter_mut().find(|(m, _)| *m == modality) {
                        Some((_, indices)) => indices.push(modality_index),
                        None => self.missing_without_data.push((modality, vec![modality_index])),
                    }
                    return Ok(());
                } else {
                    FetchPlan::Fetch(source, Some(key))
                }
            }
            None => FetchPlan::Fetch(source, None),
        };

        match cfg {
            PartCfg::Image(cfg) => self.image_plans.push((plan, cfg)),
            PartCfg::Video(cfg) => self.video_plans.push((plan, cfg)),
            PartCfg::Audio => self.audio_plans.push((plan, ())),
        }
        Ok(())
    }

    /// Reject missing UUID-only references up front, then fetch all cold
    /// sources concurrently across modalities.
    pub(super) async fn finalize(self) -> Result<TrackedRawMedia> {
        // Drop `is_cached` before awaiting so `finalize`'s future does not
        // capture the caller's closure.
        let Self {
            connector,
            image_plans,
            video_plans,
            audio_plans,
            missing_without_data,
            ..
        } = self;

        if !missing_without_data.is_empty() {
            let missing_items = missing_without_data
                .into_iter()
                .map(|(modality, indices)| {
                    let indices =
                        indices.into_iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
                    format!("{modality} at index {indices}")
                })
                .collect::<Vec<_>>()
                .join("; ");
            bail_mm_uuid_reference!("Cache miss for {missing_items} but data is not provided.");
        }

        let (images, videos, audios) = tokio::try_join!(
            fetch_plans(
                image_plans,
                |s| connector.fetch_image_bytes(s),
                |b, c| {
                    llm_multimodal::hasher::hash_image_with_transparency(
                        b,
                        c.max_long_side_pixel,
                        c.transparency,
                    )
                },
            ),
            fetch_plans(
                video_plans,
                |s| connector.fetch_video_bytes(s),
                |b, c| {
                    llm_multimodal::hasher::hash_video_with_sampling(
                        b,
                        c.sample_fps,
                        c.max_long_side_pixel,
                        c.sampling,
                    )
                },
            ),
            fetch_plans(
                audio_plans,
                |s| connector.fetch_audio_bytes(s),
                |b, _| llm_multimodal::hasher::hash_audio(b),
            ),
        )?;

        Ok(TrackedRawMedia {
            images,
            videos,
            audios,
        })
    }
}

enum FetchPlan {
    Fetch(MediaSource, Option<String>),
    Deferred(Option<MediaSource>, usize, String),
}

async fn fetch_plans<S, Cfg, Fut>(
    plans: Vec<(FetchPlan, Cfg)>,
    fetch: impl Fn(MediaSource) -> Fut,
    hash: impl Fn(&[u8], &Cfg) -> String,
) -> Result<Vec<(RawMediaInput<S, Cfg>, String)>>
where
    Fut: Future<Output = std::result::Result<RawMedia<S>, MediaConnectorError>>,
{
    futures::future::try_join_all(plans.into_iter().map(|(plan, cfg)| {
        let (fetch, hash) = (&fetch, &hash);
        async move {
            match plan {
                FetchPlan::Deferred(source, modality_index, key) => Ok((
                    RawMediaInput::Deferred {
                        source,
                        cfg,
                        modality_index,
                    },
                    key,
                )),
                FetchPlan::Fetch(source, uuid_key) => {
                    let raw = fetch(source).await?;
                    let key =
                        uuid_key.unwrap_or_else(|| format!("content:{}", hash(&raw.bytes, &cfg)));
                    Ok((RawMediaInput::Fetched(raw, cfg), key))
                }
            }
        }
    }))
    .await
}

fn video_fetch_config(
    sampling: FrameSampling,
    sample_fps: Option<f64>,
    max_long_side_pixel: Option<u32>,
) -> Result<VideoFetchConfig> {
    let mut cfg = VideoFetchConfig {
        sampling,
        max_long_side_pixel,
        ..VideoFetchConfig::default()
    };
    if let Some(value) = sample_fps {
        if !value.is_finite() || !(MIN_SAMPLE_FPS..=MAX_SAMPLE_FPS).contains(&value) {
            return Err(MediaConnectorError::InvalidSampleFps {
                value,
                min: MIN_SAMPLE_FPS,
                max: MAX_SAMPLE_FPS,
            }
            .into());
        }
        cfg.sample_fps = value;
    }
    Ok(cfg)
}

fn url_source(url: Arc<String>) -> MediaSource {
    match FetchSourceKind::of_url(&url) {
        FetchSourceKind::DataUrl => MediaSource::DataUrl(url),
        _ => MediaSource::Url(url),
    }
}
