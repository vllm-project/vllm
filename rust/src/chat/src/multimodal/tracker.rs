// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Request-scoped raw-media tracker with warm-UUID skip-fetch.
//!
//! Unlike `llm_multimodal::AsyncMultiModalTracker` (which fetches and decodes
//! eagerly per part), this tracker validates and plans all parts up front so
//! warm UUID hits skip network I/O and missing UUID-only references fail fast
//! before any fetch starts.

use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;

use llm_multimodal::{
    AudioSource, FetchSourceKind, FrameSampling, ImageDetail, ImageFetchConfig, ImageSource,
    MediaConnector, MediaConnectorError, MediaContentPart, MediaSource, Modality, MultiModalError,
    RawMedia, TransparencyPolicy, VideoFetchConfig, VideoSource, hasher::hash_video_with_sampling,
};

use crate::error::{Error, Result, bail_mm_uuid_reference};

// The MiniMax-M3 media extension bounds `llm-multimodal` enforces.
/// Multiple of a requested image `max_long_side_pixel`.
const MAX_LONG_SIDE_PIXEL_FACTOR: u32 = 28;
/// Range of a requested video sampling rate.
pub const MIN_SAMPLE_FPS: f64 = 0.2;
pub const MAX_SAMPLE_FPS: f64 = 5.0;
/// Range and multiple of a requested video `max_long_side_pixel`.
const MIN_VIDEO_LONG_SIDE: u32 = 150;
const MAX_VIDEO_LONG_SIDE: u32 = 3584;
const VIDEO_LONG_SIDE_FACTOR: u32 = 28;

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
/// (`uuid:{uuid}`, `video-config:{hash}` or `content:{hash}`) in request order.
#[derive(Default)]
pub(super) struct TrackedRawMedia {
    pub(super) images: Vec<(RawMediaInput<ImageSource, ImageFetchConfig>, String)>,
    pub(super) videos: Vec<(RawMediaInput<VideoSource, VideoFetchConfig>, String)>,
    pub(super) audios: Vec<(RawMediaInput<AudioSource>, String)>,
}

/// Request-scoped raw-media tracker decoupling raw byte acquisition from
/// decoding and multimodal cache ownership.
pub(super) struct AsyncMultiModalTracker {
    connector: Arc<MediaConnector>,
    image_transparency: TransparencyPolicy,
    video_frame_sampling: FrameSampling,
    default_video_sample_fps: Option<f64>,
    video_loader_fps: Option<f64>,
    model_video_policy: Option<(FrameSampling, Option<f64>)>,
}

impl AsyncMultiModalTracker {
    pub(super) fn new(connector: Arc<MediaConnector>) -> Self {
        Self {
            connector,
            image_transparency: TransparencyPolicy::CompositeOverWhite,
            video_frame_sampling: FrameSampling::default(),
            default_video_sample_fps: None,
            video_loader_fps: None,
            model_video_policy: None,
        }
    }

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

    pub(super) fn with_video_loader_fps(mut self, fps: Option<f64>) -> Self {
        self.video_loader_fps = fps;
        self
    }

    pub(super) fn with_model_video_policy(
        mut self,
        sampling: FrameSampling,
        fps: Option<f64>,
    ) -> Self {
        self.model_video_policy = Some((sampling, fps));
        self
    }

    /// Validate all parts and reject missing UUID-only references up front,
    /// then fetch all cold sources concurrently across modalities.
    pub(super) async fn fetch_all(
        self,
        parts: Vec<MediaContentPart>,
        is_cached: impl Fn(Modality, &str) -> bool,
    ) -> Result<TrackedRawMedia> {
        let (image_plans, video_plans, audio_plans) = self.plan_parts(parts, is_cached)?;

        let (images, videos, audios) = tokio::try_join!(
            fetch_plans(
                image_plans,
                |s| self.connector.fetch_image_bytes(s),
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
                |s| self.connector.fetch_video_bytes(s),
                video_cache_identity,
            ),
            fetch_plans(
                audio_plans,
                |s| self.connector.fetch_audio_bytes(s),
                |b, _| llm_multimodal::hasher::hash_audio(b),
            ),
        )?;

        Ok(TrackedRawMedia {
            images,
            videos,
            audios,
        })
    }

    /// Fetch images without deriving their cache keys, for a caller that has
    /// no cache.
    pub(super) async fn fetch_images(
        self,
        parts: Vec<MediaContentPart>,
    ) -> Result<Vec<RawMediaInput<ImageSource, ImageFetchConfig>>> {
        let (plans, _, _) = self.plan_parts(parts, |_, _| false)?;
        let images = fetch_plans(
            plans,
            |s| self.connector.fetch_image_bytes(s),
            |_, _| String::new(),
        )
        .await?;
        Ok(images.into_iter().map(|(image, _)| image).collect())
    }

    fn plan_parts(
        &self,
        parts: Vec<MediaContentPart>,
        is_cached: impl Fn(Modality, &str) -> bool,
    ) -> Result<PlannedParts> {
        enum PartCfg {
            Image(ImageFetchConfig),
            Video(VideoFetchConfig),
            Audio,
        }

        let (mut image_plans, mut video_plans, mut audio_plans) =
            (Vec::new(), Vec::new(), Vec::new());
        let (mut image_count, mut video_count, mut audio_count) = (0usize, 0usize, 0usize);
        let mut missing_without_data: Vec<(Modality, Vec<usize>)> = Vec::new();

        for part in parts {
            let (source, uuid, cfg) = match part {
                MediaContentPart::Text { .. } => continue,
                MediaContentPart::ImageEmbeds { .. } => {
                    return Err(MultiModalError::UnsupportedContent("image_embeds").into());
                }
                MediaContentPart::ImageUrl {
                    url,
                    detail,
                    uuid,
                    max_long_side_pixel,
                } => (
                    url_source(url)?,
                    uuid,
                    PartCfg::Image(image_fetch_config(
                        detail,
                        max_long_side_pixel,
                        self.image_transparency,
                    )?),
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
                    PartCfg::Image(image_fetch_config(
                        detail,
                        max_long_side_pixel,
                        self.image_transparency,
                    )?),
                ),
                MediaContentPart::ImageData {
                    data, detail, uuid, ..
                } => (
                    MediaSource::InlineBytes(data),
                    uuid,
                    PartCfg::Image(image_fetch_config(detail, None, self.image_transparency)?),
                ),
                MediaContentPart::VideoUrl {
                    url,
                    uuid,
                    fps,
                    max_long_side_pixel,
                    detail: _,
                } => {
                    if fps.is_some()
                        && matches!(self.video_frame_sampling, FrameSampling::UpTo { .. })
                    {
                        return Err(Error::UnsupportedMultimodalContent(
                            "video fps for a model that samples a fixed number of frames",
                        ));
                    }
                    (
                        url_source(url)?,
                        uuid,
                        PartCfg::Video(video_fetch_config(
                            self.video_frame_sampling,
                            fps.or(self.default_video_sample_fps),
                            max_long_side_pixel,
                            self.video_loader_fps,
                        )?),
                    )
                }
                MediaContentPart::VideoData { data, uuid, .. } => (
                    MediaSource::InlineBytes(data),
                    uuid,
                    PartCfg::Video(video_fetch_config(
                        self.video_frame_sampling,
                        self.default_video_sample_fps,
                        None,
                        self.video_loader_fps,
                    )?),
                ),
                MediaContentPart::AudioUrl { url, uuid } => {
                    (url_source(url)?, uuid, PartCfg::Audio)
                }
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
                PartCfg::Image(_) => (Modality::Image, &mut image_count),
                PartCfg::Video(_) => (Modality::Video, &mut video_count),
                PartCfg::Audio => (Modality::Audio, &mut audio_count),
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
                    let key = match &cfg {
                        PartCfg::Video(cfg) => video_uuid_key(&uuid, cfg, self.model_video_policy),
                        _ => format!("uuid:{uuid}"),
                    };
                    if is_cached(modality, &key) {
                        FetchPlan::Deferred(has_content.then_some(source), modality_index, key)
                    } else if !has_content {
                        match missing_without_data.iter_mut().find(|(m, _)| *m == modality) {
                            Some((_, indices)) => indices.push(modality_index),
                            None => missing_without_data.push((modality, vec![modality_index])),
                        }
                        continue;
                    } else {
                        FetchPlan::Fetch(source, Some(key))
                    }
                }
                None => FetchPlan::Fetch(source, None),
            };

            match cfg {
                PartCfg::Image(cfg) => image_plans.push((plan, cfg)),
                PartCfg::Video(cfg) => video_plans.push((plan, cfg)),
                PartCfg::Audio => audio_plans.push((plan, ())),
            }
        }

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

        Ok((image_plans, video_plans, audio_plans))
    }
}

fn video_cache_identity(input: &[u8], cfg: &VideoFetchConfig) -> String {
    let key =
        hash_video_with_sampling(input, cfg.sample_fps, cfg.max_long_side_pixel, cfg.sampling);
    // An explicit loader rate changes frame selection even when it equals
    // the default sample FPS. Keep its presence in the cache identity.
    match cfg.loader_fps {
        Some(fps) => format!("loader-fps:{fps}:{key}"),
        None => key,
    }
}

fn video_uuid_key(
    uuid: &str,
    cfg: &VideoFetchConfig,
    model_policy: Option<(FrameSampling, Option<f64>)>,
) -> String {
    let default = VideoFetchConfig::default();
    let (sampling, fps) = model_policy.unwrap_or((default.sampling, None));
    if cfg.sampling == sampling
        && cfg.sample_fps == fps.unwrap_or(default.sample_fps)
        && cfg.loader_fps.is_none()
        && cfg.max_long_side_pixel.is_none()
    {
        format!("uuid:{uuid}")
    } else {
        format!(
            "video-config:{}",
            video_cache_identity(uuid.as_bytes(), cfg)
        )
    }
}

type PlannedParts = (
    Vec<(FetchPlan, ImageFetchConfig)>,
    Vec<(FetchPlan, VideoFetchConfig)>,
    Vec<(FetchPlan, ())>,
);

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

fn image_fetch_config(
    detail: Option<ImageDetail>,
    max_long_side_pixel: Option<u32>,
    transparency: TransparencyPolicy,
) -> Result<ImageFetchConfig> {
    if let Some(value) = max_long_side_pixel
        && (value == 0 || !value.is_multiple_of(MAX_LONG_SIDE_PIXEL_FACTOR))
    {
        return Err(MediaConnectorError::InvalidMaxLongSidePixel {
            value,
            factor: MAX_LONG_SIDE_PIXEL_FACTOR,
        }
        .into());
    }
    Ok(ImageFetchConfig {
        detail: detail.unwrap_or_default(),
        max_long_side_pixel,
        transparency,
    })
}

fn video_fetch_config(
    sampling: FrameSampling,
    sample_fps: Option<f64>,
    max_long_side_pixel: Option<u32>,
    loader_fps: Option<f64>,
) -> Result<VideoFetchConfig> {
    if let Some(value) = max_long_side_pixel
        && (!(MIN_VIDEO_LONG_SIDE..=MAX_VIDEO_LONG_SIDE).contains(&value)
            || !value.is_multiple_of(VIDEO_LONG_SIDE_FACTOR))
    {
        return Err(MediaConnectorError::InvalidVideoLongSideCap {
            value,
            factor: VIDEO_LONG_SIDE_FACTOR,
            min: MIN_VIDEO_LONG_SIDE,
            max: MAX_VIDEO_LONG_SIDE,
        }
        .into());
    }
    let mut cfg = VideoFetchConfig {
        sampling,
        max_long_side_pixel,
        loader_fps,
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

/// The source a URL part is fetched from: a `file:` URL is a local path the
/// connector reads only under `--allowed-local-media-path` (no path without
/// one), and bounds the read.
fn url_source(url: Arc<String>) -> Result<MediaSource> {
    if let Some(path) = local_file_path(&url)? {
        return Ok(MediaSource::File(path));
    }
    Ok(match FetchSourceKind::of_url(&url) {
        FetchSourceKind::DataUrl => MediaSource::DataUrl(url),
        _ => MediaSource::Url(url),
    })
}

/// The path a `file:` URL names, or `None` for any other URL. A `file:` URL
/// with a host other than `localhost` names no local path and is refused as
/// one outside the allowed directory.
fn local_file_path(url: &str) -> Result<Option<PathBuf>> {
    if !url.get(..5).is_some_and(|scheme| scheme.eq_ignore_ascii_case("file:")) {
        return Ok(None);
    }
    let path = reqwest_0_13::Url::parse(url)
        .ok()
        .and_then(|url| url.to_file_path().ok())
        .ok_or_else(|| MediaConnectorError::DisallowedLocalPath(url.to_string()))?;
    Ok(Some(path))
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[tokio::test]
    async fn fixed_budget_rejects_per_part_fps() {
        let connector = super::super::new_media_connector(Default::default()).unwrap();
        let tracker = AsyncMultiModalTracker::new(Arc::new(connector))
            .with_video_frame_sampling(FrameSampling::UpTo { max_frames: 32 });
        let part = MediaContentPart::VideoUrl {
            url: "https://example.com/clip.mp4".to_owned().into(),
            detail: None,
            uuid: None,
            fps: Some(1.0),
            max_long_side_pixel: None,
        };
        assert_matches!(
            tracker.plan_parts(vec![part], |_, _| false).map(|_| ()),
            Err(crate::error::Error::UnsupportedMultimodalContent(
                "video fps for a model that samples a fixed number of frames"
            ))
        );
    }

    #[test]
    fn video_uuid_namespaces_are_disjoint_for_warm_lookups() {
        let policy = (FrameSampling::UpTo { max_frames: 32 }, Some(2.0));
        let default = video_fetch_config(policy.0, policy.1, None, None).unwrap();
        let changed =
            video_fetch_config(FrameSampling::UpTo { max_frames: 8 }, policy.1, None, None)
                .unwrap();
        let loader_rate = video_fetch_config(changed.sampling, policy.1, None, Some(2.0)).unwrap();
        assert_ne!(
            video_cache_identity(b"clip", &changed),
            video_cache_identity(b"clip", &loader_rate)
        );
        let cache =
            std::collections::HashSet::from([video_uuid_key("clip", &changed, Some(policy))]);
        let same = video_uuid_key("clip", &changed, Some(policy));
        assert!(cache.contains(&same));
        for key in [
            video_uuid_key("clip", &default, Some(policy)),
            video_uuid_key("clip", &loader_rate, Some(policy)),
            video_uuid_key("other", &changed, Some(policy)),
        ] {
            assert!(!cache.contains(&key));
        }
        assert_eq!(video_uuid_key("clip", &default, Some(policy)), "uuid:clip");
    }

    #[test]
    fn long_side_pixel_bounds_match_upstream() {
        let vid = |cap| video_fetch_config(FrameSampling::default(), None, Some(cap), None);
        let img = |cap| image_fetch_config(None, Some(cap), TransparencyPolicy::CompositeOverWhite);

        for bad in [28, 28_000, 151] {
            let err = vid(bad).unwrap_err();
            assert!(err.kind().is_invalid_request());
            assert_matches!(
                err,
                crate::error::Error::Media(MultiModalError::Media(
                    MediaConnectorError::InvalidVideoLongSideCap { value, .. }
                )) if value == bad
            );
        }
        for bad in [0, 29] {
            let err = img(bad).unwrap_err();
            assert!(err.kind().is_invalid_request());
            assert_matches!(
                err,
                crate::error::Error::Media(MultiModalError::Media(
                    MediaConnectorError::InvalidMaxLongSidePixel { value, .. }
                )) if value == bad
            );
        }
        assert_eq!(vid(280).unwrap().max_long_side_pixel, Some(280));
        assert_eq!(img(280).unwrap().max_long_side_pixel, Some(280));
    }
}
