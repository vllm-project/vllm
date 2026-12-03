// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Supported media-loader settings, shared by startup and request parsing.

use llm_multimodal::hasher::hash_video_with_config;
use llm_multimodal::{FrameSampling, MediaContentPart, VideoFetchConfig, sample_fps_in_range};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MediaIoKwargs {
    pub video: VideoIoKwargs,
}

impl<'de> Deserialize<'de> for MediaIoKwargs {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Raw {
            #[serde(default)]
            video: VideoIoKwargs,
        }
        let value = Value::deserialize(deserializer)?;
        if !value.is_object() || value.get("video").is_some_and(|video| !video.is_object()) {
            return Err(serde::de::Error::custom(
                "media_io_kwargs and video must be maps",
            ));
        }
        let raw: Raw = serde_json::from_value(value).map_err(serde::de::Error::custom)?;
        Ok(Self { video: raw.video })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoIoKwargs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) fps: Option<SampleFps>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "frame_budget"
    )]
    pub(super) num_frames: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) backend: Option<VideoBackend>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoBackend {
    Opencv,
    Pynvvideocodec,
}

/// Finite GPU admission budget, in GiB, shared with the Python engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
#[serde(transparent)]
pub struct GpuMemoryGb(f64);

impl Eq for GpuMemoryGb {}

impl GpuMemoryGb {
    pub fn get(self) -> f64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for GpuMemoryGb {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let value = f64::deserialize(d)?;
        if !value.is_finite() || value < 0.0 {
            return Err(serde::de::Error::custom(
                "GPU memory budget must be finite and nonnegative",
            ));
        }
        Ok(Self(value))
    }
}

const MAX_VIDEO_FRAMES: u32 = 256;

fn frame_budget<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<u32>, D::Error> {
    let value = Option::<u32>::deserialize(deserializer)?;
    if value.is_some_and(|count| !(1..=MAX_VIDEO_FRAMES).contains(&count)) {
        return Err(serde::de::Error::custom(
            "video.num_frames must be in [1, 256]",
        ));
    }
    Ok(value)
}

/// A finite rate within the media tracker's supported range.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct SampleFps(f64);

impl Eq for SampleFps {}

impl SampleFps {
    pub fn get(self) -> f64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for SampleFps {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let fps = f64::deserialize(deserializer)?;
        if !sample_fps_in_range(fps) {
            return Err(serde::de::Error::custom("video.fps must be in [0.2, 5]"));
        }
        Ok(Self(fps))
    }
}

impl VideoIoKwargs {
    pub fn is_empty(self) -> bool {
        self == Self::default()
    }

    /// These two fields are cross-dependent: Python clears the other startup
    /// field when a request supplies only one. Decoder selection is independent.
    pub fn merge(self, request: Self) -> Self {
        Self {
            backend: request.backend.or(self.backend),
            ..if request.fps.is_some() || request.num_frames.is_some() {
                request
            } else {
                self
            }
        }
    }

    pub(super) fn prepare_part(
        self,
        part: &mut MediaContentPart,
        sampling: FrameSampling,
        model_policy: (FrameSampling, Option<f64>),
    ) -> Result<()> {
        let (uuid, requested_fps, cap) = match part {
            MediaContentPart::VideoUrl {
                uuid,
                fps,
                max_long_side_pixel,
                ..
            } => {
                if fps.is_some() && matches!(sampling, FrameSampling::UpTo { .. }) {
                    return Err(Error::UnsupportedMultimodalContent(
                        "video fps for a model that samples a fixed number of frames",
                    ));
                }
                (uuid, *fps, *max_long_side_pixel)
            }
            MediaContentPart::VideoData { uuid, .. } => (uuid, None, None),
            _ => return Ok(()),
        };
        let default_fps = VideoFetchConfig::default().sample_fps;
        let rate = requested_fps
            .or(self.fps.map(SampleFps::get))
            .or(model_policy.1)
            .unwrap_or(default_fps);
        let original_rate = model_policy.1.unwrap_or(default_fps);
        let loader_rate = self.fps.is_some() && matches!(sampling, FrameSampling::UpTo { .. });
        if (loader_rate || (sampling, rate, cap) != (model_policy.0, original_rate, None))
            && let Some(uuid) = uuid
        {
            *uuid = hash_video_with_config(
                uuid.as_bytes(),
                &VideoFetchConfig {
                    sample_fps: rate,
                    max_long_side_pixel: cap,
                    sampling,
                    loader_fps: if loader_rate {
                        self.fps.map(SampleFps::get)
                    } else {
                        None
                    },
                    ..VideoFetchConfig::default()
                },
            );
        }
        Ok(())
    }

    pub(super) fn sampling(self, sampling: FrameSampling) -> Result<FrameSampling> {
        if self.num_frames.is_some()
            && !matches!(
                sampling,
                FrameSampling::UpTo { .. } | FrameSampling::UpToThenRate { .. }
            )
        {
            return Err(Error::UnsupportedMultimodalContent(
                "video.num_frames for this model's sampler",
            ));
        }
        Ok(sampling.with_frame_budget(self.num_frames.map(|n| n as usize)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(value: &str) -> VideoIoKwargs {
        serde_json::from_str::<MediaIoKwargs>(value).unwrap().video
    }

    #[test]
    fn request_sampling_replaces_cross_dependent_startup_fields() {
        let server = options(r#"{"video":{"fps":2,"num_frames":256}}"#);
        assert_eq!(server.merge(VideoIoKwargs::default()), server);
        for value in [r#"{"video":{"fps":1}}"#, r#"{"video":{"num_frames":8}}"#] {
            let request = options(value);
            assert_eq!(server.merge(request), request);
        }
        let gpu = options(r#"{"video":{"backend":"pynvvideocodec","fps":2}}"#);
        assert_eq!(
            gpu.merge(options(r#"{"video":{"num_frames":8}}"#)).backend,
            gpu.backend
        );
        assert_eq!(
            gpu.merge(options(r#"{"video":{"backend":"opencv"}}"#)).backend,
            Some(VideoBackend::Opencv)
        );
        let policy = FrameSampling::UpTo { max_frames: 32 };
        assert_eq!(VideoIoKwargs::default().sampling(policy).unwrap(), policy);
        assert_eq!(
            server.sampling(policy).unwrap(),
            FrameSampling::UpTo { max_frames: 256 }
        );
    }

    #[test]
    fn settings_reject_unimplemented_or_unbounded_sampling() {
        for value in [
            r#"[]"#,
            r#"{"video":[]}"#,
            r#"{"video":{"backend":"torchcodec"}}"#,
            r#"{"video":{"num_frames":0}}"#,
            r#"{"video":{"num_frames":257}}"#,
            r#"{"video":{"num_frames":2.5}}"#,
            r#"{"video":{"fps":30}}"#,
        ] {
            assert!(
                serde_json::from_str::<MediaIoKwargs>(value).is_err(),
                "{value}"
            );
        }
        let error = options(r#"{"video":{"num_frames":8}}"#)
            .sampling(FrameSampling::EvenRounded)
            .unwrap_err();
        assert!(matches!(
            error.kind(),
            vllm_text::ErrorKind::InvalidRequest { .. }
        ));
    }
    #[test]
    fn video_uuid_identity_tracks_effective_sampling_and_keeps_model_defaults() {
        let make_part = || MediaContentPart::VideoData {
            data: vec![1],
            mime_type: None,
            uuid: Some("clip".into()),
        };
        let policy = (FrameSampling::UpTo { max_frames: 32 }, None);
        let mut original = make_part();
        VideoIoKwargs::default().prepare_part(&mut original, policy.0, policy).unwrap();
        let uuid = |part: MediaContentPart| match part {
            MediaContentPart::VideoData { uuid, .. } => uuid.unwrap(),
            _ => unreachable!(),
        };
        assert_eq!(uuid(original), "clip");
        let mut identities = std::collections::HashSet::new();
        for value in [
            r#"{"video":{"num_frames":8}}"#,
            r#"{"video":{"num_frames":16}}"#,
            r#"{"video":{"fps":1,"num_frames":8}}"#,
            r#"{"video":{"fps":2}}"#,
            r#"{"video":{"fps":2,"num_frames":8}}"#,
        ] {
            let opts = options(value);
            let mut part = make_part();
            opts.prepare_part(&mut part, opts.sampling(policy.0).unwrap(), policy).unwrap();
            assert!(identities.insert(uuid(part)));
        }
        let opts = options(r#"{"video":{"num_frames":32}}"#);
        let mut explicit_default = make_part();
        opts.prepare_part(
            &mut explicit_default,
            opts.sampling(policy.0).unwrap(),
            policy,
        )
        .unwrap();
        assert_eq!(uuid(explicit_default), "clip");
    }
}
