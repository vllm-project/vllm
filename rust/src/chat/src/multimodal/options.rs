// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Supported media-loader settings, shared by startup and request parsing.

use llm_multimodal::{FrameSampling, sample_fps_in_range};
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
    num_frames: Option<u32>,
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
    /// field when a request supplies only one. No backend/decoder fields live here.
    pub fn merge(self, request: Self) -> Self {
        if request.is_empty() { self } else { request }
    }

    pub(super) fn sampling(
        self,
        sampling: FrameSampling,
        profiling_frame_limit: Option<usize>,
    ) -> Result<FrameSampling> {
        let max = match sampling {
            FrameSampling::UpTo { max_frames } | FrameSampling::UpToThenRate { max_frames, .. } => {
                profiling_frame_limit.map_or(max_frames, |limit| max_frames.min(limit))
            }
            _ if self.num_frames.is_none() => return Ok(sampling),
            _ => {
                return Err(Error::UnsupportedMultimodalContent(
                    "video.num_frames for this model's sampler",
                ));
            }
        };
        // Omitting num_frames (including an FPS-only override) must not
        // restore a larger budget than the engine profiled for.
        let requested = self.num_frames.map_or(max, |n| n as usize);
        if requested > max {
            return Err(Error::VideoFrameBudgetExceeded { requested, max });
        }
        Ok(sampling.with_frame_budget(Some(requested)))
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
    }

    #[test]
    fn settings_reject_unimplemented_or_unbounded_sampling() {
        for value in [
            r#"[]"#,
            r#"{"video":[]}"#,
            r#"{"video":{"backend":"pynvvideocodec"}}"#,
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
            .sampling(FrameSampling::EvenRounded, None)
            .unwrap_err();
        assert!(matches!(
            error.kind(),
            vllm_text::ErrorKind::InvalidRequest { .. }
        ));
    }

    #[test]
    fn overrides_cannot_raise_either_loader_budget() {
        for model in [
            FrameSampling::UpTo { max_frames: 32 },
            FrameSampling::UpToThenRate {
                max_frames: 32,
                rate_max_frames: 16,
            },
        ] {
            assert_eq!(
                VideoIoKwargs::default().sampling(model, None).unwrap(),
                model
            );
            assert_eq!(
                options(r#"{"video":{"num_frames":32}}"#).sampling(model, None).unwrap(),
                model
            );
            assert_eq!(
                options(r#"{"video":{"num_frames":8}}"#).sampling(model, None).unwrap(),
                model.with_frame_budget(Some(8))
            );
            let error =
                options(r#"{"video":{"num_frames":33}}"#).sampling(model, Some(48)).unwrap_err();
            assert_eq!(
                error.kind(),
                vllm_text::ErrorKind::invalid_param("media_io_kwargs.video.num_frames")
            );
        }
    }

    #[test]
    fn profiled_frame_limit_survives_fps_only_override() {
        let model = FrameSampling::UpTo { max_frames: 32 };
        let startup = options(r#"{"video":{"num_frames":2}}"#);
        let request = options(r#"{"video":{"fps":2}}"#);
        let expected = FrameSampling::UpTo { max_frames: 4 };
        assert_eq!(
            VideoIoKwargs::default().sampling(model, Some(4)).unwrap(),
            expected
        );
        assert_eq!(
            startup.merge(request).sampling(model, Some(4)).unwrap(),
            expected
        );
        let error = options(r#"{"video":{"num_frames":5}}"#).sampling(model, Some(4)).unwrap_err();
        assert!(matches!(
            error,
            Error::VideoFrameBudgetExceeded {
                requested: 5,
                max: 4
            }
        ));
    }
}
