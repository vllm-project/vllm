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

fn frame_budget<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<u32>, D::Error> {
    let value = Option::<u32>::deserialize(deserializer)?;
    if value == Some(0) {
        return Err(serde::de::Error::custom(
            "video.num_frames must be positive",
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
    /// field when a request supplies only one. The decoder is fixed at startup.
    pub fn merge(self, request: Self) -> Self {
        if request.is_empty() {
            self
        } else {
            Self {
                backend: self.backend,
                ..request
            }
        }
    }

    pub(super) fn sampling(
        self,
        sampling: FrameSampling,
        effective: Self,
    ) -> Result<FrameSampling> {
        let max = match sampling {
            FrameSampling::UpTo { max_frames } | FrameSampling::UpToThenRate { max_frames, .. } => {
                self.num_frames.map_or(max_frames, |n| n as usize)
            }
            _ if effective.num_frames.is_none() => return Ok(sampling),
            _ => {
                return Err(Error::UnsupportedMultimodalContent(
                    "video.num_frames for this model's sampler",
                ));
            }
        };
        // Omitting num_frames (including an FPS-only override) must not
        // restore a larger budget than the engine profiled for.
        let requested = effective.num_frames.map_or(max, |n| n as usize);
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
            r#"{"video":{"backend":"unknown"}}"#,
            r#"{"video":{"num_frames":0}}"#,
            r#"{"video":{"num_frames":2.5}}"#,
            r#"{"video":{"fps":30}}"#,
        ] {
            assert!(
                serde_json::from_str::<MediaIoKwargs>(value).is_err(),
                "{value}"
            );
        }
        let error = options(r#"{"video":{"num_frames":8}}"#)
            .sampling(
                FrameSampling::EvenRounded,
                options(r#"{"video":{"num_frames":8}}"#),
            )
            .unwrap_err();
        assert!(matches!(
            error.kind(),
            vllm_text::ErrorKind::InvalidRequest { .. }
        ));
    }

    #[test]
    fn startup_budget_replaces_loader_default_and_bounds_requests() {
        for model in [
            FrameSampling::UpTo { max_frames: 32 },
            FrameSampling::UpToThenRate {
                max_frames: 32,
                rate_max_frames: 16,
            },
        ] {
            let empty = VideoIoKwargs::default();
            let fps = options(r#"{"video":{"fps":5}}"#);
            assert_eq!(empty.sampling(model, fps).unwrap(), model);
            for count in [4, 128, 256, 512] {
                let startup = VideoIoKwargs {
                    num_frames: Some(count),
                    ..empty
                };
                let budget = model.with_frame_budget(Some(count as usize));
                assert_eq!(startup.sampling(model, startup).unwrap(), budget);
                assert_eq!(startup.sampling(model, fps).unwrap(), budget);
                let smaller = VideoIoKwargs {
                    num_frames: Some(2),
                    ..empty
                };
                assert_eq!(
                    startup.sampling(model, smaller).unwrap(),
                    model.with_frame_budget(Some(2))
                );
                let larger = VideoIoKwargs {
                    num_frames: Some(count + 1),
                    ..empty
                };
                assert_eq!(
                    startup.sampling(model, larger).unwrap_err().kind(),
                    vllm_text::ErrorKind::invalid_param("media_io_kwargs.video.num_frames")
                );
            }
            assert!(matches!(
                empty.sampling(model, options(r#"{"video":{"num_frames":33}}"#)),
                Err(Error::VideoFrameBudgetExceeded {
                    requested: 33,
                    max: 32
                })
            ));
        }
    }
}
