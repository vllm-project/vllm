// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Video decoding at the frames a family's sampling rule picks.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dynamo_multimodal::MmError;
use dynamo_multimodal::processor::DecodedMedia;
use dynamo_multimodal::video::VideoOptions;
use dynamo_multimodal::video_decode::{self, RgbConversion, Video, VideoDecodeLimits};

use crate::error::{Result, multimodal};

/// A family's frame sampling: the source frame indices of a clip of
/// `total_frames` frames at `source_fps` that lasts `duration` seconds, under
/// the request's video options.
pub(crate) type FrameSampler =
    Arc<dyn Fn(u64, f64, f64, &VideoOptions) -> dynamo_multimodal::Result<Vec<u64>> + Send + Sync>;

/// The request `fps` of a sampler that takes no other option.
pub(crate) fn fps_only(options: &VideoOptions) -> dynamo_multimodal::Result<Option<f64>> {
    if options.num_frames.is_some() || options.max_frames.is_some() {
        return Err(MmError::invalid_input(
            "this model takes no video num_frames",
        ));
    }
    Ok(options.fps)
}

/// The frame bounds of the engine's video loader.
const MIN_FRAMES: u64 = 4;
const MAX_FRAMES: u64 = 768;

/// The longest one clip may take to decode.
const DECODE_TIMEOUT: Duration = Duration::from_secs(30);

/// The largest decoded clip, in RGB bytes.
const MAX_DECODED_BYTES: usize = 1 << 30;

/// The Qwen3-VL family's reference video processor sampling at `fps`:
/// `trunc(duration x fps)` frames, at least 4, at most 768 and never more than
/// the clip has, each the nearest frame of `numpy.linspace(0, n - 1, count)`;
/// a clip whose rate is unknown gets 768.
pub(crate) fn even_rounded(
    total_frames: u64,
    source_fps: f64,
    fps: f64,
) -> dynamo_multimodal::Result<Vec<u64>> {
    if total_frames == 0 {
        return Ok(Vec::new());
    }
    let target = if source_fps.is_finite() && source_fps > 0.0 {
        (total_frames as f64 / source_fps * fps).trunc() as u64
    } else {
        MAX_FRAMES
    };
    let count = target.clamp(MIN_FRAMES, MAX_FRAMES).min(total_frames);
    video_decode::sample_indices(total_frames, count)
}

/// Decode the frames `sample` picks from a clip, at its source size. A clip
/// past the deadline fails the request, but its blocking decode cannot be
/// cancelled and runs to its end; one that starts past it decodes nothing.
pub(super) async fn decode(
    bytes: Vec<u8>,
    sample: FrameSampler,
    options: VideoOptions,
) -> Result<DecodedMedia> {
    let deadline = Instant::now() + DECODE_TIMEOUT;
    let decoding =
        tokio::task::spawn_blocking(move || decode_blocking(&bytes, &sample, &options, deadline));
    let Ok(joined) = tokio::time::timeout(DECODE_TIMEOUT, decoding).await else {
        return Err(timed_out().into());
    };
    Ok(joined.map_err(|error| multimodal!("video decoding task failed: {error}"))??)
}

fn timed_out() -> MmError {
    MmError::limit_exceeded(format!(
        "video decoding timed out after {} seconds",
        DECODE_TIMEOUT.as_secs()
    ))
}

fn decode_blocking(
    bytes: &[u8],
    sample: &FrameSampler,
    options: &VideoOptions,
    deadline: Instant,
) -> dynamo_multimodal::Result<DecodedMedia> {
    if Instant::now() >= deadline {
        return Err(timed_out());
    }
    let mut limits = VideoDecodeLimits::default();
    limits.max_output_bytes = MAX_DECODED_BYTES;
    let video = Video::open(&bytes, &limits)?;
    let info = video.info();
    let frame_indices = sample(info.frame_count, info.average_fps, info.duration, options)?;
    // OpenCV's FFmpeg backend converts with swscale; dmm's swscale path refuses
    // odd heights, so those take the float conversion.
    let conversion = match info.height % 2 {
        0 => RgbConversion::Swscale,
        _ => RgbConversion::Float,
    };
    let frames = video.decode_with(&frame_indices, None, &limits, conversion)?;
    Ok(DecodedMedia::Video {
        height: frames.height(),
        width: frames.width(),
        rgb: frames.into_rgb(),
        frame_indices,
        fps: info.average_fps,
    })
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use thiserror_ext::AsReport as _;

    use super::*;

    /// A decode the blocking pool starts past its deadline, once the request
    /// has given up on it, returns without opening the clip.
    #[test]
    fn a_decode_started_past_its_deadline_decodes_nothing() {
        let sample: FrameSampler = Arc::new(|_, _, _, _| panic!("the clip was opened"));
        let Err(error) = decode_blocking(&[], &sample, &VideoOptions::default(), Instant::now())
        else {
            panic!("expected a refusal");
        };
        expect!["video decoding timed out after 30 seconds"].assert_eq(&error.to_report_string());
    }

    /// The `EvenRounded` cases of the engine loader's own tests.
    #[test]
    fn even_rounded_picks_the_nearest_frames_of_an_even_spread() {
        for (fps, total, source_fps, expected) in [
            (0.3, 70, 3.0, &[0, 14, 28, 41, 55, 69][..]),
            (0.7, 30, 3.0, &[0, 5, 10, 14, 19, 24, 29][..]),
            (0.9, 20, 3.0, &[0, 4, 8, 11, 15, 19][..]),
            (2.0, 8, 24.0, &[0, 2, 5, 7][..]),
            (2.0, 3, 24.0, &[0, 1, 2][..]),
        ] {
            assert_eq!(even_rounded(total, source_fps, fps).unwrap(), expected);
        }
        assert_eq!(even_rounded(14_400, 24.0, 2.0).unwrap().len(), 768);
        assert!(even_rounded(0, 24.0, 2.0).unwrap().is_empty());
        assert_eq!(even_rounded(100, 0.0, 2.0).unwrap().len(), 100);
    }
}
