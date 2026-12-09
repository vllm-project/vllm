// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Borrowed views over media the shared loader decoded for a
//! [`MediaBoundary::Decoded`](super::providers::MediaBoundary::Decoded)
//! provider.

use std::collections::HashMap;
use std::sync::Arc;

use image::DynamicImage;
use llm_multimodal::{AudioClip, ImageFrame, VideoClip};

use super::MmModality;
use crate::error::{Result, multimodal};

#[derive(Debug)]
pub struct DecodedMediaItem<'a> {
    /// Index within this modality, independent of interleaved request order.
    pub item_index: usize,
    /// The shared loader's cache key: `uuid:{uuid}` or `content:{hash}`.
    pub identifier: &'a str,
    pub data: DecodedMedia<'a>,
}

#[derive(Debug)]
pub enum DecodedMedia<'a> {
    Image(&'a DynamicImage),
    Video(DecodedVideo<'a>),
    Audio(DecodedAudio<'a>),
}

#[derive(Debug)]
pub enum DecodedVideoFrame<'a> {
    Rgb {
        width: u32,
        height: u32,
        pixels: &'a [u8],
    },
    Image(&'a DynamicImage),
}

#[derive(Debug)]
pub struct DecodedVideo<'a> {
    pub frames: Vec<DecodedVideoFrame<'a>>,
    /// Effective rate after the loader's sampling and frame-count clamps.
    pub sample_fps: f64,
    pub source_fps: Option<f64>,
    pub source_frame_indices: Option<&'a [usize]>,
    pub max_long_side_pixel: Option<u32>,
}

#[derive(Debug)]
pub struct DecodedAudio<'a> {
    pub samples: &'a [f32],
    pub sample_rate: usize,
    /// The shared decoder downmixes to mono.
    pub channels: u16,
}

/// One request's decoded media with each item's cache key, per modality in
/// request order.
#[derive(Default)]
pub(super) struct DecodedBatch {
    pub(super) images: Vec<(Arc<ImageFrame>, String)>,
    pub(super) videos: Vec<(Arc<VideoClip>, String)>,
    pub(super) audios: Vec<(Arc<AudioClip>, String)>,
}

impl DecodedBatch {
    /// Views of every item, in the interleaved request `order`. Images must
    /// already be decoded.
    pub(super) fn items(&self, order: &[MmModality]) -> Result<Vec<DecodedMediaItem<'_>>> {
        let mut counts = HashMap::new();
        order
            .iter()
            .map(|&modality| {
                let index = counts.entry(modality).or_insert(0usize);
                let item_index = *index;
                *index += 1;
                let missing = || multimodal!("no decoded {modality:?} at index {item_index}");
                let (data, identifier) = match modality {
                    MmModality::Image => {
                        let (frame, key) = self.images.get(item_index).ok_or_else(missing)?;
                        (DecodedMedia::Image(frame.image()?), key)
                    }
                    MmModality::Video => {
                        let (clip, key) = self.videos.get(item_index).ok_or_else(missing)?;
                        (DecodedMedia::Video(video_view(clip)?), key)
                    }
                    MmModality::Audio => {
                        let (clip, key) = self.audios.get(item_index).ok_or_else(missing)?;
                        let audio = DecodedAudio {
                            samples: &clip.decoded.samples,
                            sample_rate: clip.decoded.sample_rate,
                            channels: 1,
                        };
                        (DecodedMedia::Audio(audio), key)
                    }
                };
                Ok(DecodedMediaItem {
                    item_index,
                    identifier,
                    data,
                })
            })
            .collect()
    }
}

fn video_view(clip: &VideoClip) -> Result<DecodedVideo<'_>> {
    let frames = match clip.rgb_video() {
        Some(rgb) => (rgb.frame_refs().map_err(|error| multimodal!("{error}"))?)
            .into_iter()
            .map(|frame| DecodedVideoFrame::Rgb {
                width: frame.width,
                height: frame.height,
                pixels: frame.data,
            })
            .collect(),
        None => clip.frames.iter().map(DecodedVideoFrame::Image).collect(),
    };
    Ok(DecodedVideo {
        frames,
        sample_fps: clip.sample_fps,
        source_fps: clip.sampling.as_ref().map(|sampling| sampling.source_fps),
        source_frame_indices: (clip.sampling.as_ref())
            .map(|sampling| sampling.frame_indices.as_slice()),
        max_long_side_pixel: clip.max_long_side_pixel,
    })
}
