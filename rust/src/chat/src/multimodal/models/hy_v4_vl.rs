// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! HY4-VL (HunYuan HYV4 VL) vision model contract: image and video lanes.
//!
//! Mirrors vLLM's `transformers_utils/processors/hy_v4.py` (`HYV4VLProcessor`)
//! prompt expansion and `models/hy_v4/common/mm_preprocess.py`
//! (`HYV4VLMultiModalProcessor`) placeholder targets and engine fields:
//!
//! - The prompt markers join the config-declared start, embed and end token
//!   strings, matching `HYV4VLProcessor.get_placeholder` and the checkpoint
//!   chat template. Matching the complete marker is essential: replacing only
//!   the embed token with the sequence below would duplicate the structural
//!   boundaries.
//! - Image expansion: `[image_start] + [image_token] * count + [image_end]`
//!   with `count` the processor's per-item feature-token count
//!   (`vision_token_count(grid, config, "image")`).
//! - Video expansion: `[video_start]`, then per merged frame the stamp text
//!   `"<{ts:.1f} seconds>"` encoded with the model tokenizer, followed by
//!   `[image_start] + [video_token] * per_frame + [image_end]`, closed by
//!   `[video_end]`. `per_frame` is `vision_token_count(grid) // frames`,
//!   taken from the processor's feature-token count divided by the merged
//!   frame count so checkpoint overrides of `use_image_newline_token` /
//!   `cat_extra_token` stay in one place (the processor).

use dynamo_multimodal::processor::{
    Capabilities, DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor,
    Modality, ProcessedItem, Segment, TextEncoder, TokenLayout,
};
use dynamo_multimodal::{MmError, Result};
use serde_json::Value;

use self::processor::{HyV4VLImageProcessor, HyV4VLVideoProcessor, HyV4VisionParams};
use super::Checkpoint;

mod processor;
mod sampling;

// The tensor views the model test modules share.
#[cfg(test)]
pub(super) use self::processor::tests::{aux, f32s, i64s};

// `HYV4VLConfig` defaults (transformers_utils/configs/hy_v4.py), used when
// the model config does not carry the field.
const IMAGE_START_TOKEN_ID: i32 = 120118;
const IMAGE_END_TOKEN_ID: i32 = 120119;
const IMAGE_TOKEN_ID: i32 = 120120;
const VIDEO_START_TOKEN_ID: i32 = 120122;
const VIDEO_END_TOKEN_ID: i32 = 120123;
const VIDEO_TOKEN_ID: i32 = 120124;

pub(crate) struct HyV4VLProcessor {
    tokens: StructuralTokens,
    image: HyV4VLImageProcessor,
    video: HyV4VLVideoProcessor,
}

/// The structural token ids framing image and video expansions, resolved
/// from the model config. Mirrors the id resolution in
/// `HYV4VLProcessor.__init__`.
struct StructuralTokens {
    image_start: i32,
    image_end: i32,
    image: i32,
    video_start: i32,
    video_end: i32,
    video: i32,
}

impl StructuralTokens {
    fn from_checkpoint(ckpt: &Checkpoint<'_>) -> Result<Self> {
        let id = |field, default| config_token_id(ckpt, field, default);
        Ok(Self {
            image_start: id("image_start_token_id", IMAGE_START_TOKEN_ID)?,
            image_end: id("image_end_token_id", IMAGE_END_TOKEN_ID)?,
            image: id("image_token_id", IMAGE_TOKEN_ID)?,
            video_start: id("video_start_token_id", VIDEO_START_TOKEN_ID)?,
            video_end: id("video_end_token_id", VIDEO_END_TOKEN_ID)?,
            video: id("video_token_id", VIDEO_TOKEN_ID)?,
        })
    }
}

/// A structural token id from the model config: an integer id directly, a
/// token string resolved against the tokenizer vocabulary (checkpoints
/// spell their structural tokens either way), or the `HYV4VLConfig` class
/// default when the field is absent.
fn config_token_id(ckpt: &Checkpoint<'_>, field: &str, default: i32) -> Result<i32> {
    let invalid =
        |reason: String| MmError::invalid_input(format!("hy_v4_vl: config {field}: {reason}"));
    match ckpt.config.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(id)) => (id.as_i64())
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| invalid(format!("token id {id} does not fit a token id"))),
        Some(Value::String(token)) => ((ckpt.token_id)(token))
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| invalid(format!("token {token} is not in the tokenizer vocabulary"))),
        Some(_) => Err(invalid(
            "expected an integer token id or a token string".to_string(),
        )),
    }
}

impl HyV4VLProcessor {
    /// Ok(None) when config.json's model_type is not this family.
    pub(crate) fn from_checkpoint(ckpt: &Checkpoint<'_>) -> Result<Option<Self>> {
        if !matches!(ckpt.model_type, "hy_v4_vl" | "hy_v4_flash") {
            return Ok(None);
        }
        let vision = ckpt.config.get("vision_config");
        let image = HyV4VisionParams::image().resolve(ckpt.image_processor, vision)?;
        let video = HyV4VisionParams::video().resolve(ckpt.video_processor, vision)?;
        Ok(Some(Self {
            tokens: StructuralTokens::from_checkpoint(ckpt)?,
            image: HyV4VLImageProcessor::with_params(image),
            video: HyV4VLVideoProcessor::with_params(video),
        }))
    }

    /// The reference `sample_frames` count rule (`floor(duration x fps)`
    /// frames) with two divergences: picks sit at the rounded
    /// `linspace(0, n - 1, count)` positions, not at segment midpoints, and
    /// the count clamps to [4, 768], not [4, 100], so `process` rejects a clip
    /// that samples to more than 100 frames where Python serves 100.
    // TODO(video-sampling parity): sample with `sampling::sample_frame_indices`.
    pub(crate) fn frame_indices(
        &self,
        total_frames: u64,
        source_fps: f64,
        requested_fps: Option<f64>,
    ) -> Result<Vec<u64>> {
        let fps = requested_fps.unwrap_or(self.video.params.sample_fps);
        crate::multimodal::video::even_rounded(total_frames, source_fps, fps)
    }

    /// The text the chat template writes for an image and a video: the
    /// structural start, embed and end tokens joined, as in
    /// `HYV4VLProcessor.get_placeholder`; `None` when the tokenizer lacks one.
    pub(crate) fn markers(&self, token: &dyn Fn(u32) -> Option<String>) -> [Option<String>; 3] {
        let t = &self.tokens;
        let marker = |ids: [i32; 3]| ids.into_iter().map(|id| token(id as u32)).collect();
        [
            marker([t.image_start, t.image, t.image_end]),
            marker([t.video_start, t.video, t.video_end]),
            None,
        ]
    }

    /// Each `[start, embed, end]` prompt marker's position and modality.
    fn placeholders<'a>(
        &'a self,
        input_ids: &'a [i32],
    ) -> impl Iterator<Item = (usize, Modality)> + 'a {
        let t = &self.tokens;
        input_ids.windows(3).enumerate().filter_map(move |(pos, window)| {
            if window == [t.image_start, t.image, t.image_end] {
                Some((pos, Modality::Image))
            } else if window == [t.video_start, t.video, t.video_end] {
                Some((pos, Modality::Video))
            } else {
                None
            }
        })
    }

    fn expansion(
        &self,
        item: &ProcessedItem,
        text: &dyn TextEncoder,
    ) -> Result<Vec<ExpansionPart>> {
        let t = &self.tokens;
        if item.modality == Modality::Image {
            return Ok(vec![
                ExpansionPart::Literal(vec![t.image_start]),
                ExpansionPart::Feature {
                    id: t.image,
                    n: item.feature_token_count,
                },
                ExpansionPart::Literal(vec![t.image_end]),
            ]);
        }
        let Some(Geometry::TimedGrid { timestamps, .. }) = &item.geometry else {
            return Err(MmError::invalid_input(
                "hy_v4_vl: video item is missing its timestamps",
            ));
        };
        // `vision_token_grid`: merged frames, and `get_replacement`'s
        // `vision_token_count(grid) // frames` per-frame token count.
        let frames = timestamps.len();
        let per_frame = (frames > 0 && item.feature_token_count.is_multiple_of(frames))
            .then(|| item.feature_token_count / frames)
            .ok_or_else(|| {
                MmError::invalid_input(
                    "hy_v4_vl: video feature count does not divide into its frames",
                )
            })?;
        let mut parts = Vec::with_capacity(2 * frames + 1);
        let mut literal = vec![t.video_start];
        for ts in timestamps {
            // `f"<{float(timestamp):.1f} seconds>"`: Rust's `{:.1}`
            // rounds the exact binary value with ties to even, as
            // Python's `:.1f` does.
            literal.extend(text.encode(&format!("<{ts:.1} seconds>"))?);
            literal.push(t.image_start);
            parts.push(ExpansionPart::Literal(std::mem::take(&mut literal)));
            parts.push(ExpansionPart::Feature {
                id: t.video,
                n: per_frame,
            });
            literal.push(t.image_end);
        }
        literal.push(t.video_end);
        parts.push(ExpansionPart::Literal(literal));
        Ok(parts)
    }
}

impl MmFamilyProcessor for HyV4VLProcessor {
    fn capabilities(&self) -> Capabilities {
        Capabilities::new(true, true, false)
    }

    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        match *media {
            // The image_start and image_end literals frame the feature tokens.
            MediaMetadata::Image { width, height } => {
                Ok(self.image.num_tokens(width as usize, height as usize)? + 2)
            }
            _ => Err(MmError::unsupported(
                "hy_v4_vl: only image token accounting is supported",
            )),
        }
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        match media {
            DecodedMedia::Image { rgb, height, width } => self.image.process(rgb, *height, *width),
            DecodedMedia::Video {
                rgb,
                height,
                width,
                frame_indices,
                fps,
            } => self.video.process(rgb, (*height, *width), frame_indices, *fps),
            _ => Err(MmError::unsupported(
                "hy_v4_vl: expects an RGB image or video",
            )),
        }
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        self.layout_with_text(input_ids, items, &NoTextEncoder)
    }

    fn placeholder_modalities(&self, input_ids: &[i32]) -> Result<Vec<Modality>> {
        Ok(self.placeholders(input_ids).map(|(_, modality)| modality).collect())
    }

    fn layout_with_text(
        &self,
        input_ids: &[i32],
        items: &[ProcessedItem],
        text: &dyn TextEncoder,
    ) -> Result<TokenLayout> {
        let placeholders: Vec<_> = self.placeholders(input_ids).collect();
        if placeholders.len() != items.len() {
            return Err(MmError::invalid_input(format!(
                "hy_v4_vl: prompt has {} media placeholder(s) but {} media item(s)",
                placeholders.len(),
                items.len()
            )));
        }
        let mut segments = Vec::with_capacity(2 * items.len() + 1);
        let mut text_start = 0;
        for (index, ((pos, modality), item)) in placeholders.into_iter().zip(items).enumerate() {
            if modality != item.modality {
                return Err(MmError::invalid_input(format!(
                    "hy_v4_vl: media placeholder {index} is {modality:?} but its item is {:?}",
                    item.modality
                )));
            }
            if text_start < pos {
                segments.push(Segment::Text(text_start..pos));
            }
            segments.push(Segment::Media {
                item: index,
                src: pos..pos + 3,
                expansion: self.expansion(item, text)?,
            });
            text_start = pos + 3;
        }
        if text_start < input_ids.len() {
            segments.push(Segment::Text(text_start..input_ids.len()));
        }
        Ok(TokenLayout { segments })
    }
}

struct NoTextEncoder;

impl TextEncoder for NoTextEncoder {
    fn encode(&self, _text: &str) -> Result<Vec<i32>> {
        Err(MmError::unsupported(
            "hy_v4_vl: video layout needs a text encoder (layout_with_text)",
        ))
    }
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;
    use dynamo_multimodal::image::decode::DecodeLimits;
    use dynamo_multimodal::processor::{Tensor, TensorData};
    use dynamo_multimodal::token_layout::{ExpandedPrompt, apply_layout};
    use serde_json::json;

    use super::processor::tests::{aux, f32s, i64s, normalized, solid};
    use super::*;

    // Structural token ids from the real HY4-VL checkpoint's `config.json`.
    const HY4_IMAGE_START_ID: i32 = 120118;
    const HY4_IMAGE_END_ID: i32 = 120119;
    const HY4_IMAGE_TOKEN_ID: i32 = 120120;
    const HY4_VIDEO_START_ID: i32 = 120122;
    const HY4_VIDEO_END_ID: i32 = 120123;
    const HY4_VIDEO_TOKEN_ID: i32 = 120124;
    const IMAGE_MARKER: [i32; 3] = [HY4_IMAGE_START_ID, HY4_IMAGE_TOKEN_ID, HY4_IMAGE_END_ID];
    const VIDEO_MARKER: [i32; 3] = [HY4_VIDEO_START_ID, HY4_VIDEO_TOKEN_ID, HY4_VIDEO_END_ID];

    /// Test encoder that encodes stamp text one byte per token, so tests
    /// can assert the exact `"<{ts:.1f} seconds>"` text in expansions.
    struct ByteEncoder;

    impl TextEncoder for ByteEncoder {
        fn encode(&self, text: &str) -> Result<Vec<i32>> {
            Ok(stamp(text))
        }
    }

    fn stamp(text: &str) -> Vec<i32> {
        text.bytes().map(i32::from).collect()
    }

    fn hy4_config() -> Value {
        json!({"model_type": "hy_v4_vl"})
    }

    fn processor_with(
        config: Value,
        image: Option<Value>,
        video: Option<Value>,
        token_id: &dyn Fn(&str) -> Option<u32>,
    ) -> Result<Option<HyV4VLProcessor>> {
        let model_type = config["model_type"].as_str().unwrap_or_default().to_string();
        HyV4VLProcessor::from_checkpoint(&Checkpoint {
            model_type: &model_type,
            config: &config,
            image_processor: image.as_ref(),
            video_processor: video.as_ref(),
            token_id,
            token: &|_| None,
        })
    }

    fn hy4(config: Value) -> HyV4VLProcessor {
        processor_with(config, None, None, &|_| None).unwrap().unwrap()
    }

    /// Expand `prompt` around `items` the way the host does.
    fn expand(
        processor: &HyV4VLProcessor,
        prompt: &[i32],
        items: &[ProcessedItem],
    ) -> Result<ExpandedPrompt> {
        let layout = processor.layout_with_text(prompt, items, &ByteEncoder)?;
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        apply_layout(prompt, &layout, &counts, usize::MAX)
    }

    /// The `start..end` of every feature range, over all items.
    fn embeds(expanded: &ExpandedPrompt) -> Vec<(u32, u32)> {
        let ranges = expanded.feature_ranges.iter().flatten();
        ranges.map(|range| (range.start, range.end)).collect()
    }

    /// A layout-only item, as the host's processor cache keeps it.
    fn stub(modality: Modality, count: usize, geometry: Option<Geometry>) -> ProcessedItem {
        ProcessedItem {
            modality,
            feature_token_count: count,
            feature: Tensor {
                shape: vec![0],
                data: TensorData::F32(Vec::new()),
            },
            aux: Vec::new(),
            geometry,
        }
    }

    fn video_stub(count: usize, timestamps: &[f64]) -> ProcessedItem {
        let grid = [timestamps.len() as u32, 4, 4];
        let timestamps = timestamps.to_vec();
        stub(
            Modality::Video,
            count,
            Some(Geometry::TimedGrid { grid, timestamps }),
        )
    }

    fn video(frames: usize, frame_indices: Vec<u64>, fps: f64) -> DecodedMedia {
        DecodedMedia::Video {
            rgb: solid(64, 64, [1, 2, 3]).repeat(frames),
            height: 64,
            width: 64,
            frame_indices,
            fps,
        }
    }

    /// The expected video expansion: one stamp and `per_frame` embeds per
    /// merged frame.
    fn video_span(stamps: &[&str], per_frame: usize) -> Vec<i32> {
        let mut expected = vec![HY4_VIDEO_START_ID];
        for text in stamps {
            expected.extend(stamp(text));
            expected.push(HY4_IMAGE_START_ID);
            expected.extend(std::iter::repeat_n(HY4_VIDEO_TOKEN_ID, per_frame));
            expected.push(HY4_IMAGE_END_ID);
        }
        expected.push(HY4_VIDEO_END_ID);
        expected
    }

    /// Render a HY4-VL replacement compactly: stamp-text bytes (ids in the
    /// tokenizer's byte range) as their string, runs of a repeated token as
    /// `id xN`, structural ids bare.
    fn hy4_signature(tokens: &[i32]) -> String {
        let mut parts = Vec::new();
        let mut text = String::new();
        let mut index = 0;
        while index < tokens.len() {
            let token = tokens[index];
            if (0..=255).contains(&token) {
                text.push(char::from(token as u8));
                index += 1;
                continue;
            }
            if !text.is_empty() {
                parts.push(format!("{text:?}"));
                text.clear();
            }
            let mut end = index + 1;
            while end < tokens.len() && tokens[end] == token {
                end += 1;
            }
            if end - index > 1 {
                parts.push(format!("{token} x{}", end - index));
            } else {
                parts.push(token.to_string());
            }
            index = end;
        }
        if !text.is_empty() {
            parts.push(format!("{text:?}"));
        }
        parts.join(" ")
    }

    #[test]
    fn matches_the_hy4_model_types() {
        for model_type in ["hy_v4_vl", "hy_v4_flash"] {
            let config = json!({"model_type": model_type});
            assert!(processor_with(config, None, None, &|_| None).unwrap().is_some());
        }
        // An unrelated model_type must not match.
        let config = json!({"model_type": "hy_v4"});
        assert!(processor_with(config, None, None, &|_| None).unwrap().is_none());
    }

    #[test]
    fn placeholders_and_embed_ids_come_from_config_with_defaults() {
        // Structural ids spelled the way the real checkpoint's config.json
        // carries them (they coincide with the class defaults).
        let checkpoint = hy4(json!({
            "model_type": "hy_v4_vl",
            "image_start_token_id": HY4_IMAGE_START_ID,
            "image_end_token_id": HY4_IMAGE_END_ID,
            "image_token_id": HY4_IMAGE_TOKEN_ID,
            "video_start_token_id": HY4_VIDEO_START_ID,
            "video_end_token_id": HY4_VIDEO_END_ID,
            "video_token_id": HY4_VIDEO_TOKEN_ID,
        }));
        let prompt = [
            &[7][..],
            &IMAGE_MARKER,
            &[8],
            &VIDEO_MARKER,
            &[HY4_IMAGE_TOKEN_ID],
        ]
        .concat();
        for processor in [checkpoint, hy4(hy4_config())] {
            assert_eq!(
                processor.placeholder_modalities(&prompt).unwrap(),
                [Modality::Image, Modality::Video]
            );
        }

        // Integer config fields override the class defaults.
        let overridden =
            hy4(json!({"model_type": "hy_v4_vl", "image_token_id": 42, "video_token_id": 43}));
        let prompt = [
            120118, 42, 120119, 120122, 43, 120123, 120118, 120120, 120119,
        ];
        assert_eq!(
            overridden.placeholder_modalities(&prompt).unwrap(),
            [Modality::Image, Modality::Video]
        );

        // A config that carries token strings resolves them via the tokenizer.
        let vocab = |token: &str| match token {
            "<|img|>" => Some(7),
            "<|vid|>" => Some(8),
            _ => None,
        };
        let config = json!({"model_type": "hy_v4_vl", "image_token_id": "<|img|>", "video_token_id": "<|vid|>"});
        let named = processor_with(config, None, None, &vocab).unwrap().unwrap();
        assert_eq!(
            named.placeholder_modalities(&[120118, 7, 120119, 120122, 8, 120123]).unwrap(),
            [Modality::Image, Modality::Video]
        );
        for field in [json!("<|missing|>"), json!([7]), json!(1_i64 << 40)] {
            let config = json!({"model_type": "hy_v4_vl", "image_token_id": field});
            assert!(processor_with(config, None, None, &vocab).is_err());
        }
    }

    #[test]
    fn image_layout_wraps_feature_tokens_with_markers() {
        let processor = hy4(hy4_config());
        let prompt = [&[11][..], &IMAGE_MARKER, &[12]].concat();
        let image = stub(Modality::Image, 3, Some(Geometry::Grid([1, 4, 4])));

        let expanded = expand(&processor, &prompt, &[image]).unwrap();

        assert_eq!(
            expanded.input_ids,
            [11, 120118, 120120, 120120, 120120, 120119, 12]
        );
        assert_eq!(expanded.offsets, [(1, 5)]);
        assert_eq!(embeds(&expanded), [(2, 5)]);
    }

    #[test]
    fn video_layout_interleaves_stamps_and_frame_spans() {
        let processor = hy4(hy4_config());

        // One video, grid [2, 64, 96]: 2 merged frames, rows = 64 / 2 = 32,
        // cols = 96 / 2 + 1 = 49, so 1568 embed tokens per frame.
        let per_frame = 32 * 49;
        let expanded = expand(
            &processor,
            &VIDEO_MARKER,
            &[video_stub(2 * per_frame, &[0.0, 2.0])],
        )
        .unwrap();

        let expected = video_span(&["<0.0 seconds>", "<2.0 seconds>"], per_frame);
        assert_eq!(expanded.input_ids, expected);
        assert_eq!(expanded.offsets, [(0, expected.len() as u32 - 1)]);
        // Each frame's embeds follow its 13-byte stamp and image_start.
        assert_eq!(embeds(&expanded), [(15, 1583), (1598, 3166)]);
    }

    /// With the decoder-reported sampling the stamps are the reference's
    /// `sum(group) / tau / source_fps` of the actually-served frames, while
    /// the `video_timestamps` kwarg keeps the synthesized uniform grid.
    #[test]
    fn video_stamps_come_from_the_sampled_frame_indices() {
        // 64x64 frames keep their size: 4x4 patches, 2 x (2 + 1) = 6 embed
        // tokens per merged frame.
        let processor = hy4(hy4_config());
        let item = processor.process_item(&video(4, vec![6, 18, 30, 42], 24.0)).unwrap();
        assert_eq!(f32s(aux(&item, "video_timestamps")), [0.0, 0.5, 1.0, 1.5]);
        let expanded = expand(&processor, &VIDEO_MARKER, &[item]).unwrap();

        // tau = 1: each frame stamps at index / 24 — 6/24 = 0.25 rounds
        // ties-to-even to "<0.2 seconds>", 18/24 = 0.75 to "<0.8 seconds>".
        let stamps = [
            "<0.2 seconds>",
            "<0.8 seconds>",
            "<1.2 seconds>",
            "<1.8 seconds>",
        ];
        assert_eq!(expanded.input_ids, video_span(&stamps, 6));

        // 3 sampled frames merge into ceil(3 / 2) = 2 stamped frames.
        let tau = json!({"temporal_patch_size": 2});
        let config = json!({"model_type": "hy_v4_vl", "vision_config": tau});
        let processor = processor_with(config, Some(tau.clone()), Some(tau), &|_| None)
            .unwrap()
            .unwrap();
        let item = processor.process_item(&video(3, vec![6, 18, 30], 24.0)).unwrap();
        let expanded = expand(&processor, &VIDEO_MARKER, &[item]).unwrap();

        // tau = 2: indices pad to [6, 18, 30, 30]; groups (6, 18) and
        // (30, 30) stamp at 24/2/24 = 0.5 and 60/2/24 = 1.25 ("<1.2
        // seconds>", ties to even).
        assert_eq!(
            expanded.input_ids,
            video_span(&["<0.5 seconds>", "<1.2 seconds>"], 6)
        );
    }

    /// A mixed prompt expands each placeholder from its own item, in prompt
    /// order.
    #[test]
    fn mixed_prompt_expands_each_item_in_order() {
        let processor = hy4(hy4_config());
        let prompt = [
            &[1][..],
            &IMAGE_MARKER,
            &[2],
            &VIDEO_MARKER,
            &[3],
            &VIDEO_MARKER,
        ]
        .concat();
        let items = [
            stub(Modality::Image, 3, Some(Geometry::Grid([1, 4, 4]))),
            video_stub(4, &[0.0, 0.5]),
            video_stub(4, &[7.0, 9.0]),
        ];

        let expanded = expand(&processor, &prompt, &items).unwrap();

        let spans: Vec<String> = (expanded.offsets.iter())
            .map(|&(start, end)| hy4_signature(&expanded.input_ids[start as usize..=end as usize]))
            .collect();
        expect_test::expect![[r#"
            [
                "120118 120120 x3 120119",
                "120122 \"<0.0 seconds>\" 120118 120124 x2 120119 \"<0.5 seconds>\" 120118 120124 x2 120119 120123",
                "120122 \"<7.0 seconds>\" 120118 120124 x2 120119 \"<9.0 seconds>\" 120118 120124 x2 120119 120123",
            ]
        "#]]
        .assert_debug_eq(&spans);
        assert_eq!(&expanded.input_ids[..2], [1, 120118]);
    }

    /// Unusable sampling reports (no indices, a non-positive or non-finite
    /// source fps) fall back to the synthesized stamps like absent media.
    #[test]
    fn video_stamps_fall_back_when_sampling_is_unusable() {
        let processor = hy4(hy4_config());
        let span = |media: &DecodedMedia| {
            let item = processor.process_item(media).unwrap();
            expand(&processor, &VIDEO_MARKER, &[item]).unwrap().input_ids
        };
        for media in [
            video(2, vec![], 24.0),
            video(2, vec![24, 36], 0.0),
            video(2, vec![24, 36], f64::NAN),
        ] {
            let expected = video_span(&["<0.0 seconds>", "<0.5 seconds>"], 6);
            assert_eq!(span(&media), expected);
        }

        // Indices 24 and 36 of a 24 fps source stamp only the first two of
        // four groups; the rest keep the synthesized 1.0 and 1.5.
        let stamps = [
            "<1.0 seconds>",
            "<1.5 seconds>",
            "<1.0 seconds>",
            "<1.5 seconds>",
        ];
        assert_eq!(span(&video(4, vec![24, 36], 24.0)), video_span(&stamps, 6));
    }

    #[test]
    fn layout_errors_cleanly_on_missing_or_mismatched_items() {
        let processor = hy4(hy4_config());
        let image = || stub(Modality::Image, 3, Some(Geometry::Grid([1, 4, 4])));
        let layout = |prompt: &[i32], items: &[ProcessedItem]| {
            processor.layout_with_text(prompt, items, &ByteEncoder)
        };

        // A video without its timestamps.
        assert!(layout(&VIDEO_MARKER, &[stub(Modality::Video, 4, None)]).is_err());
        // A feature count that does not divide into whole frames.
        assert!(layout(&VIDEO_MARKER, &[video_stub(5, &[0.0, 1.0])]).is_err());
        // More items than placeholders, and an item of another modality.
        assert!(layout(&IMAGE_MARKER, &[image(), image()]).is_err());
        assert!(layout(&VIDEO_MARKER, &[image()]).is_err());
        // A bare embed token is not a placeholder.
        assert!(layout(&[HY4_IMAGE_TOKEN_ID], &[image()]).is_err());
        // Without a text encoder only images lay out.
        assert!(processor.layout(&IMAGE_MARKER, &[image()]).is_ok());
        assert!(matches!(
            processor.layout(&VIDEO_MARKER, &[video_stub(4, &[0.0, 1.0])]),
            Err(MmError::Unsupported { .. })
        ));
    }

    #[test]
    fn video_sampling_follows_the_reference_processor_and_its_config() {
        let with_video = |video: Value| {
            processor_with(hy4_config(), None, Some(video), &|_| None).unwrap().unwrap()
        };
        // The `EvenRounded` cases of the media connector's own tests.
        for (fps, total, source_fps, expected) in [
            (0.3, 70, 3.0, &[0, 14, 28, 41, 55, 69][..]),
            (0.7, 30, 3.0, &[0, 5, 10, 14, 19, 24, 29][..]),
            (0.9, 20, 3.0, &[0, 4, 8, 11, 15, 19][..]),
        ] {
            let processor = with_video(json!({ "fps": fps }));
            assert_eq!(
                processor.frame_indices(total, source_fps, None).unwrap(),
                expected
            );
        }

        // fps 2 within the connector's [4, 768] and the clip length; the
        // checkpoint's min_frames 2 does not apply.
        let processor = with_video(json!({"fps": 2, "min_frames": 2, "max_frames": 1024}));
        assert_eq!(
            processor.frame_indices(8, 24.0, None).unwrap(),
            [0, 2, 5, 7]
        );
        assert_eq!(processor.frame_indices(3, 24.0, None).unwrap(), [0, 1, 2]);
        assert_eq!(
            processor.frame_indices(14_400, 24.0, None).unwrap().len(),
            768
        );
        assert!(processor.frame_indices(0, 24.0, None).unwrap().is_empty());
        // An unknown source rate takes the 768 bound, capped by the clip.
        assert_eq!(processor.frame_indices(100, 0.0, None).unwrap().len(), 100);
        // A non-positive configured fps keeps the reference's 2.
        let processor = with_video(json!({"fps": 0}));
        assert_eq!(processor.frame_indices(240, 24.0, None).unwrap().len(), 20);
        // The request's fps replaces the configured one.
        assert_eq!(
            processor.frame_indices(240, 24.0, Some(1.0)).unwrap().len(),
            10
        );
    }

    #[test]
    fn serves_images_and_video_only() {
        let processor = hy4(hy4_config());
        let capabilities = processor.capabilities();
        assert!(capabilities.supports(Modality::Image));
        assert!(capabilities.supports(Modality::Video));
        assert!(!capabilities.supports(Modality::Audio));
        assert!(capabilities.tensors());

        let audio = DecodedMedia::Audio {
            samples: vec![0.0; 16],
            sample_rate: 16_000,
            channels: 1,
        };
        assert!(matches!(
            processor.process_item(&audio),
            Err(MmError::Unsupported { .. })
        ));
        let clip = MediaMetadata::Video {
            width: 64,
            height: 64,
            num_frames: 2,
        };
        assert!(matches!(
            processor.num_media_tokens(&clip),
            Err(MmError::Unsupported { .. })
        ));
    }

    /// Mirrors the reference's construction check
    /// (`HYV4VLProcessor.__init__`): the preprocessor config's patch geometry
    /// must agree with the model config's `vision_config`, or building the
    /// processor fails instead of serving wrong-shaped requests later.
    #[test]
    fn vision_config_geometry_mismatch_fails_processor_construction() {
        let build = |vision: Value, preprocessor: Option<Value>| {
            let config = json!({"model_type": "hy_v4_vl", "vision_config": vision});
            processor_with(config, preprocessor.clone(), preprocessor, &|_| None)
        };
        // vision_config.patch_size 14 vs the preprocessor default 16.
        assert!(build(json!({"patch_size": 14}), None).is_err());
        // vision_config.spatial_merge_size 1 vs the preprocessor default
        // merge_size 2 (the reference's merge_size/spatial_merge_size
        // field-name mapping).
        assert!(build(json!({"spatial_merge_size": 1}), None).is_err());
        // vision_config.temporal_patch_size 2 vs the preprocessor default
        // 1; agreeing values build fine.
        let tau = json!({"temporal_patch_size": 2});
        assert!(build(tau.clone(), None).is_err());
        assert!(build(tau.clone(), Some(tau)).is_ok());
        // One lane that disagrees fails the whole processor.
        let config = json!({"model_type": "hy_v4_vl", "vision_config": {"temporal_patch_size": 2}});
        let image_only = Some(json!({"temporal_patch_size": 2}));
        assert!(processor_with(config, image_only, None, &|_| None).is_err());

        // An absent vision_config skips the check entirely.
        assert!(processor_with(hy4_config(), None, None, &|_| None).is_ok());
    }

    /// The reference reads `use_image_newline_token` / `cat_extra_token` from
    /// the model config's `vision_config` (`vision_token_grid`), not the
    /// preprocessor config.
    #[test]
    fn vision_config_token_knobs_drive_token_counts() {
        let tokens = |vision: Value| {
            let processor = hy4(json!({"model_type": "hy_v4_vl", "vision_config": vision}));
            let image = MediaMetadata::Image {
                width: 512,
                height: 512,
            };
            // Less the image_start and image_end literals.
            processor.num_media_tokens(&image).unwrap() - 2
        };
        // 512x512 -> 16 rows x 16 cols; the newline column adds 1.
        assert_eq!(tokens(json!({"use_image_newline_token": false})), 256);
        // The reference adds 2 * bool(cat_extra_token) structural tokens.
        assert_eq!(tokens(json!({"cat_extra_token": 1})), 274);
        // Defaults (absent knobs): 16 * 17 = 272.
        assert_eq!(tokens(json!({})), 272);
    }

    #[test]
    fn timestamp_format_matches_python_one_decimal_spec() {
        // Python `f"<{ts:.1f} seconds>"` and Rust `format!("<{ts:.1} seconds>")`
        // both round the exact binary value with ties to even.
        for (ts, expected) in [
            (0.0, "<0.0 seconds>"),
            (2.0, "<2.0 seconds>"),
            (0.25, "<0.2 seconds>"),
            (0.75, "<0.8 seconds>"),
            (0.05, "<0.1 seconds>"),
            (1.05, "<1.1 seconds>"),
            (3.45, "<3.5 seconds>"),
            (7.35, "<7.3 seconds>"),
            (12.5, "<12.5 seconds>"),
            (100.0, "<100.0 seconds>"),
        ] {
            assert_eq!(format!("<{ts:.1} seconds>"), expected, "ts={ts}");
        }
    }

    #[test]
    fn hy4_vl_preprocessing_builds_engine_features() {
        let processor = hy4(hy4_config());
        let png = base64::engine::general_purpose::STANDARD
            .decode("iVBORw0KGgoAAAANSUhEUgAAAoAAAAHgAQAAAAAdquFJAAAAPUlEQVR42u3BAQ0AAADCoPdPbQ43oAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADgzwCX4AABS8wbSgAAAABJRU5ErkJggg==")
            .unwrap();
        let image = processor.decode_image(&png, &DecodeLimits::default()).unwrap();
        // The chat template frames its embed marker with structural tokens;
        // expansion must consume the complete marker without duplicating them.
        let prompt = [&[11; 100][..], &IMAGE_MARKER].concat();

        let items = processor.process_items(&prompt, &[image]).unwrap();
        let expanded = expand(&processor, &prompt, &items).unwrap();

        // The 640x480 image is already a 32-multiple inside the 512^2..2048^2
        // pixel budget, so smart_resize keeps it: the 30x40 patch grid merges
        // to 15 rows x (20 + 1 newline) cols = 315 embed tokens wrapped in
        // image_start/image_end.
        assert_eq!(expanded.offsets, [(100, 416)]);
        assert_eq!(embeds(&expanded), [(101, 416)]);
        let tokens = &expanded.input_ids;
        assert_eq!(tokens.len(), 417);
        assert_eq!(tokens[100], HY4_IMAGE_START_ID);
        assert!(tokens[101..416].iter().all(|&token| token == HY4_IMAGE_TOKEN_ID));
        assert_eq!(tokens[416], HY4_IMAGE_END_ID);

        // Normalized f32 patches flat over the image's 30x40 grid: the
        // frontend rescales (1/255) and CLIP-normalizes in the processor
        // because the engine runs with `mm_device_do_normalize=False` (an
        // IdentityInputNorm pass-through).
        let item = &items[0];
        assert_eq!(item.feature.shape, [1200, 3 * 16 * 16]);
        let min = (0..3).map(|channel| normalized(0, channel)).fold(f32::INFINITY, f32::min);
        let max = (0..3).map(|channel| normalized(255, channel)).fold(f32::NEG_INFINITY, f32::max);
        assert!(f32s(&item.feature).iter().all(|value| (min..=max).contains(value)));
        let grid = aux(item, "image_grid_thw");
        assert_eq!(grid.shape, [3]);
        assert_eq!(i64s(grid), [1, 30, 40]);
    }

    #[test]
    fn hy4_vl_video_expansion_stamps_each_merged_frame() {
        let processor = hy4(hy4_config());
        let clip = DecodedMedia::Video {
            rgb: solid(512, 512, [120, 30, 200]).repeat(2),
            height: 512,
            width: 512,
            frame_indices: vec![0, 1],
            fps: 2.0,
        };
        let prompt = [&[11; 100][..], &VIDEO_MARKER].concat();

        let items = processor.process_items(&prompt, &[clip]).unwrap();
        let expanded = expand(&processor, &prompt, &items).unwrap();

        // 512x512 frames survive adaptive_resize; each frame's 32x32 patch
        // grid merges to 16 x (16 + 1 newline) = 272 embed tokens, and the
        // 2 fps clip stamps its frames at 0.0s and 0.5s.
        let expected = video_span(&["<0.0 seconds>", "<0.5 seconds>"], 272);
        assert_eq!(expanded.input_ids[100..], expected);
        assert_eq!(expanded.offsets, [(100, 100 + expected.len() as u32 - 1)]);
    }
}
