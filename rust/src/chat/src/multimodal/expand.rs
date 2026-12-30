// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prompt placeholder expansion shared across modalities.

use std::collections::{HashMap, VecDeque};

use llm_multimodal::{Modality, PromptReplacement};
use vllm_engine_core_client::protocol::multimodal::PlaceholderRange;
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::PreparedMedia;
use super::timing::MM_STAGE_TARGET;
use crate::error::{Error, Result, bail_multimodal};

/// One modality's queue of pending placeholder replacements for prompt
/// expansion.
struct ExpansionLane<'a> {
    modality: Modality,
    marker_token_ids: &'a [u32],
    wrapped_marker_token_ids: Option<&'a [u32]>,
    embed_token_id: u32,
    placeholder_token: &'a str,
    replacements: VecDeque<&'a PromptReplacement>,
}

impl<'a> ExpansionLane<'a> {
    fn from_prepared(media: &'a PreparedMedia) -> Option<Self> {
        if media.replacements.is_empty() {
            return None;
        }

        Some(Self {
            modality: media.modality,
            marker_token_ids: &media.placeholder.marker_token_ids,
            wrapped_marker_token_ids: media.placeholder.wrapped_marker_token_ids.as_deref(),
            embed_token_id: media.placeholder.embed_token_id,
            placeholder_token: &media.placeholder.token,
            replacements: media.replacements.iter().map(AsRef::as_ref).collect(),
        })
    }

    /// The marker tokens at the start of `prompt` that the next pending
    /// replacement takes the place of, with their wrapper if it is there.
    fn marker_at(&self, prompt: &[u32]) -> Option<&'a [u32]> {
        self.replacements.front()?;
        (self.wrapped_marker_token_ids.into_iter())
            .chain([self.marker_token_ids])
            .find(|marker| prompt.starts_with(marker))
    }
}

/// Replace rendered placeholder markers with model-specific replacement
/// tokens across all modalities in one left-to-right pass.
///
/// Each prepared modality consumes its own marker occurrences in order,
/// matching the original media-part order within that modality; markers of
/// different modalities may interleave freely.
///
/// The returned ranges point into the already-expanded prompt, grouped per
/// modality in item order.
#[tracing::instrument(
    name = "mm_stage",
    target = MM_STAGE_TARGET,
    skip_all,
    fields(stage = "prompt_expansion")
)]
pub(super) fn expand_prompt_token_ids(
    prompt_token_ids: &mut Vec<u32>,
    prepared: &[PreparedMedia],
) -> Result<HashMap<Modality, Vec<PlaceholderRange>>> {
    let mut lanes = prepared.iter().filter_map(ExpansionLane::from_prepared).collect::<Vec<_>>();
    if lanes.is_empty() {
        return Ok(HashMap::new());
    }

    let replacement_growth = lanes.iter().fold(0usize, |total, lane| {
        lane.replacements.iter().fold(total, |total, replacement| {
            total.saturating_add(
                replacement.tokens.len().saturating_sub(lane.marker_token_ids.len()),
            )
        })
    });
    let expanded_len = prompt_token_ids.len().saturating_add(replacement_growth);

    let mut expanded = Vec::with_capacity(expanded_len);
    let mut ranges = HashMap::<Modality, Vec<PlaceholderRange>>::new();

    let mut prompt_index = 0;
    while prompt_index < prompt_token_ids.len() {
        let matched = lanes.iter_mut().find_map(|lane| {
            let marker = lane.marker_at(&prompt_token_ids[prompt_index..])?;
            Some((lane, marker))
        });
        let Some((lane, marker)) = matched else {
            expanded.push(prompt_token_ids[prompt_index]);
            prompt_index += 1;
            continue;
        };

        prompt_index += marker.len();
        let replacement = lane.replacements.pop_front().expect("lane queue is non-empty");
        debug_assert_eq!(replacement.modality, lane.modality);
<<<<<<< HEAD
        let range = place_replacement(
            &mut expanded,
            replacement,
            lane.embed_token_id,
            lane.placeholder_token,
        )?;
=======

        let structural_prefix = replacement.structural_prefix;
        if structural_prefix > expanded.len() {
            bail_multimodal!(
                "placeholder token `{}` declares a structural prefix of {} token(s), but only {} token(s) precede it",
                lane.placeholder_token,
                structural_prefix,
                expanded.len()
            );
        }
        let range = replacement_range(
            expanded.len() - structural_prefix,
            replacement,
            lane.embed_token_id,
        )?;
        expanded.extend(replacement.tokens.iter().map(|&token| token as u32));
>>>>>>> origin/main
        ranges.entry(lane.modality).or_default().push(range);
    }

    for lane in &lanes {
        if !lane.replacements.is_empty() {
            return Err(Error::MissingMultimodalPlaceholder {
                placeholder: lane.placeholder_token.to_string(),
                remaining: lane.replacements.len(),
                modality: lane.modality,
            });
        }
    }

    *prompt_token_ids = expanded;

    Ok(ranges)
}

<<<<<<< HEAD
/// Append one item's replacement to `expanded`, which ends where its marker
/// stood, and return the item's placeholder range.
pub(super) fn place_replacement(
    expanded: &mut Vec<u32>,
    replacement: &PromptReplacement,
    embed_token_id: u32,
    placeholder_token: &str,
) -> Result<PlaceholderRange> {
    if replacement.tokens.is_empty() {
        bail_multimodal!("placeholder token `{placeholder_token}` expanded to no tokens");
    }
    let replacement_len = replacement.tokens.len();
    let structural_prefix = replacement.structural_prefix;
    if structural_prefix > expanded.len() {
        bail_multimodal!(
            "placeholder token `{}` declares a structural prefix of {} token(s), but only {} token(s) precede it",
            placeholder_token,
            structural_prefix,
            expanded.len()
        );
    }
    let range_len = structural_prefix + replacement_len;
    let is_embed = {
        let mut mask = Vec::with_capacity(range_len);
        mask.extend(std::iter::repeat_n(false, structural_prefix));
        mask.extend(replacement.tokens.iter().map(|&token| token as u32 == embed_token_id));
        WireTensor::from_bool(vec![range_len], mask).map_err(Error::Multimodal)?
    };

    let expanded_offset = expanded.len() - structural_prefix;
    expanded.extend(replacement.tokens.iter().map(|&token| token as u32));
    Ok(PlaceholderRange {
        offset: expanded_offset,
        length: range_len,
=======
/// The placeholder range `replacement` occupies in an expanded prompt whose
/// range starts at `offset`.
///
/// The range covers the replacement's structural prefix (tokens the template
/// already emitted before the marker) followed by its tokens. Only a
/// replacement token equal to `embed_token_id` receives an embedding, so the
/// prefix and structural tokens such as Llama 4's tile separators are masked
/// out. Shared by prompt expansion and by the check of a caller-expanded
/// prompt, so both derive the same range from one replacement.
pub(super) fn replacement_range(
    offset: usize,
    replacement: &PromptReplacement,
    embed_token_id: u32,
) -> Result<PlaceholderRange> {
    if replacement.tokens.is_empty() {
        bail_multimodal!(
            "placeholder token `{}` expanded to no tokens",
            replacement.placeholder_token
        );
    }
    let structural_prefix = replacement.structural_prefix;
    let length = structural_prefix + replacement.tokens.len();
    let mut mask = Vec::with_capacity(length);
    mask.extend(std::iter::repeat_n(false, structural_prefix));
    mask.extend(replacement.tokens.iter().map(|&token| token as u32 == embed_token_id));
    let is_embed = WireTensor::from_bool(vec![length], mask).map_err(Error::Multimodal)?;
    Ok(PlaceholderRange {
        offset,
        length,
>>>>>>> origin/main
        is_embed: Some(is_embed),
    })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use llm_multimodal::TokenId;
    use vllm_engine_core_client::protocol::tensor::WireArrayData;
    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::super::tests::{
        HY4_IMAGE_END_ID, HY4_IMAGE_START_ID, HY4_IMAGE_TOKEN, HY4_IMAGE_TOKEN_ID,
        HY4_VIDEO_END_ID, HY4_VIDEO_START_ID, HY4_VIDEO_TOKEN, HY4_VIDEO_TOKEN_ID,
        LLAMA4_IMAGE_END_ID, LLAMA4_IMAGE_ID, LLAMA4_IMAGE_START_ID, LLAMA4_PATCH_ID,
        LLAMA4_TILE_X_SEPARATOR_ID, LLAMA4_TILE_Y_SEPARATOR_ID, QWEN3_IMAGE_PAD_ID,
        QWEN3_VIDEO_PAD_ID, STEP3_IM_END_ID, STEP3_IM_PATCH_ID, STEP3_IM_START_ID,
        STEP3_PATCH_END_ID, STEP3_PATCH_NEWLINE_ID, STEP3_PATCH_START_ID, qwen3_vl_info,
        step3_vl_tokenizer,
    };
    use super::super::{PreparedMedia, ResolvedPlaceholder};
    use super::*;

    /// Build prepared media directly from placeholder token IDs.
    fn prepared_media(
        modality: Modality,
        placeholder_token: &str,
        marker_token_id: u32,
        embed_token_id: u32,
        replacements: Vec<PromptReplacement>,
    ) -> PreparedMedia {
        PreparedMedia::from_preprocessed(
            modality,
            ResolvedPlaceholder {
                token: placeholder_token.to_string(),
                marker_token_ids: vec![marker_token_id],
                wrapped_marker_token_ids: None,
                embed_token_id,
            },
            replacements,
            Vec::new(),
        )
    }

    #[test]
    fn expand_prompt_tokens_matches_multi_token_placeholder() {
        let marker_token_ids = vec![40, 41, 42];
        let replacement = PromptReplacement::sequence(
            Modality::Image,
            "<image-placeholder>",
            vec![QWEN3_IMAGE_PAD_ID as TokenId; 2],
        );
        let prepared = vec![PreparedMedia {
            modality: Modality::Image,
            placeholder: ResolvedPlaceholder {
                token: "<image-placeholder>".to_string(),
                marker_token_ids: marker_token_ids.clone(),
                wrapped_marker_token_ids: None,
                embed_token_id: QWEN3_IMAGE_PAD_ID,
            },
            replacements: vec![replacement.into()],
            items: Vec::new(),
        }];
        let mut prompt_token_ids = vec![1, 40, 41, 42, 2];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();

        assert_eq!(
            prompt_token_ids,
            vec![1, QWEN3_IMAGE_PAD_ID, QWEN3_IMAGE_PAD_ID, 2]
        );
        assert_eq!(ranges[&Modality::Image][0].offset, 1);
        assert_eq!(ranges[&Modality::Image][0].length, 2);
    }

    /// Llama4 image prepared media: the `<|image|>` marker expands to
    /// sequences whose embed positions are the `<|patch|>` tokens.
    fn llama4_prepared(replacements: Vec<PromptReplacement>) -> PreparedMedia {
        prepared_media(
            Modality::Image,
            "<|image|>",
            LLAMA4_IMAGE_ID,
            LLAMA4_PATCH_ID,
            replacements,
        )
    }

    fn qwen3_image_prepared(replacements: Vec<PromptReplacement>) -> PreparedMedia {
        prepared_media(
            Modality::Image,
            "<|image_pad|>",
            QWEN3_IMAGE_PAD_ID,
            QWEN3_IMAGE_PAD_ID,
            replacements,
        )
    }

    fn qwen3_video_prepared(replacements: Vec<PromptReplacement>) -> PreparedMedia {
        prepared_media(
            Modality::Video,
            "<|video_pad|>",
            QWEN3_VIDEO_PAD_ID,
            QWEN3_VIDEO_PAD_ID,
            replacements,
        )
    }

    fn llama4_single_tile_replacement() -> PromptReplacement {
        PromptReplacement::sequence(
            Modality::Image,
            "<|image|>",
            vec![
                LLAMA4_IMAGE_START_ID as TokenId,
                LLAMA4_IMAGE_ID as TokenId,
                LLAMA4_PATCH_ID as TokenId,
                LLAMA4_PATCH_ID as TokenId,
                LLAMA4_IMAGE_END_ID as TokenId,
            ],
        )
    }

    fn llama4_multi_tile_replacement() -> PromptReplacement {
        PromptReplacement::sequence(
            Modality::Image,
            "<|image|>",
            vec![
                LLAMA4_IMAGE_START_ID as TokenId,
                LLAMA4_PATCH_ID as TokenId,
                LLAMA4_TILE_X_SEPARATOR_ID as TokenId,
                LLAMA4_PATCH_ID as TokenId,
                LLAMA4_TILE_Y_SEPARATOR_ID as TokenId,
                LLAMA4_IMAGE_ID as TokenId,
                LLAMA4_PATCH_ID as TokenId,
                LLAMA4_IMAGE_END_ID as TokenId,
            ],
        )
    }

    fn assert_bool_mask(range: &PlaceholderRange, expected: &[bool]) {
        let tensor = range.is_embed.as_ref().expect("is_embed mask");
        assert_eq!(tensor.dtype.as_str(), "bool");
        assert_eq!(tensor.shape, vec![expected.len()]);
        assert_eq!(
            tensor.data,
            WireArrayData::RawView(
                expected.iter().map(|value| u8::from(*value)).collect::<Vec<_>>().into(),
            )
        );
    }

    #[test]
    fn expand_prompt_tokens_marks_only_llama4_patch_tokens_as_embed() {
        let mut prompt_token_ids = vec![1, LLAMA4_IMAGE_ID, 2];
        let prepared = vec![llama4_prepared(vec![llama4_multi_tile_replacement()])];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();
        let ranges = &ranges[&Modality::Image];

        assert_eq!(
            prompt_token_ids,
            vec![
                1,
                LLAMA4_IMAGE_START_ID,
                LLAMA4_PATCH_ID,
                LLAMA4_TILE_X_SEPARATOR_ID,
                LLAMA4_PATCH_ID,
                LLAMA4_TILE_Y_SEPARATOR_ID,
                LLAMA4_IMAGE_ID,
                LLAMA4_PATCH_ID,
                LLAMA4_IMAGE_END_ID,
                2,
            ]
        );
        assert_eq!(ranges[0].offset, 1);
        assert_eq!(ranges[0].length, 8);
        assert_bool_mask(
            &ranges[0],
            &[false, true, false, true, false, false, true, false],
        );
    }

    #[test]
    fn expand_prompt_tokens_errors_when_placeholder_missing() {
        let mut prompt_token_ids = vec![1, 2, 3];
        let prepared = vec![llama4_prepared(vec![llama4_single_tile_replacement()])];

        let error = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap_err();

        assert_matches!(
            error,
            Error::MissingMultimodalPlaceholder { remaining: 1, .. }
        );
    }

    #[test]
    fn expand_prompt_tokens_ignores_empty_replacements() {
        let mut prompt_token_ids = vec![1, LLAMA4_IMAGE_ID, 2];
        let original_prompt_token_ids = prompt_token_ids.clone();
        let prepared = vec![llama4_prepared(Vec::new())];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();

        assert!(ranges.is_empty());
        assert_eq!(prompt_token_ids, original_prompt_token_ids);
    }

    #[test]
    fn expand_prompt_tokens_leaves_prompt_unchanged_when_later_placeholder_missing() {
        let mut prompt_token_ids = vec![1, LLAMA4_IMAGE_ID, 2];
        let original_prompt_token_ids = prompt_token_ids.clone();
        let prepared = vec![llama4_prepared(vec![
            llama4_single_tile_replacement(),
            llama4_single_tile_replacement(),
        ])];

        let error = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap_err();

        assert_matches!(
            error,
            Error::MissingMultimodalPlaceholder { remaining: 1, .. }
        );
        assert_eq!(prompt_token_ids, original_prompt_token_ids);
    }

    #[test]
    fn expand_prompt_tokens_errors_when_replacement_is_empty() {
        let mut prompt_token_ids = vec![1, LLAMA4_IMAGE_ID, 2];
        let original_prompt_token_ids = prompt_token_ids.clone();
        let prepared = vec![llama4_prepared(vec![PromptReplacement::sequence(
            Modality::Image,
            "<|image|>",
            Vec::new(),
        )])];

        let error = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap_err();

        assert_matches!(
            error,
            Error::Multimodal(message) if message.contains("expanded to no tokens")
        );
        assert_eq!(prompt_token_ids, original_prompt_token_ids);
    }

    #[test]
    fn expand_prompt_tokens_skips_llama4_image_marker_inside_replacement() {
        let mut prompt_token_ids = vec![1, LLAMA4_IMAGE_ID, 2, LLAMA4_IMAGE_ID, 3];
        let prepared = vec![llama4_prepared(vec![
            llama4_single_tile_replacement(),
            llama4_single_tile_replacement(),
        ])];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();
        let ranges = &ranges[&Modality::Image];

        assert_eq!(
            prompt_token_ids,
            vec![
                1,
                LLAMA4_IMAGE_START_ID,
                LLAMA4_IMAGE_ID,
                LLAMA4_PATCH_ID,
                LLAMA4_PATCH_ID,
                LLAMA4_IMAGE_END_ID,
                2,
                LLAMA4_IMAGE_START_ID,
                LLAMA4_IMAGE_ID,
                LLAMA4_PATCH_ID,
                LLAMA4_PATCH_ID,
                LLAMA4_IMAGE_END_ID,
                3,
            ]
        );
        assert_eq!(ranges[0].offset, 1);
        assert_eq!(ranges[0].length, 5);
        assert_bool_mask(&ranges[0], &[false, false, true, true, false]);
        assert_eq!(ranges[1].offset, 7);
        assert_eq!(ranges[1].length, 5);
        assert_bool_mask(&ranges[1], &[false, false, true, true, false]);
    }

    #[test]
    fn expand_prompt_tokens_interleaves_image_and_video_prepared_media() {
        let mut prompt_token_ids = vec![
            1,
            QWEN3_IMAGE_PAD_ID,
            2,
            QWEN3_VIDEO_PAD_ID,
            3,
            QWEN3_IMAGE_PAD_ID,
            4,
        ];
        let prepared = vec![
            qwen3_image_prepared(vec![
                PromptReplacement::sequence(
                    Modality::Image,
                    "<|image_pad|>",
                    vec![QWEN3_IMAGE_PAD_ID as TokenId; 2],
                ),
                PromptReplacement::sequence(
                    Modality::Image,
                    "<|image_pad|>",
                    vec![QWEN3_IMAGE_PAD_ID as TokenId; 3],
                ),
            ]),
            qwen3_video_prepared(vec![PromptReplacement::sequence(
                Modality::Video,
                "<|video_pad|>",
                vec![QWEN3_VIDEO_PAD_ID as TokenId; 4],
            )]),
        ];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();

        assert_eq!(
            prompt_token_ids,
            vec![
                1,
                QWEN3_IMAGE_PAD_ID,
                QWEN3_IMAGE_PAD_ID,
                2,
                QWEN3_VIDEO_PAD_ID,
                QWEN3_VIDEO_PAD_ID,
                QWEN3_VIDEO_PAD_ID,
                QWEN3_VIDEO_PAD_ID,
                3,
                QWEN3_IMAGE_PAD_ID,
                QWEN3_IMAGE_PAD_ID,
                QWEN3_IMAGE_PAD_ID,
                4,
            ]
        );

        let image_ranges = &ranges[&Modality::Image];
        assert_eq!(image_ranges[0].offset, 1);
        assert_eq!(image_ranges[0].length, 2);
        assert_bool_mask(&image_ranges[0], &[true, true]);
        assert_eq!(image_ranges[1].offset, 9);
        assert_eq!(image_ranges[1].length, 3);
        assert_bool_mask(&image_ranges[1], &[true, true, true]);

        let video_ranges = &ranges[&Modality::Video];
        assert_eq!(video_ranges[0].offset, 4);
        assert_eq!(video_ranges[0].length, 4);
        assert_bool_mask(&video_ranges[0], &[true, true, true, true]);
    }

    #[test]
    fn expand_prompt_tokens_includes_structural_prefix_in_video_range() {
        const VISION_START_ID: u32 = 151652;
        const VISION_END_ID: u32 = 151653;

        let mut prompt_token_ids = vec![1, VISION_START_ID, QWEN3_VIDEO_PAD_ID, VISION_END_ID, 2];
        let replacement = PromptReplacement {
            structural_prefix: 1,
            ..PromptReplacement::sequence(
                Modality::Video,
                "<|video_pad|>",
                vec![QWEN3_VIDEO_PAD_ID as TokenId; 3],
            )
        };
        let prepared = vec![qwen3_video_prepared(vec![replacement])];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();

        let range = &ranges[&Modality::Video][0];
        assert_eq!(range.offset, 1);
        assert_eq!(range.length, 4);
        assert_bool_mask(range, &[false, true, true, true]);
    }

    /// Every frame block has its own markers, so the pair the chat template
    /// writes around the video goes with the placeholder. A placeholder without
    /// the whole pair is replaced alone.
    #[test]
    fn expand_prompt_tokens_replaces_the_qwen3_vl_video_wrapper() {
        const START: u32 = 151652;
        const PAD: u32 = QWEN3_VIDEO_PAD_ID;
        const END: u32 = 151653;
        const TIMESTAMP: u32 = 7;

        let info = qwen3_vl_info();
        let frame = [TIMESTAMP, START, PAD, PAD, END];
        let replacement = PromptReplacement::sequence(
            Modality::Video,
            "<|video_pad|>",
            frame.map(|token| token as TokenId).to_vec(),
        );
        let prepared = [PreparedMedia::from_preprocessed(
            Modality::Video,
            info.video.as_ref().unwrap().placeholder.clone(),
            vec![replacement; 3],
            Vec::new(),
        )];
        let mut prompt_token_ids = vec![1, START, PAD, END, START, PAD, END, 2, START, PAD, 3];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();

        let expected = [&[1], &frame[..], &frame, &[2, START], &frame, &[3]].concat();
        assert_eq!(prompt_token_ids, expected);
        let ranges = &ranges[&Modality::Video];
        assert_eq!(
            ranges.iter().map(|range| (range.offset, range.length)).collect::<Vec<_>>(),
            [(1, 5), (6, 5), (13, 5)]
        );
        assert_bool_mask(&ranges[0], &[false, false, true, true, false]);
    }

    const QWEN3_AUDIO_PAD_ID: u32 = 151_676;
    fn qwen3_audio_prepared(replacements: Vec<PromptReplacement>) -> PreparedMedia {
        prepared_media(
            Modality::Audio,
            "<|audio_pad|>",
            QWEN3_AUDIO_PAD_ID,
            QWEN3_AUDIO_PAD_ID,
            replacements,
        )
    }

    fn qwen3_audio_replacement(tokens: usize) -> PromptReplacement {
        PromptReplacement::sequence(
            Modality::Audio,
            "<|audio_pad|>",
            vec![QWEN3_AUDIO_PAD_ID as TokenId; tokens],
        )
    }

    #[test]
    fn expand_prompt_tokens_interleaves_audio_and_image_prepared_media() {
        // Audio marker precedes the image marker: the image range offset must
        // account for the earlier audio expansion growth.
        let mut prompt_token_ids = vec![1, QWEN3_AUDIO_PAD_ID, 2, LLAMA4_IMAGE_ID, 3];
        let prepared = vec![
            llama4_prepared(vec![llama4_single_tile_replacement()]),
            qwen3_audio_prepared(vec![qwen3_audio_replacement(3)]),
        ];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();

        assert_eq!(
            prompt_token_ids,
            vec![
                1,
                QWEN3_AUDIO_PAD_ID,
                QWEN3_AUDIO_PAD_ID,
                QWEN3_AUDIO_PAD_ID,
                2,
                LLAMA4_IMAGE_START_ID,
                LLAMA4_IMAGE_ID,
                LLAMA4_PATCH_ID,
                LLAMA4_PATCH_ID,
                LLAMA4_IMAGE_END_ID,
                3,
            ]
        );

        let audio_ranges = &ranges[&Modality::Audio];
        assert_eq!(audio_ranges[0].offset, 1);
        assert_eq!(audio_ranges[0].length, 3);
        assert_bool_mask(&audio_ranges[0], &[true, true, true]);

        let image_ranges = &ranges[&Modality::Image];
        assert_eq!(image_ranges[0].offset, 5);
        assert_eq!(image_ranges[0].length, 5);
        assert_bool_mask(&image_ranges[0], &[false, false, true, true, false]);
    }

    #[test]
    fn expand_prompt_tokens_error_names_modality_with_leftover_replacements() {
        let mut prompt_token_ids = vec![1, QWEN3_IMAGE_PAD_ID, 2];
        let original_prompt_token_ids = prompt_token_ids.clone();
        let prepared = vec![
            qwen3_image_prepared(vec![PromptReplacement::sequence(
                Modality::Image,
                "<|image_pad|>",
                vec![QWEN3_IMAGE_PAD_ID as TokenId; 2],
            )]),
            qwen3_video_prepared(vec![PromptReplacement::sequence(
                Modality::Video,
                "<|video_pad|>",
                vec![QWEN3_VIDEO_PAD_ID as TokenId; 4],
            )]),
        ];

        let error = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap_err();

        assert_matches!(
            error,
            Error::MissingMultimodalPlaceholder { placeholder, remaining: 1, modality: Modality::Video }
                if placeholder == "<|video_pad|>"
        );
        assert_eq!(prompt_token_ids, original_prompt_token_ids);
    }

    /// Step3-VL/Step5-VL image prepared media: `<im_patch>` is both the prompt
    /// marker and the embed token; the other five special tokens are
    /// structural.
    fn step3_vl_prepared(replacements: Vec<PromptReplacement>) -> PreparedMedia {
        prepared_media(
            Modality::Image,
            "<im_patch>",
            STEP3_IM_PATCH_ID,
            STEP3_IM_PATCH_ID,
            replacements,
        )
    }

    /// The replacement layout `Step3VLVisionSpec` builds for one image with
    /// two patches (newline flag on the first) plus the global-view span.
    fn step3_vl_expanded_tokens() -> Vec<u32> {
        let mut tokens = vec![STEP3_PATCH_START_ID];
        tokens.extend(std::iter::repeat_n(STEP3_IM_PATCH_ID, 81));
        tokens.push(STEP3_PATCH_END_ID);
        tokens.push(STEP3_PATCH_NEWLINE_ID);
        tokens.push(STEP3_PATCH_START_ID);
        tokens.extend(std::iter::repeat_n(STEP3_IM_PATCH_ID, 81));
        tokens.push(STEP3_PATCH_END_ID);
        tokens.push(STEP3_IM_START_ID);
        tokens.extend(std::iter::repeat_n(STEP3_IM_PATCH_ID, 169));
        tokens.push(STEP3_IM_END_ID);
        tokens
    }

    #[test]
    fn expand_prompt_tokens_marks_only_step3_vl_im_patch_tokens_as_embed() {
        use vllm_text::tokenizer::Tokenizer as _;

        let tokenizer = step3_vl_tokenizer();
        let mut prompt_token_ids = tokenizer.encode("a <im_patch> b", false).unwrap();
        let replacement = step3_vl_expanded_tokens();
        let prepared = vec![step3_vl_prepared(vec![PromptReplacement::sequence(
            Modality::Image,
            "<im_patch>",
            replacement.iter().map(|&token| token as TokenId).collect(),
        )])];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();
        let ranges = &ranges[&Modality::Image];

        let mut expected = vec![u32::from(b'a'), u32::from(b' ')];
        expected.extend(&replacement);
        expected.extend([u32::from(b' '), u32::from(b'b')]);
        assert_eq!(prompt_token_ids, expected);

        // Two text bytes precede the marker; the span covers both patch spans
        // and the global-view span.
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].offset, 2);
        assert_eq!(ranges[0].length, replacement.len());

        let expected_mask =
            replacement.iter().map(|&token| token == STEP3_IM_PATCH_ID).collect::<Vec<_>>();
        assert_bool_mask(&ranges[0], &expected_mask);
    }

    /// HY4-VL prepared media with the real `[start, embed, end]` prompt marker.
    fn hy4_vl_prepared(
        modality: Modality,
        placeholder_token: &str,
        [start, embed, end]: [u32; 3],
        replacements: Vec<PromptReplacement>,
    ) -> PreparedMedia {
        PreparedMedia::from_preprocessed(
            modality,
            ResolvedPlaceholder {
                token: placeholder_token.to_string(),
                marker_token_ids: vec![start, embed, end],
                wrapped_marker_token_ids: None,
                embed_token_id: embed,
            },
            replacements,
            Vec::new(),
        )
    }

    fn hy4_vl_image_prepared(replacements: Vec<PromptReplacement>) -> PreparedMedia {
        hy4_vl_prepared(
            Modality::Image,
            HY4_IMAGE_TOKEN,
            [HY4_IMAGE_START_ID, HY4_IMAGE_TOKEN_ID, HY4_IMAGE_END_ID],
            replacements,
        )
    }

    fn hy4_vl_video_prepared(replacements: Vec<PromptReplacement>) -> PreparedMedia {
        hy4_vl_prepared(
            Modality::Video,
            HY4_VIDEO_TOKEN,
            [HY4_VIDEO_START_ID, HY4_VIDEO_TOKEN_ID, HY4_VIDEO_END_ID],
            replacements,
        )
    }

    #[test]
    fn expand_prompt_tokens_marks_only_hy4_vl_embed_tokens_as_embed() {
        let image_replacement = {
            let mut tokens = vec![HY4_IMAGE_START_ID as TokenId];
            tokens.extend(std::iter::repeat_n(HY4_IMAGE_TOKEN_ID as TokenId, 3));
            tokens.push(HY4_IMAGE_END_ID as TokenId);
            tokens
        };
        // A one-frame video replacement: the timestamp stamp text rides as
        // ordinary text (byte) tokens between the structural tokens.
        let video_replacement = {
            let mut tokens = vec![HY4_VIDEO_START_ID as TokenId];
            tokens.extend("<0.0 seconds>".bytes().map(TokenId::from));
            tokens.push(HY4_IMAGE_START_ID as TokenId);
            tokens.extend(std::iter::repeat_n(HY4_VIDEO_TOKEN_ID as TokenId, 2));
            tokens.push(HY4_IMAGE_END_ID as TokenId);
            tokens.push(HY4_VIDEO_END_ID as TokenId);
            tokens
        };
        let mut prompt_token_ids = vec![
            1,
            HY4_IMAGE_START_ID,
            HY4_IMAGE_TOKEN_ID,
            HY4_IMAGE_END_ID,
            2,
            HY4_VIDEO_START_ID,
            HY4_VIDEO_TOKEN_ID,
            HY4_VIDEO_END_ID,
            3,
        ];
        let prepared = vec![
            hy4_vl_image_prepared(vec![PromptReplacement::sequence(
                Modality::Image,
                HY4_IMAGE_TOKEN,
                image_replacement.clone(),
            )]),
            hy4_vl_video_prepared(vec![PromptReplacement::sequence(
                Modality::Video,
                HY4_VIDEO_TOKEN,
                video_replacement.clone(),
            )]),
        ];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();

        let mut expected = vec![1];
        expected.extend(image_replacement.iter().map(|&token| token as u32));
        expected.push(2);
        expected.extend(video_replacement.iter().map(|&token| token as u32));
        expected.push(3);
        assert_eq!(prompt_token_ids, expected);

        let image_ranges = &ranges[&Modality::Image];
        assert_eq!(image_ranges.len(), 1);
        assert_eq!((image_ranges[0].offset, image_ranges[0].length), (1, 5));
        assert_bool_mask(&image_ranges[0], &[false, true, true, true, false]);

        // Only the video_token positions are embeds; the stamp text and every
        // structural token (video_start/end, image_start/end) are not.
        let video_ranges = &ranges[&Modality::Video];
        assert_eq!(video_ranges.len(), 1);
        assert_eq!(
            (video_ranges[0].offset, video_ranges[0].length),
            (7, video_replacement.len())
        );
        let expected_mask = video_replacement
            .iter()
            .map(|&token| token as u32 == HY4_VIDEO_TOKEN_ID)
            .collect::<Vec<_>>();
        assert_bool_mask(&video_ranges[0], &expected_mask);
    }

    /// Each token in HY4-VL's framed marker is atomic, so adjacent text cannot
    /// BPE-merge with a boundary (the OCRBench HME100k failure mode:
    /// `<image>Please` -> `< image >P ...`), and expansion finds the complete
    /// `[start, embed, end]` marker.
    #[test]
    fn expand_prompt_tokens_special_marker_survives_bpe_hostile_suffix() {
        const GT_P: u32 = 300;

        let tokenizer = TestTokenizer::new()
            .with_regular_token(">P", GT_P)
            .with_regular_token("<｜hy_image▁start:opensource｜>", HY4_IMAGE_START_ID)
            .with_regular_token("<｜hy_image▁pad:opensource｜>", HY4_IMAGE_TOKEN_ID)
            .with_regular_token("<｜hy_image▁end:opensource｜>", HY4_IMAGE_END_ID);
        let mut prompt_token_ids =
            tokenizer.encode(&format!("{HY4_IMAGE_TOKEN}Please"), false).unwrap();
        assert_eq!(
            prompt_token_ids[..3],
            [HY4_IMAGE_START_ID, HY4_IMAGE_TOKEN_ID, HY4_IMAGE_END_ID]
        );

        let replacement = {
            let mut tokens = vec![HY4_IMAGE_START_ID as TokenId];
            tokens.extend(std::iter::repeat_n(HY4_IMAGE_TOKEN_ID as TokenId, 3));
            tokens.push(HY4_IMAGE_END_ID as TokenId);
            tokens
        };
        let prepared = vec![hy4_vl_image_prepared(vec![PromptReplacement::sequence(
            Modality::Image,
            HY4_IMAGE_TOKEN,
            replacement.clone(),
        )])];

        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &prepared).unwrap();

        let mut expected = replacement.iter().map(|&token| token as u32).collect::<Vec<_>>();
        expected.extend("Please".bytes().map(u32::from));
        assert_eq!(prompt_token_ids, expected);

        let image_ranges = &ranges[&Modality::Image];
        assert_eq!(
            (image_ranges[0].offset, image_ranges[0].length),
            (0, replacement.len())
        );
        assert_bool_mask(&image_ranges[0], &[false, true, true, true, false]);
    }
}
