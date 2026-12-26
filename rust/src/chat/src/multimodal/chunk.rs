// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Native patch-budget multimodal chunking in the Rust multimodal processor.

use llm_multimodal::{ModelSpecificValue, PreprocessedEncoderInputs, PromptReplacement};

use super::PreparedMedia;
use crate::error::{Result, multimodal};

/// How a model's preprocessed multimodal item splits along its independent unit axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChunkSpec {
    /// Name of the `[1, 3]` i64 grid tensor `(units, h, w)` (e.g. `"video_grid_thw"`).
    pub grid_key: &'static str,
    /// Extra `model_specific` tensors whose first axis scales proportionally with `units`.
    pub sliced_keys: &'static [&'static str],
}

/// Split one preprocessed multimodal item into K `(replacement, preprocessed, mm_hash)`
/// chunks under `max_patches`, returning the single unsplit item when it fits.
///
/// Chunk 0 keeps `mm_hash` so SHM cache lookup and FIFO eviction stay keyed on
/// the parent media hash; subsequent chunks use `{mm_hash}@chunk={index}`.
pub(super) fn chunk_preprocessed_item(
    spec: ChunkSpec,
    max_patches: usize,
    embed_token_id: u32,
    replacement: PromptReplacement,
    preprocessed: PreprocessedEncoderInputs,
    mm_hash: String,
) -> Result<Vec<(PromptReplacement, PreprocessedEncoderInputs, String)>> {
    let Some([num_units, height, width]) = read_grid_thw(&preprocessed, spec.grid_key) else {
        return Ok(vec![(replacement, preprocessed, mm_hash)]);
    };
    let patches_per_unit = height * width;
    if num_units <= 1 || patches_per_unit == 0 || max_patches == 0 {
        return Ok(vec![(replacement, preprocessed, mm_hash)]);
    }
    let units_per_chunk = (max_patches / patches_per_unit).max(1);
    if num_units <= units_per_chunk {
        return Ok(vec![(replacement, preprocessed, mm_hash)]);
    }

    let embed_positions: Vec<usize> = replacement
        .tokens
        .iter()
        .enumerate()
        .filter_map(|(index, &token)| (token as u32 == embed_token_id).then_some(index))
        .collect();
    if embed_positions.is_empty() || !embed_positions.len().is_multiple_of(num_units) {
        return Ok(vec![(replacement, preprocessed, mm_hash)]);
    }
    let embeds_per_unit = embed_positions.len() / num_units;

    let spans: Vec<(usize, usize)> = (0..num_units)
        .step_by(units_per_chunk)
        .map(|start| (start, (start + units_per_chunk).min(num_units)))
        .collect();
    let patch_lengths: Vec<usize> =
        spans.iter().map(|&(start, end)| (end - start) * patches_per_unit).collect();
    let split_inputs = preprocessed
        .encoder_input
        .split_axis0(&patch_lengths)
        .map_err(|error| multimodal!("failed to split encoder input: {error}"))?;

    let mut chunks = Vec::with_capacity(spans.len());
    let mut token_start = 0;
    for (chunk_index, (&(start, end), encoder_input)) in spans.iter().zip(split_inputs).enumerate()
    {
        let chunk_units = end - start;
        let token_end = if chunk_index + 1 == spans.len() {
            replacement.tokens.len()
        } else {
            embed_positions[end * embeds_per_unit - 1] + 1
        };
        let chunk_replacement = PromptReplacement {
            modality: replacement.modality,
            placeholder_token: replacement.placeholder_token.clone(),
            tokens: replacement.tokens[token_start..token_end].to_vec(),
            feature_ranges: None,
            structural_prefix: if chunk_index == 0 {
                replacement.structural_prefix
            } else {
                0
            },
        };
        token_start = token_end;

        let mut model_specific = preprocessed.model_specific.clone();
        model_specific.insert(
            spec.grid_key.to_owned(),
            ModelSpecificValue::int_2d(vec![chunk_units as i64, height as i64, width as i64], 1, 3),
        );
        for &key in spec.sliced_keys {
            if let Some(value) = preprocessed.model_specific.get(key) {
                let first_dim = match value {
                    ModelSpecificValue::Tensor { shape, .. }
                    | ModelSpecificValue::IntTensor { shape, .. }
                    | ModelSpecificValue::UintTensor { shape, .. } => shape.first().copied(),
                    _ => None,
                };
                if let Some(dim) = first_dim {
                    let stride = dim / num_units;
                    let sliced = value
                        .slice_first_dim(start * stride, chunk_units * stride)
                        .map_err(|error| multimodal!("failed to slice `{key}`: {error}"))?;
                    model_specific.insert(key.to_owned(), sliced);
                }
            }
        }
        let chunk_preprocessed = PreprocessedEncoderInputs {
            encoder_input,
            feature_token_counts: vec![chunk_units * embeds_per_unit],
            item_sizes: preprocessed.item_sizes.clone(),
            model_specific,
        };
        let chunk_hash = if chunk_index == 0 {
            mm_hash.clone()
        } else {
            format!("{mm_hash}@chunk={chunk_index}")
        };
        chunks.push((chunk_replacement, chunk_preprocessed, chunk_hash));
    }
    Ok(chunks)
}

/// Duplicate prompt markers for any media item that expanded into multiple chunks
/// so `expand_prompt_token_ids` emits one `PlaceholderRange` per chunk directly.
pub(super) fn expand_chunked_markers(prompt_token_ids: &mut Vec<u32>, prepared: &[PreparedMedia]) {
    for media in prepared {
        if media.chunks_per_source.iter().all(|&count| count <= 1) {
            continue;
        }
        let marker = media.placeholder.marker_token_ids.as_slice();
        let mut counts = media.chunks_per_source.iter().copied();
        let mut out = Vec::with_capacity(prompt_token_ids.len());
        let mut index = 0;
        while index < prompt_token_ids.len() {
            if prompt_token_ids[index..].starts_with(marker)
                && let Some(repeat) = counts.next()
            {
                for _ in 0..repeat {
                    out.extend_from_slice(marker);
                }
                index += marker.len();
            } else {
                out.push(prompt_token_ids[index]);
                index += 1;
            }
        }
        *prompt_token_ids = out;
    }
}

fn read_grid_thw(preprocessed: &PreprocessedEncoderInputs, grid_key: &str) -> Option<[usize; 3]> {
    let ModelSpecificValue::IntTensor { data, shape } =
        preprocessed.model_specific.get(grid_key)?
    else {
        return None;
    };
    if shape.as_slice() != [1, 3] || data.len() != 3 {
        return None;
    }
    Some([
        usize::try_from(data[0]).ok()?,
        usize::try_from(data[1]).ok()?,
        usize::try_from(data[2]).ok()?,
    ])
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use llm_multimodal::{Modality, TokenId};
    use ndarray::Array2;
    use vllm_engine_core_client::protocol::dtype::ModelDtype;
    use vllm_engine_core_client::protocol::multimodal::MmKwargValue;
    use vllm_engine_core_client::protocol::tensor::WireArrayData;

    use super::super::cache::{is_address_item, test_shm_cache};
    use super::super::expand::expand_prompt_token_ids;
    use super::super::tests::{GLM53_IMAGE_ID, glm53_flash_info, glm53_flash_video_config};
    use super::super::video::build_video_item;
    use super::super::{MmCachePins, PreparedItem};
    use super::*;

    fn synthetic_clip(
        num_units: usize,
        height: usize,
        width: usize,
        hidden: usize,
    ) -> (PromptReplacement, PreprocessedEncoderInputs) {
        let num_patches = num_units * height * width;
        let pixels: Vec<f32> = (0..(num_patches * hidden)).map(|i| i as f32).collect();
        let encoder_input = Array2::from_shape_vec((num_patches, hidden), pixels).unwrap().into();
        let preprocessed = PreprocessedEncoderInputs {
            encoder_input,
            feature_token_counts: vec![num_units * 4],
            item_sizes: vec![(height as u32 * 14, width as u32 * 14)],
            model_specific: HashMap::from([(
                "video_grid_thw".to_string(),
                ModelSpecificValue::int_2d(
                    vec![num_units as i64, height as i64, width as i64],
                    1,
                    3,
                ),
            )]),
        };
        let mut tokens = Vec::new();
        for unit in 0..num_units {
            tokens.push((100 + unit) as TokenId);
            tokens.push(900 as TokenId);
            tokens.extend(std::iter::repeat_n(GLM53_IMAGE_ID as TokenId, 4));
            tokens.push(901 as TokenId);
        }
        (
            PromptReplacement::sequence(Modality::Video, "<|video|>", tokens),
            preprocessed,
        )
    }

    #[tokio::test]
    async fn chunked_video_processor_emits_items_ranges_and_hits_shm_cache() {
        let info = glm53_flash_info(glm53_flash_video_config())
            .with_mm_encoder_max_patches_per_chunk(Some(32));
        let support = info.video.as_ref().unwrap();
        let placeholder = support.placeholder.clone();
        let marker_id = placeholder.marker_token_ids[0];
        let (replacement, preprocessed) = synthetic_clip(5, 4, 4, 2);
        let orig_item = build_video_item(
            support,
            preprocessed.clone(),
            "content:video0".to_string(),
            ModelDtype::Float32,
        )
        .unwrap();
        let orig_bytes = match orig_item.data["pixel_values_videos"].data.as_ref().unwrap() {
            MmKwargValue::Tensor(wire) => wire.data.as_raw_view().unwrap().to_vec(),
            _ => panic!("expected tensor"),
        };

        let make_chunks = || -> Result<Vec<(PromptReplacement, PreparedItem)>> {
            chunk_preprocessed_item(
                support.spec.chunk_spec.unwrap(),
                32,
                placeholder.embed_token_id,
                replacement.clone(),
                preprocessed.clone(),
                "content:video0".to_string(),
            )?
            .into_iter()
            .map(|(repl, pre, hash)| {
                Ok((
                    repl,
                    build_video_item(support, pre, hash, ModelDtype::Float32)?,
                ))
            })
            .collect()
        };

        let inline = info
            .prepare_media_chunks(
                Modality::Video,
                &placeholder,
                vec![((), "content:video0".to_string())],
                None,
                async |_| Ok(vec![make_chunks()?]),
            )
            .await
            .unwrap();
        assert_eq!(inline.items.len(), 3);
        assert_eq!(inline.replacements.len(), 3);
        let rebuilt_bytes: Vec<u8> = inline
            .items
            .iter()
            .flat_map(
                |chunk| match chunk.data["pixel_values_videos"].data.as_ref().unwrap() {
                    MmKwargValue::Tensor(wire) => wire.data.as_raw_view().unwrap().to_vec(),
                    _ => panic!("expected tensor"),
                },
            )
            .collect();
        assert_eq!(rebuilt_bytes, orig_bytes);

        let mut prompt = vec![1, marker_id, 2];
        expand_chunked_markers(&mut prompt, std::slice::from_ref(&inline));
        let ranges = expand_prompt_token_ids(&mut prompt, std::slice::from_ref(&inline))
            .unwrap()
            .remove(&Modality::Video)
            .unwrap();
        assert_eq!(ranges.len(), 3);
        let expected_embeds: Vec<usize> = prompt
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == GLM53_IMAGE_ID).then_some(i))
            .collect();
        let chunk_embeds: Vec<usize> = ranges
            .iter()
            .flat_map(|r| {
                let WireArrayData::RawView(b) = &r.is_embed.as_ref().unwrap().data else {
                    panic!("expected inline mask");
                };
                b.iter().enumerate().filter_map(move |(i, &f)| (f != 0).then_some(r.offset + i))
            })
            .collect();
        assert_eq!(chunk_embeds, expected_embeds);

        let cache = test_shm_cache();
        let calls = Arc::new(AtomicUsize::new(0));
        let run = async |pins: &MmCachePins| {
            let calls = Arc::clone(&calls);
            let chunks = make_chunks();
            info.prepare_media_chunks(
                Modality::Video,
                &placeholder,
                vec![((), "content:video0".to_string())],
                Some(pins),
                async move |_| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    Ok(vec![chunks?])
                },
            )
            .await
            .unwrap()
        };

        let pins1 = cache.pins();
        let hit1 = run(&pins1).await;
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(hit1.items.iter().all(|c| is_address_item(&c.data)));
        assert!(cache.is_cached("content:video0"));
        drop(pins1);

        let pins2 = cache.pins();
        let hit2 = run(&pins2).await;
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(hit2.items.len(), 3);
        assert_eq!(hit2.replacements.len(), 3);
        drop(pins2);

        cache.clear();
        let pins3 = cache.pins();
        assert!(!cache.is_cached("content:video0"));
        assert_eq!(run(&pins3).await.items.len(), 3);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}
