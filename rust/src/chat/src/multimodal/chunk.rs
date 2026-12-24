// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Native patch-budget video chunking and SHM cache manifest helpers.

use std::mem::size_of;
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use llm_multimodal::PromptReplacement;
use vllm_engine_core_client::protocol::dtype::TensorDtype;
use vllm_engine_core_client::protocol::multimodal::{
    MmField, MmFieldElem, MmFlatField, MmKwargValue, MmKwargsItem, MmSlice, PlaceholderRange,
    SliceSpec,
};
use vllm_engine_core_client::protocol::tensor::{WireArrayData, WireTensor};

use super::{MmCacheItem, MmCachePins, PreparedItem, tensor};
use crate::error::{Error, Result, bail_multimodal, multimodal};

const MAX_CHUNK_MANIFESTS: usize = 4096;

/// How a model's video `MmKwargsItem` splits along its temporal unit axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VideoChunkSpec {
    /// Name of the `[3]` integer grid tensor `(t, h, w)` (e.g. `"video_grid_thw"`).
    pub grid_key: &'static str,
    /// Fields whose first axis scales proportionally with `t` and must be sliced per chunk.
    pub sliced_keys: &'static [&'static str],
}

pub(super) type SplitVideo = (Vec<PreparedItem>, Vec<usize>);

/// Partition `num_units` uniform temporal units into `[start, end)` spans under `max_patches`.
pub(super) fn plan_unit_chunks(
    num_units: usize,
    patches_per_unit: usize,
    max_patches: usize,
) -> Vec<(usize, usize)> {
    if num_units <= 1 || patches_per_unit == 0 || max_patches == 0 {
        return Vec::new();
    }
    let units_per_chunk = (max_patches / patches_per_unit).max(1);
    if num_units <= units_per_chunk {
        return Vec::new();
    }
    (0..num_units)
        .step_by(units_per_chunk)
        .map(|start| (start, (start + units_per_chunk).min(num_units)))
        .collect()
}

/// Split one preprocessed video item into temporal chunks when it exceeds `max_patches`.
pub(super) fn split_video_item(
    spec: VideoChunkSpec,
    item: PreparedItem,
    replacement: &PromptReplacement,
    embed_token_id: u32,
    max_patches: usize,
) -> Result<SplitVideo> {
    let Some((num_units, height, width, grid_dtype)) = read_grid_thw(&item.data, spec.grid_key)?
    else {
        return Ok((vec![item], Vec::new()));
    };
    let spans = plan_unit_chunks(num_units, height * width, max_patches);
    if spans.is_empty() {
        return Ok((vec![item], Vec::new()));
    }
    let total_embeds = replacement
        .tokens
        .iter()
        .filter(|&&token| token as u32 == embed_token_id)
        .count();
    if total_embeds == 0 || total_embeds % num_units != 0 {
        return Ok((vec![item], Vec::new()));
    }
    let embeds_per_unit = total_embeds / num_units;

    let mut chunks = Vec::with_capacity(spans.len());
    let mut embeds = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        let chunk_units = end - start;
        let mut chunk_data = MmKwargsItem::new();
        for (key, elem) in &item.data {
            if key == spec.grid_key {
                let grid_wire = make_grid_thw(grid_dtype, chunk_units, height, width)?;
                chunk_data.insert(
                    key.clone(),
                    MmFieldElem {
                        data: Some(MmKwargValue::Tensor(grid_wire)),
                        field: elem.field.clone(),
                    },
                );
            } else if spec.sliced_keys.contains(&key.as_str()) {
                chunk_data.insert(key.clone(), slice_field_elem(elem, start, end, num_units)?);
            } else {
                chunk_data.insert(key.clone(), elem.clone());
            }
        }
        chunks.push(PreparedItem {
            data: chunk_data,
            mm_hash: format!("{}@chunk={start}-{end}", item.mm_hash),
        });
        embeds.push(chunk_units * embeds_per_unit);
    }
    Ok((chunks, embeds))
}

/// Partition expanded placeholder ranges across per-item chunk embedding counts.
pub(super) fn split_placeholder_ranges(
    ranges: Vec<PlaceholderRange>,
    chunk_embeds: &[Vec<usize>],
) -> Result<Vec<PlaceholderRange>> {
    if ranges.len() != chunk_embeds.len() {
        bail_multimodal!(
            "placeholder range count {} does not match chunk embed count {}",
            ranges.len(),
            chunk_embeds.len()
        );
    }
    let mut expanded = Vec::with_capacity(ranges.len());
    for (range, counts) in ranges.into_iter().zip(chunk_embeds) {
        if counts.is_empty() {
            expanded.push(range);
        } else {
            expanded.extend(split_placeholder_range(range, counts)?);
        }
    }
    Ok(expanded)
}

/// Partition one expanded placeholder span across chunk embedding counts.
fn split_placeholder_range(
    range: PlaceholderRange,
    chunk_embeds: &[usize],
) -> Result<Vec<PlaceholderRange>> {
    let Some(mask_tensor) = range.is_embed else {
        let mut ranges = Vec::with_capacity(chunk_embeds.len());
        let mut offset = range.offset;
        for &num_embeds in chunk_embeds {
            ranges.push(PlaceholderRange {
                offset,
                length: num_embeds,
                is_embed: None,
            });
            offset += num_embeds;
        }
        return Ok(ranges);
    };
    let WireArrayData::RawView(mask_bytes) = &mask_tensor.data else {
        bail_multimodal!("cannot split placeholder with non-inline is_embed mask");
    };
    let embed_positions = mask_bytes
        .iter()
        .enumerate()
        .filter_map(|(index, &flag)| (flag != 0).then_some(index))
        .collect::<Vec<_>>();
    let expected_total: usize = chunk_embeds.iter().sum();
    if embed_positions.len() != expected_total {
        bail_multimodal!(
            "chunk embedding count sum {expected_total} does not match placeholder embeddings {}",
            embed_positions.len()
        );
    }

    let mut ranges = Vec::with_capacity(chunk_embeds.len());
    let mut local_start = 0;
    let mut embed_cursor = 0;
    for (index, &num_embeds) in chunk_embeds.iter().enumerate() {
        embed_cursor += num_embeds;
        let local_end = if index + 1 == chunk_embeds.len() {
            mask_bytes.len()
        } else {
            embed_positions[embed_cursor - 1] + 1
        };
        let len = local_end - local_start;
        let mask = WireTensor::from_bool(
            vec![len],
            mask_bytes[local_start..local_end].iter().map(|&b| b != 0).collect(),
        )
        .map_err(Error::Multimodal)?;
        ranges.push(PlaceholderRange {
            offset: range.offset + local_start,
            length: len,
            is_embed: Some(mask),
        });
        local_start = local_end;
    }
    Ok(ranges)
}

#[derive(Clone)]
struct ChunkManifest {
    replacement: Arc<PromptReplacement>,
    chunks: Vec<(String, usize)>,
}

/// Maps `(shm_name, parent_hash)` to the chunk hashes stored in SHM so warm
/// hits skip media fetch, decode, and preprocessing.
#[derive(Default)]
pub(super) struct VideoChunkManifests {
    entries: Mutex<IndexMap<(String, String), ChunkManifest>>,
}

impl VideoChunkManifests {
    pub(super) fn is_cached(&self, cache: &MmCachePins, parent_hash: &str) -> bool {
        let key = (cache.shm_name().to_owned(), parent_hash.to_owned());
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(manifest) = guard.get(&key) else {
            return false;
        };
        if manifest.chunks.iter().all(|(chunk_hash, _)| cache.is_cached(chunk_hash)) {
            true
        } else {
            guard.shift_remove(&key);
            false
        }
    }

    pub(super) fn get_cached(
        &self,
        cache: &MmCachePins,
        parent_hash: &str,
    ) -> Option<(Arc<PromptReplacement>, SplitVideo)> {
        let key = (cache.shm_name().to_owned(), parent_hash.to_owned());
        let manifest = {
            let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let manifest = guard.get(&key)?.clone();
            if !manifest.chunks.iter().all(|(chunk_hash, _)| cache.is_cached(chunk_hash)) {
                guard.shift_remove(&key);
                return None;
            }
            manifest
        };

        let mut chunks = Vec::with_capacity(manifest.chunks.len());
        let mut embeds = Vec::with_capacity(manifest.chunks.len());
        for (chunk_hash, num_embeds) in &manifest.chunks {
            let Some(MmCacheItem { data, .. }) = cache.get_cached(chunk_hash) else {
                self.entries.lock().unwrap_or_else(|e| e.into_inner()).shift_remove(&key);
                return None;
            };
            chunks.push(PreparedItem {
                data,
                mm_hash: chunk_hash.clone(),
            });
            embeds.push(*num_embeds);
        }
        Some((manifest.replacement, (chunks, embeds)))
    }

    pub(super) fn insert(
        &self,
        cache: &MmCachePins,
        parent_hash: String,
        replacement: Arc<PromptReplacement>,
        chunks: &[PreparedItem],
        embed_counts: &[usize],
    ) {
        if chunks.len() <= 1 || !chunks.iter().all(|chunk| cache.is_cached(&chunk.mm_hash)) {
            return;
        }
        let specs = chunks
            .iter()
            .zip(embed_counts)
            .map(|(chunk, &num_embeds)| (chunk.mm_hash.clone(), num_embeds))
            .collect();
        let key = (cache.shm_name().to_owned(), parent_hash);
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(
            key,
            ChunkManifest {
                replacement,
                chunks: specs,
            },
        );
        while guard.len() > MAX_CHUNK_MANIFESTS {
            guard.shift_remove_index(0);
        }
    }
}

fn read_grid_thw(
    data: &MmKwargsItem,
    grid_key: &str,
) -> Result<Option<(usize, usize, usize, TensorDtype)>> {
    let Some(MmKwargValue::Tensor(wire)) = data.get(grid_key).and_then(|elem| elem.data.as_ref())
    else {
        return Ok(None);
    };
    wire.validate_inline().map_err(Error::Multimodal)?;
    let bytes = wire.data.as_raw_view().expect("validated inline tensor");
    let values = match wire.dtype {
        TensorDtype::I64 => bytes
            .chunks_exact(size_of::<i64>())
            .map(|chunk| {
                usize::try_from(i64::from_ne_bytes(chunk.try_into().expect("exact i64")))
                    .map_err(|_| multimodal!("negative value in `{grid_key}`"))
            })
            .collect::<Result<Vec<_>>>()?,
        TensorDtype::U32 => bytes
            .chunks_exact(size_of::<u32>())
            .map(|chunk| u32::from_ne_bytes(chunk.try_into().expect("exact u32")) as usize)
            .collect(),
        _ => return Ok(None),
    };
    if values.len() != 3 {
        return Ok(None);
    }
    Ok(Some((values[0], values[1], values[2], wire.dtype)))
}

fn make_grid_thw(dtype: TensorDtype, t: usize, h: usize, w: usize) -> Result<WireTensor> {
    match dtype {
        TensorDtype::I64 => WireTensor::from_i64(vec![3], vec![t as i64, h as i64, w as i64]),
        TensorDtype::U32 => WireTensor::from_u32(vec![3], vec![t as u32, h as u32, w as u32]),
        _ => unreachable!("validated integer grid dtype"),
    }
    .map_err(Error::Multimodal)
}

fn slice_field_elem(
    elem: &MmFieldElem,
    start: usize,
    end: usize,
    num_units: usize,
) -> Result<MmFieldElem> {
    let Some(value) = &elem.data else {
        return Ok(elem.clone());
    };
    match value {
        MmKwargValue::Tensor(wire) => {
            let first_dim =
                *wire.shape.first().ok_or_else(|| multimodal!("cannot slice scalar tensor"))?;
            let stride = first_dim / num_units;
            let sliced = tensor::slice_first_axis_range(wire, start * stride, end * stride, false)?;
            let field = match &elem.field {
                MmField::Flat(flat) => MmField::Flat(MmFlatField {
                    slices: vec![MmSlice::Slice(SliceSpec {
                        start: Some(0),
                        stop: Some(((end - start) * stride) as isize),
                        step: None,
                    })],
                    dim: flat.dim,
                    keep_on_cpu: flat.keep_on_cpu,
                }),
                other => other.clone(),
            };
            Ok(MmFieldElem {
                data: Some(MmKwargValue::Tensor(sliced)),
                field,
            })
        }
        MmKwargValue::List(values) => {
            let stride = values.len() / num_units;
            let sliced = values[start * stride..end * stride].to_vec();
            let field = match &elem.field {
                MmField::Flat(flat) => MmField::Flat(MmFlatField {
                    slices: vec![MmSlice::Slice(SliceSpec {
                        start: Some(0),
                        stop: Some(sliced.len() as isize),
                        step: None,
                    })],
                    dim: flat.dim,
                    keep_on_cpu: flat.keep_on_cpu,
                }),
                other => other.clone(),
            };
            Ok(MmFieldElem {
                data: Some(MmKwargValue::List(sliced)),
                field,
            })
        }
        _ => Ok(elem.clone()),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use llm_multimodal::{Modality, ModelMetadata, PreProcessorConfig, TokenId};
    use vllm_engine_core_client::protocol::multimodal::MmBatchedField;

    use super::super::cache::{is_address_item, test_shm_cache};
    use super::super::expand::expand_prompt_token_ids;
    use super::super::models::test_helpers::{TestTokenizer, builtin};
    use super::super::tests::{
        GLM53_IMAGE_ID, QWEN3_IMAGE_PAD_ID, QWEN3_VIDEO_PAD_ID, from_context, glm53_flash_info,
        glm53_flash_video_config, qwen3_vl_tokenizer,
    };
    use super::super::{MultimodalModelContext, MultimodalModelInfo, TokenizerResolver};
    use super::*;

    fn qwen4_info(model_type: &str) -> MultimodalModelInfo {
        let context = MultimodalModelContext {
            model_id: "Qwen/Qwen4-Exp".to_string(),
            model_type: Some(model_type.to_string()),
            config: serde_json::json!({
                "model_type": model_type,
                "image_token_id": QWEN3_IMAGE_PAD_ID,
                "video_token_id": QWEN3_VIDEO_PAD_ID,
                "vision_start_token_id": 151652,
                "vision_end_token_id": 151653,
            }),
            tokenizer: TokenizerResolver(Arc::new(qwen3_vl_tokenizer())),
        };
        from_context(
            context,
            PreProcessorConfig::default(),
            PreProcessorConfig::default(),
            PreProcessorConfig::default(),
            HashMap::new(),
        )
        .unwrap()
        .expect("Qwen4 multimodal support")
    }

    fn synthetic_video_item(
        num_units: usize,
        height: usize,
        width: usize,
        hidden: usize,
    ) -> PreparedItem {
        let num_patches = num_units * height * width;
        let pixels = (0..(num_patches * hidden)).map(|i| i as f32).collect::<Vec<_>>();
        let mut data = MmKwargsItem::new();
        data.insert(
            "pixel_values_videos".to_string(),
            MmFieldElem {
                data: Some(MmKwargValue::Tensor(
                    WireTensor::from_f32(vec![num_patches, hidden], pixels).unwrap(),
                )),
                field: MmField::Flat(MmFlatField {
                    slices: vec![MmSlice::Slice(SliceSpec {
                        start: Some(0),
                        stop: Some(num_patches as isize),
                        step: None,
                    })],
                    dim: 0,
                    keep_on_cpu: false,
                }),
            },
        );
        data.insert(
            "video_grid_thw".to_string(),
            MmFieldElem {
                data: Some(MmKwargValue::Tensor(
                    WireTensor::from_i64(
                        vec![3],
                        vec![num_units as i64, height as i64, width as i64],
                    )
                    .unwrap(),
                )),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
            },
        );
        PreparedItem {
            data,
            mm_hash: "content:video0".to_string(),
        }
    }

    fn interleaved_video_replacement(
        placeholder: &str,
        embed_token_id: u32,
        num_units: usize,
        embeds_per_unit: usize,
    ) -> PromptReplacement {
        let mut tokens = Vec::new();
        for unit in 0..num_units {
            tokens.push((100 + unit) as TokenId);
            tokens.push(900 as TokenId);
            tokens.extend(std::iter::repeat_n(
                embed_token_id as TokenId,
                embeds_per_unit,
            ));
            tokens.push(901 as TokenId);
        }
        PromptReplacement::sequence(Modality::Video, placeholder, tokens)
    }

    #[test]
    fn video_chunk_spec_is_scoped_to_glm5_and_qwen4() {
        let registry = builtin();
        let tokenizer = TestTokenizer::new(&[]);
        for model_type in ["glm53_flash", "glm5_next", "qwen4_exp", "qwen4_moe"] {
            let config = serde_json::json!({ "model_type": model_type });
            let metadata = ModelMetadata {
                model_id: model_type,
                tokenizer: &tokenizer,
                config: &config,
            };
            assert!(
                registry.video_chunk_spec(&metadata).is_some(),
                "{model_type} should register VideoChunkSpec"
            );
        }
        for model_type in ["qwen3_vl", "qwen3_5", "qwen2_5_vl"] {
            let config = serde_json::json!({ "model_type": model_type });
            let metadata = ModelMetadata {
                model_id: model_type,
                tokenizer: &tokenizer,
                config: &config,
            };
            assert!(
                registry.video_chunk_spec(&metadata).is_none(),
                "{model_type} should not register VideoChunkSpec"
            );
        }
    }

    #[test]
    fn plan_unit_chunks_respects_budget_and_single_unit_floor() {
        assert!(plan_unit_chunks(1, 16, 8).is_empty());
        assert!(plan_unit_chunks(4, 16, 64).is_empty());
        assert_eq!(plan_unit_chunks(5, 16, 32), vec![(0, 2), (2, 4), (4, 5)]);
        assert_eq!(plan_unit_chunks(3, 64, 16), vec![(0, 1), (1, 2), (2, 3)]);
    }

    #[test]
    fn split_video_item_preserves_tensors_and_grid() {
        let item = synthetic_video_item(5, 4, 4, 2);
        let replacement = interleaved_video_replacement("<|video_pad|>", QWEN3_VIDEO_PAD_ID, 5, 4);

        let spec = VideoChunkSpec {
            grid_key: "video_grid_thw",
            sliced_keys: &["pixel_values_videos"],
        };
        let (chunks, embeds) =
            split_video_item(spec, item.clone(), &replacement, QWEN3_VIDEO_PAD_ID, 32).unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(
            chunks.iter().map(|c| c.mm_hash.as_str()).collect::<Vec<_>>(),
            [
                "content:video0@chunk=0-2",
                "content:video0@chunk=2-4",
                "content:video0@chunk=4-5",
            ]
        );
        assert_eq!(embeds, vec![8, 8, 4]);

        let orig_bytes = match item.data["pixel_values_videos"].data.as_ref().unwrap() {
            MmKwargValue::Tensor(wire) => wire.data.as_raw_view().unwrap().to_vec(),
            _ => panic!("expected tensor"),
        };
        let rebuilt_bytes = chunks
            .iter()
            .flat_map(
                |chunk| match chunk.data["pixel_values_videos"].data.as_ref().unwrap() {
                    MmKwargValue::Tensor(wire) => wire.data.as_raw_view().unwrap().to_vec(),
                    _ => panic!("expected tensor"),
                },
            )
            .collect::<Vec<_>>();
        assert_eq!(rebuilt_bytes, orig_bytes);
    }

    #[test]
    fn split_placeholder_range_preserves_interleaved_embed_positions() {
        let replacement = interleaved_video_replacement("<|video|>", GLM53_IMAGE_ID, 5, 4);
        let mask = replacement
            .tokens
            .iter()
            .map(|&token| token as u32 == GLM53_IMAGE_ID)
            .collect::<Vec<_>>();
        let parent_range = PlaceholderRange {
            offset: 10,
            length: mask.len(),
            is_embed: Some(WireTensor::from_bool(vec![mask.len()], mask.clone()).unwrap()),
        };
        let ranges = split_placeholder_range(parent_range, &[8, 8, 4]).unwrap();
        assert_eq!(ranges.len(), 3);
        assert_eq!(ranges[0].offset, 10);
        for window in ranges.windows(2) {
            assert_eq!(window[0].offset + window[0].length, window[1].offset);
        }
        let last = ranges.last().unwrap();
        assert_eq!(last.offset + last.length, 10 + mask.len());

        let orig_positions = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(10 + i))
            .collect::<Vec<_>>();
        let chunk_positions = ranges
            .iter()
            .flat_map(|range| {
                let WireArrayData::RawView(bytes) = &range.is_embed.as_ref().unwrap().data else {
                    panic!("expected inline mask");
                };
                bytes
                    .iter()
                    .enumerate()
                    .filter_map(move |(i, &b)| (b != 0).then_some(range.offset + i))
            })
            .collect::<Vec<_>>();
        assert_eq!(chunk_positions, orig_positions);
    }

    #[tokio::test]
    async fn chunked_video_hits_shm_cache_and_recovers_after_clear() {
        for (info, marker_id, embed_id, placeholder_str) in [
            (
                glm53_flash_info(glm53_flash_video_config())
                    .with_mm_encoder_max_patches_per_chunk(Some(32)),
                glm53_flash_info(glm53_flash_video_config())
                    .video
                    .unwrap()
                    .placeholder
                    .marker_token_ids[0],
                GLM53_IMAGE_ID,
                "<|video|>",
            ),
            (
                qwen4_info("qwen4_exp").with_mm_encoder_max_patches_per_chunk(Some(32)),
                QWEN3_VIDEO_PAD_ID,
                QWEN3_VIDEO_PAD_ID,
                "<|video_pad|>",
            ),
        ] {
            let cache = test_shm_cache();
            let placeholder = info.video.as_ref().unwrap().placeholder.clone();
            let calls = Arc::new(AtomicUsize::new(0));

            let run = async |pins: &MmCachePins| {
                let calls = Arc::clone(&calls);
                info.prepare_media(
                    Modality::Video,
                    &placeholder,
                    vec![((), "content:video0".to_string())],
                    Some(pins),
                    async move |_| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok((
                            vec![interleaved_video_replacement(
                                placeholder_str,
                                embed_id,
                                5,
                                4,
                            )],
                            vec![synthetic_video_item(5, 4, 4, 2)],
                        ))
                    },
                )
                .await
                .unwrap()
            };

            let pins1 = cache.pins();
            let media1 = run(&pins1).await;
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert_eq!(media1.items.len(), 3);
            assert!(media1.items.iter().all(|c| is_address_item(&c.data)));
            let mut prompt1 = vec![1, marker_id, 2];
            let raw_ranges1 = expand_prompt_token_ids(&mut prompt1, std::slice::from_ref(&media1))
                .unwrap()
                .remove(&Modality::Video)
                .unwrap();
            let ranges1 = split_placeholder_ranges(raw_ranges1, &media1.chunk_embeds).unwrap();
            assert_eq!(ranges1.len(), 3);
            assert!(info.video_chunk_manifests.is_cached(&pins1, "content:video0"));
            drop(pins1);

            let pins2 = cache.pins();
            let media2 = run(&pins2).await;
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert_eq!(media2.items.len(), 3);
            assert!(media2.items.iter().all(|c| is_address_item(&c.data)));
            let mut prompt2 = vec![1, marker_id, 2];
            let raw_ranges2 = expand_prompt_token_ids(&mut prompt2, std::slice::from_ref(&media2))
                .unwrap()
                .remove(&Modality::Video)
                .unwrap();
            let ranges2 = split_placeholder_ranges(raw_ranges2, &media2.chunk_embeds).unwrap();
            assert_eq!(prompt2, prompt1);
            assert_eq!(ranges2.len(), 3);
            drop(pins2);

            cache.clear();
            let pins3 = cache.pins();
            assert!(!info.video_chunk_manifests.is_cached(&pins3, "content:video0"));
            let media3 = run(&pins3).await;
            assert_eq!(calls.load(Ordering::Relaxed), 2);
            assert_eq!(media3.items.len(), 3);
        }
    }
}
