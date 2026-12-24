// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prepare multimodal items using the SHM processor cache.

use std::collections::{HashMap, hash_map::Entry};
use std::sync::Arc;

use itertools::izip;
use llm_multimodal::{Modality, PromptReplacement};
#[cfg(test)]
use vllm_engine_core_client::protocol::multimodal::MmKwargsItem;

#[cfg(test)]
use super::MmProcessorCache;
use super::chunk::{SplitVideo, split_video_item};
use super::{
    MmCacheItem, MmCachePins, MultimodalModelInfo, PreparedItem, PreparedMedia, ResolvedPlaceholder,
};
use crate::error::Result;

impl MultimodalModelInfo {
    /// Nemotron-H Omni's image resolution depends on the request token budget,
    /// which the cache key does not include.
    // TODO: use a processor capability flag once llm-multimodal exposes one.
    pub(super) fn mm_cache_for<'a>(
        &self,
        modality: Modality,
        cache: Option<&'a MmCachePins>,
    ) -> Option<&'a MmCachePins> {
        let cache = cache?;
        if modality == Modality::Image
            && self.image.as_ref().is_some_and(|image| {
                matches!(image.spec.raw.name(), "nemotron_omni" | "nemotron_vl")
            })
        {
            return None;
        }
        Some(cache)
    }

    /// Prepare one modality in request order, computing only cache misses.
    pub(super) async fn prepare_media<Source>(
        &self,
        modality: Modality,
        placeholder: &ResolvedPlaceholder,
        sources: Vec<(Source, String)>,
        mm_cache: Option<&MmCachePins>,
        compute: impl AsyncFnOnce(
            Vec<(Source, String)>,
        ) -> Result<(Vec<PromptReplacement>, Vec<PreparedItem>)>,
    ) -> Result<PreparedMedia> {
        let chunker = (modality == Modality::Video)
            .then(|| self.video_chunk_spec.zip(self.mm_encoder_max_patches_per_chunk))
            .flatten();
        let Some(cache) = self.mm_cache_for(modality, mm_cache) else {
            let (replacements, raw_items) = compute(sources).await?;
            let Some((spec, max_patches)) = chunker else {
                return Ok(PreparedMedia::from_preprocessed(
                    modality,
                    placeholder.clone(),
                    replacements,
                    raw_items,
                ));
            };
            let mut items = Vec::with_capacity(raw_items.len());
            let mut chunk_embeds = Vec::with_capacity(raw_items.len());
            for (replacement, item) in replacements.iter().zip(raw_items) {
                let (chunks, embeds) = split_video_item(
                    spec,
                    item,
                    replacement,
                    placeholder.embed_token_id,
                    max_patches,
                )?;
                items.extend(chunks);
                chunk_embeds.push(embeds);
            }
            return Ok(PreparedMedia {
                modality,
                placeholder: placeholder.clone(),
                replacements: replacements.into_iter().map(Arc::new).collect(),
                items,
                chunk_embeds,
            });
        };
        let count = sources.len();
        let mut slots: Vec<Option<(Arc<PromptReplacement>, SplitVideo)>> =
            (0..count).map(|_| None).collect();
        let mut pending = Vec::new();
        let mut positions: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut content_misses = HashMap::<String, usize>::new();
        let mut hits = 0;
        for (index, (media, key)) in sources.into_iter().enumerate() {
            if let Some(MmCacheItem { data, replacement }) = cache.get_cached(&key) {
                slots[index] = Some((
                    replacement,
                    (vec![PreparedItem { data, mm_hash: key }], Vec::new()),
                ));
                hits += 1;
                continue;
            }
            if chunker.is_some()
                && let Some(hit) = self.video_chunk_manifests.get_cached(cache, &key)
            {
                slots[index] = Some(hit);
                hits += 1;
                continue;
            }
            // A client UUID can name different media within the same cold batch.
            if count > 1 && key.starts_with("content:") {
                match content_misses.entry(key.clone()) {
                    Entry::Occupied(entry) => {
                        let (_, duplicates) = &mut positions[*entry.get()];
                        duplicates.push(index);
                        continue;
                    }
                    Entry::Vacant(entry) => {
                        entry.insert(pending.len());
                    }
                }
            }
            pending.push((media, key));
            positions.push((index, Vec::new()));
        }

        if !pending.is_empty() {
            let (replacements, items) = compute(pending).await?;
            for ((first, duplicates), replacement, item) in izip!(positions, replacements, items) {
                let parent_hash = item.mm_hash.clone();
                let (mut chunks, embeds) = match chunker {
                    Some((spec, max_patches)) => split_video_item(
                        spec,
                        item,
                        &replacement,
                        placeholder.embed_token_id,
                        max_patches,
                    )?,
                    None => (vec![item], Vec::new()),
                };
                let mut replacement = Arc::new(replacement);
                for chunk in &mut chunks {
                    let MmCacheItem {
                        data,
                        replacement: stored,
                    } = cache.put_or_inline(
                        &chunk.mm_hash,
                        MmCacheItem {
                            data: std::mem::take(&mut chunk.data),
                            replacement: Arc::clone(&replacement),
                        },
                    );
                    chunk.data = data;
                    replacement = stored;
                }
                if !embeds.is_empty() {
                    self.video_chunk_manifests.insert(
                        cache,
                        parent_hash,
                        Arc::clone(&replacement),
                        &chunks,
                        &embeds,
                    );
                }
                // As in Python, a repeated item hits the first one's entry,
                // unless that one could not be cached.
                if !duplicates.is_empty() && chunks.iter().all(|c| cache.is_cached(&c.mm_hash)) {
                    hits += duplicates.len();
                }
                for index in duplicates {
                    slots[index] =
                        Some((Arc::clone(&replacement), (chunks.clone(), embeds.clone())));
                }
                slots[first] = Some((replacement, (chunks, embeds)));
            }
        }
        // Like Python, count only media that was prepared successfully.
        cache.record_lookups(count, hits);
        let mut replacements = Vec::with_capacity(count);
        let mut items = Vec::with_capacity(count);
        let mut chunk_embeds = Vec::with_capacity(if chunker.is_some() { count } else { 0 });
        for slot in slots {
            let (replacement, (chunks, embeds)) = slot.expect("one result per media item");
            replacements.push(replacement);
            items.extend(chunks);
            if chunker.is_some() {
                chunk_embeds.push(embeds);
            }
        }
        Ok(PreparedMedia {
            modality,
            placeholder: placeholder.clone(),
            replacements,
            items,
            chunk_embeds,
        })
    }
}

/// 64x64 solid-color PNG.
#[cfg(test)]
pub(super) const TEST_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAeklEQVR4nO3PUQkAIBTAwBfNaEYzmiH8OITBAtxm7fN1wwUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWPHYBHsYBafyS08sAAAAASUVORK5CYII=";

#[cfg(test)]
pub(super) fn test_shm_cache() -> Arc<MmProcessorCache> {
    let cache = MmProcessorCache::create(vllm_mm_cache::MmCacheConfig {
        shm_name: vllm_mm_cache::MmCacheConfig::unique_shm_name(),
        data_buffer_size: 16 * 1024 * 1024,
        max_object_size: 4 * 1024 * 1024,
    })
    .expect("shm cache should be created");
    cache.set_n_readers(1);
    Arc::new(cache)
}

#[cfg(test)]
pub(super) fn is_address_item(item: &MmKwargsItem) -> bool {
    item.contains_key("address")
        && item.contains_key("monotonic_id")
        && item.contains_key("signature")
}

#[cfg(test)]
pub(super) mod tests {
    use llm_multimodal::{FrameSampling, MediaContentPart, TransparencyPolicy, hasher};
    use thiserror_ext::AsReport as _;
    use vllm_engine_core_client::protocol::dtype::ModelDtype;
    use vllm_engine_core_client::protocol::multimodal::{MmFeatures, MmKwargValue, MmKwargsItem};

    use super::super::tests::{
        QWEN3_IMAGE_PAD_ID, kimi_k3_info, muse_spark_info, nemotron_omni_info, qwen3_vl_info,
    };
    use super::*;

    fn address_of(item: &MmKwargsItem) -> (i64, i64) {
        let get = |key: &str| match item[key].data {
            Some(MmKwargValue::Int(value)) => value,
            _ => panic!("address item `{key}` should be an int"),
        };
        (get("address"), get("monotonic_id"))
    }

    fn entry(data: MmKwargsItem, replacement: Arc<PromptReplacement>) -> MmCacheItem {
        MmCacheItem { data, replacement }
    }

    fn test_replacement() -> PromptReplacement {
        PromptReplacement::sequence(Modality::Image, "<|image_pad|>", vec![151_655; 2])
    }

    fn test_item(value: i64) -> MmKwargsItem {
        MmKwargsItem::from([(
            "pixel_values".to_string(),
            vllm_engine_core_client::protocol::multimodal::MmFieldElem {
                data: Some(MmKwargValue::Int(value)),
                field: vllm_engine_core_client::protocol::multimodal::MmField::Batched(
                    vllm_engine_core_client::protocol::multimodal::MmBatchedField {
                        keep_on_cpu: false,
                    },
                ),
            },
        )])
    }

    /// The query and hit counts of engine 0.
    fn mm_cache_counts(metrics: &vllm_metrics::Metrics) -> (u64, u64) {
        let labels = vllm_metrics::EngineLabels {
            model_name: "model".to_string(),
            engine: 0,
        };
        let count = |family: &vllm_metrics::Family<_, vllm_metrics::U64Counter>| {
            family.get_or_create(&labels).get()
        };
        (
            count(&metrics.mm_cache.queries),
            count(&metrics.mm_cache.hits),
        )
    }

    #[test]
    fn duplicate_put_preserves_cached_replacement_and_address() {
        let pins = test_shm_cache().pins();
        let MmCacheItem {
            data: sent,
            replacement,
        } = pins.put_or_inline(
            "uuid:uuid-1",
            entry(test_item(11), Arc::new(test_replacement())),
        );
        assert!(is_address_item(&sent));

        let mut other_replacement = test_replacement();
        other_replacement.tokens.push(151_655);
        let other_replacement = Arc::new(other_replacement);
        let MmCacheItem {
            data: inline,
            replacement: inline_replacement,
        } = pins.put_or_inline(
            "uuid:uuid-1",
            entry(test_item(22), Arc::clone(&other_replacement)),
        );
        assert_eq!(inline, test_item(22));
        assert!(Arc::ptr_eq(&inline_replacement, &other_replacement));

        let Some(MmCacheItem {
            data: hit,
            replacement: cached_replacement,
        }) = pins.get_cached("uuid:uuid-1")
        else {
            panic!("uuid-1 should be cached");
        };
        assert!(Arc::ptr_eq(&cached_replacement, &replacement));
        assert_eq!(hit, sent);
    }

    #[tokio::test]
    async fn cold_content_duplicates_share_one_result_in_request_order() {
        let cache = test_shm_cache();
        let metrics = vllm_metrics::Metrics::new();
        cache.set_metrics(metrics.mm_cache.resolve("model", 0));
        let pins = cache.pins();
        let hot = pins
            .put_or_inline(
                "content:hot",
                entry(test_item(0), Arc::new(test_replacement())),
            )
            .data;
        let info = qwen3_vl_info();
        let placeholder = &info.image.as_ref().unwrap().placeholder;
        let keys = ["content:a", "uuid:b", "content:hot", "content:a", "uuid:b"];
        let sources = keys.iter().enumerate().map(|(i, key)| (i, key.to_string())).collect();
        let PreparedMedia {
            replacements,
            items,
            ..
        } = info
            .prepare_media(
                Modality::Image,
                placeholder,
                sources,
                Some(&pins),
                async |misses| {
                    assert_eq!(
                        misses.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
                        [0, 1, 4]
                    );
                    Ok(misses
                        .into_iter()
                        .map(|(i, mm_hash)| {
                            (
                                test_replacement(),
                                PreparedItem {
                                    data: test_item(i as i64),
                                    mm_hash,
                                },
                            )
                        })
                        .unzip())
                },
            )
            .await
            .unwrap();

        assert_eq!(
            items.iter().map(|item| item.mm_hash.as_str()).collect::<Vec<_>>(),
            keys
        );
        assert_eq!(items[2].data, hot);
        assert!(is_address_item(&items[0].data));
        assert_eq!(items[0].data, items[3].data);
        assert!(Arc::ptr_eq(&replacements[0], &replacements[3]));
        assert!(is_address_item(&items[1].data));
        assert_eq!(items[4].data, test_item(4));

        // The hits are `content:hot` and the second `content:a`.
        assert_eq!(mm_cache_counts(&metrics), (5, 2));
    }

    #[tokio::test]
    async fn failed_preparation_counts_no_lookups() {
        let cache = test_shm_cache();
        let metrics = vllm_metrics::Metrics::new();
        cache.set_metrics(metrics.mm_cache.resolve("model", 0));
        let info = qwen3_vl_info();
        let result = info
            .prepare_media(
                Modality::Image,
                &info.image.as_ref().unwrap().placeholder,
                vec![((), "content:a".to_string())],
                Some(&cache.pins()),
                async |_| Err(crate::Error::Multimodal("undecodable image".to_string())),
            )
            .await;
        assert!(result.is_err());
        assert_eq!(mm_cache_counts(&metrics), (0, 0));
    }

    #[tokio::test]
    async fn oversize_repeated_images_match_uncached_features_and_prompt() {
        let shm = Arc::new(
            MmProcessorCache::create(vllm_mm_cache::MmCacheConfig {
                shm_name: vllm_mm_cache::MmCacheConfig::unique_shm_name(),
                data_buffer_size: 4096,
                max_object_size: 1,
            })
            .unwrap(),
        );
        shm.set_n_readers(1);
        let metrics = vllm_metrics::Metrics::new();
        shm.set_metrics(metrics.mm_cache.resolve("model", 0));
        let prepare = async |cache: Option<&MmCachePins>| {
            let media = MediaContentPart::ImageUrl {
                max_long_side_pixel: None,
                url: format!("data:image/png;base64,{TEST_PNG_BASE64}").into(),
                detail: None,
                uuid: None,
            };
            let mut tokens = vec![1, QWEN3_IMAGE_PAD_ID, 2, QWEN3_IMAGE_PAD_ID, 3];
            let features = qwen3_vl_info()
                .prepare_multimodal(
                    vec![media.clone(), media],
                    &mut tokens,
                    ModelDtype::Float32,
                    None,
                    cache,
                )
                .await
                .unwrap();
            (tokens, features)
        };
        assert_eq!(prepare(Some(&shm.pins())).await, prepare(None).await);
        // The second image reuses the first one's result, not a cached item.
        assert_eq!(mm_cache_counts(&metrics), (2, 0));
    }

    /// Both prepares fetch the image. The second one reuses the
    /// cached address and replacement instead of re-preprocessing or
    /// re-putting it, which would produce inline data for the duplicate key.
    #[tokio::test]
    async fn image_cache_hit_reuses_address_and_replacement_after_fetch() {
        let shm = test_shm_cache();
        let info = qwen3_vl_info();
        let prepare = async |uuid| {
            let media_part = MediaContentPart::ImageUrl {
                max_long_side_pixel: None,
                url: format!("data:image/png;base64,{TEST_PNG_BASE64}").into(),
                detail: None,
                uuid,
            };
            let mut tokens = vec![1, QWEN3_IMAGE_PAD_ID, 2];
            let [feature] = info
                .prepare_multimodal(
                    vec![media_part],
                    &mut tokens,
                    ModelDtype::Float32,
                    None,
                    Some(&shm.pins()),
                )
                .await
                .unwrap()
                .try_into()
                .unwrap();
            assert!(is_address_item(feature.data.as_ref().unwrap()));
            assert!(
                shm.is_cached(feature.mm_hash.as_deref().unwrap()),
                "SHM key must match feature mm_hash"
            );
            (tokens, feature)
        };

        let by_content = prepare(None).await;
        let content_key = by_content.1.mm_hash.as_deref().unwrap();
        let uuid = content_key.strip_prefix("content:").unwrap().to_owned();
        let by_uuid = prepare(Some(uuid.clone())).await;
        assert_eq!(
            by_uuid.1.mm_hash.as_deref().unwrap(),
            format!("uuid:{uuid}")
        );
        assert_ne!(
            address_of(by_content.1.data.as_ref().unwrap()),
            address_of(by_uuid.1.data.as_ref().unwrap())
        );

        assert_eq!(prepare(None).await, by_content);
        assert_eq!(prepare(Some(uuid)).await, by_uuid);
    }

    const INVALID_BYTES: &[u8] = b"not-valid-media";
    const INVALID_B64: &str = "bm90LXZhbGlkLW1lZGlh";

    fn img_url(url: impl Into<String>, uuid: Option<&str>) -> MediaContentPart {
        MediaContentPart::ImageUrl {
            url: Arc::new(url.into()),
            detail: None,
            uuid: uuid.map(str::to_owned),
            max_long_side_pixel: None,
        }
    }

    fn vid_url(url: impl Into<String>, uuid: Option<&str>, fps: Option<f64>) -> MediaContentPart {
        MediaContentPart::VideoUrl {
            url: Arc::new(url.into()),
            detail: None,
            uuid: uuid.map(str::to_owned),
            fps,
            max_long_side_pixel: None,
        }
    }

    fn seed(
        info: &MultimodalModelInfo,
        cache: &Arc<MmProcessorCache>,
        key: &str,
        m: Modality,
    ) -> (MmKwargsItem, u32) {
        let tok = match m {
            Modality::Image => info.image.as_ref().unwrap().placeholder.embed_token_id,
            Modality::Video => info.video.as_ref().unwrap().placeholder.embed_token_id,
            Modality::Audio => info.audio.as_ref().unwrap().placeholder.embed_token_id,
            Modality::ImageEmbeds => unreachable!(),
        };
        let ph = info.placeholder_token(m).unwrap();
        let repl = Arc::new(PromptReplacement::sequence(m, ph, vec![tok as i32; 2]));
        let sent = cache.pins().put_or_inline(key, entry(test_item(1), repl)).data;
        assert!(is_address_item(&sent));
        (sent, tok)
    }

    async fn prepare_with(
        info: &MultimodalModelInfo,
        parts: Vec<MediaContentPart>,
        tokens: &[u32],
        cache: Option<&Arc<MmProcessorCache>>,
    ) -> Result<MmFeatures> {
        let mut tokens = tokens.to_vec();
        let pins = cache.map(|cache| cache.pins());
        info.prepare_multimodal(parts, &mut tokens, ModelDtype::Float32, None, pins.as_ref())
            .await
    }

    #[tokio::test]
    async fn uuid_hit_skips_fetch_and_decode_for_image_audio_and_video() {
        let shm = test_shm_cache();
        let info = muse_spark_info();
        let (img, img_t) = seed(&info, &shm, "uuid:img-1", Modality::Image);
        let (vid, vid_t) = seed(&info, &shm, "uuid:vid-1@fps=1", Modality::Video);
        let (aud, aud_t) = seed(&info, &shm, "uuid:aud-1", Modality::Audio);
        let tokens = [1, img_t, 2, vid_t, 3, aud_t, 4];
        let expected = [
            (address_of(&img), Some("uuid:img-1")),
            (address_of(&vid), Some("uuid:vid-1@fps=1")),
            (address_of(&aud), Some("uuid:aud-1")),
        ];

        for parts in [
            vec![
                img_url("", Some("img-1")),
                vid_url("", Some("vid-1"), Some(1.0)),
                MediaContentPart::AudioUrl {
                    url: Arc::new(String::new()),
                    uuid: Some("aud-1".into()),
                },
            ],
            vec![
                img_url("https://bad.invalid/i.png", Some("img-1")),
                vid_url("https://bad.invalid/v.mp4", Some("vid-1"), Some(1.0)),
                MediaContentPart::AudioData {
                    data: Vec::new(),
                    mime_type: Some("audio/wav".into()),
                    uuid: Some("aud-1".into()),
                },
            ],
        ] {
            let feats = prepare_with(&info, parts, &tokens, Some(&shm)).await.unwrap();
            let got: Vec<_> = feats
                .iter()
                .map(|f| (address_of(f.data.as_ref().unwrap()), f.mm_hash.as_deref()))
                .collect();
            assert_eq!(got, expected);
        }
    }

    #[tokio::test]
    async fn uuid_only_miss_returns_invalid_request() {
        let shm = test_shm_cache();
        let (qwen, nem) = (qwen3_vl_info(), nemotron_omni_info());
        let (_, img_t) = seed(&qwen, &shm, "uuid:img-hit", Modality::Image);
        let (_, vid_t) = seed(&qwen, &shm, "uuid:vid@fps=1", Modality::Video);
        let (_, nem_t) = seed(&nem, &shm, "uuid:nem-img", Modality::Image);

        let check = async |info, parts, tokens: &[u32], cache, expected: &str| {
            let err = prepare_with(info, parts, tokens, cache).await.unwrap_err();
            assert!(err.kind().is_invalid_request());
            assert_eq!(err.to_report_string(), expected);
        };
        // Multi-modality miss (incl. wrong video fps) formats indices like Python.
        let mixed = vec![
            img_url("", Some("img-hit")),
            img_url("", Some("miss")),
            vid_url("", Some("vid"), Some(2.0)),
        ];
        check(
            &qwen,
            mixed,
            &[1, img_t, img_t, vid_t, 2],
            Some(&shm),
            "Cache miss for image at index 1; video at index 0 but data is not provided.",
        )
        .await;
        // Cache disabled rejects even a warm UUID-only ref; Nemotron images bypass SHM.
        let img0 = "Cache miss for image at index 0 but data is not provided.";
        check(
            &qwen,
            vec![img_url("", Some("img-hit"))],
            &[1, img_t, 2],
            None,
            img0,
        )
        .await;
        check(
            &nem,
            vec![img_url("", Some("nem-img"))],
            &[11, nem_t, 12],
            Some(&shm),
            img0,
        )
        .await;
    }

    #[tokio::test]
    async fn content_hits_skip_decode_across_modalities() {
        let (shm, shm_keep) = (test_shm_cache(), test_shm_cache());
        let (qwen, kimi, muse) = (qwen3_vl_info(), kimi_k3_info(), muse_spark_info());
        let img_data = format!("data:image/png;base64,{INVALID_B64}");
        let vid_data = format!("data:video/mp4;base64,{INVALID_B64}");
        let raw = INVALID_BYTES;
        let white =
            hasher::hash_image_with_transparency(raw, None, TransparencyPolicy::CompositeOverWhite);
        let keep = hasher::hash_image_with_transparency(raw, None, TransparencyPolicy::KeepAlpha);
        let aud = hasher::hash_audio(raw);
        let vid = hasher::hash_video_with_sampling(raw, 1.0, None, FrameSampling::EvenRounded);

        let cases = [
            (
                &qwen,
                &shm,
                white,
                Modality::Image,
                img_url(img_data.clone(), None),
            ),
            (
                &kimi,
                &shm_keep,
                keep,
                Modality::Image,
                MediaContentPart::ImageData {
                    data: raw.to_vec(),
                    mime_type: Some("image/png".into()),
                    uuid: None,
                    detail: None,
                },
            ),
            (
                &muse,
                &shm,
                aud,
                Modality::Audio,
                MediaContentPart::AudioData {
                    data: raw.to_vec(),
                    mime_type: Some("audio/wav".into()),
                    uuid: None,
                },
            ),
            (
                &qwen,
                &shm,
                vid,
                Modality::Video,
                vid_url(vid_data, None, Some(1.0)),
            ),
        ];
        for (info, cache, hash, modality, part) in cases {
            let (sent, tok) = seed(info, cache, &format!("content:{hash}"), modality);
            let [feat] = prepare_with(info, vec![part], &[1, tok, 2], Some(cache))
                .await
                .unwrap()
                .try_into()
                .unwrap();
            assert_eq!(address_of(feat.data.as_ref().unwrap()), address_of(&sent));
        }

        // `KeepAlpha` key must miss a `CompositeOverWhite` model and fail decode.
        let err = prepare_with(
            &qwen,
            vec![img_url(img_data, None)],
            &[1, QWEN3_IMAGE_PAD_ID, 2],
            Some(&shm_keep),
        )
        .await
        .unwrap_err();
        assert!(err.kind().is_invalid_request());
    }

    #[test]
    fn empty_input_audio_with_uuid_is_uuid_only_reference() {
        use super::super::{InputAudioFormat, extract_media_parts};
        use crate::request::{ChatContentPart, ChatMessage, ChatRequest};

        let part = |uuid: Option<&str>| ChatContentPart::InputAudio {
            data: String::new(),
            format: Some(InputAudioFormat::Wav),
            uuid: uuid.map(str::to_owned),
        };
        let req = ChatRequest {
            messages: vec![ChatMessage::user(vec![part(Some("aud-uuid")), part(None)])],
            ..ChatRequest::for_test()
        };
        let parts = extract_media_parts(&req, None).unwrap();
        assert!(
            matches!(&parts[0], MediaContentPart::AudioUrl { url, uuid } if url.is_empty() && uuid.as_deref() == Some("aud-uuid"))
        );
        assert!(
            matches!(&parts[1], MediaContentPart::AudioUrl { url, uuid } if url.as_str() == "data:audio/wav;base64," && uuid.is_none())
        );
    }
}
