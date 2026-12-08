// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prepare multimodal items using the SHM processor cache.

use std::collections::{HashMap, hash_map::Entry};
use std::num::NonZeroUsize;
use std::sync::Arc;

use itertools::izip;
use llm_multimodal::{Modality, PromptReplacement};
#[cfg(test)]
use vllm_engine_core_client::protocol::multimodal::MmKwargsItem;
use vllm_mm_cache::UnsentHandles;

use super::{
    MmCacheItem, MmProcessorCache, MultimodalModelInfo, PreparedItem, PreparedMedia,
    ResolvedPlaceholder,
};
use crate::error::Result;

impl MultimodalModelInfo {
    /// Nemotron-H Omni's image resolution depends on the request token budget,
    /// which the cache key does not include.
    // TODO: use a processor capability flag once llm-multimodal exposes one.
    pub(super) fn mm_cache_for<'a>(
        &self,
        modality: Modality,
        cache: Option<&'a MmProcessorCache>,
    ) -> Option<&'a MmProcessorCache> {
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
        mm_cache: Option<&MmProcessorCache>,
        compute: impl AsyncFnOnce(
            Vec<(Source, String)>,
        ) -> Result<(Vec<PromptReplacement>, Vec<PreparedItem>)>,
    ) -> Result<PreparedMedia> {
        let Some(cache) = self.mm_cache_for(modality, mm_cache) else {
            let (replacements, items) = compute(sources).await?;
            return Ok(PreparedMedia::from_preprocessed(
                modality,
                placeholder.clone(),
                replacements,
                items,
            ));
        };
        let count = sources.len();
        let mut slots = vec![None; count];
        let mut pending = Vec::new();
        let mut positions: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut content_misses = HashMap::<String, usize>::new();
        let mut unsent = UnsentHandles::new(Some(cache));
        for (index, (media, key)) in sources.into_iter().enumerate() {
            if let Some(MmCacheItem { data, replacement }) = cache.get_cached(&key) {
                unsent.push(&key, &data);
                slots[index] = Some((replacement, PreparedItem { data, mm_hash: key }));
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
            for ((first, duplicates), replacement, mut item) in
                izip!(positions, replacements, items)
            {
                let occurrences = NonZeroUsize::MIN.saturating_add(duplicates.len());
                let MmCacheItem { data, replacement } = cache.put_or_inline(
                    &item.mm_hash,
                    MmCacheItem {
                        data: item.data,
                        replacement: Arc::new(replacement),
                    },
                    occurrences,
                );
                item.data = data;
                for index in duplicates {
                    slots[index] = Some((Arc::clone(&replacement), item.clone()));
                }
                slots[first] = Some((replacement, item));
            }
        }
        unsent.disarm();
        let (replacements, items) =
            slots.into_iter().map(|slot| slot.expect("one result per media item")).unzip();
        Ok(PreparedMedia {
            modality,
            placeholder: placeholder.clone(),
            replacements,
            items,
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
        PromptReplacement::repeated(Modality::Image, "<|image_pad|>", 151_655, 2)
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

    #[test]
    fn duplicate_put_preserves_cached_replacement_and_address() {
        let cache = test_shm_cache();
        let MmCacheItem {
            data: sent,
            replacement,
        } = cache.put_or_inline(
            "uuid:uuid-1",
            entry(test_item(11), Arc::new(test_replacement())),
            NonZeroUsize::MIN,
        );
        assert!(is_address_item(&sent));

        let mut other_replacement = test_replacement();
        other_replacement.tokens.push(151_655);
        let other_replacement = Arc::new(other_replacement);
        let MmCacheItem {
            data: inline,
            replacement: inline_replacement,
        } = cache.put_or_inline(
            "uuid:uuid-1",
            entry(test_item(22), Arc::clone(&other_replacement)),
            NonZeroUsize::MIN,
        );
        assert_eq!(inline, test_item(22));
        assert!(Arc::ptr_eq(&inline_replacement, &other_replacement));

        let Some(MmCacheItem {
            data: hit,
            replacement: cached_replacement,
        }) = cache.get_cached("uuid:uuid-1")
        else {
            panic!("uuid-1 should be cached");
        };
        assert!(Arc::ptr_eq(&cached_replacement, &replacement));
        assert_eq!(hit, sent);
    }

    #[tokio::test]
    async fn cold_content_duplicates_share_one_result_in_request_order() {
        let cache = test_shm_cache();
        let hot = cache
            .put_or_inline(
                "content:hot",
                entry(test_item(0), Arc::new(test_replacement())),
                NonZeroUsize::MIN,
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
                Some(&cache),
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
        let prepare = async |cache: Option<&MmProcessorCache>| {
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
        assert_eq!(prepare(Some(&shm)).await, prepare(None).await);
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
                    Some(&shm),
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
            uuid: uuid.map(str::to_owned),
            fps,
            max_long_side_pixel: None,
        }
    }

    fn seed(
        info: &MultimodalModelInfo,
        cache: &MmProcessorCache,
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
        let repl = Arc::new(PromptReplacement::repeated(m, ph, tok as i32, 2));
        let sent = cache.put_or_inline(key, entry(test_item(1), repl), NonZeroUsize::MIN).data;
        assert!(is_address_item(&sent));
        (sent, tok)
    }

    async fn prepare_with(
        info: &MultimodalModelInfo,
        parts: Vec<MediaContentPart>,
        tokens: &[u32],
        cache: Option<&MmProcessorCache>,
    ) -> Result<MmFeatures> {
        let mut tokens = tokens.to_vec();
        info.prepare_multimodal(parts, &mut tokens, ModelDtype::Float32, None, cache)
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

    fn tight_shm_cache(data_buffer_size: usize) -> MmProcessorCache {
        let cache = MmProcessorCache::create(vllm_mm_cache::MmCacheConfig {
            shm_name: vllm_mm_cache::MmCacheConfig::unique_shm_name(),
            data_buffer_size,
            max_object_size: data_buffer_size,
        })
        .expect("tight shm cache");
        cache.set_n_readers(1);
        cache
    }

    #[tokio::test]
    async fn prepare_media_failure_releases_earlier_hit_handles() {
        let shm = tight_shm_cache(96);
        let stored = shm
            .put_or_inline(
                "content:hot",
                entry(test_item(1), Arc::new(test_replacement())),
                NonZeroUsize::MIN,
            )
            .data;
        // Release the seed handout so only the failing request's hit could pin it.
        UnsentHandles::new(Some(&shm)).push("content:hot", &stored);

        let info = qwen3_vl_info();
        let placeholder = &info.image.as_ref().unwrap().placeholder;
        let err = info
            .prepare_media(
                Modality::Image,
                placeholder,
                vec![(0, "content:hot".into()), (1, "content:miss".into())],
                Some(&shm),
                async |_| Err(crate::error::Error::Multimodal("boom".into())),
            )
            .await
            .err()
            .expect("compute failure should propagate");
        assert!(err.to_report_string().contains("boom"));

        let stored = shm
            .put_or_inline(
                "content:new",
                entry(test_item(2), Arc::new(test_replacement())),
                NonZeroUsize::MIN,
            )
            .data;
        assert!(is_address_item(&stored));
        assert!(!shm.is_cached("content:hot") && shm.is_cached("content:new"));
    }

    #[tokio::test]
    async fn failed_prepare_and_append_release_cached_image_handles() {
        use vllm_engine_core_client::protocol::multimodal::{
            MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmModality, PlaceholderRange,
        };

        // 2 MiB fits one ~1.5 MiB Float32 Qwen3-VL image at a time, so each stage
        // proves the previous failure released its handle by evicting it.
        let shm = tight_shm_cache(2 << 20);
        let info = qwen3_vl_info();
        let png_url = format!("data:image/png;base64,{TEST_PNG_BASE64}");
        let img = |uuid: &str| img_url(png_url.clone(), Some(uuid));

        // 1. Prompt expansion failure (missing image pad token).
        assert!(prepare_with(&info, vec![img("expand")], &[1, 2], Some(&shm)).await.is_err());
        assert!(shm.is_cached("uuid:expand"));

        // 2. Cross-modality failure: raw fetch succeeds for both image & video,
        // `prepare_images` evicts `expand` and caches `cross`, then `prepare_videos`
        // fails to decode invalid video bytes -> `cross` is released.
        let bad_video = vid_url(
            format!("data:video/mp4;base64,{INVALID_B64}"),
            None,
            Some(1.0),
        );
        assert!(
            prepare_with(
                &info,
                vec![img("cross"), bad_video],
                &[1, QWEN3_IMAGE_PAD_ID, 2],
                Some(&shm)
            )
            .await
            .is_err()
        );
        assert!(!shm.is_cached("uuid:expand") && shm.is_cached("uuid:cross"));

        // 3. `append_multimodal` failing in `validate_batching` (`keep_on_cpu` mismatch).
        let mut features = vec![MmFeatureSpec {
            identifier: "pre-0".into(),
            modality: MmModality::Image,
            mm_position: PlaceholderRange {
                offset: 0,
                length: 1,
                is_embed: None,
            },
            data: Some(MmKwargsItem::from([(
                "address".into(),
                MmFieldElem {
                    data: Some(MmKwargValue::Int(0)),
                    field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
                },
            )])),
            mm_hash: None,
            is_metadata_only: false,
        }];
        let mut tokens = vec![QWEN3_IMAGE_PAD_ID, 1, QWEN3_IMAGE_PAD_ID];
        let err = info
            .append_multimodal(
                &mut features,
                vec![img("append")],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap_err();
        assert!(err.to_report_string().contains("incompatible batching"));
        assert!(!shm.is_cached("uuid:cross") && shm.is_cached("uuid:append"));

        // 4. Subsequent valid request evicts `append` and caches in SHM.
        let [feat] = prepare_with(
            &info,
            vec![img("ok")],
            &[1, QWEN3_IMAGE_PAD_ID, 2],
            Some(&shm),
        )
        .await
        .unwrap()
        .try_into()
        .unwrap();
        assert!(is_address_item(feat.data.as_ref().unwrap()));
        assert!(!shm.is_cached("uuid:append") && shm.is_cached("uuid:ok"));
    }
}
