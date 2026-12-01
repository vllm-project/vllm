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

use super::{
    MmProcessorCache, MultimodalModelInfo, PreparedItem, PreparedMedia, ResolvedPlaceholder,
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
        for (index, (media, key)) in sources.into_iter().enumerate() {
            if let Some((data, replacement)) = cache.get_cached(&key) {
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
                let (data, replacement) = cache.put_or_inline(
                    &item.mm_hash,
                    (item.data, Arc::new(replacement)),
                    occurrences,
                );
                item.data = data;
                for index in duplicates {
                    slots[index] = Some((Arc::clone(&replacement), item.clone()));
                }
                slots[first] = Some((replacement, item));
            }
        }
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
    item.len() == 3
        && item.contains_key("address")
        && item.contains_key("monotonic_id")
        && item.contains_key("signature")
}

#[cfg(test)]
pub(super) mod tests {
    use thiserror_ext::AsReport as _;
    use vllm_engine_core_client::protocol::multimodal::{MmKwargValue, MmKwargsItem};

    use super::*;

    fn address_of(item: &MmKwargsItem) -> (i64, i64) {
        let get = |key: &str| match item[key].data {
            Some(MmKwargValue::Int(value)) => value,
            _ => panic!("address item `{key}` should be an int"),
        };
        (get("address"), get("monotonic_id"))
    }

    fn test_replacement() -> PromptReplacement {
        PromptReplacement::repeated(llm_multimodal::Modality::Image, "<|image_pad|>", 151_655, 2)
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
        let (sent, replacement) = cache.put_or_inline(
            "uuid:uuid-1",
            (test_item(11), Arc::new(test_replacement())),
            NonZeroUsize::MIN,
        );
        assert!(is_address_item(&sent));

        let mut other_replacement = test_replacement();
        other_replacement.tokens.push(151_655);
        let other_replacement = Arc::new(other_replacement);
        let (inline, inline_replacement) = cache.put_or_inline(
            "uuid:uuid-1",
            (test_item(22), Arc::clone(&other_replacement)),
            NonZeroUsize::MIN,
        );
        assert_eq!(inline, test_item(22));
        assert!(Arc::ptr_eq(&inline_replacement, &other_replacement));

        let Some((hit, cached_replacement)) = cache.get_cached("uuid:uuid-1") else {
            panic!("uuid-1 should be cached");
        };
        assert!(Arc::ptr_eq(&cached_replacement, &replacement));
        assert_eq!(hit, sent);
    }

    #[tokio::test]
    async fn cold_content_duplicates_share_one_result_in_request_order() {
        let cache = test_shm_cache();
        let (hot, _) = cache.put_or_inline(
            "content:hot",
            (test_item(0), Arc::new(test_replacement())),
            NonZeroUsize::MIN,
        );
        let info = super::super::tests::qwen3_vl_info();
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
        use llm_multimodal::MediaContentPart;
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::{QWEN3_IMAGE_PAD_ID, qwen3_vl_info};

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
        use llm_multimodal::MediaContentPart;
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::{QWEN3_IMAGE_PAD_ID, qwen3_vl_info};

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

    const INVALID_MEDIA_BYTES: &[u8] = b"not-valid-media";
    /// Base64 of `INVALID_MEDIA_BYTES` (`b"not-valid-media"`).
    const INVALID_MEDIA_BASE64: &str = "bm90LXZhbGlkLW1lZGlh";

    fn image_url(url: impl Into<String>, uuid: Option<&str>) -> llm_multimodal::MediaContentPart {
        llm_multimodal::MediaContentPart::ImageUrl {
            url: Arc::new(url.into()),
            detail: None,
            uuid: uuid.map(str::to_owned),
            max_long_side_pixel: None,
        }
    }

    fn video_url(
        url: impl Into<String>,
        uuid: Option<&str>,
        fps: Option<f64>,
    ) -> llm_multimodal::MediaContentPart {
        llm_multimodal::MediaContentPart::VideoUrl {
            url: Arc::new(url.into()),
            uuid: uuid.map(str::to_owned),
            fps,
            max_long_side_pixel: None,
        }
    }

    fn audio_url(url: impl Into<String>, uuid: Option<&str>) -> llm_multimodal::MediaContentPart {
        llm_multimodal::MediaContentPart::AudioUrl {
            url: Arc::new(url.into()),
            uuid: uuid.map(str::to_owned),
        }
    }

    fn with_local_http_connector(mut info: MultimodalModelInfo) -> MultimodalModelInfo {
        info.media_connector = Arc::new(
            llm_multimodal::MediaConnector::new(
                reqwest_0_13::Client::builder(),
                llm_multimodal::MediaConnectorConfig {
                    allow_private_hosts: true,
                    ..llm_multimodal::MediaConnectorConfig::default()
                },
            )
            .expect("test media connector"),
        );
        info
    }

    fn kimi_k3_info() -> MultimodalModelInfo {
        use vllm_tokenizer::test_utils::TestTokenizer;

        super::super::tests::test_info(
            "kimi_k3",
            serde_json::json!({"model_type": "kimi_k3", "media_placeholder_token_id": 163_605}),
            TestTokenizer::new()
                .with_regular_token("<|media_begin|>", 163_602)
                .with_regular_token("<|media_content|>", 163_603)
                .with_regular_token("<|media_end|>", 163_604)
                .with_regular_token("<|media_pad|>", 163_605),
        )
    }

    async fn one_shot_http_server(body: &'static [u8]) -> (String, tokio::task::JoinHandle<usize>) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 1024];
            let _ = socket.read(&mut request).await.unwrap();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            socket.write_all(body).await.unwrap();
            1
        });
        (format!("http://{address}/media"), server)
    }

    fn seed_cached(
        cache: &MmProcessorCache,
        key: &str,
        modality: Modality,
        placeholder: &str,
        token_id: i32,
        value: i64,
    ) -> MmKwargsItem {
        let replacement = Arc::new(PromptReplacement::repeated(
            modality,
            placeholder,
            token_id,
            2,
        ));
        let (sent, _) =
            cache.put_or_inline(key, (test_item(value), replacement), NonZeroUsize::MIN);
        assert!(is_address_item(&sent));
        sent
    }

    #[tokio::test]
    async fn uuid_hit_skips_fetch_and_decode_for_image_audio_and_video() {
        use llm_multimodal::MediaContentPart;
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::muse_spark_info;

        let shm = test_shm_cache();
        let info = muse_spark_info();
        let img_sent = seed_cached(&shm, "uuid:img-1", Modality::Image, "<|patch|>", 200_092, 1);
        let vid_sent = seed_cached(&shm, "uuid:vid-1", Modality::Video, "<|video|>", 200_091, 2);
        let aud_sent = seed_cached(&shm, "uuid:aud-1", Modality::Audio, "<|audio|>", 200_038, 3);

        for parts in [
            vec![
                image_url("", Some("img-1")),
                video_url("", Some("vid-1"), None),
                audio_url("", Some("aud-1")),
            ],
            vec![
                image_url("https://unreachable.invalid/img.png", Some("img-1")),
                video_url("https://unreachable.invalid/vid.mp4", Some("vid-1"), None),
                MediaContentPart::AudioData {
                    data: Vec::new(),
                    mime_type: Some("audio/wav".to_string()),
                    uuid: Some("aud-1".to_string()),
                },
            ],
        ] {
            let mut tokens = vec![1, 200_092, 2, 200_091, 3, 200_038, 4];
            let features = info
                .prepare_multimodal(parts, &mut tokens, ModelDtype::Float32, None, Some(&shm))
                .await
                .expect("warm UUID hits must skip fetch and decode");
            assert_eq!(features.len(), 3);
            assert_eq!(
                address_of(features[0].data.as_ref().unwrap()),
                address_of(&img_sent)
            );
            assert_eq!(
                address_of(features[1].data.as_ref().unwrap()),
                address_of(&vid_sent)
            );
            assert_eq!(
                address_of(features[2].data.as_ref().unwrap()),
                address_of(&aud_sent)
            );
            assert_eq!(features[0].mm_hash.as_deref(), Some("uuid:img-1"));
            assert_eq!(features[1].mm_hash.as_deref(), Some("uuid:vid-1"));
            assert_eq!(features[2].mm_hash.as_deref(), Some("uuid:aud-1"));
        }
    }

    #[tokio::test]
    async fn uuid_only_miss_returns_invalid_request_with_python_message() {
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::{QWEN3_IMAGE_PAD_ID, QWEN3_VIDEO_PAD_ID, qwen3_vl_info};

        let shm = test_shm_cache();
        let info = qwen3_vl_info();
        seed_cached(
            &shm,
            "uuid:img-hit",
            Modality::Image,
            "<|image_pad|>",
            QWEN3_IMAGE_PAD_ID as i32,
            1,
        );

        // Cache on: single miss + multi-modality miss.
        let mut tokens = vec![1, QWEN3_IMAGE_PAD_ID, 2];
        let err = info
            .prepare_multimodal(
                vec![image_url("", Some("missing"))],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap_err();
        assert!(err.kind().is_invalid_request());
        assert_eq!(
            err.to_report_string(),
            "Cache miss for image at index 0 but data is not provided."
        );

        let mut tokens = vec![
            1,
            QWEN3_IMAGE_PAD_ID,
            QWEN3_IMAGE_PAD_ID,
            QWEN3_VIDEO_PAD_ID,
            2,
        ];
        let err = info
            .prepare_multimodal(
                vec![
                    image_url("", Some("img-hit")),
                    image_url("", Some("img-miss")),
                    video_url("", Some("vid-miss"), None),
                ],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap_err();
        assert!(err.kind().is_invalid_request());
        assert_eq!(
            err.to_report_string(),
            "Cache miss for image at index 1; video at index 0 but data is not provided."
        );

        // Cache disabled: UUID-only ref still returns 400.
        let mut tokens = vec![1, QWEN3_IMAGE_PAD_ID, 2];
        let err = info
            .prepare_multimodal(
                vec![image_url("", Some("img-hit"))],
                &mut tokens,
                ModelDtype::Float32,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(err.kind().is_invalid_request());
        assert_eq!(
            err.to_report_string(),
            "Cache miss for image at index 0 but data is not provided."
        );
    }

    #[tokio::test]
    async fn nemotron_image_bypasses_cache_and_rejects_uuid_only_references() {
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::nemotron_omni_info;

        let shm = test_shm_cache();
        let info = nemotron_omni_info();
        seed_cached(&shm, "uuid:nem-img", Modality::Image, "<image>", 1018, 9);

        let mut tokens = vec![11, 1018, 12];
        let err = info
            .prepare_multimodal(
                vec![image_url("", Some("nem-img"))],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap_err();
        assert!(err.kind().is_invalid_request());
        assert_eq!(
            err.to_report_string(),
            "Cache miss for image at index 0 but data is not provided."
        );

        let mut tokens = vec![11, 1018, 12];
        let features = info
            .prepare_multimodal(
                vec![image_url(
                    format!("data:image/png;base64,{TEST_PNG_BASE64}"),
                    Some("nem-live"),
                )],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap();
        assert!(!is_address_item(features[0].data.as_ref().unwrap()));
        assert!(!shm.is_cached("uuid:nem-live"));
    }

    #[tokio::test]
    async fn http_and_data_url_content_hits_skip_decode_across_modalities() {
        use llm_multimodal::{FrameSampling, TransparencyPolicy};
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::{
            QWEN3_IMAGE_PAD_ID, QWEN3_VIDEO_PAD_ID, muse_spark_info, qwen3_vl_info,
        };

        // Image: CompositeOverWhite (Qwen3-VL) over HTTP + data URL, and KeepAlpha mismatch.
        {
            let shm = test_shm_cache();
            let info = with_local_http_connector(qwen3_vl_info());
            assert_eq!(
                info.image_transparency(),
                TransparencyPolicy::CompositeOverWhite
            );

            let key = format!(
                "content:{}",
                llm_multimodal::hasher::hash_image_with_transparency(
                    INVALID_MEDIA_BYTES,
                    None,
                    TransparencyPolicy::CompositeOverWhite,
                )
            );
            let sent = seed_cached(
                &shm,
                &key,
                Modality::Image,
                "<|image_pad|>",
                QWEN3_IMAGE_PAD_ID as i32,
                7,
            );
            let (url, server) = one_shot_http_server(INVALID_MEDIA_BYTES).await;
            for part in [
                image_url(url, None),
                image_url(
                    format!("data:image/png;base64,{INVALID_MEDIA_BASE64}"),
                    None,
                ),
            ] {
                let mut tokens = vec![1, QWEN3_IMAGE_PAD_ID, 2];
                let features = info
                    .prepare_multimodal(
                        vec![part],
                        &mut tokens,
                        ModelDtype::Float32,
                        None,
                        Some(&shm),
                    )
                    .await
                    .expect("CompositeOverWhite content hit must skip decode");
                assert_eq!(
                    address_of(features[0].data.as_ref().unwrap()),
                    address_of(&sent)
                );
                assert_eq!(features[0].mm_hash.as_deref(), Some(key.as_str()));
            }
            assert_eq!(server.await.unwrap(), 1);

            // A KeepAlpha-hashed entry must NOT hit a CompositeOverWhite model.
            let shm_wrong = test_shm_cache();
            let wrong_key = format!(
                "content:{}",
                llm_multimodal::hasher::hash_image_with_transparency(
                    INVALID_MEDIA_BYTES,
                    None,
                    TransparencyPolicy::KeepAlpha,
                )
            );
            seed_cached(
                &shm_wrong,
                &wrong_key,
                Modality::Image,
                "<|image_pad|>",
                QWEN3_IMAGE_PAD_ID as i32,
                8,
            );
            let (url, server) = one_shot_http_server(INVALID_MEDIA_BYTES).await;
            let mut tokens = vec![1, QWEN3_IMAGE_PAD_ID, 2];
            let err = info
                .prepare_multimodal(
                    vec![image_url(url, None)],
                    &mut tokens,
                    ModelDtype::Float32,
                    None,
                    Some(&shm_wrong),
                )
                .await
                .unwrap_err();
            assert_eq!(server.await.unwrap(), 1);
            assert!(err.kind().is_invalid_request());
        }

        // Image: KeepAlpha (Kimi-K3) over HTTP.
        {
            let shm = test_shm_cache();
            let info = with_local_http_connector(kimi_k3_info());
            assert_eq!(info.image_transparency(), TransparencyPolicy::KeepAlpha);

            let key = format!(
                "content:{}",
                llm_multimodal::hasher::hash_image_with_transparency(
                    INVALID_MEDIA_BYTES,
                    None,
                    TransparencyPolicy::KeepAlpha,
                )
            );
            let sent = seed_cached(&shm, &key, Modality::Image, "<|media_pad|>", 163_605, 11);
            let (url, server) = one_shot_http_server(INVALID_MEDIA_BYTES).await;
            let mut tokens = vec![1, 163_605, 2];
            let features = info
                .prepare_multimodal(
                    vec![image_url(url, None)],
                    &mut tokens,
                    ModelDtype::Float32,
                    None,
                    Some(&shm),
                )
                .await
                .expect("KeepAlpha content hit must skip decode");
            assert_eq!(server.await.unwrap(), 1);
            assert_eq!(
                address_of(features[0].data.as_ref().unwrap()),
                address_of(&sent)
            );
        }

        // Audio over HTTP.
        {
            let shm = test_shm_cache();
            let info = with_local_http_connector(muse_spark_info());
            let key = format!(
                "content:{}",
                llm_multimodal::hasher::hash_audio(INVALID_MEDIA_BYTES)
            );
            let sent = seed_cached(&shm, &key, Modality::Audio, "<|audio|>", 200_038, 13);
            let (url, server) = one_shot_http_server(INVALID_MEDIA_BYTES).await;
            let mut tokens = vec![1, 200_038, 2];
            let features = info
                .prepare_multimodal(
                    vec![audio_url(url, None)],
                    &mut tokens,
                    ModelDtype::Float32,
                    None,
                    Some(&shm),
                )
                .await
                .expect("audio content hit must skip decode");
            assert_eq!(server.await.unwrap(), 1);
            assert_eq!(
                address_of(features[0].data.as_ref().unwrap()),
                address_of(&sent)
            );
        }

        // Video with custom fps and model FrameSampling (Qwen3-VL uses EvenRounded).
        {
            let shm = test_shm_cache();
            let info = with_local_http_connector(qwen3_vl_info());
            let key = format!(
                "content:{}",
                llm_multimodal::hasher::hash_video_with_sampling(
                    INVALID_MEDIA_BYTES,
                    1.0,
                    None,
                    FrameSampling::EvenRounded,
                )
            );
            let sent = seed_cached(
                &shm,
                &key,
                Modality::Video,
                "<|video_pad|>",
                QWEN3_VIDEO_PAD_ID as i32,
                17,
            );
            let (url, server) = one_shot_http_server(INVALID_MEDIA_BYTES).await;
            let mut tokens = vec![1, QWEN3_VIDEO_PAD_ID, 2];
            let features = info
                .prepare_multimodal(
                    vec![video_url(url, None, Some(1.0))],
                    &mut tokens,
                    ModelDtype::Float32,
                    None,
                    Some(&shm),
                )
                .await
                .expect("video content hit must skip decode");
            assert_eq!(server.await.unwrap(), 1);
            assert_eq!(
                address_of(features[0].data.as_ref().unwrap()),
                address_of(&sent)
            );
        }
    }

    #[tokio::test]
    async fn video_fps_scopes_uuid_and_validates_sampling_before_cache_lookup() {
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::{QWEN3_VIDEO_PAD_ID, nemotron_omni_info, qwen3_vl_info};

        let shm = test_shm_cache();
        let info = qwen3_vl_info();
        let sent = seed_cached(
            &shm,
            "uuid:clip@fps=1",
            Modality::Video,
            "<|video_pad|>",
            QWEN3_VIDEO_PAD_ID as i32,
            31,
        );

        let mut tokens = vec![1, QWEN3_VIDEO_PAD_ID, 2];
        let features = info
            .prepare_multimodal(
                vec![video_url("", Some("clip"), Some(1.0))],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .expect("video_fps-scoped UUID must hit");
        assert_eq!(
            address_of(features[0].data.as_ref().unwrap()),
            address_of(&sent)
        );
        assert_eq!(features[0].mm_hash.as_deref(), Some("uuid:clip@fps=1"));

        let mut tokens = vec![1, QWEN3_VIDEO_PAD_ID, 2];
        let err = info
            .prepare_multimodal(
                vec![video_url("", Some("clip"), Some(2.0))],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap_err();
        assert!(err.kind().is_invalid_request());
        assert_eq!(
            err.to_report_string(),
            "Cache miss for video at index 0 but data is not provided."
        );

        // Fixed-frame (`FrameSampling::UpTo`) models reject video fps before cache lookup.
        let mut tokens = vec![11, 1030, 12];
        let err = nemotron_omni_info()
            .prepare_multimodal(
                vec![video_url("", Some("clip"), Some(1.0))],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            crate::error::Error::UnsupportedMultimodalContent(_)
        ));
    }

    #[tokio::test]
    async fn mixed_uuid_hit_content_hit_cold_miss_and_cold_dup_preserve_order() {
        use llm_multimodal::TransparencyPolicy;
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::{QWEN3_IMAGE_PAD_ID, qwen3_vl_info};

        let shm = test_shm_cache();
        let info = qwen3_vl_info();
        let uuid_sent = seed_cached(
            &shm,
            "uuid:slot-0",
            Modality::Image,
            "<|image_pad|>",
            QWEN3_IMAGE_PAD_ID as i32,
            100,
        );
        let content_key = format!(
            "content:{}",
            llm_multimodal::hasher::hash_image_with_transparency(
                INVALID_MEDIA_BYTES,
                None,
                TransparencyPolicy::CompositeOverWhite,
            )
        );
        let content_sent = seed_cached(
            &shm,
            &content_key,
            Modality::Image,
            "<|image_pad|>",
            QWEN3_IMAGE_PAD_ID as i32,
            200,
        );

        let cold_png = format!("data:image/png;base64,{TEST_PNG_BASE64}");
        let mut tokens = vec![
            1,
            QWEN3_IMAGE_PAD_ID,
            2,
            QWEN3_IMAGE_PAD_ID,
            3,
            QWEN3_IMAGE_PAD_ID,
            4,
            QWEN3_IMAGE_PAD_ID,
            5,
        ];
        let features = info
            .prepare_multimodal(
                vec![
                    image_url("", Some("slot-0")),
                    image_url(
                        format!("data:image/png;base64,{INVALID_MEDIA_BASE64}"),
                        None,
                    ),
                    image_url(cold_png.clone(), None),
                    image_url(cold_png.clone(), None),
                ],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap();

        assert_eq!(features.len(), 4);
        assert_eq!(features[0].mm_hash.as_deref(), Some("uuid:slot-0"));
        assert_eq!(
            address_of(features[0].data.as_ref().unwrap()),
            address_of(&uuid_sent)
        );
        assert_eq!(features[1].mm_hash.as_deref(), Some(content_key.as_str()));
        assert_eq!(
            address_of(features[1].data.as_ref().unwrap()),
            address_of(&content_sent)
        );
        assert!(features[2].mm_hash.as_deref().unwrap().starts_with("content:"));
        assert_eq!(features[2].mm_hash, features[3].mm_hash);
        assert_eq!(features[2].data, features[3].data);
        assert!(is_address_item(features[2].data.as_ref().unwrap()));

        // A new UUID with the same PNG bytes must NOT fall back to `content:{hash}`.
        let mut tokens = vec![1, QWEN3_IMAGE_PAD_ID, 2];
        let [uuid_feat] = info
            .prepare_multimodal(
                vec![image_url(cold_png, Some("fresh-uuid"))],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap()
            .try_into()
            .unwrap();
        assert_eq!(uuid_feat.mm_hash.as_deref(), Some("uuid:fresh-uuid"));
        assert_ne!(
            address_of(uuid_feat.data.as_ref().unwrap()),
            address_of(features[2].data.as_ref().unwrap())
        );
    }

    #[tokio::test]
    async fn empty_input_audio_with_uuid_is_uuid_only_reference() {
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::muse_spark_info;
        use super::super::{InputAudioFormat, extract_media_parts};
        use crate::request::{ChatContentPart, ChatMessage, ChatRequest};

        let request = ChatRequest {
            messages: vec![ChatMessage::user(vec![
                ChatContentPart::InputAudio {
                    data: String::new(),
                    format: Some(InputAudioFormat::Wav),
                    uuid: Some("aud-uuid".to_string()),
                },
                ChatContentPart::InputAudio {
                    data: String::new(),
                    format: Some(InputAudioFormat::Wav),
                    uuid: None,
                },
            ])],
            ..ChatRequest::for_test()
        };
        let parts = extract_media_parts(&request, None).unwrap();
        assert_eq!(parts.len(), 2);
        match &parts[0] {
            llm_multimodal::MediaContentPart::AudioUrl { url, uuid } => {
                assert!(url.is_empty());
                assert_eq!(uuid.as_deref(), Some("aud-uuid"));
            }
            other => panic!("expected AudioUrl, got {other:?}"),
        }
        match &parts[1] {
            llm_multimodal::MediaContentPart::AudioUrl { url, uuid } => {
                assert_eq!(url.as_str(), "data:audio/wav;base64,");
                assert_eq!(*uuid, None);
            }
            other => panic!("expected AudioUrl, got {other:?}"),
        }

        let shm = test_shm_cache();
        let info = muse_spark_info();
        let mut tokens = vec![1, 200_038, 2];
        let err = info
            .prepare_multimodal(
                vec![parts[0].clone()],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap_err();
        assert!(err.kind().is_invalid_request());
        assert_eq!(
            err.to_report_string(),
            "Cache miss for audio at index 0 but data is not provided."
        );

        let sent = seed_cached(
            &shm,
            "uuid:aud-uuid",
            Modality::Audio,
            "<|audio|>",
            200_038,
            42,
        );
        let mut tokens = vec![1, 200_038, 2];
        let features = info
            .prepare_multimodal(
                vec![parts[0].clone()],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&shm),
            )
            .await
            .unwrap();
        assert_eq!(
            address_of(features[0].data.as_ref().unwrap()),
            address_of(&sent)
        );
    }

    /// If a warm UUID entry is cleared/evicted between `fetch_raw_media`'s
    /// read-only `is_cached` check and `prepare_media`'s `get_cached`, a
    /// content-backed item falls back to fetching+decoding while a UUID-only
    /// item returns 400.
    #[tokio::test]
    async fn deferred_uuid_evicted_before_prepare_falls_back_or_rejects() {
        use vllm_engine_core_client::protocol::dtype::ModelDtype;

        use super::super::tests::{QWEN3_IMAGE_PAD_ID, qwen3_vl_info};

        let shm = test_shm_cache();
        let info = qwen3_vl_info();
        seed_cached(
            &shm,
            "uuid:evict-me",
            Modality::Image,
            "<|image_pad|>",
            QWEN3_IMAGE_PAD_ID as i32,
            1,
        );

        // Content-backed deferred UUID: evicted before `prepare_images` -> falls back cleanly.
        let fetched = info
            .fetch_raw_media(
                vec![image_url(
                    format!("data:image/png;base64,{TEST_PNG_BASE64}"),
                    Some("evict-me"),
                )],
                Some(&shm),
            )
            .await
            .unwrap();
        shm.clear();
        let prepared = info
            .prepare_images(
                fetched.images,
                ModelDtype::Float32,
                llm_multimodal::VisionPreprocessingContext::default(),
                Some(&shm),
            )
            .await
            .expect("evicted content-backed deferred UUID must fall back to fetch+decode");
        assert_eq!(prepared.items[0].mm_hash, "uuid:evict-me");
        assert!(is_address_item(&prepared.items[0].data));

        // UUID-only deferred item: evicted before `prepare_images` -> returns 400.
        let fetched = info
            .fetch_raw_media(vec![image_url("", Some("evict-me"))], Some(&shm))
            .await
            .unwrap();
        shm.clear();
        let err = info
            .prepare_images(
                fetched.images,
                ModelDtype::Float32,
                llm_multimodal::VisionPreprocessingContext::default(),
                Some(&shm),
            )
            .await
            .err()
            .expect("evicted UUID-only deferred item must fail with 400");
        assert!(err.kind().is_invalid_request());
        assert_eq!(
            err.to_report_string(),
            "Cache miss for image at index 0 but data is not provided."
        );
    }
}
