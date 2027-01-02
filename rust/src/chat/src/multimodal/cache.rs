// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prepare multimodal items using the SHM processor cache and in-flight coalescing.

use std::collections::{HashMap, hash_map::Entry};
use std::future::Future;
use std::sync::{Arc, Mutex};

use itertools::izip;
use llm_multimodal::{Modality, PromptReplacement};
use tokio::sync::watch;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
#[cfg(test)]
use vllm_engine_core_client::protocol::multimodal::MmKwargsItem;

#[cfg(test)]
use super::MmProcessorCache;
use super::{
    MmCacheItem, MmCachePins, MultimodalModelInfo, PreparedItem, PreparedMedia, ResolvedPlaceholder,
};
use crate::error::Result;

type InFlightKey = (Modality, u8, String);
type InFlightValue = Option<Arc<MmCacheItem>>;

fn in_flight_key(modality: Modality, dtype: ModelDtype, key: String) -> InFlightKey {
    let dtype_id = match dtype {
        ModelDtype::Float16 => 0,
        ModelDtype::BFloat16 => 1,
        ModelDtype::Float32 => 2,
    };
    (modality, dtype_id, key)
}

/// Coalesces concurrent requests that miss on the same `content:` media item.
#[derive(Default)]
pub(super) struct InFlightMedia {
    entries: Mutex<HashMap<InFlightKey, watch::Sender<InFlightValue>>>,
}

enum ClaimResult {
    Leader(InFlightClaim),
    Follower(watch::Receiver<InFlightValue>),
}

struct InFlightClaim {
    in_flight: Arc<InFlightMedia>,
    key: InFlightKey,
    tx: Option<watch::Sender<InFlightValue>>,
}

impl InFlightMedia {
    fn claim_or_subscribe(self: &Arc<Self>, key: InFlightKey) -> ClaimResult {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        match entries.entry(key.clone()) {
            Entry::Occupied(entry) => ClaimResult::Follower(entry.get().subscribe()),
            Entry::Vacant(entry) => {
                let (tx, _rx) = watch::channel(None);
                entry.insert(tx.clone());
                ClaimResult::Leader(InFlightClaim {
                    in_flight: Arc::clone(self),
                    key,
                    tx: Some(tx),
                })
            }
        }
    }

    fn remove(&self, key: &InFlightKey) {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).remove(key);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    #[cfg(test)]
    fn receiver_count(&self, modality: Modality, dtype: ModelDtype, key: &str) -> usize {
        let key = in_flight_key(modality, dtype, key.to_owned());
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map_or(0, watch::Sender::receiver_count)
    }
}

impl InFlightClaim {
    fn has_followers(&self) -> bool {
        self.tx.as_ref().is_some_and(|tx| tx.receiver_count() > 0)
    }

    fn complete(mut self, make_item: impl FnOnce() -> Option<Arc<MmCacheItem>>) {
        if let Some(tx) = self.tx.take() {
            self.in_flight.remove(&self.key);
            if tx.receiver_count() > 0
                && let Some(item) = make_item()
            {
                let _ = tx.send(Some(item));
            }
        }
    }
}

impl Drop for InFlightClaim {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            self.in_flight.remove(&self.key);
            drop(tx);
        }
    }
}

fn fill_slots(
    key: String,
    MmCacheItem { data, replacement }: MmCacheItem,
    indices: &[usize],
    slots: &mut [Option<(Arc<PromptReplacement>, PreparedItem)>],
) {
    let item = PreparedItem { data, mm_hash: key };
    let (&first, rest) = indices.split_first().expect("non-empty indices");
    for &index in rest {
        slots[index] = Some((Arc::clone(&replacement), item.clone()));
    }
    slots[first] = Some((replacement, item));
}

fn try_fill_shm_hit(
    cache: &MmCachePins,
    key: &str,
    indices: &[usize],
    slots: &mut [Option<(Arc<PromptReplacement>, PreparedItem)>],
) -> bool {
    let Some(entry) = cache.get_cached(key) else {
        return false;
    };
    fill_slots(key.to_owned(), entry, indices, slots);
    true
}

fn store_and_fill_slots(
    cache: Option<&MmCachePins>,
    key: String,
    entry: MmCacheItem,
    indices: &[usize],
    slots: &mut [Option<(Arc<PromptReplacement>, PreparedItem)>],
) -> usize {
    let (entry, repeated_hits) = match cache {
        Some(cache) => {
            let stored = cache.put_or_inline(&key, entry);
            // As in Python, a repeated item hits the first one's entry,
            // unless that one could not be cached.
            let repeated_hits = if indices.len() > 1 && cache.is_cached(&key) {
                indices.len() - 1
            } else {
                0
            };
            (stored, repeated_hits)
        }
        None => (entry, 0),
    };
    fill_slots(key, entry, indices, slots);
    repeated_hits
}

impl MultimodalModelInfo {
    /// Nemotron-H Omni's image resolution depends on the request token budget,
    /// which the cache key does not include.
    // TODO: use a processor capability flag once llm-multimodal exposes one.
    fn is_item_cacheable(&self, modality: Modality) -> bool {
        !(modality == Modality::Image
            && self.image.as_ref().is_some_and(|image| {
                matches!(image.spec.raw.name(), "nemotron_omni" | "nemotron_vl")
            }))
    }

    pub(super) fn mm_cache_for<'a>(
        &self,
        modality: Modality,
        cache: Option<&'a MmCachePins>,
    ) -> Option<&'a MmCachePins> {
        self.is_item_cacheable(modality).then_some(cache?)
    }

    /// Prepare one modality in request order, computing only cache misses and
    /// coalescing concurrent identical `content:` items across requests.
    pub(super) async fn prepare_media<Source, Fut>(
        &self,
        modality: Modality,
        placeholder: &ResolvedPlaceholder,
        sources: Vec<(Source, String)>,
        model_dtype: ModelDtype,
        mm_cache: Option<&MmCachePins>,
        mut compute: impl FnMut(Vec<(Source, String)>) -> Fut,
    ) -> Result<PreparedMedia>
    where
        Fut: Future<Output = Result<(Vec<PromptReplacement>, Vec<PreparedItem>)>>,
    {
        if !self.is_item_cacheable(modality) {
            let (replacements, items) = compute(sources).await?;
            return Ok(PreparedMedia::from_preprocessed(
                modality,
                placeholder.clone(),
                replacements,
                items,
            ));
        }

        let cache = self.mm_cache_for(modality, mm_cache);
        let count = sources.len();
        let mut hits = 0usize;
        let mut slots = vec![None; count];
        let mut remaining: Vec<_> = sources
            .into_iter()
            .enumerate()
            .map(|(i, (media, key))| (vec![i], media, key))
            .collect();

        while !remaining.is_empty() {
            let mut pending = Vec::new();
            let mut pending_meta: Vec<(Vec<usize>, Option<InFlightClaim>)> = Vec::new();
            let mut local_leaders = HashMap::<String, usize>::new();
            let mut awaited: Vec<(Vec<usize>, Source, String, watch::Receiver<InFlightValue>)> =
                Vec::new();
            let mut local_awaited = HashMap::<String, usize>::new();

            for (indices, media, key) in remaining {
                if let Some(cache) = cache
                    && try_fill_shm_hit(cache, &key, &indices, &mut slots)
                {
                    hits += indices.len();
                    continue;
                }
                // Only content-addressed keys can be deduplicated or coalesced.
                if key.starts_with("content:") {
                    if let Some(&idx) = local_leaders.get(&key) {
                        pending_meta[idx].0.extend(indices);
                        continue;
                    }
                    if let Some(&idx) = local_awaited.get(&key) {
                        awaited[idx].0.extend(indices);
                        continue;
                    }
                    let if_key = in_flight_key(modality, model_dtype, key.clone());
                    match self.in_flight.claim_or_subscribe(if_key) {
                        ClaimResult::Follower(rx) => {
                            local_awaited.insert(key.clone(), awaited.len());
                            awaited.push((indices, media, key, rx));
                            continue;
                        }
                        ClaimResult::Leader(claim) => {
                            if let Some(cache) = cache
                                && try_fill_shm_hit(cache, &key, &indices, &mut slots)
                            {
                                hits += indices.len();
                                drop(claim);
                                continue;
                            }
                            local_leaders.insert(key.clone(), pending.len());
                            pending.push((media, key));
                            pending_meta.push((indices, Some(claim)));
                            continue;
                        }
                    }
                }
                pending.push((media, key));
                pending_meta.push((indices, None));
            }

            // Compute and publish all leader items before awaiting followers
            // so overlapping batches cannot deadlock.
            if !pending.is_empty() {
                let (replacements, items) = compute(pending).await?;
                for ((indices, claim), replacement, item) in
                    izip!(pending_meta, replacements, items)
                {
                    let entry = MmCacheItem {
                        data: item.data,
                        replacement: Arc::new(replacement),
                    };
                    let clone_entry = |entry: &MmCacheItem| {
                        Arc::new(MmCacheItem {
                            data: entry.data.clone(),
                            replacement: Arc::clone(&entry.replacement),
                        })
                    };
                    if cache.is_some() {
                        let published = claim
                            .as_ref()
                            .filter(|c| c.has_followers())
                            .map(|_| clone_entry(&entry));
                        hits +=
                            store_and_fill_slots(cache, item.mm_hash, entry, &indices, &mut slots);
                        if let Some(claim) = claim {
                            claim.complete(|| published);
                        }
                    } else {
                        if let Some(claim) = claim {
                            claim.complete(|| Some(clone_entry(&entry)));
                        }
                        store_and_fill_slots(None, item.mm_hash, entry, &indices, &mut slots);
                    }
                }
            }

            remaining = Vec::new();
            if !awaited.is_empty() {
                let results = futures::future::join_all(awaited.into_iter().map(
                    |(indices, media, key, mut rx)| async move {
                        let done = rx.wait_for(Option::is_some).await.ok().and_then(|v| v.clone());
                        (indices, media, key, done)
                    },
                ))
                .await;

                for (indices, media, key, done) in results {
                    let Some(done) = done else {
                        remaining.push((indices, media, key));
                        continue;
                    };
                    if let Some(cache) = cache
                        && try_fill_shm_hit(cache, &key, &indices, &mut slots)
                    {
                        hits += indices.len();
                        continue;
                    }
                    let entry = MmCacheItem {
                        data: done.data.clone(),
                        replacement: Arc::clone(&done.replacement),
                    };
                    hits += store_and_fill_slots(cache, key, entry, &indices, &mut slots);
                }
            }
        }
        // Like Python, count only media that was prepared successfully.
        if let Some(cache) = cache {
            cache.record_lookups(count, hits);
        }
        let (replacements, items) =
            slots.into_iter().map(|s| s.expect("one result per media item")).unzip();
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
    use std::assert_matches;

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
                ModelDtype::Float32,
                Some(&pins),
                |misses| async move {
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
                ModelDtype::Float32,
                Some(&cache.pins()),
                |_| async move { Err(crate::Error::Multimodal("undecodable image".to_string())) },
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
        assert_matches!(
            &parts[0],
            MediaContentPart::AudioUrl { url, uuid }
                if url.is_empty() && uuid.as_deref() == Some("aud-uuid")
        );
        assert_matches!(
            &parts[1],
            MediaContentPart::AudioUrl { url, uuid }
                if url.as_str() == "data:audio/wav;base64," && uuid.is_none()
        );
    }

    fn fake_results(misses: Vec<(i64, String)>) -> (Vec<PromptReplacement>, Vec<PreparedItem>) {
        misses
            .into_iter()
            .map(|(v, mm_hash)| {
                (
                    test_replacement(),
                    PreparedItem {
                        data: test_item(v),
                        mm_hash,
                    },
                )
            })
            .unzip()
    }

    async fn wait_subscribers(info: &MultimodalModelInfo, dtype: ModelDtype, key: &str, n: usize) {
        while info.in_flight.receiver_count(Modality::Image, dtype, key) < n {
            tokio::task::yield_now().await;
        }
    }

    struct Gate {
        entered: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        release: tokio::sync::Notify,
    }

    impl Gate {
        fn new() -> (Arc<Self>, tokio::sync::oneshot::Receiver<()>) {
            let (tx, rx) = tokio::sync::oneshot::channel();
            (
                Arc::new(Self {
                    entered: Mutex::new(Some(tx)),
                    release: Default::default(),
                }),
                rx,
            )
        }
        fn signal(&self) {
            if let Some(tx) = self.entered.lock().unwrap().take() {
                let _ = tx.send(());
            }
        }
        async fn enter(&self) {
            self.signal();
            self.release.notified().await;
        }
    }

    async fn prepare_fake<Fut>(
        info: &MultimodalModelInfo,
        sources: Vec<(i64, &str)>,
        dtype: ModelDtype,
        cache: Option<&MmCachePins>,
        compute: impl FnMut(Vec<(i64, String)>) -> Fut,
    ) -> Result<PreparedMedia>
    where
        Fut: Future<Output = Result<(Vec<PromptReplacement>, Vec<PreparedItem>)>>,
    {
        let placeholder = &info.image.as_ref().unwrap().placeholder;
        let sources = sources.into_iter().map(|(v, k)| (v, k.to_owned())).collect();
        info.prepare_media(Modality::Image, placeholder, sources, dtype, cache, compute)
            .await
    }

    fn spawn_gated(
        info: &Arc<MultimodalModelInfo>,
        sources: Vec<(i64, &'static str)>,
        dtype: ModelDtype,
        cache: Option<Arc<MmProcessorCache>>,
        expected_misses: Option<usize>,
        calls: Option<Arc<std::sync::atomic::AtomicUsize>>,
        gate: &Arc<Gate>,
    ) -> tokio::task::JoinHandle<PreparedMedia> {
        let (info, gate) = (Arc::clone(info), Arc::clone(gate));
        tokio::spawn(async move {
            let pins = cache.as_ref().map(|c| c.pins());
            prepare_fake(&info, sources, dtype, pins.as_ref(), |m| {
                let (gate, calls) = (Arc::clone(&gate), calls.clone());
                async move {
                    if let Some(c) = calls {
                        c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    }
                    if let Some(n) = expected_misses {
                        assert_eq!(m.len(), n);
                    }
                    gate.enter().await;
                    Ok(fake_results(m))
                }
            })
            .await
            .unwrap()
        })
    }

    fn spawn_follower(
        info: &Arc<MultimodalModelInfo>,
        sources: Vec<(i64, &'static str)>,
        dtype: ModelDtype,
        cache: Option<Arc<MmProcessorCache>>,
        allow_compute: bool,
    ) -> tokio::task::JoinHandle<PreparedMedia> {
        let info = Arc::clone(info);
        tokio::spawn(async move {
            let pins = cache.as_ref().map(|c| c.pins());
            prepare_fake(&info, sources, dtype, pins.as_ref(), |m| async move {
                assert!(allow_compute, "follower must not recompute");
                Ok(fake_results(m))
            })
            .await
            .unwrap()
        })
    }

    #[tokio::test]
    async fn concurrent_content_requests_coalesce_without_shm_cache() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let info = Arc::new(qwen3_vl_info());
        let calls = Arc::new(AtomicUsize::new(0));
        let (gate, entered) = Gate::new();
        let srcs = || vec![(10, "content:a"), (20, "content:b"), (10, "content:a")];

        let leader = spawn_gated(
            &info,
            srcs(),
            ModelDtype::BFloat16,
            None,
            Some(2),
            Some(Arc::clone(&calls)),
            &gate,
        );
        entered.await.unwrap();
        assert_eq!(info.in_flight.len(), 2);

        let followers: Vec<_> = (0..7)
            .map(|_| spawn_follower(&info, srcs(), ModelDtype::BFloat16, None, false))
            .collect();
        wait_subscribers(&info, ModelDtype::BFloat16, "content:a", 7).await;
        gate.release.notify_one();

        let leader_res = leader.await.unwrap();
        for f in followers {
            let res = f.await.unwrap();
            assert_eq!(
                res.items.iter().map(|i| &i.data).collect::<Vec<_>>(),
                vec![&test_item(10), &test_item(20), &test_item(10)]
            );
            assert!(Arc::ptr_eq(
                &res.replacements[0],
                &leader_res.replacements[0]
            ));
            assert!(Arc::ptr_eq(&res.replacements[0], &res.replacements[2]));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(info.in_flight.len(), 0);
    }

    #[tokio::test]
    async fn concurrent_content_requests_coalesce_and_share_shm_addresses() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let info = Arc::new(qwen3_vl_info());
        let cache = test_shm_cache();
        let calls = Arc::new(AtomicUsize::new(0));
        let (gate, entered) = Gate::new();
        let srcs = || vec![(11, "content:shared"); 2];

        let leader = spawn_gated(
            &info,
            srcs(),
            ModelDtype::Float32,
            Some(Arc::clone(&cache)),
            Some(1),
            Some(Arc::clone(&calls)),
            &gate,
        );
        entered.await.unwrap();

        let followers: Vec<_> = (0..3)
            .map(|_| {
                spawn_follower(
                    &info,
                    srcs(),
                    ModelDtype::Float32,
                    Some(Arc::clone(&cache)),
                    false,
                )
            })
            .collect();
        wait_subscribers(&info, ModelDtype::Float32, "content:shared", 3).await;
        gate.release.notify_one();

        let leader_res = leader.await.unwrap();
        let expected_addr = address_of(&leader_res.items[0].data);
        assert!(is_address_item(&leader_res.items[0].data));
        assert_eq!(address_of(&leader_res.items[1].data), expected_addr);
        for f in followers {
            for item in &f.await.unwrap().items {
                assert!(is_address_item(&item.data));
                assert_eq!(address_of(&item.data), expected_addr);
            }
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.cached_len(), 1);
        assert_eq!(info.in_flight.len(), 0);
    }

    #[tokio::test]
    async fn overlapping_concurrent_batches_do_not_deadlock() {
        let info = Arc::new(qwen3_vl_info());
        let (a_gate, a_entered) = Gate::new();
        let (b_gate, b_done) = Gate::new();

        let req1 = spawn_gated(
            &info,
            vec![(1, "content:a")],
            ModelDtype::Float32,
            None,
            None,
            None,
            &a_gate,
        );
        a_entered.await.unwrap();

        let req2 = {
            let (info, b_gate) = (Arc::clone(&info), Arc::clone(&b_gate));
            tokio::spawn(async move {
                prepare_fake(
                    &info,
                    vec![(1, "content:a"), (2, "content:b")],
                    ModelDtype::Float32,
                    None,
                    |m| {
                        let b_gate = Arc::clone(&b_gate);
                        async move {
                            assert_eq!(m.len(), 1);
                            assert_eq!(m[0].1, "content:b");
                            b_gate.signal();
                            Ok(fake_results(m))
                        }
                    },
                )
                .await
                .unwrap()
            })
        };

        // `content:b` must complete while `content:a` is still blocked.
        b_done.await.unwrap();
        a_gate.release.notify_one();
        let (r1, r2) = (req1.await.unwrap(), req2.await.unwrap());
        assert_eq!(r1.items[0].data, test_item(1));
        assert_eq!(r2.items[0].data, test_item(1));
        assert_eq!(r2.items[1].data, test_item(2));
        assert_eq!(info.in_flight.len(), 0);
    }

    #[tokio::test]
    async fn follower_recovers_when_leader_is_cancelled_or_errors() {
        let info = Arc::new(qwen3_vl_info());

        // Case 1: cancelled leader releases its claim so follower retries.
        let (gate, entered) = Gate::new();
        let leader = {
            let (info, gate) = (Arc::clone(&info), Arc::clone(&gate));
            tokio::spawn(async move {
                prepare_fake(
                    &info,
                    vec![(7, "content:cancel")],
                    ModelDtype::Float32,
                    None,
                    |_| {
                        let gate = Arc::clone(&gate);
                        async move {
                            gate.signal();
                            std::future::pending().await
                        }
                    },
                )
                .await
            })
        };
        entered.await.unwrap();
        let follower = spawn_follower(
            &info,
            vec![(7, "content:cancel")],
            ModelDtype::Float32,
            None,
            true,
        );
        wait_subscribers(&info, ModelDtype::Float32, "content:cancel", 1).await;
        leader.abort();
        let _ = leader.await;
        assert_eq!(follower.await.unwrap().items[0].data, test_item(7));
        assert_eq!(info.in_flight.len(), 0);

        // Case 2: failing leader (bad sibling) does not poison follower's good key.
        let (gate, entered) = Gate::new();
        let failing = {
            let (info, gate) = (Arc::clone(&info), Arc::clone(&gate));
            tokio::spawn(async move {
                prepare_fake(
                    &info,
                    vec![(9, "content:good"), (0, "content:bad")],
                    ModelDtype::Float32,
                    None,
                    |_| {
                        let gate = Arc::clone(&gate);
                        async move {
                            gate.enter().await;
                            Err(crate::error::Error::Multimodal("bad sibling".to_owned()))
                        }
                    },
                )
                .await
            })
        };
        entered.await.unwrap();
        let follower = spawn_follower(
            &info,
            vec![(9, "content:good")],
            ModelDtype::Float32,
            None,
            true,
        );
        wait_subscribers(&info, ModelDtype::Float32, "content:good", 1).await;
        gate.release.notify_one();
        assert!(failing.await.unwrap().is_err());
        assert_eq!(follower.await.unwrap().items[0].data, test_item(9));
        assert_eq!(info.in_flight.len(), 0);
    }

    #[tokio::test]
    async fn uuid_and_nemotron_items_do_not_coalesce_across_requests() {
        let qwen = Arc::new(qwen3_vl_info());
        let (gate, entered) = Gate::new();
        let first = spawn_gated(
            &qwen,
            vec![(1, "uuid:same")],
            ModelDtype::Float32,
            None,
            None,
            None,
            &gate,
        );
        entered.await.unwrap();
        assert_eq!(qwen.in_flight.len(), 0);
        let second = prepare_fake(
            &qwen,
            vec![(2, "uuid:same")],
            ModelDtype::Float32,
            None,
            |m| async move { Ok(fake_results(m)) },
        )
        .await
        .unwrap();
        assert_eq!(second.items[0].data, test_item(2));
        gate.release.notify_one();
        assert_eq!(first.await.unwrap().items[0].data, test_item(1));

        let nem = nemotron_omni_info();
        let res = prepare_fake(
            &nem,
            vec![(1, "content:nem"), (2, "content:nem")],
            ModelDtype::Float32,
            None,
            |m| async move {
                assert_eq!(m.len(), 2);
                Ok(fake_results(m))
            },
        )
        .await
        .unwrap();
        assert_eq!(res.items[0].data, test_item(1));
        assert_eq!(res.items[1].data, test_item(2));
    }
}
