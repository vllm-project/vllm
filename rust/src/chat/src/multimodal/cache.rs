// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prepare multimodal items using the SHM processor cache and cross-request
//! in-flight coalescing.

use std::collections::{HashMap, hash_map::Entry};
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use itertools::izip;
use llm_multimodal::{Modality, PromptReplacement};
use tokio::sync::watch;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::MmKwargsItem;

use super::{
    MmCacheItem, MmProcessorCache, MultimodalModelInfo, PreparedItem, PreparedMedia,
    ResolvedPlaceholder,
};
use crate::error::Result;

/// Identifies one cross-request shareable multimodal item (`content:` key).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct InFlightKey {
    modality: Modality,
    dtype: u8,
    key: String,
}

impl InFlightKey {
    fn new(modality: Modality, model_dtype: ModelDtype, key: String) -> Self {
        let dtype = match model_dtype {
            ModelDtype::Float16 => 0,
            ModelDtype::BFloat16 => 1,
            ModelDtype::Float32 => 2,
        };
        Self {
            modality,
            dtype,
            key,
        }
    }
}

/// Prepared item published by the leader to concurrent followers.
///
/// Tensor payloads inside [`MmKwargsItem`] are backed by `bytes::Bytes`, so
/// cloning `data` for followers shares the underlying allocation in O(1).
struct CompletedItem {
    data: MmKwargsItem,
    replacement: Arc<PromptReplacement>,
}

type InFlightValue = Option<Arc<CompletedItem>>;

/// Coalesces concurrent requests that miss on the same `content:` media item.
///
/// Entries live only while the leader is actively preprocessing and are
/// removed unconditionally on completion, error, cancellation, or panic via
/// [`InFlightClaim`]'s `Drop` guard.
#[derive(Default)]
pub(super) struct InFlightMedia {
    entries: Mutex<HashMap<InFlightKey, watch::Sender<InFlightValue>>>,
}

enum ClaimResult {
    Leader(InFlightClaim),
    Follower(watch::Receiver<InFlightValue>),
}

/// RAII guard for one in-flight key owned by the leader request.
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
    fn receiver_count(&self, modality: Modality, model_dtype: ModelDtype, key: &str) -> usize {
        let key = InFlightKey::new(modality, model_dtype, key.to_owned());
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map_or(0, watch::Sender::receiver_count)
    }
}

impl InFlightClaim {
    /// Remove the entry from the in-flight table and publish the completed
    /// result to subscribed followers.
    ///
    /// When SHM caching is enabled, callers must invoke `put_or_inline` before
    /// `complete` so waking followers and subsequent arrivals observe the warm
    /// SHM entry immediately.
    fn complete(mut self, item: Arc<CompletedItem>) {
        if let Some(tx) = self.tx.take() {
            self.in_flight.remove(&self.key);
            let _ = tx.send(Some(item));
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

/// Fill as many occurrences of `key` as the SHM cache can serve, bumping the
/// writer flag once per placed slot. Returns `true` when every occurrence has
/// been placed.
fn drain_shm_hits(
    cache: &MmProcessorCache,
    key: &str,
    indices: &mut Vec<usize>,
    slots: &mut [Option<(Arc<PromptReplacement>, PreparedItem)>],
) -> bool {
    while let Some(&index) = indices.last() {
        let Some(MmCacheItem { data, replacement }) = cache.get_cached(key) else {
            return false;
        };
        indices.pop();
        slots[index] = Some((
            replacement,
            PreparedItem {
                data,
                mm_hash: key.to_owned(),
            },
        ));
    }
    true
}

/// Place a completed in-flight result into every `indices` slot, hitting SHM
/// when enabled (or populating SHM if the leader ran without it).
fn place_completed_item(
    cache: Option<&MmProcessorCache>,
    key: &str,
    completed: &CompletedItem,
    mut indices: Vec<usize>,
    slots: &mut [Option<(Arc<PromptReplacement>, PreparedItem)>],
) {
    if let Some(cache) = cache {
        if drain_shm_hits(cache, key, &mut indices, slots) {
            return;
        }
        let occurrences = NonZeroUsize::new(indices.len()).expect("non-empty remaining indices");
        let MmCacheItem { data, replacement } = cache.put_or_inline(
            key,
            MmCacheItem {
                data: completed.data.clone(),
                replacement: Arc::clone(&completed.replacement),
            },
            occurrences,
        );
        let item = PreparedItem {
            data,
            mm_hash: key.to_owned(),
        };
        for index in indices {
            slots[index] = Some((Arc::clone(&replacement), item.clone()));
        }
    } else {
        let item = PreparedItem {
            data: completed.data.clone(),
            mm_hash: key.to_owned(),
        };
        for index in indices {
            slots[index] = Some((Arc::clone(&completed.replacement), item.clone()));
        }
    }
}

impl MultimodalModelInfo {
    /// Whether items of `modality` are independent of batch composition and
    /// request token budget, and therefore safe to cache and coalesce by key.
    ///
    /// Nemotron-H Omni's image resolution depends on the request token budget
    /// and batch composition, which the cache key does not include.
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
        cache: Option<&'a MmProcessorCache>,
    ) -> Option<&'a MmProcessorCache> {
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
        mm_cache: Option<&MmProcessorCache>,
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
        let mut slots: Vec<Option<(Arc<PromptReplacement>, PreparedItem)>> = vec![None; count];

        let mut remaining: Vec<(Vec<usize>, Source, String)> = sources
            .into_iter()
            .enumerate()
            .map(|(index, (media, key))| (vec![index], media, key))
            .collect();

        while !remaining.is_empty() {
            let mut pending: Vec<(Source, String)> = Vec::new();
            let mut pending_meta: Vec<(Vec<usize>, Option<InFlightClaim>)> = Vec::new();
            let mut local_leaders: HashMap<String, usize> = HashMap::new();

            struct AwaitedItem<Source> {
                indices: Vec<usize>,
                media: Source,
                key: String,
                rx: watch::Receiver<InFlightValue>,
            }
            let mut awaited: Vec<AwaitedItem<Source>> = Vec::new();
            let mut local_awaited: HashMap<String, usize> = HashMap::new();

            for (mut indices, media, key) in remaining {
                if let Some(cache) = cache
                    && drain_shm_hits(cache, &key, &mut indices, &mut slots)
                {
                    continue;
                }

                // A client UUID can name different media within the same cold
                // batch or across concurrent requests, so only content-addressed
                // keys are deduplicated and coalesced.
                if key.starts_with("content:") {
                    if let Some(&leader_idx) = local_leaders.get(&key) {
                        pending_meta[leader_idx].0.extend(indices);
                        continue;
                    }
                    if let Some(&awaited_idx) = local_awaited.get(&key) {
                        awaited[awaited_idx].indices.extend(indices);
                        continue;
                    }

                    let in_flight_key = InFlightKey::new(modality, model_dtype, key.clone());
                    match self.in_flight.claim_or_subscribe(in_flight_key) {
                        ClaimResult::Follower(rx) => {
                            local_awaited.insert(key.clone(), awaited.len());
                            awaited.push(AwaitedItem {
                                indices,
                                media,
                                key,
                                rx,
                            });
                            continue;
                        }
                        ClaimResult::Leader(claim) => {
                            // Re-check SHM after claiming leadership so a race
                            // with a just-completed leader hits SHM instead of
                            // recomputing.
                            if let Some(cache) = cache
                                && drain_shm_hits(cache, &key, &mut indices, &mut slots)
                            {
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
            // so overlapping batches across requests can never deadlock.
            if !pending.is_empty() {
                let (replacements, items) = compute(pending).await?;
                for ((indices, claim), replacement, mut item) in
                    izip!(pending_meta, replacements, items)
                {
                    let replacement = Arc::new(replacement);
                    let completed = claim.as_ref().map(|_| {
                        Arc::new(CompletedItem {
                            data: item.data.clone(),
                            replacement: Arc::clone(&replacement),
                        })
                    });
                    let (replacement, item) = if let Some(cache) = cache {
                        let occurrences =
                            NonZeroUsize::new(indices.len()).expect("non-empty pending indices");
                        let MmCacheItem { data, replacement } = cache.put_or_inline(
                            &item.mm_hash,
                            MmCacheItem {
                                data: item.data,
                                replacement,
                            },
                            occurrences,
                        );
                        item.data = data;
                        (replacement, item)
                    } else {
                        (replacement, item)
                    };
                    if let (Some(claim), Some(completed)) = (claim, completed) {
                        claim.complete(completed);
                    }
                    let mut indices = indices.into_iter();
                    let first = indices.next().expect("non-empty pending indices");
                    for index in indices {
                        slots[index] = Some((Arc::clone(&replacement), item.clone()));
                    }
                    slots[first] = Some((replacement, item));
                }
            }

            remaining = Vec::new();
            if !awaited.is_empty() {
                let results =
                    futures::future::join_all(awaited.into_iter().map(|mut item| async move {
                        let completed = item
                            .rx
                            .wait_for(Option::is_some)
                            .await
                            .ok()
                            .and_then(|value| value.clone());
                        (item.indices, item.media, item.key, completed)
                    }))
                    .await;

                for (indices, media, key, completed) in results {
                    let Some(completed) = completed else {
                        remaining.push((indices, media, key));
                        continue;
                    };
                    place_completed_item(cache, &key, &completed, indices, &mut slots);
                }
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
                ModelDtype::Float32,
                Some(&cache),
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

    #[tokio::test]
    async fn concurrent_content_requests_coalesce_without_shm_cache() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::{Notify, oneshot};

        let info = Arc::new(qwen3_vl_info());
        let compute_calls = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = oneshot::channel();
        let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
        let release = Arc::new(Notify::new());

        let make_sources = || {
            vec![
                (10i64, "content:a".to_string()),
                (20i64, "content:b".to_string()),
                (10i64, "content:a".to_string()),
            ]
        };

        let leader = {
            let info = Arc::clone(&info);
            let compute_calls = Arc::clone(&compute_calls);
            let entered_tx = Arc::clone(&entered_tx);
            let release = Arc::clone(&release);
            tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    make_sources(),
                    ModelDtype::BFloat16,
                    None,
                    |misses| {
                        let compute_calls = Arc::clone(&compute_calls);
                        let entered_tx = Arc::clone(&entered_tx);
                        let release = Arc::clone(&release);
                        async move {
                            compute_calls.fetch_add(1, Ordering::SeqCst);
                            assert_eq!(misses.len(), 2, "within-request duplicates must dedup");
                            if let Some(tx) = entered_tx.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            release.notified().await;
                            Ok(misses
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
                                .unzip())
                        }
                    },
                )
                .await
                .unwrap()
            })
        };

        // Wait until the leader has claimed both keys and entered `compute`.
        entered_rx.await.unwrap();
        assert_eq!(info.in_flight.len(), 2);

        let mut followers = Vec::new();
        for _ in 0..7 {
            let info = Arc::clone(&info);
            let compute_calls = Arc::clone(&compute_calls);
            followers.push(tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    make_sources(),
                    ModelDtype::BFloat16,
                    None,
                    |_misses| {
                        let compute_calls = Arc::clone(&compute_calls);
                        async move {
                            compute_calls.fetch_add(1, Ordering::SeqCst);
                            panic!("follower must not run compute while leader succeeds");
                        }
                    },
                )
                .await
                .unwrap()
            }));
        }

        // Wait until every follower has subscribed before releasing the leader.
        while info
            .in_flight
            .receiver_count(Modality::Image, ModelDtype::BFloat16, "content:a")
            < 7
        {
            tokio::task::yield_now().await;
        }
        release.notify_one();

        let leader_res = leader.await.unwrap();
        for follower in followers {
            let res = follower.await.unwrap();
            assert_eq!(res.items.len(), 3);
            assert_eq!(res.items[0].data, test_item(10));
            assert_eq!(res.items[1].data, test_item(20));
            assert_eq!(res.items[2].data, test_item(10));
            assert!(Arc::ptr_eq(
                &res.replacements[0],
                &leader_res.replacements[0]
            ));
            assert!(Arc::ptr_eq(&res.replacements[0], &res.replacements[2]));
        }
        assert_eq!(compute_calls.load(Ordering::SeqCst), 1);
        assert_eq!(info.in_flight.len(), 0);
    }

    #[tokio::test]
    async fn concurrent_content_requests_coalesce_and_share_shm_addresses() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::{Notify, oneshot};

        let info = Arc::new(qwen3_vl_info());
        let cache = test_shm_cache();
        let compute_calls = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = oneshot::channel();
        let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
        let release = Arc::new(Notify::new());

        let make_sources = || vec![(11i64, "content:shared".to_string()); 2];

        let leader = {
            let info = Arc::clone(&info);
            let cache = Arc::clone(&cache);
            let compute_calls = Arc::clone(&compute_calls);
            let entered_tx = Arc::clone(&entered_tx);
            let release = Arc::clone(&release);
            tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    make_sources(),
                    ModelDtype::Float32,
                    Some(&cache),
                    |misses| {
                        let compute_calls = Arc::clone(&compute_calls);
                        let entered_tx = Arc::clone(&entered_tx);
                        let release = Arc::clone(&release);
                        async move {
                            compute_calls.fetch_add(1, Ordering::SeqCst);
                            assert_eq!(misses.len(), 1);
                            if let Some(tx) = entered_tx.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            release.notified().await;
                            Ok(misses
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
                                .unzip())
                        }
                    },
                )
                .await
                .unwrap()
            })
        };

        entered_rx.await.unwrap();

        let mut followers = Vec::new();
        for _ in 0..3 {
            let info = Arc::clone(&info);
            let cache = Arc::clone(&cache);
            followers.push(tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    make_sources(),
                    ModelDtype::Float32,
                    Some(&cache),
                    |_misses| async {
                        panic!("follower must reuse leader SHM entry without recomputing");
                    },
                )
                .await
                .unwrap()
            }));
        }

        while info
            .in_flight
            .receiver_count(Modality::Image, ModelDtype::Float32, "content:shared")
            < 3
        {
            tokio::task::yield_now().await;
        }
        release.notify_one();

        let leader_res = leader.await.unwrap();
        assert!(is_address_item(&leader_res.items[0].data));
        let expected_addr = address_of(&leader_res.items[0].data);
        assert_eq!(address_of(&leader_res.items[1].data), expected_addr);

        for follower in followers {
            let res = follower.await.unwrap();
            assert!(is_address_item(&res.items[0].data));
            assert!(is_address_item(&res.items[1].data));
            assert_eq!(address_of(&res.items[0].data), expected_addr);
            assert_eq!(address_of(&res.items[1].data), expected_addr);
        }
        assert_eq!(compute_calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.cached_len(), 1);
        assert_eq!(info.in_flight.len(), 0);
    }

    #[tokio::test]
    async fn overlapping_concurrent_batches_do_not_deadlock() {
        use tokio::sync::{Notify, oneshot};

        let info = Arc::new(qwen3_vl_info());
        let (a_entered_tx, a_entered_rx) = oneshot::channel();
        let a_entered_tx = Arc::new(Mutex::new(Some(a_entered_tx)));
        let a_release = Arc::new(Notify::new());
        let (b_done_tx, b_done_rx) = oneshot::channel();
        let b_done_tx = Arc::new(Mutex::new(Some(b_done_tx)));

        // Request 1 claims `content:a` and blocks in compute.
        let req1 = {
            let info = Arc::clone(&info);
            let a_entered_tx = Arc::clone(&a_entered_tx);
            let a_release = Arc::clone(&a_release);
            tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    vec![(1i64, "content:a".to_string())],
                    ModelDtype::Float32,
                    None,
                    |misses| {
                        let a_entered_tx = Arc::clone(&a_entered_tx);
                        let a_release = Arc::clone(&a_release);
                        async move {
                            if let Some(tx) = a_entered_tx.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            a_release.notified().await;
                            Ok(misses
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
                                .unzip())
                        }
                    },
                )
                .await
                .unwrap()
            })
        };

        a_entered_rx.await.unwrap();

        // Request 2 needs `content:a` (follower) AND `content:b` (leader). It
        // must compute and publish `content:b` before waiting for `content:a`.
        let req2 = {
            let info = Arc::clone(&info);
            let b_done_tx = Arc::clone(&b_done_tx);
            tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    vec![
                        (1i64, "content:a".to_string()),
                        (2i64, "content:b".to_string()),
                    ],
                    ModelDtype::Float32,
                    None,
                    |misses| {
                        let b_done_tx = Arc::clone(&b_done_tx);
                        async move {
                            assert_eq!(misses.len(), 1);
                            assert_eq!(misses[0].1, "content:b");
                            if let Some(tx) = b_done_tx.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            Ok(misses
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
                                .unzip())
                        }
                    },
                )
                .await
                .unwrap()
            })
        };

        // `content:b` must finish while `content:a` is still blocked; if
        // followers were awaited before leaders computed, this would hang.
        b_done_rx.await.unwrap();
        a_release.notify_one();

        let r1 = req1.await.unwrap();
        let r2 = req2.await.unwrap();
        assert_eq!(r1.items[0].data, test_item(1));
        assert_eq!(r2.items[0].data, test_item(1));
        assert_eq!(r2.items[1].data, test_item(2));
        assert_eq!(info.in_flight.len(), 0);
    }

    #[tokio::test]
    async fn follower_recovers_when_leader_is_cancelled_or_errors() {
        use tokio::sync::{Notify, oneshot};

        let info = Arc::new(qwen3_vl_info());

        // Case 1: leader future is cancelled (dropped) mid-compute.
        let (entered_tx, entered_rx) = oneshot::channel();
        let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
        let leader = {
            let info = Arc::clone(&info);
            let entered_tx = Arc::clone(&entered_tx);
            tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    vec![(7i64, "content:cancel".to_string())],
                    ModelDtype::Float32,
                    None,
                    |_misses| {
                        let entered_tx = Arc::clone(&entered_tx);
                        async move {
                            if let Some(tx) = entered_tx.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            std::future::pending::<
                                Result<(Vec<PromptReplacement>, Vec<PreparedItem>)>,
                            >()
                            .await
                        }
                    },
                )
                .await
            })
        };

        entered_rx.await.unwrap();
        let follower = {
            let info = Arc::clone(&info);
            tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    vec![(7i64, "content:cancel".to_string())],
                    ModelDtype::Float32,
                    None,
                    |misses| async move {
                        Ok(misses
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
                            .unzip())
                    },
                )
                .await
                .unwrap()
            })
        };

        while info
            .in_flight
            .receiver_count(Modality::Image, ModelDtype::Float32, "content:cancel")
            < 1
        {
            tokio::task::yield_now().await;
        }
        leader.abort();
        let _ = leader.await;

        let res = follower.await.unwrap();
        assert_eq!(res.items[0].data, test_item(7));
        assert_eq!(info.in_flight.len(), 0);

        // Case 2: leader batch errors on an unrelated bad sibling item.
        let (err_entered_tx, err_entered_rx) = oneshot::channel();
        let err_entered_tx = Arc::new(Mutex::new(Some(err_entered_tx)));
        let err_release = Arc::new(Notify::new());
        let failing_leader = {
            let info = Arc::clone(&info);
            let err_entered_tx = Arc::clone(&err_entered_tx);
            let err_release = Arc::clone(&err_release);
            tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    vec![
                        (9i64, "content:good".to_string()),
                        (0i64, "content:bad".to_string()),
                    ],
                    ModelDtype::Float32,
                    None,
                    |_misses| {
                        let err_entered_tx = Arc::clone(&err_entered_tx);
                        let err_release = Arc::clone(&err_release);
                        async move {
                            if let Some(tx) = err_entered_tx.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            err_release.notified().await;
                            Err(crate::error::Error::Multimodal(
                                "simulated bad sibling".to_owned(),
                            ))
                        }
                    },
                )
                .await
            })
        };

        err_entered_rx.await.unwrap();
        let good_follower = {
            let info = Arc::clone(&info);
            tokio::spawn(async move {
                let placeholder = &info.image.as_ref().unwrap().placeholder;
                info.prepare_media(
                    Modality::Image,
                    placeholder,
                    vec![(9i64, "content:good".to_string())],
                    ModelDtype::Float32,
                    None,
                    |misses| async move {
                        Ok(misses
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
                            .unzip())
                    },
                )
                .await
                .unwrap()
            })
        };

        while info
            .in_flight
            .receiver_count(Modality::Image, ModelDtype::Float32, "content:good")
            < 1
        {
            tokio::task::yield_now().await;
        }
        err_release.notify_one();

        assert!(failing_leader.await.unwrap().is_err());
        let res = good_follower.await.unwrap();
        assert_eq!(res.items[0].data, test_item(9));
        assert_eq!(info.in_flight.len(), 0);
    }

    #[tokio::test]
    async fn uuid_and_nemotron_items_do_not_coalesce_across_requests() {
        use tokio::sync::{Notify, oneshot};

        // UUID keys are client-chosen and not content-addressed, so concurrent
        // requests with the same cold UUID must run independently.
        let qwen = Arc::new(qwen3_vl_info());
        let (entered_tx, entered_rx) = oneshot::channel();
        let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
        let release = Arc::new(Notify::new());

        let first = {
            let qwen = Arc::clone(&qwen);
            let entered_tx = Arc::clone(&entered_tx);
            let release = Arc::clone(&release);
            tokio::spawn(async move {
                let placeholder = &qwen.image.as_ref().unwrap().placeholder;
                qwen.prepare_media(
                    Modality::Image,
                    placeholder,
                    vec![(1i64, "uuid:same".to_string())],
                    ModelDtype::Float32,
                    None,
                    |misses| {
                        let entered_tx = Arc::clone(&entered_tx);
                        let release = Arc::clone(&release);
                        async move {
                            if let Some(tx) = entered_tx.lock().unwrap().take() {
                                let _ = tx.send(());
                            }
                            release.notified().await;
                            Ok(misses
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
                                .unzip())
                        }
                    },
                )
                .await
                .unwrap()
            })
        };

        entered_rx.await.unwrap();
        assert_eq!(qwen.in_flight.len(), 0);

        // Second request must complete immediately without waiting on `first`.
        let second = qwen
            .prepare_media(
                Modality::Image,
                &qwen.image.as_ref().unwrap().placeholder,
                vec![(2i64, "uuid:same".to_string())],
                ModelDtype::Float32,
                None,
                |misses| async move {
                    Ok(misses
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
                        .unzip())
                },
            )
            .await
            .unwrap();
        assert_eq!(second.items[0].data, test_item(2));
        release.notify_one();
        assert_eq!(first.await.unwrap().items[0].data, test_item(1));

        // Nemotron images depend on request token budget and batch size, so
        // repeated `content:` keys must not deduplicate or coalesce.
        let nem = nemotron_omni_info();
        let res = nem
            .prepare_media(
                Modality::Image,
                &nem.image.as_ref().unwrap().placeholder,
                vec![
                    (1i64, "content:nem".to_string()),
                    (2i64, "content:nem".to_string()),
                ],
                ModelDtype::Float32,
                None,
                |misses| async move {
                    assert_eq!(misses.len(), 2);
                    Ok(misses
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
                        .unzip())
                },
            )
            .await
            .unwrap();
        assert_eq!(res.items[0].data, test_item(1));
        assert_eq!(res.items[1].data, test_item(2));
    }
}
