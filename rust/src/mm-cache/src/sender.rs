// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Frontend (P0) sender cache for `--mm-processor-cache-type shm`.
//!
//! Rust port of `ShmObjectStoreSenderCache` from
//! `vllm/multimodal/cache/shm.py`. The receiver side
//! (`ShmObjectStoreReceiverCache`) runs in the Python engine's worker
//! processes.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

use base64::Engine as _;
use base64::prelude::BASE64_URL_SAFE_NO_PAD;
use parking_lot::Mutex;
use tracing::{debug, warn};

use super::serde::{serialize_mm_item_into, serialized_mm_item_len};
use crate::{Error, Result};
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmKwargValue, MmKwargsItem,
};
use vllm_metrics::MmCacheHandles;
use vllm_shm_object_storage::{
    PutFailure, SingleWriterShmObjectStorage, SingleWriterShmRingBuffer,
};

/// Configuration for the writer-side multimodal processor shm cache.
#[derive(Debug)]
pub struct MmCacheConfig {
    /// POSIX shm object name (no leading slash), matching the
    /// `--mm-shm-cache-buffer-name` argument given to the Python engine.
    pub shm_name: String,
    /// Ring buffer size in bytes (`mm_processor_cache_gb * GiB`).
    pub data_buffer_size: usize,
    /// Per-object size cap in bytes (`mm_shm_cache_max_object_size_mb * MiB`).
    pub max_object_size: usize,
}

impl MmCacheConfig {
    /// Unique per-process name in Python's format: `vllm_mm_` and the
    /// unpadded base64url UUID. Its 30 characters fit macOS, which limits shm
    /// names to 31 bytes including the leading slash.
    pub fn unique_shm_name() -> String {
        let uuid = uuid::Uuid::new_v4();
        format!("vllm_mm_{}", BASE64_URL_SAFE_NO_PAD.encode(uuid.as_bytes()))
    }
}

/// A processor result split between a SHM payload and a value kept by the writer.
pub trait MmCacheEntry:
    From<(MmKwargsItem, Self::Local)> + Into<(MmKwargsItem, Self::Local)>
{
    /// Stored alongside the SHM handle and released on eviction or reset.
    type Local: Clone;
}

impl<Local: Clone> MmCacheEntry for (MmKwargsItem, Local) {
    type Local = Local;
}

/// The cache which is used on P0 when SHM caching is enabled.
///
/// How to update each item:
///
/// - If the item is already in the cache, send a tiny "address item" in place
///   of the data to avoid unnecessary IPC.
///
/// - If the item is not in the cache, store the data in shared memory.
///
/// Requests get and put items through their [`MmCachePins`], and each engine
/// request is counted with [`MmHandouts::hand_out`] as it is sent, since the
/// workers read every handle once per engine request carrying it.
///
/// Send + Sync, internally locked.
pub struct MmProcessorShmCache<Entry: MmCacheEntry> {
    shm_name: String,
    inner: Mutex<SingleWriterShmObjectStorage<Entry::Local>>,
    /// Per-engine world size (TP*PP); 0 until `set_n_readers` is called.
    n_readers: AtomicU32,
    warned_oversize: AtomicBool,
    /// Lookup counters of the engine that reads this cache.
    metrics: OnceLock<MmCacheHandles>,
}

impl<Entry: MmCacheEntry> MmProcessorShmCache<Entry> {
    /// Create the shm segment (fails if the name already exists).
    pub fn create(config: MmCacheConfig) -> Result<Self> {
        let ring_buffer =
            SingleWriterShmRingBuffer::create(config.data_buffer_size, &config.shm_name)?;
        Ok(Self {
            shm_name: config.shm_name,
            inner: Mutex::new(SingleWriterShmObjectStorage::new(
                ring_buffer,
                config.max_object_size,
            )?),
            n_readers: AtomicU32::new(0),
            warned_oversize: AtomicBool::new(false),
            metrics: OnceLock::new(),
        })
    }

    /// POSIX shm object name (no leading slash) backing this cache.
    pub fn shm_name(&self) -> &str {
        &self.shm_name
    }

    /// Per-engine world size; learned from the engine handshake.
    ///
    /// Until this is called, all operations are safe no-ops (`is_cached` is
    /// false, `put_or_inline` returns the inline item) because the free
    /// threshold cannot be computed.
    pub fn set_n_readers(&self, n_readers: u32) {
        let mut inner = self.inner.lock();
        inner.set_n_readers(n_readers);
        self.n_readers.store(n_readers, Ordering::Release);
    }

    /// Set the counters that [`MmCachePins::record_lookups`] records in; only the
    /// first call takes effect.
    pub fn set_metrics(&self, metrics: MmCacheHandles) {
        let _ = self.metrics.set(metrics);
    }

    /// Remove the segment's name once every reader has opened it, so a crash
    /// cannot leak it; existing mappings stay valid.
    pub fn unlink_name(&self) {
        self.inner.lock().unlink_name();
    }

    /// Check if the item with the given hash is cached.
    pub fn is_cached(&self, hash: &str) -> bool {
        if self.n_readers() == 0 {
            return false;
        }
        self.inner.lock().is_cached(hash)
    }

    /// Start pinning the items one request gets or puts.
    pub fn pins(self: &Arc<Self>) -> MmCachePins<Entry> {
        MmCachePins {
            cache: Arc::clone(self),
            ids: Mutex::new(Vec::new()),
        }
    }

    /// Clear the cache (used by /reset_mm_cache).
    pub fn clear(&self) {
        self.inner.lock().clear();
        if let Some(metrics) = self.metrics.get() {
            metrics.reset_recent();
        }
    }

    /// Number of cached multimodal items.
    pub fn cached_len(&self) -> usize {
        self.inner.lock().cached_len()
    }

    fn n_readers(&self) -> u32 {
        self.n_readers.load(Ordering::Acquire)
    }

    /// Count every reader's read of the handle in the address item `item`, as
    /// the engine's workers do for each scheduled request carrying it.
    #[cfg(feature = "test-util")]
    pub fn record_reads(&self, item: &MmKwargsItem) {
        let Some(MmKwargValue::Int(address)) = item.get("address").and_then(|e| e.data.as_ref())
        else {
            panic!("not an address item: {item:?}");
        };
        self.inner.lock().record_reads(*address as usize);
    }
}

/// Counts the shm handles in each engine request as it is sent, for the client
/// that sends them without knowing the cache's entry type.
pub trait MmHandouts: Send + Sync {
    /// Count one read by every reader of each shm handle in `features`, as
    /// the workers read it once for the engine request carrying `features`.
    ///
    /// A handle that is not the one cached under the feature's key, which the
    /// workers verify it against, such as one forged by a client, fails the
    /// whole request and counts nothing: its read never happens.
    fn hand_out(&self, features: &[MmFeatureSpec]) -> Result<()>;
}

impl<Entry: MmCacheEntry> MmHandouts for MmProcessorShmCache<Entry>
where
    Entry::Local: Send,
{
    fn hand_out(&self, features: &[MmFeatureSpec]) -> Result<()> {
        let mut inner = self.inner.lock();
        let mut ids = Vec::new();
        for (index, feature) in features.iter().enumerate() {
            let Some(item) = feature.data.as_ref().filter(|item| item.contains_key("address"))
            else {
                continue;
            };
            let key = (feature.mm_hash.as_deref())
                .filter(|hash| !hash.is_empty())
                .unwrap_or(&feature.identifier);
            match handle_of(item) {
                Some((address, id, signature)) if inner.is_handle(key, address, id, &signature) => {
                    ids.push(id);
                }
                _ => return Err(Error::InvalidHandle { index }),
            }
        }
        for id in ids {
            inner.hand_out(id);
        }
        Ok(())
    }
}

/// The items one request gets from or puts into the cache, kept cached until
/// the pins drop: after every engine request carrying their handles has been
/// handed out, or the request failed before sending one.
pub struct MmCachePins<Entry: MmCacheEntry> {
    cache: Arc<MmProcessorShmCache<Entry>>,
    /// Monotonic ids of the pinned items, one per pin.
    ids: Mutex<Vec<u32>>,
}

impl<Entry: MmCacheEntry> MmCachePins<Entry> {
    /// POSIX shm object name backing this cache.
    pub fn shm_name(&self) -> &str {
        self.cache.shm_name()
    }

    /// See [`MmProcessorShmCache::is_cached`].
    pub fn is_cached(&self, hash: &str) -> bool {
        self.cache.is_cached(hash)
    }

    /// Record that the request looked up `queries` media items in this cache
    /// and `hits` of them were cached.
    pub fn record_lookups(&self, queries: usize, hits: usize) {
        if let Some(metrics) = self.cache.metrics.get() {
            metrics.record(queries as u64, hits as u64);
        }
    }

    /// Pin the item and return the entry with a signed address in place of its payload.
    pub fn get_cached(&self, hash: &str) -> Option<Entry> {
        if self.cache.n_readers() == 0 {
            return None;
        }
        let (address, monotonic_id, signature, local) = {
            let mut inner = self.cache.inner.lock();
            let (address, monotonic_id, local) = inner.get_cached(hash)?;
            let signature = inner.make_signature(hash, address, monotonic_id);
            (address, monotonic_id, signature, local)
        };
        self.ids.lock().push(monotonic_id);
        Some(Entry::from((
            address_as_item(address, monotonic_id, signature),
            local,
        )))
    }

    /// Store the payload in SHM, pin it, and return the entry with its signed
    /// address. If it cannot be cached, return the original entry for inline
    /// sending.
    pub fn put_or_inline(&self, hash: &str, entry: Entry) -> Entry {
        if self.cache.n_readers() == 0 {
            return entry;
        }
        let (item, local) = entry.into();
        // Size the chunk with a counting write pass, then serialize directly
        // into the shm chunk: tensor bytes are copied exactly once.
        let payload_len = match serialized_mm_item_len(&item) {
            Ok(len) => len,
            Err(error) => {
                warn!(
                    hash,
                    error = %error,
                    "mm_input failed to serialize for shm cache; sending inline"
                );
                return Entry::from((item, local));
            }
        };

        let stored_local = local.clone();
        let put_result = {
            let mut inner = self.cache.inner.lock();
            inner
                .put_with(hash, payload_len, stored_local, |buf| {
                    serialize_mm_item_into(&item, buf)
                })
                .map(|res| {
                    res.map(|(address, monotonic_id)| {
                        let signature = inner.make_signature(hash, address, monotonic_id);
                        (address, monotonic_id, signature)
                    })
                })
        };
        let item = match put_result {
            Ok(Ok((address, monotonic_id, signature))) => {
                self.ids.lock().push(monotonic_id);
                address_as_item(address, monotonic_id, signature)
            }
            Err(error) => {
                warn!(
                    hash,
                    error = %error,
                    "mm_input failed to serialize for shm cache; sending inline"
                );
                item
            }
            // The duplicate-key case (concurrent insert) is benign, so we only
            // warn on the oversize case.
            Ok(Err(PutFailure::DuplicateKey)) => item,
            Ok(Err(PutFailure::Oversize)) => {
                if !self.cache.warned_oversize.swap(true, Ordering::Relaxed) {
                    warn!(
                        hash,
                        "mm_input too large to cache; \
                         raise --mm-shm-cache-max-object-size-mb."
                    );
                }
                item
            }
            Ok(Err(PutFailure::BufferFull)) => {
                // Cache full and protected items prevent eviction.
                debug!(
                    hash,
                    "mm_input not cached; shm cache full, \
                     consider raising --mm-processor-cache-gb."
                );
                item
            }
        };
        Entry::from((item, local))
    }
}

impl<Entry: MmCacheEntry> Drop for MmCachePins<Entry> {
    fn drop(&mut self) {
        let ids = self.ids.get_mut();
        if ids.is_empty() {
            return;
        }
        let mut inner = self.cache.inner.lock();
        for id in ids.drain(..) {
            inner.untouch(id);
        }
    }
}

/// The `(address, monotonic_id, signature)` handle of an address item built
/// by [`address_as_item`].
fn handle_of(item: &MmKwargsItem) -> Option<(usize, u32, [u8; 32])> {
    let int = |key: &str| match item.get(key)?.data.as_ref()? {
        MmKwargValue::Int(value) => Some(*value),
        _ => None,
    };
    let Some(MmKwargValue::List(signature)) = item.get("signature")?.data.as_ref() else {
        return None;
    };
    let signature = signature
        .iter()
        .map(|byte| match byte {
            MmKwargValue::Int(byte) => u8::try_from(*byte).ok(),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?
        .try_into()
        .ok()?;
    Some((
        usize::try_from(int("address")?).ok()?,
        u32::try_from(int("monotonic_id")?).ok()?,
        signature,
    ))
}

/// Build the tiny "address item" sent to the engine in place of the real
/// data, matching `ShmObjectStoreSenderCache.address_as_item`.
///
/// The signature is the HMAC-SHA256 handle signature as a list of 32 ints
/// (0-255), which workers verify in get/touch before reading shared memory.
fn address_as_item(address: usize, monotonic_id: u32, signature: [u8; 32]) -> MmKwargsItem {
    fn elem(value: MmKwargValue) -> MmFieldElem {
        MmFieldElem {
            data: Some(value),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
        }
    }

    BTreeMap::from([
        (
            "address".to_string(),
            elem(MmKwargValue::Int(address as i64)),
        ),
        (
            "monotonic_id".to_string(),
            elem(MmKwargValue::Int(monotonic_id as i64)),
        ),
        (
            "signature".to_string(),
            elem(MmKwargValue::List(
                signature.iter().map(|&byte| MmKwargValue::Int(i64::from(byte))).collect(),
            )),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use vllm_engine_core_client::protocol::multimodal::{MmModality, PlaceholderRange};
    use vllm_engine_core_client::protocol::tensor::WireTensor;

    #[test]
    fn unique_shm_name_fits_macos() {
        let name = MmCacheConfig::unique_shm_name();
        assert_eq!(name.len(), 30, "{name}");
        assert!(name.starts_with("vllm_mm_"), "{name}");
        assert_ne!(name, MmCacheConfig::unique_shm_name());
    }

    fn create_cache<Entry: MmCacheEntry>(
        data_buffer_size: usize,
        max_object_size: usize,
    ) -> Arc<MmProcessorShmCache<Entry>> {
        Arc::new(
            MmProcessorShmCache::create(MmCacheConfig {
                shm_name: MmCacheConfig::unique_shm_name(),
                data_buffer_size,
                max_object_size,
            })
            .unwrap(),
        )
    }

    fn item_with_tensor(elems: usize) -> MmKwargsItem {
        BTreeMap::from([(
            "pixel_values".to_string(),
            MmFieldElem {
                data: Some(MmKwargValue::Tensor(
                    WireTensor::from_f32(vec![elems], vec![1.0; elems]).unwrap(),
                )),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
            },
        )])
    }

    /// The feature sending `item` cached under `hash`.
    fn feature(hash: &str, item: &MmKwargsItem) -> MmFeatureSpec {
        MmFeatureSpec {
            data: Some(item.clone()),
            modality: MmModality::Image,
            identifier: hash.to_owned(),
            mm_position: PlaceholderRange {
                offset: 0,
                length: 1,
                is_embed: None,
            },
            mm_hash: Some(hash.to_owned()),
            is_metadata_only: false,
        }
    }

    /// Put `item` for one request that sends it once.
    fn put(
        cache: &Arc<MmProcessorShmCache<(MmKwargsItem, ())>>,
        hash: &str,
        item: MmKwargsItem,
    ) -> MmKwargsItem {
        let item = cache.pins().put_or_inline(hash, (item, ())).0;
        cache.hand_out(&[feature(hash, &item)]).unwrap();
        item
    }

    /// The 32 signature bytes of an address item.
    fn signature_of(item: &MmKwargsItem) -> [u8; 32] {
        handle_of(item).expect("address item").2
    }

    #[test]
    fn operations_are_noops_until_n_readers_is_set() {
        let cache = create_cache(1 << 20, 1 << 16);
        let item = item_with_tensor(8);

        assert!(!cache.is_cached("hash-a"));
        assert!(cache.pins().get_cached("hash-a").is_none());

        // The item comes back unchanged for inline sending.
        let returned = put(&cache, "hash-a", item.clone());
        assert_eq!(returned, item);
        assert!(!cache.is_cached("hash-a"));
        assert_eq!(cache.cached_len(), 0);
    }

    #[test]
    fn put_returns_address_item_and_hit_returns_same_address() {
        let cache = create_cache(1 << 20, 1 << 16);
        cache.set_n_readers(2);
        let pins = cache.pins();

        let (address_item, metadata) =
            pins.put_or_inline("hash-a", (item_with_tensor(8), "metadata"));
        assert_eq!(metadata, "metadata");
        assert_eq!(address_item.len(), 3);
        assert_eq!(address_item["address"].data, Some(MmKwargValue::Int(0)));
        assert_eq!(
            address_item["monotonic_id"].data,
            Some(MmKwargValue::Int(0))
        );
        assert!(
            address_item
                .values()
                .all(|elem| elem.field == MmField::Batched(MmBatchedField { keep_on_cpu: false }))
        );
        assert!(cache.is_cached("hash-a"));
        assert_eq!(cache.cached_len(), 1);

        // Hit path re-uses the address and signature.
        let (hit_item, metadata) = pins.get_cached("hash-a").unwrap();
        assert_eq!(metadata, "metadata");
        assert_eq!(hit_item, address_item);
        assert!(pins.get_cached("hash-b").is_none());
    }

    #[test]
    fn address_items_are_signed_over_the_key() {
        let cache = create_cache(1 << 20, 1 << 16);
        cache.set_n_readers(1);

        let item = put(&cache, "hash-a", item_with_tensor(8));
        let signature = signature_of(&item);

        let inner = cache.inner.lock();
        assert_eq!(signature, inner.make_signature("hash-a", 0, 0));
        // Not over another key, and not over another handle.
        assert_ne!(signature, inner.make_signature("hash-b", 0, 0));
        assert_ne!(signature, inner.make_signature("hash-a", 0, 1));
    }

    #[test]
    fn put_with_duplicate_key_returns_inline_item() {
        let cache = create_cache(1 << 20, 1 << 16);
        cache.set_n_readers(1);

        let original = item_with_tensor(8);
        put(&cache, "hash-a", original.clone());
        let returned = put(&cache, "hash-a", original.clone());
        assert_eq!(returned, original);
    }

    #[test]
    fn oversize_item_falls_back_to_inline() {
        let cache = create_cache(1 << 20, 256);
        cache.set_n_readers(1);

        let original = item_with_tensor(1024); // 4 KiB tensor > 256 byte cap
        let returned = put(&cache, "hash-a", original.clone());
        assert_eq!(returned, original);
        assert!(!cache.is_cached("hash-a"));
    }

    #[test]
    fn full_buffer_with_unread_chunks_falls_back_to_inline() {
        // Only one small item fits in the buffer.
        let cache = create_cache(160, 1 << 16);
        cache.set_n_readers(1);

        let first = put(&cache, "hash-a", item_with_tensor(8));
        assert!(first.contains_key("address"));

        // Unread first chunk cannot be evicted, so the second item is inline.
        let original = item_with_tensor(8);
        let returned = put(&cache, "hash-b", original.clone());
        assert_eq!(returned, original);
        assert!(!cache.is_cached("hash-b"));
    }

    #[test]
    fn pins_keep_an_item_until_they_drop() {
        let cache = create_cache(160, 1 << 16);
        cache.set_n_readers(1);

        // A request that never sends its item keeps it only while pinned.
        let pins = cache.pins();
        assert!(
            pins.put_or_inline("hash-a", (item_with_tensor(8), ()))
                .0
                .contains_key("address")
        );
        let original = item_with_tensor(8);
        assert_eq!(put(&cache, "hash-b", original.clone()), original);

        drop(pins);
        assert!(put(&cache, "hash-b", original).contains_key("address"));
        assert!(!cache.is_cached("hash-a"));
    }

    #[test]
    fn hand_out_rejects_a_forged_handle_without_counting_others() {
        // Only one small item fits in the buffer.
        let cache = create_cache(160, 1 << 16);
        cache.set_n_readers(1);
        let pins = cache.pins();
        let item = pins.put_or_inline("hash-a", (item_with_tensor(8), ())).0;

        let mut forged = item.clone();
        forged.get_mut("monotonic_id").unwrap().data = Some(MmKwargValue::Int(1));
        let inline = item_with_tensor(8);
        let error = cache
            .hand_out(&[
                feature("hash-a", &item),
                feature("hash-inline", &inline),
                feature("hash-a", &forged),
            ])
            .unwrap_err();
        assert!(
            matches!(error, Error::InvalidHandle { index: 2 }),
            "{error:?}"
        );
        // A valid handle sent under another key, which workers would reject.
        let error = cache.hand_out(&[feature("hash-b", &item)]).unwrap_err();
        assert!(
            matches!(error, Error::InvalidHandle { index: 0 }),
            "{error:?}"
        );

        // The valid handle was not counted either, so once unpinned it is
        // reclaimed for the next item.
        drop(pins);
        assert!(put(&cache, "hash-b", inline).contains_key("address"));
        assert!(!cache.is_cached("hash-a"));
    }
}
