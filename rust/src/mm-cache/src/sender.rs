// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Frontend (P0) sender cache for `--mm-processor-cache-type shm`.
//!
//! Rust port of `ShmObjectStoreSenderCache` from
//! `vllm/multimodal/cache/shm.py`. The receiver side
//! (`ShmObjectStoreReceiverCache`) runs in the Python engine's worker
//! processes.

use std::collections::BTreeMap;
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use base64::Engine as _;
use base64::prelude::BASE64_URL_SAFE_NO_PAD;
use parking_lot::Mutex;
use tracing::{debug, warn};

use super::serde::{serialize_mm_item_into, serialized_mm_item_len};
use crate::Result;
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmKwargValue, MmKwargsItem,
};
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
/// Send + Sync, internally locked.
pub struct MmProcessorShmCache<Entry: MmCacheEntry> {
    shm_name: String,
    inner: Mutex<SingleWriterShmObjectStorage<Entry::Local>>,
    /// Per-engine world size (TP*PP); 0 until `set_n_readers` is called.
    n_readers: AtomicU32,
    warned_oversize: AtomicBool,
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

    /// Bump the writer flag and return the entry with a signed address in place of its payload.
    pub fn get_cached(&self, hash: &str) -> Option<Entry> {
        if self.n_readers() == 0 {
            return None;
        }
        let (address, monotonic_id, signature, local) = {
            let mut inner = self.inner.lock();
            let (address, monotonic_id, local) = inner.get_cached(hash)?;
            let signature = inner.make_signature(hash, address, monotonic_id);
            (address, monotonic_id, signature, local)
        };
        Some(Entry::from((
            address_as_item(address, monotonic_id, signature),
            local,
        )))
    }

    /// Store the payload in SHM and return the entry with its signed address.
    /// If it cannot be cached, return the original entry for inline sending.
    ///
    /// Each of the `occurrences` issues one handle signed over `hash`.
    pub fn put_or_inline(&self, hash: &str, entry: Entry, occurrences: NonZeroUsize) -> Entry {
        if self.n_readers() == 0 {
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
            let mut inner = self.inner.lock();
            inner
                .put_with(hash, payload_len, stored_local, occurrences, |buf| {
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
                if !self.warned_oversize.swap(true, Ordering::Relaxed) {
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

    fn release_unsent(&self, handles: &[ShmHandle]) {
        if handles.is_empty() {
            return;
        }
        let mut inner = self.inner.lock();
        for handle in handles {
            inner.release_unsent(
                &handle.key,
                handle.address,
                handle.monotonic_id,
                &handle.signature,
            );
        }
    }

    /// Clear the cache (used by /reset_mm_cache).
    pub fn clear(&self) {
        self.inner.lock().clear();
    }

    /// Number of cached multimodal items.
    pub fn cached_len(&self) -> usize {
        self.inner.lock().cached_len()
    }

    fn n_readers(&self) -> u32 {
        self.n_readers.load(Ordering::Acquire)
    }
}

struct ShmHandle {
    key: String,
    address: usize,
    monotonic_id: u32,
    signature: [u8; 32],
}

fn parse_handle(key: &str, item: &MmKwargsItem) -> Option<ShmHandle> {
    let int = |name| match item.get(name)?.data.as_ref()? {
        MmKwargValue::Int(v) => Some(*v),
        _ => None,
    };
    let address = usize::try_from(int("address")?).ok()?;
    let monotonic_id = u32::try_from(int("monotonic_id")?).ok()?;
    let MmKwargValue::List(sig) = item.get("signature")?.data.as_ref()? else {
        return None;
    };
    if sig.len() != 32 {
        return None;
    }
    let mut signature = [0u8; 32];
    for (dst, val) in signature.iter_mut().zip(sig) {
        let MmKwargValue::Int(byte) = val else {
            return None;
        };
        *dst = u8::try_from(*byte).ok()?;
    }
    Some(ShmHandle {
        key: key.to_string(),
        address,
        monotonic_id,
        signature,
    })
}

/// RAII guard releasing SHM writer handouts if a request fails before reaching
/// the engine workers.
pub struct UnsentHandles<'a, Entry: MmCacheEntry> {
    cache: Option<&'a MmProcessorShmCache<Entry>>,
    handles: Vec<ShmHandle>,
}

impl<'a, Entry: MmCacheEntry> UnsentHandles<'a, Entry> {
    /// Start an empty guard backed by `cache` (a no-op when `None`).
    pub fn new(cache: Option<&'a MmProcessorShmCache<Entry>>) -> Self {
        Self {
            cache,
            handles: Vec::new(),
        }
    }

    /// Guard all SHM handles present in `features` (no-op when `cache` is `None`).
    pub fn from_features(
        cache: Option<&'a MmProcessorShmCache<Entry>>,
        features: Option<&[MmFeatureSpec]>,
    ) -> Self {
        let mut guard = Self::new(cache);
        if cache.is_some() {
            for feature in features.into_iter().flatten() {
                if let (Some(key), Some(data)) = (feature.mm_hash.as_deref(), feature.data.as_ref())
                {
                    guard.push(key, data);
                }
            }
        }
        guard
    }

    /// Record an SHM handle from `item` if it is a cached address item.
    pub fn push(&mut self, key: &str, item: &MmKwargsItem) {
        if self.cache.is_some()
            && let Some(handle) = parse_handle(key, item)
        {
            self.handles.push(handle);
        }
    }

    /// Disarm the guard so its handles stay active for the caller or workers.
    pub fn disarm(mut self) {
        self.handles.clear();
    }

    /// Hand off handles to an async engine submission: releases on `Err`, keeps
    /// them on `Ok` and if cancelled mid-await (so detached sends never race
    /// with eviction).
    pub async fn submit<T, E>(
        mut self,
        fut: impl Future<Output = std::result::Result<T, E>>,
    ) -> std::result::Result<T, E> {
        let handles = std::mem::take(&mut self.handles);
        let result = fut.await;
        if result.is_err()
            && let Some(cache) = self.cache
        {
            cache.release_unsent(&handles);
        }
        result
    }
}

impl<Entry: MmCacheEntry> Drop for UnsentHandles<'_, Entry> {
    fn drop(&mut self) {
        if let Some(cache) = self.cache {
            cache.release_unsent(&self.handles);
        }
    }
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
    ) -> MmProcessorShmCache<Entry> {
        MmProcessorShmCache::create(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            data_buffer_size,
            max_object_size,
        })
        .unwrap()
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

    fn put(
        cache: &MmProcessorShmCache<(MmKwargsItem, ())>,
        hash: &str,
        item: MmKwargsItem,
    ) -> MmKwargsItem {
        cache.put_or_inline(hash, (item, ()), NonZeroUsize::MIN).0
    }

    /// The 32 signature bytes of an address item.
    fn signature_of(item: &MmKwargsItem) -> Vec<u8> {
        let Some(MmKwargValue::List(signature)) = item["signature"].data.as_ref() else {
            panic!("signature must be a list");
        };
        signature
            .iter()
            .map(|value| match value {
                MmKwargValue::Int(byte) => u8::try_from(*byte).expect("signature byte"),
                _ => panic!("signature bytes must be ints"),
            })
            .collect()
    }

    #[test]
    fn operations_are_noops_until_n_readers_is_set() {
        let cache = create_cache(1 << 20, 1 << 16);
        let item = item_with_tensor(8);

        assert!(!cache.is_cached("hash-a"));
        assert!(cache.get_cached("hash-a").is_none());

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

        let (address_item, metadata) = cache.put_or_inline(
            "hash-a",
            (item_with_tensor(8), "metadata"),
            NonZeroUsize::MIN,
        );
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

        // Hit path bumps the writer flag and re-uses the address and signature.
        let (hit_item, metadata) = cache.get_cached("hash-a").unwrap();
        assert_eq!(metadata, "metadata");
        assert_eq!(hit_item, address_item);
        assert!(cache.get_cached("hash-b").is_none());
    }

    #[test]
    fn address_items_are_signed_over_the_key() {
        let cache = create_cache(1 << 20, 1 << 16);
        cache.set_n_readers(1);

        let item = put(&cache, "hash-a", item_with_tensor(8));
        let signature = signature_of(&item);

        let inner = cache.inner.lock();
        assert_eq!(signature.as_slice(), inner.make_signature("hash-a", 0, 0));
        // Not over another key, and not over another handle.
        assert_ne!(signature.as_slice(), inner.make_signature("hash-b", 0, 0));
        assert_ne!(signature.as_slice(), inner.make_signature("hash-a", 0, 1));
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
    fn unsent_handles_guard_releases_on_drop_and_err_retains_on_ok_cancel_and_forged() {
        use std::future::{pending, ready};
        use std::pin::pin;
        use std::task::{Context, Poll, Waker};

        let cache = create_cache::<(MmKwargsItem, ())>(160, 1 << 16);
        cache.set_n_readers(2);

        // Inline items are ignored; put (2 occurrences) + hit = 3 handouts.
        let (put_item, ()) = cache.put_or_inline(
            "hash-a",
            (item_with_tensor(8), ()),
            NonZeroUsize::new(2).unwrap(),
        );
        let (mut hit_item, ()) = cache.get_cached("hash-a").expect("hit");
        // Address items carrying extra `keep_on_cpu` fields (`item.len() > 3`)
        // must still parse and release cleanly.
        hit_item.insert(
            "image_grid_thw".to_string(),
            MmFieldElem {
                data: Some(MmKwargValue::Int(1)),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
            },
        );
        let mut forged = put_item.clone();
        if let Some(MmKwargValue::List(sig)) = forged.get_mut("signature").unwrap().data.as_mut() {
            sig[0] = MmKwargValue::Int(match sig[0] {
                MmKwargValue::Int(b) => b ^ 0xff,
                _ => unreachable!(),
            });
        }
        {
            let mut g = UnsentHandles::new(Some(&cache));
            g.push("hash-a", &item_with_tensor(8));
            g.push("hash-a", &forged);
        }
        // Forged sig + inline item released nothing; disarm also retains.
        {
            let mut g = UnsentHandles::new(Some(&cache));
            g.push("hash-a", &put_item);
            g.disarm();
        }
        assert!(!put(&cache, "hash-b", item_with_tensor(8)).contains_key("address"));

        // Dropping all 3 valid handles keeps hash-a cached and unblocks FIFO eviction.
        {
            let mut g = UnsentHandles::new(Some(&cache));
            g.push("hash-a", &put_item);
            g.push("hash-a", &put_item);
            g.push("hash-a", &hit_item);
        }
        assert!(cache.is_cached("hash-a"));
        assert!(put(&cache, "hash-b", item_with_tensor(8)).contains_key("address"));
        assert!(!cache.is_cached("hash-a"));

        // submit(): Err releases, Ok commits, cancel mid-await retains.
        let mut cx = Context::from_waker(Waker::noop());
        let seed = || {
            let c = create_cache::<(MmKwargsItem, ())>(160, 1 << 16);
            c.set_n_readers(1);
            let item = put(&c, "a", item_with_tensor(8));
            (c, item)
        };
        let (c, item) = seed();
        let mut g = UnsentHandles::new(Some(&c));
        g.push("a", &item);
        assert_eq!(
            pin!(g.submit(ready(Err::<(), ()>(())))).poll(&mut cx),
            Poll::Ready(Err(()))
        );
        assert!(put(&c, "b", item_with_tensor(8)).contains_key("address"));

        let (c, item) = seed();
        let mut g = UnsentHandles::new(Some(&c));
        g.push("a", &item);
        assert_eq!(
            pin!(g.submit(ready(Ok::<(), ()>(())))).poll(&mut cx),
            Poll::Ready(Ok(()))
        );
        assert!(!put(&c, "b", item_with_tensor(8)).contains_key("address"));

        let (c, item) = seed();
        {
            let mut g = UnsentHandles::new(Some(&c));
            g.push("a", &item);
            assert!(
                pin!(g.submit(pending::<std::result::Result<(), ()>>()))
                    .poll(&mut cx)
                    .is_pending()
            );
        }
        assert!(!put(&c, "b", item_with_tensor(8)).contains_key("address"));
    }
}
