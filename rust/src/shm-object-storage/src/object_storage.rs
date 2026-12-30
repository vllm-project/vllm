// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Writer-side key-value object storage on top of the shm ring buffer.
//!
//! Rust port of the writer half of `SingleWriterShmObjectStorage` from
//! `vllm/distributed/device_communicators/shm_object_storage.py`. The reader
//! half lives in the Python engine's worker processes.

use std::collections::HashMap;

use subtle::ConstantTimeEq;

use super::ring_buffer::{MD_SIZE, SingleWriterShmRingBuffer};
use crate::error::{Error, Result};

/// Number of payload bytes reserved for the reader reference-count flag.
const FLAG_BYTES: usize = 4;

/// Why a `put` could not store the object.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PutFailure {
    /// The key already exists in the storage.
    #[error("key already exists in the storage")]
    DuplicateKey,
    /// Serialized object size exceeds `max_object_size`.
    #[error("serialized object exceeds max object size")]
    Oversize,
    /// Not enough space in the buffer even after freeing unused chunks;
    /// protected items prevent eviction.
    #[error("shm cache full")]
    BufferFull,
    #[error("could not sign shm handle: {0}")]
    Signing(String),
}

/// A handle authenticated for the lifetime of its chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignedHandle {
    pub address: usize,
    pub monotonic_id: u32,
    pub signature: [u8; 32],
}

/// A shm handle and its writer-local metadata, evicted together.
struct CachedEntry<Metadata> {
    handle: SignedHandle,
    metadata: Metadata,
}

/// Writer-side key-value store of serialized objects in the shm ring buffer.
///
/// Each object is one chunk whose payload is `[4-byte reader_count][bytes]`.
/// Readers increment `reader_count` after each read. The writer counts the
/// handles it hands out per chunk in `writer_flag`, and a chunk is reclaimable
/// once it is not touched and `reader_count >= writer_flag * n_readers`, i.e.
/// every reader has read every handout. A handle is touched from `put` or
/// `get_cached` until it is handed out, so it cannot be reclaimed in between.
/// Reclamation is FIFO and only happens when a `put` runs out of space, so one
/// unread chunk at the head blocks all later ones.
///
/// Handles are `(address, monotonic_id)` signed with an HMAC over
/// `(key, address, monotonic_id)`, keyed by the secret at the start of the
/// segment; readers verify the signature before reading.
pub struct SingleWriterShmObjectStorage<Metadata> {
    ring_buffer: SingleWriterShmRingBuffer,
    max_object_size: usize,
    n_readers: u32,
    /// Key-value mapping: key -> cached entry
    key_index: HashMap<String, CachedEntry<Metadata>>,
    /// Reverse mapping: monotonic_id -> key
    id_index: HashMap<u32, String>,
    /// Writer flag to track in-use status: monotonic_id -> count
    writer_flag: HashMap<u32, u64>,
    /// Outstanding `touch` count per monotonic id; a touched item is not
    /// freed until every touch is released with `untouch`.
    touched: HashMap<u32, usize>,
}

impl<Metadata> SingleWriterShmObjectStorage<Metadata> {
    pub fn new(ring_buffer: SingleWriterShmRingBuffer, max_object_size: usize) -> Result<Self> {
        // Readers decode the chunk size header as a signed 32-bit integer.
        let limit = i32::MAX as usize - MD_SIZE;
        if max_object_size > limit {
            return Err(Error::MaxObjectSizeTooLarge {
                max_object_size,
                limit,
            });
        }
        Ok(Self {
            ring_buffer,
            max_object_size,
            // Learned from the engine handshake; callers gate all operations
            // until `set_n_readers` is called because the free threshold
            // cannot be computed before that.
            n_readers: 0,
            key_index: HashMap::new(),
            id_index: HashMap::new(),
            writer_flag: HashMap::new(),
            touched: HashMap::new(),
        })
    }

    /// See [`SingleWriterShmRingBuffer::unlink_name`].
    pub fn unlink_name(&mut self) {
        self.ring_buffer.unlink_name();
    }

    pub fn set_n_readers(&mut self, n_readers: u32) {
        self.n_readers = n_readers;
    }

    /// Clear the object storage.
    pub fn clear(&mut self) {
        self.ring_buffer.clear();
        self.key_index.clear();
        self.id_index.clear();
        self.writer_flag.clear();
        self.touched.clear();
        tracing::debug!("object storage cleared and reinitialized");
    }

    /// Check if the object with the given key is cached.
    pub fn is_cached(&self, key: &str) -> bool {
        self.key_index.contains_key(key)
    }

    /// Number of cached keys.
    pub fn cached_len(&self) -> usize {
        self.key_index.len()
    }

    /// Get the cached handle and metadata together, touching the item until
    /// a matching `untouch`.
    pub fn get_cached(&mut self, key: &str) -> Option<(SignedHandle, Metadata)>
    where
        Metadata: Clone,
    {
        let entry = self.key_index.get(key)?;
        let hit = (entry.handle, entry.metadata.clone());
        self.touch(key);
        Some(hit)
    }

    /// Number of items currently protected by `touch`, for tests.
    #[cfg(feature = "test-util")]
    pub fn touched_len(&self) -> usize {
        self.touched.len()
    }

    /// Return the signature created before the first handout.
    pub fn get_signature(&self, key: &str) -> Option<[u8; 32]> {
        self.key_index.get(key).map(|entry| entry.handle.signature)
    }

    /// Whether `(address, monotonic_id)` is the handle of the object cached
    /// under `key` and `signature` signs it, as readers verify it.
    pub fn is_handle(
        &self,
        key: &str,
        address: usize,
        monotonic_id: u32,
        signature: &[u8],
    ) -> bool {
        self.key_index.get(key).is_some_and(|entry| {
            (entry.handle.address, entry.handle.monotonic_id) == (address, monotonic_id)
                && bool::from(entry.handle.signature.ct_eq(signature))
        })
    }

    /// Count one more handout of the handle with monotonic id `monotonic_id`,
    /// checked with `is_handle`: every reader will read it once more.
    pub fn hand_out(&mut self, monotonic_id: u32) {
        *self.writer_flag.entry(monotonic_id).or_insert(0) += 1;
    }

    /// Protect a cached item from eviction until a matching `untouch`.
    ///
    /// Touches nest, so concurrent requests can each protect the same item.
    /// Returns the item's monotonic id to pass to `untouch`, or `None` if
    /// `key` is not cached.
    pub fn touch(&mut self, key: &str) -> Option<u32> {
        let id = self.key_index.get(key)?.handle.monotonic_id;
        *self.touched.entry(id).or_insert(0) += 1;
        Some(id)
    }

    /// Release one `touch` of the item with monotonic id `id`.
    ///
    /// A no-op if the item is not touched, e.g. after `clear`.
    pub fn untouch(&mut self, id: u32) {
        if let Some(count) = self.touched.get_mut(&id) {
            *count -= 1;
            if *count == 0 {
                self.touched.remove(&id);
            }
        }
    }

    /// Store a key-value pair in the object storage, touching the item until
    /// a matching `untouch`.
    ///
    /// Attempts to free `2 * max_object_size` bytes using FIFO order when the
    /// ring buffer runs out of space during a put() operation.
    pub fn put(
        &mut self,
        key: &str,
        body: &[u8],
        metadata: Metadata,
    ) -> std::result::Result<(usize, u32), PutFailure> {
        match self.put_with::<std::convert::Infallible>(key, body.len(), metadata, |buf| {
            buf.copy_from_slice(body);
            Ok(())
        }) {
            Ok(result) => result.map(|handle| (handle.address, handle.monotonic_id)),
        }
    }

    /// Store a key-value pair, serializing the payload into the chunk in
    /// place through `write` instead of copying a pre-built buffer, and touch
    /// the item until a matching `untouch`.
    ///
    /// On a `write` error the chunk is left unrecorded — it is untouched and
    /// has no writer-flag entry, so the next eviction pass reclaims it
    /// immediately.
    pub fn put_with<E>(
        &mut self,
        key: &str,
        payload_len: usize,
        metadata: Metadata,
        write: impl FnOnce(&mut [u8]) -> std::result::Result<(), E>,
    ) -> std::result::Result<std::result::Result<SignedHandle, PutFailure>, E> {
        if self.key_index.contains_key(key) {
            return Ok(Err(PutFailure::DuplicateKey));
        }

        let buffer_size = FLAG_BYTES + payload_len;
        // Sanity checks
        if buffer_size > self.max_object_size {
            return Ok(Err(PutFailure::Oversize));
        }

        // Allocate new buffer, freeing unused chunks on first failure.
        let (address, monotonic_id) = match self.ring_buffer.allocate_buf(buffer_size) {
            Ok(allocated) => allocated,
            Err(_) => {
                self.free_unused();
                // try again after freeing up space
                match self.ring_buffer.allocate_buf(buffer_size) {
                    Ok(allocated) => allocated,
                    Err(_) => return Ok(Err(PutFailure::BufferFull)),
                }
            }
        };

        // Write data to buffer: `[reader_count = 0][payload]`.
        self.ring_buffer.write_payload(address, 0, &0_i32.to_le_bytes());
        self.ring_buffer.write_payload_with(address, FLAG_BYTES, payload_len, write)?;
        // Sign before touching the chunk. Like a failed write, a failed
        // signature leaves the chunk reclaimable without reader acknowledgments.
        let signature =
            match crate::auth::sign(&self.ring_buffer.auth_secret(), key, address, monotonic_id) {
                Ok(signature) => signature,
                Err(error) => {
                    use thiserror_ext::AsReport as _;
                    return Ok(Err(PutFailure::Signing(error.to_report_string())));
                }
            };
        self.touched.insert(monotonic_id, 1);

        let handle = SignedHandle {
            address,
            monotonic_id,
            signature,
        };
        // Update key index
        self.key_index.insert(key.to_string(), CachedEntry { handle, metadata });
        self.id_index.insert(monotonic_id, key.to_string());
        Ok(Ok(handle))
    }

    /// Free unused buffers in the ring buffer.
    fn free_unused(&mut self) {
        // try to free up 2*max_object_size bytes of space in the ring buffer,
        // since the buffer might be fragmented
        let budget = 2 * self.max_object_size;
        let Self {
            ring_buffer,
            writer_flag,
            n_readers,
            touched,
            ..
        } = self;
        let n_readers = u64::from(*n_readers);
        let freed_ids = ring_buffer.free_buf(
            |id, reader_count| {
                // Touched items stay until every touch is released.
                if touched.contains_key(&id) {
                    return false;
                }
                // An item is freeable iff
                // `reader_count >= writer_flag[id] * n_readers`.
                let writer_count = *writer_flag.get(&id).unwrap_or(&0);
                u64::try_from(reader_count).unwrap_or(0) >= writer_count * n_readers
            },
            Some(budget),
        );
        // update the metadata after freeing up space
        for freed_id in freed_ids {
            if let Some(key) = self.id_index.remove(&freed_id) {
                self.key_index.remove(&key);
            }
            self.writer_flag.remove(&freed_id);
        }
    }

    /// Count one read of the chunk at `address` by every reader, as the
    /// engine's workers do for each scheduled request carrying its handle.
    #[cfg(feature = "test-util")]
    pub fn record_reads(&mut self, address: usize) {
        let count = self.ring_buffer.reader_count(address) + self.n_readers as i32;
        self.ring_buffer.write_payload(address, 0, &count.to_le_bytes());
    }

    /// Set the reader count of the chunk at `address`, simulating reader
    /// reads from the Python engine workers, for tests.
    #[cfg(test)]
    fn set_reader_count(&mut self, address: usize, count: i32) {
        self.ring_buffer.write_payload(address, 0, &count.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::ring_buffer::MD_SIZE;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn create_storage<Metadata>(
        data_buffer_size: usize,
        max_object_size: usize,
    ) -> SingleWriterShmObjectStorage<Metadata> {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("vllm-mm-shm-test-storage-{}-{id}", std::process::id());
        let ring_buffer = SingleWriterShmRingBuffer::create(data_buffer_size, &name).unwrap();
        let mut storage = SingleWriterShmObjectStorage::new(ring_buffer, max_object_size).unwrap();
        storage.set_n_readers(1);
        storage
    }

    fn body(len: usize) -> Vec<u8> {
        vec![0xAB; len]
    }

    /// Put `key` and hand its handle out once, as for one sent request.
    fn put_handed_out(storage: &mut SingleWriterShmObjectStorage<()>, key: &str) -> usize {
        let (address, id) = storage.put(key, &body(108), ()).unwrap();
        storage.hand_out(id);
        storage.untouch(id);
        address
    }

    #[test]
    fn put_and_get_cached_touch_until_handed_out() {
        let mut storage = create_storage(4096, 1024);

        let (address, id) = storage.put("hash-a", &body(100), ()).unwrap();
        assert!(storage.is_cached("hash-a"));
        assert!(!storage.is_cached("hash-b"));
        assert_eq!(storage.touched[&id], 1);
        assert!(!storage.writer_flag.contains_key(&id));

        // Hit path touches the item again and returns the same address.
        let (hit, ()) = storage.get_cached("hash-a").unwrap();
        assert_eq!((hit.address, hit.monotonic_id), (address, id));
        assert_eq!(storage.touched[&id], 2);
        assert_eq!(storage.get_cached("hash-b"), None);

        // Only handing the handle out counts a read owed by every reader.
        storage.hand_out(id);
        storage.hand_out(id);
        assert_eq!(storage.writer_flag[&id], 2);
        assert_eq!(storage.touched[&id], 2);

        // The payload starts with a zeroed reader-count flag.
        assert_eq!(storage.ring_buffer.reader_count(address), 0);
        let (_, size) = storage.ring_buffer.chunk_header(address);
        assert_eq!(size, MD_SIZE + FLAG_BYTES + 100);
    }

    #[test]
    fn get_signature_signs_over_the_key() {
        let mut storage = create_storage(4096, 1024);
        storage.put("hash-a", &body(10), ()).unwrap();

        let signature = storage.get_signature("hash-a").unwrap();
        let secret = storage.ring_buffer.auth_secret();
        let sign = |key, address, id| crate::auth::sign(&secret, key, address, id).unwrap();
        let expected = sign("hash-a", 0, 0);
        assert_eq!(signature, expected);
        // Not over another key, and not over another handle.
        assert_ne!(signature, sign("hash-b", 0, 0));
        assert_ne!(signature, sign("hash-a", 0, 1));
        assert_eq!(storage.get_signature("hash-b"), None);

        // Another segment has a different secret, hence a different signature.
        let mut other = create_storage(4096, 1024);
        other.put("hash-a", &body(10), ()).unwrap();
        assert_ne!(other.get_signature("hash-a").unwrap(), signature);
    }

    #[test]
    fn is_handle_checks_the_mapping_and_the_signature() {
        let mut storage = create_storage(320, 256);
        let (address, id) = storage.put("hash-a", &body(108), ()).unwrap();
        let signature = storage.get_signature("hash-a").unwrap();

        assert!(storage.is_handle("hash-a", address, id, &signature));
        assert!(!storage.is_handle("hash-a", address + 8, id, &signature));
        assert!(!storage.is_handle("hash-a", address, id + 1, &signature));
        assert!(!storage.is_handle("hash-a", address, id, &signature[1..]));
        let forged =
            crate::auth::sign(&storage.ring_buffer.auth_secret(), "hash-b", address, id).unwrap();
        assert!(!storage.is_handle("hash-a", address, id, &forged));

        // An evicted handle names no cached object.
        storage.hand_out(id);
        storage.untouch(id);
        storage.set_reader_count(address, 1);
        put_handed_out(&mut storage, "hash-b");
        let (address_c, id_c) = storage.put("hash-c", &body(108), ()).unwrap();
        assert!(!storage.is_cached("hash-a"));
        assert!(!storage.is_handle("hash-a", address, id, &signature));

        // A handle is only valid under the key it was signed for.
        let signature_c = storage.get_signature("hash-c").unwrap();
        assert!(storage.is_handle("hash-c", address_c, id_c, &signature_c));
        assert!(!storage.is_handle("hash-b", address_c, id_c, &signature_c));
    }

    #[test]
    fn put_rejects_duplicate_key_without_touching_flags() {
        let mut storage = create_storage(4096, 1024);
        let (_, id) = storage.put("hash-a", &body(10), ()).unwrap();

        assert_eq!(
            storage.put("hash-a", &body(10), ()),
            Err(PutFailure::DuplicateKey)
        );
        assert_eq!(storage.touched[&id], 1);
        assert!(!storage.writer_flag.contains_key(&id));
    }

    #[test]
    fn new_rejects_max_object_size_beyond_the_chunk_size_header() {
        let name = format!("vllm-mm-shm-test-storage-max-{}", std::process::id());
        let ring_buffer = SingleWriterShmRingBuffer::create(4096, &name).unwrap();
        let result = SingleWriterShmObjectStorage::<()>::new(ring_buffer, i32::MAX as usize);
        assert!(matches!(result, Err(Error::MaxObjectSizeTooLarge { .. })));
    }

    #[test]
    fn put_rejects_oversize_object() {
        let mut storage = create_storage(4096, 64);
        assert_eq!(
            storage.put("hash-a", &body(100), ()),
            Err(PutFailure::Oversize)
        );
        assert!(!storage.is_cached("hash-a"));
    }

    #[test]
    fn put_evicts_fully_read_chunks_when_full() {
        use std::sync::Arc;

        // Two 108-byte bodies fit; the third needs eviction.
        let mut storage = create_storage(320, 256);
        let metadata = Arc::new(());
        let cached_metadata = Arc::downgrade(&metadata);
        let (address_a, id_a) = storage.put("hash-a", &body(108), metadata).unwrap();
        storage.hand_out(id_a);
        storage.untouch(id_a);
        let (_, id_b) = storage.put("hash-b", &body(108), Arc::new(())).unwrap();
        storage.hand_out(id_b);
        storage.untouch(id_b);

        // Both chunks are unread: eviction is blocked and the put fails.
        assert_eq!(
            storage.put("hash-c", &body(108), Arc::new(())),
            Err(PutFailure::BufferFull)
        );

        // hash-a is fully read (reader_count = writer_flag * n_readers = 1).
        storage.set_reader_count(address_a, 1);
        storage.put("hash-c", &body(108), Arc::new(())).unwrap();
        assert!(cached_metadata.upgrade().is_none());
        assert!(!storage.is_cached("hash-a"));
        assert!(storage.is_cached("hash-b"));
        assert!(storage.is_cached("hash-c"));
        assert!(!storage.writer_flag.contains_key(&id_a));
        assert!(!storage.id_index.contains_key(&id_a));
    }

    #[test]
    fn touch_blocks_eviction_until_every_touch_is_released() {
        let mut storage = create_storage(320, 256);
        let address_a = put_handed_out(&mut storage, "hash-a");
        put_handed_out(&mut storage, "hash-b");

        // Two concurrent requests look hash-a up. Its only handout is read,
        // so only their touches block eviction.
        let id_a = storage.get_cached("hash-a").unwrap().0.monotonic_id;
        storage.get_cached("hash-a");
        storage.set_reader_count(address_a, 1);
        assert_eq!(
            storage.put("hash-c", &body(108), ()),
            Err(PutFailure::BufferFull)
        );

        // One request finishing keeps the other's protection.
        storage.untouch(id_a);
        assert_eq!(
            storage.put("hash-c", &body(108), ()),
            Err(PutFailure::BufferFull)
        );

        storage.untouch(id_a);
        storage.put("hash-c", &body(108), ()).unwrap();
        assert!(!storage.is_cached("hash-a"));
    }

    #[test]
    fn eviction_respects_writer_flag_threshold() {
        let mut storage = create_storage(320, 256);
        storage.set_n_readers(2);
        let address_a = put_handed_out(&mut storage, "hash-a");
        put_handed_out(&mut storage, "hash-b");

        // Three handouts of hash-a to two readers require six reads.
        let id_a = storage.get_cached("hash-a").unwrap().0.monotonic_id;
        storage.hand_out(id_a);
        storage.hand_out(id_a);
        storage.untouch(id_a);
        storage.set_reader_count(address_a, 5);
        assert_eq!(
            storage.put("hash-c", &body(108), ()),
            Err(PutFailure::BufferFull)
        );

        storage.set_reader_count(address_a, 6);
        storage.put("hash-c", &body(108), ()).unwrap();
        assert!(!storage.is_cached("hash-a"));
    }

    #[test]
    fn clear_empties_all_indices() {
        let mut storage = create_storage(4096, 1024);
        let (_, id) = storage.put("hash-a", &body(10), ()).unwrap();
        storage.touch("hash-a");
        storage.clear();

        assert!(!storage.is_cached("hash-a"));
        assert_eq!(storage.cached_len(), 0);
        assert!(storage.writer_flag.is_empty());
        assert!(storage.id_index.is_empty());
        assert!(storage.touched.is_empty());
        // Releasing a touch taken before the clear is a no-op.
        storage.untouch(id);
    }
}
