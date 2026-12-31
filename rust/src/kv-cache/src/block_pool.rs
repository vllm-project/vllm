// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Physical block pool: arena storage, intrusive free/LRU queue with cached-head
//! splicing, ref counts, secondary/partial hashes, CoW hash moves, and optional
//! metrics tracking.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::num::NonZeroU32;

use rustc_hash::{FxHashMap, FxHasher};
use smallvec::SmallVec;

use crate::error::{KVCacheError, Result, bail_invalid_config, bail_invariant};

pub(crate) const METRIC_ALLOCATED: u8 = 0;
pub(crate) const METRIC_ACCESSED: u8 = 1;
pub(crate) const METRIC_EVICTED: u8 = 2;

// Block 0 is the null block and is never cached, so 0 unambiguously marks
// overflow buckets that hold multiple block IDs under the same 64-bit fingerprint.
const OVERFLOW_SENTINEL: u32 = 0;

/// Compact block hash storing up to 32 bytes (SHA-256 / xxHash-128) inline
/// without heap allocation, spilling to the heap only for longer keys.
pub type BlockHash = SmallVec<[u8; 32]>;

/// Compute the 64-bit fingerprint used to index `BlockPool::cached_blocks`.
#[inline]
pub(crate) fn fingerprint_block_hash(bytes: &[u8]) -> u64 {
    let mut hasher = FxHasher::default();
    bytes.hash(&mut hasher);
    hasher.finish()
}

/// No-op hasher for maps keyed by a precomputed `u64` fingerprint.
#[derive(Default)]
struct IdentityU64Hasher(u64);

impl Hasher for IdentityU64Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0 = fingerprint_block_hash(bytes);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FingerprintMap<V> = HashMap<u64, V, BuildHasherDefault<IdentityU64Hasher>>;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CacheKey {
    // Keep `fingerprint` first so derived `PartialEq` rejects mismatches in one u64 check.
    fingerprint: u64,
    pub group_id: usize,
    pub block_hash: BlockHash,
}

impl CacheKey {
    #[inline]
    pub(crate) fn new(group_id: usize, block_hash: BlockHash) -> Self {
        let fingerprint = fingerprint_block_hash(block_hash.as_slice());
        Self {
            fingerprint,
            group_id,
            block_hash,
        }
    }

    #[inline]
    fn matches(&self, group_id: usize, fingerprint: u64, block_hash: &[u8]) -> bool {
        self.fingerprint == fingerprint
            && self.group_id == group_id
            && self.block_hash.as_slice() == block_hash
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RawKVCacheEvent {
    FullStored {
        group_id: usize,
        block_size: usize,
        num_cached_blocks: usize,
        num_full_blocks: usize,
        stored_indices: Vec<usize>,
    },
    PartialStored {
        group_id: usize,
        num_tokens: usize,
    },
    Removed {
        group_id: usize,
        block_hash: BlockHash,
    },
    AllCleared,
}

/// Hot per-block metadata kept compact (32 bytes, half a cache line) so free-list
/// and ref-count traversals avoid loading cold hash bytes.
#[derive(Default)]
struct BlockState {
    ref_count: u32,
    hash_clear_epoch: u32,
    unmaterialized_epoch: u32,
    previous_free: Option<NonZeroU32>,
    next_free: Option<NonZeroU32>,
    block_hash_num_tokens: usize,
    in_free_queue: bool,
    has_cache_key: bool,
}

pub struct BlockPool {
    enable_caching: bool,
    track_metrics: bool,
    track_events: bool,
    blocks: Vec<BlockState>,
    primary_cache_keys: Vec<Option<CacheKey>>,
    free_head: Option<NonZeroU32>,
    free_tail: Option<NonZeroU32>,
    cached_head: Option<NonZeroU32>,
    num_free_blocks: usize,
    /// Compact per-group fingerprint index (`fp -> block_id`, or `0` for overflow).
    /// Full hash bytes live once in `primary_cache_keys` / `secondary_cache_keys`
    /// and are verified on every hit to guarantee exact equality under collisions.
    cached_blocks: Vec<FingerprintMap<u32>>,
    overflow_blocks: Vec<FingerprintMap<Vec<u32>>>,
    secondary_cache_keys: FxHashMap<u32, Vec<CacheKey>>,
    /// Current step epoch for O(1) unmaterialized-block tracking and clearing.
    step_epoch: u32,
    metrics_ops: Vec<(u8, u32)>,
    raw_events: Vec<RawKVCacheEvent>,
}

impl BlockPool {
    pub(crate) fn new(
        num_blocks: usize,
        num_groups: usize,
        enable_caching: bool,
        track_metrics: bool,
        track_events: bool,
    ) -> Result<Self> {
        if num_blocks == 0 {
            bail_invalid_config!("the KV cache pool must include at least the null block");
        }
        let mut blocks = (0..num_blocks).map(|_| BlockState::default()).collect::<Vec<_>>();
        for (block_id, state) in blocks.iter_mut().enumerate().skip(1) {
            state.previous_free = NonZeroU32::new((block_id - 1) as u32);
            state.next_free = (block_id + 1 < num_blocks)
                .then(|| NonZeroU32::new((block_id + 1) as u32))
                .flatten();
            state.in_free_queue = true;
        }
        let (free_head, free_tail, num_free_blocks) = if num_blocks > 1 {
            (
                NonZeroU32::new(1),
                NonZeroU32::new((num_blocks - 1) as u32),
                num_blocks - 1,
            )
        } else {
            (None, None, 0)
        };
        Ok(Self {
            enable_caching,
            track_metrics,
            track_events,
            blocks,
            primary_cache_keys: vec![None; num_blocks],
            free_head,
            free_tail,
            cached_head: None,
            num_free_blocks,
            cached_blocks: (0..num_groups).map(|_| FingerprintMap::default()).collect(),
            overflow_blocks: (0..num_groups).map(|_| FingerprintMap::default()).collect(),
            secondary_cache_keys: FxHashMap::default(),
            step_epoch: 1,
            metrics_ops: Vec::new(),
            raw_events: Vec::new(),
        })
    }

    pub(crate) fn tracks_events(&self) -> bool {
        self.track_events
    }

    pub(crate) fn record_full_blocks_stored(
        &mut self,
        group_id: usize,
        block_size: usize,
        num_cached_blocks: usize,
        num_full_blocks: usize,
        stored_indices: Vec<usize>,
    ) {
        if self.track_events {
            self.raw_events.push(RawKVCacheEvent::FullStored {
                group_id,
                block_size,
                num_cached_blocks,
                num_full_blocks,
                stored_indices,
            });
        }
    }

    fn state(&self, block_id: u32) -> Result<&BlockState> {
        self.blocks
            .get(block_id as usize)
            .ok_or_else(|| KVCacheError::block_id_out_of_range(block_id, self.blocks.len()))
    }

    fn state_mut(&mut self, block_id: u32) -> Result<&mut BlockState> {
        let num_blocks = self.blocks.len();
        self.blocks
            .get_mut(block_id as usize)
            .ok_or_else(|| KVCacheError::block_id_out_of_range(block_id, num_blocks))
    }

    fn remove_free(&mut self, block_id: u32) -> Result<()> {
        let state = self.state(block_id)?;
        if !state.in_free_queue {
            bail_invariant!("block {block_id} is not in the free queue");
        }
        let nz_id = NonZeroU32::new(block_id);
        let previous = state.previous_free;
        let next = state.next_free;
        if let Some(previous) = previous {
            self.blocks[previous.get() as usize].next_free = next;
        } else {
            self.free_head = next;
        }
        if let Some(next) = next {
            self.blocks[next.get() as usize].previous_free = previous;
        } else {
            self.free_tail = previous;
        }
        if self.cached_head == nz_id {
            self.cached_head = next;
        }
        let state = &mut self.blocks[block_id as usize];
        state.previous_free = None;
        state.next_free = None;
        state.in_free_queue = false;
        self.num_free_blocks -= 1;
        Ok(())
    }

    fn pop_free(&mut self) -> Result<u32> {
        let block_id = self.free_head.ok_or_else(KVCacheError::no_free_blocks)?.get();
        self.remove_free(block_id)?;
        Ok(block_id)
    }

    fn link_free_slice(
        &mut self,
        block_ids: &[u32],
        before: Option<NonZeroU32>,
        after: Option<NonZeroU32>,
    ) {
        if block_ids.is_empty() {
            return;
        }
        let mut previous = before;
        for &block_id in block_ids {
            let nz_id = NonZeroU32::new(block_id);
            let state = &mut self.blocks[block_id as usize];
            state.previous_free = previous;
            state.next_free = None;
            state.in_free_queue = true;
            if let Some(prev) = previous {
                self.blocks[prev.get() as usize].next_free = nz_id;
            }
            previous = nz_id;
        }
        let first = NonZeroU32::new(block_ids[0]);
        let last = NonZeroU32::new(block_ids[block_ids.len() - 1]);
        if before.is_none() {
            self.free_head = first;
        }
        self.blocks[block_ids[block_ids.len() - 1] as usize].next_free = after;
        if let Some(next) = after {
            self.blocks[next.get() as usize].previous_free = last;
        } else {
            self.free_tail = last;
        }
        self.num_free_blocks += block_ids.len();
    }

    fn prepend_free(&mut self, block_ids: &[u32]) {
        self.link_free_slice(block_ids, None, self.free_head);
    }

    fn append_free(&mut self, block_ids: &[u32]) {
        if block_ids.is_empty() {
            return;
        }
        self.link_free_slice(block_ids, self.free_tail, None);
        if self.cached_head.is_none() {
            self.cached_head = NonZeroU32::new(block_ids[0]);
        }
    }

    fn insert_before_cached(&mut self, block_ids: &[u32]) {
        let after = self.cached_head;
        let before = after.map_or(self.free_tail, |t| {
            self.blocks[t.get() as usize].previous_free
        });
        self.link_free_slice(block_ids, before, after);
    }

    fn clear_unmaterialized_epochs(&mut self) {
        self.step_epoch = self.step_epoch.wrapping_add(1);
        if self.step_epoch == 0 {
            for state in &mut self.blocks {
                state.unmaterialized_epoch = 0;
            }
            self.step_epoch = 1;
        }
    }

    fn remove_key_entry(&mut self, group_id: usize, fingerprint: u64, block_id: u32) -> bool {
        let group_map = &mut self.cached_blocks[group_id];
        match group_map.entry(fingerprint) {
            Entry::Occupied(mut entry) => {
                let stored = *entry.get();
                if stored == block_id {
                    entry.remove();
                    return true;
                }
                if stored != OVERFLOW_SENTINEL {
                    return false;
                }
                let overflow_map = &mut self.overflow_blocks[group_id];
                let Some(ids) = overflow_map.get_mut(&fingerprint) else {
                    return false;
                };
                let Some(index) = ids.iter().position(|&id| id == block_id) else {
                    return false;
                };
                ids.remove(index);
                match ids.len() {
                    0 => {
                        overflow_map.remove(&fingerprint);
                        entry.remove();
                    }
                    1 => {
                        *entry.get_mut() = ids[0];
                        overflow_map.remove(&fingerprint);
                    }
                    _ => {}
                }
                true
            }
            Entry::Vacant(_) => false,
        }
    }

    fn set_primary_key(&mut self, idx: usize, key: CacheKey, num_tokens: usize) {
        self.blocks[idx].has_cache_key = true;
        self.blocks[idx].block_hash_num_tokens = num_tokens;
        self.primary_cache_keys[idx] = Some(key);
    }

    fn take_primary_key(&mut self, idx: usize) -> Option<CacheKey> {
        if !self.blocks[idx].has_cache_key {
            return None;
        }
        self.blocks[idx].has_cache_key = false;
        self.primary_cache_keys[idx].take()
    }

    fn remove_block_keys(
        &mut self,
        block_id: u32,
        mut on_removed: impl FnMut(&mut Self, CacheKey),
    ) -> bool {
        let Some(primary) = self.take_primary_key(block_id as usize) else {
            return false;
        };
        let mut removed = false;
        if self.remove_key_entry(primary.group_id, primary.fingerprint, block_id) {
            on_removed(self, primary);
            removed = true;
        }
        if !self.secondary_cache_keys.is_empty()
            && let Some(secondaries) = self.secondary_cache_keys.remove(&block_id)
        {
            for key in secondaries {
                if self.remove_key_entry(key.group_id, key.fingerprint, block_id) {
                    on_removed(self, key);
                    removed = true;
                }
            }
        }
        removed
    }

    fn clear_cached_hashes(&mut self, block_id: u32) -> bool {
        let idx = block_id as usize;
        if !self.blocks[idx].has_cache_key {
            return false;
        }
        let removed = self.remove_block_keys(block_id, |pool, key| {
            if pool.track_events {
                pool.raw_events.push(RawKVCacheEvent::Removed {
                    group_id: key.group_id,
                    block_hash: key.block_hash,
                });
            }
        });
        self.blocks[idx].block_hash_num_tokens = 0;
        self.blocks[idx].hash_clear_epoch = self.blocks[idx].hash_clear_epoch.wrapping_add(1);
        removed
    }

    pub(crate) fn maybe_evict_cached_block(&mut self, block_id: u32) -> bool {
        if self.track_metrics {
            self.metrics_ops.push((METRIC_EVICTED, block_id));
        }
        self.clear_cached_hashes(block_id)
    }

    pub(crate) fn allocate(&mut self) -> Result<u32> {
        let block_id = self.pop_free()?;
        if self.enable_caching {
            if self.track_metrics || self.blocks[block_id as usize].has_cache_key {
                self.maybe_evict_cached_block(block_id);
            }
        } else if self.blocks[block_id as usize].has_cache_key {
            self.clear_cached_hashes(block_id);
        }
        let state = &mut self.blocks[block_id as usize];
        if state.ref_count != 0 {
            bail_invariant!("free block {block_id} has ref_count {}", state.ref_count);
        }
        state.ref_count = 1;
        if self.track_metrics {
            self.metrics_ops.push((METRIC_ALLOCATED, block_id));
        }
        Ok(block_id)
    }

    pub(crate) fn allocate_into(&mut self, count: usize, out: &mut Vec<u32>) -> Result<()> {
        if count > self.num_free_blocks {
            return Err(KVCacheError::no_free_blocks());
        }
        let start = out.len();
        out.reserve(count);
        for _ in 0..count {
            out.push(self.allocate()?);
        }
        if count > 1 {
            out[start..].sort_unstable();
        }
        Ok(())
    }

    pub(crate) fn allocate_n(&mut self, count: usize) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        self.allocate_into(count, &mut out)?;
        Ok(out)
    }

    pub fn touch(&mut self, block_ids: &[u32]) -> Result<()> {
        for &block_id in block_ids {
            if block_id != 0 {
                self.state(block_id)?;
            }
        }
        for &block_id in block_ids {
            if block_id == 0 {
                continue;
            }
            if self.blocks[block_id as usize].ref_count == 0 {
                self.remove_free(block_id)?;
            }
            self.blocks[block_id as usize].ref_count += 1;
            if self.track_metrics {
                self.metrics_ops.push((METRIC_ACCESSED, block_id));
            }
        }
        Ok(())
    }

    pub(crate) fn inc_ref(&mut self, block_id: u32) -> Result<()> {
        if block_id == 0 {
            return Ok(());
        }
        let state = self.state_mut(block_id)?;
        state.ref_count += 1;
        Ok(())
    }

    pub(crate) fn is_block_writable(&self, block_id: u32) -> bool {
        if block_id == 0 {
            return false;
        }
        self.blocks
            .get(block_id as usize)
            .is_some_and(|s| s.ref_count == 1 && !s.has_cache_key)
    }

    pub(crate) fn count_evictable(&self, block_ids: &[u32]) -> Result<usize> {
        block_ids.iter().try_fold(0, |count, &block_id| {
            if block_id == 0 {
                return Ok(count);
            }
            Ok(count + usize::from(self.state(block_id)?.ref_count == 0))
        })
    }

    pub(crate) fn release_one(&mut self, block_id: u32) -> Result<()> {
        if block_id == 0 {
            return Ok(());
        }
        let enable_caching = self.enable_caching;
        let state = self.state_mut(block_id)?;
        if state.ref_count == 0 {
            bail_invariant!("cannot free unreferenced block {block_id}");
        }
        state.ref_count -= 1;
        if state.ref_count == 0 {
            if enable_caching && state.has_cache_key {
                self.append_free(&[block_id]);
            } else {
                self.prepend_free(&[block_id]);
            }
        }
        Ok(())
    }

    pub fn release<I>(&mut self, block_ids: I) -> Result<()>
    where
        I: Iterator<Item = u32>,
    {
        let mut decremented = Vec::new();
        let mut reuse_first = Vec::new();
        let mut reuse_last = Vec::new();
        let enable_caching = self.enable_caching;
        for block_id in block_ids {
            if block_id == 0 {
                continue;
            }
            let state = match self.state_mut(block_id) {
                Ok(s) if s.ref_count > 0 => s,
                Ok(_) => {
                    for prev in decremented {
                        self.blocks[prev as usize].ref_count += 1;
                    }
                    bail_invariant!("cannot free unreferenced block {block_id}");
                }
                Err(err) => {
                    for prev in decremented {
                        self.blocks[prev as usize].ref_count += 1;
                    }
                    return Err(err);
                }
            };
            state.ref_count -= 1;
            decremented.push(block_id);
            if state.ref_count == 0 {
                if enable_caching && state.has_cache_key {
                    reuse_last.push(block_id);
                } else {
                    reuse_first.push(block_id);
                }
            }
        }
        self.prepend_free(&reuse_first);
        self.append_free(&reuse_last);
        Ok(())
    }

    pub(crate) fn deprioritize(&mut self, block_ids: &[u32]) -> Result<()> {
        self.deprioritize_impl(block_ids, false)
    }

    pub fn deprioritize_cached(&mut self, block_ids: &[u32]) -> Result<()> {
        self.deprioritize_impl(block_ids, true)
    }

    fn deprioritize_impl(&mut self, block_ids: &[u32], cached_only: bool) -> Result<()> {
        for &block_id in block_ids {
            if block_id != 0 {
                self.state(block_id)?;
            }
        }
        let mut moved = Vec::new();
        for &block_id in block_ids {
            if block_id == 0 {
                continue;
            }
            let state = &self.blocks[block_id as usize];
            if state.ref_count == 0 && state.in_free_queue && (!cached_only || state.has_cache_key)
            {
                self.remove_free(block_id)?;
                moved.push(block_id);
            }
        }
        self.insert_before_cached(&moved);
        Ok(())
    }

    #[inline]
    fn has_secondary_key(&self, block_id: u32, key: &CacheKey) -> bool {
        !self.secondary_cache_keys.is_empty()
            && self.secondary_cache_keys.get(&block_id).is_some_and(|keys| keys.contains(key))
    }

    #[inline]
    fn block_matches_hash(
        &self,
        block_id: u32,
        group_id: usize,
        fingerprint: u64,
        block_hash: &[u8],
    ) -> bool {
        if let Some(primary) = &self.primary_cache_keys[block_id as usize]
            && primary.matches(group_id, fingerprint, block_hash)
        {
            return true;
        }
        !self.secondary_cache_keys.is_empty()
            && self.secondary_cache_keys.get(&block_id).is_some_and(|keys| {
                keys.iter().any(|k| k.matches(group_id, fingerprint, block_hash))
            })
    }

    #[inline]
    pub(crate) fn find_cached_with_fp(
        &self,
        block_hash: &[u8],
        fingerprint: u64,
        group_id: usize,
    ) -> Option<u32> {
        let &stored = self.cached_blocks.get(group_id)?.get(&fingerprint)?;
        if stored != OVERFLOW_SENTINEL {
            return self
                .block_matches_hash(stored, group_id, fingerprint, block_hash)
                .then_some(stored);
        }
        self.overflow_blocks[group_id]
            .get(&fingerprint)?
            .iter()
            .copied()
            .find(|&bid| self.block_matches_hash(bid, group_id, fingerprint, block_hash))
    }

    pub fn find_cached(&self, block_hash: &[u8], group_id: usize) -> Option<u32> {
        self.find_cached_with_fp(block_hash, fingerprint_block_hash(block_hash), group_id)
    }

    pub fn new_step_starts(&mut self) {
        self.clear_unmaterialized_epochs();
    }

    pub fn is_block_unmaterialized(&self, block_id: u32) -> bool {
        self.blocks
            .get(block_id as usize)
            .is_some_and(|state| state.unmaterialized_epoch == self.step_epoch)
    }

    fn insert_hash_key(&mut self, block_id: u32, cache_key: CacheKey, num_tokens: usize) {
        let idx = block_id as usize;
        let group_id = cache_key.group_id;
        let fingerprint = cache_key.fingerprint;
        if !self.blocks[idx].has_cache_key {
            self.set_primary_key(idx, cache_key, num_tokens);
        } else if self.primary_cache_keys[idx].as_ref() == Some(&cache_key) {
            return;
        } else {
            if self.has_secondary_key(block_id, &cache_key) {
                return;
            }
            self.secondary_cache_keys.entry(block_id).or_default().push(cache_key);
        }
        match self.cached_blocks[group_id].entry(fingerprint) {
            Entry::Vacant(entry) => {
                entry.insert(block_id);
            }
            Entry::Occupied(mut entry) => {
                let stored = *entry.get();
                if stored == OVERFLOW_SENTINEL {
                    self.overflow_blocks[group_id].entry(fingerprint).or_default().push(block_id);
                } else {
                    *entry.get_mut() = OVERFLOW_SENTINEL;
                    self.overflow_blocks[group_id].insert(fingerprint, vec![stored, block_id]);
                }
            }
        }
    }

    pub(crate) fn cache(
        &mut self,
        block_id: u32,
        cache_key: CacheKey,
        num_tokens: usize,
        materialized: bool,
    ) -> Result<()> {
        if block_id == 0 {
            return Ok(());
        }
        let state = self.state(block_id)?;
        if state.has_cache_key {
            // Partial -> full promotion of the same cache block.
            if state.block_hash_num_tokens == 0 || state.block_hash_num_tokens >= num_tokens {
                bail_invariant!(
                    "uncached request block {block_id} already has a hash at {} tokens (new={num_tokens})",
                    state.block_hash_num_tokens
                );
            }
            self.clear_cached_hashes(block_id);
        }
        self.insert_hash_key(block_id, cache_key, num_tokens);
        if !materialized {
            self.blocks[block_id as usize].unmaterialized_epoch = self.step_epoch;
        }
        Ok(())
    }

    /// Register a partial prefix-cache key on `block_id`.
    pub(crate) fn cache_partial(
        &mut self,
        block_id: u32,
        cache_key: CacheKey,
        num_tokens: usize,
    ) -> Result<()> {
        if block_id == 0 {
            return Ok(());
        }
        let state = self.state(block_id)?;
        let already_cached = state.has_cache_key
            && (self.primary_cache_keys[block_id as usize].as_ref() == Some(&cache_key)
                || self.has_secondary_key(block_id, &cache_key));
        let newly_populated =
            state.block_hash_num_tokens == 0 || state.block_hash_num_tokens < num_tokens;
        if !already_cached
            && state.has_cache_key
            && state.block_hash_num_tokens > 0
            && state.block_hash_num_tokens < num_tokens
        {
            self.clear_cached_hashes(block_id);
        }
        let group_id = cache_key.group_id;
        self.insert_hash_key(block_id, cache_key, num_tokens);
        if newly_populated {
            self.blocks[block_id as usize].unmaterialized_epoch = self.step_epoch;
        }
        if self.track_events && !already_cached {
            self.raw_events.push(RawKVCacheEvent::PartialStored {
                group_id,
                num_tokens,
            });
        }
        Ok(())
    }

    /// Re-point all prefix-cache entries from `src_block_id` to `dst_block_id`.
    pub(crate) fn move_block_hashes(&mut self, src_block_id: u32, dst_block_id: u32) -> Result<()> {
        let dst = self.state(dst_block_id)?;
        if dst.has_cache_key || self.secondary_cache_keys.contains_key(&dst_block_id) {
            bail_invariant!("destination block {dst_block_id} already has cached hashes");
        }
        self.state(src_block_id)?;
        let src_idx = src_block_id as usize;
        if !self.blocks[src_idx].has_cache_key {
            return Ok(());
        }
        self.blocks[src_idx].hash_clear_epoch =
            self.blocks[src_idx].hash_clear_epoch.wrapping_add(1);
        let num_tokens = std::mem::take(&mut self.blocks[src_idx].block_hash_num_tokens);
        let moved_any = self.remove_block_keys(src_block_id, |pool, key| {
            pool.insert_hash_key(dst_block_id, key, num_tokens);
        });
        if moved_any {
            self.blocks[dst_block_id as usize].unmaterialized_epoch = self.step_epoch;
        }
        Ok(())
    }

    pub fn cache_key(&self, block_id: u32) -> Option<&CacheKey> {
        self.primary_cache_keys.get(block_id as usize).and_then(Option::as_ref)
    }

    pub fn secondary_cache_keys(&self, block_id: u32) -> &[CacheKey] {
        self.secondary_cache_keys.get(&block_id).map_or(&[], Vec::as_slice)
    }

    pub fn block_hash_info(
        &self,
        block_id: u32,
    ) -> Result<(Option<&CacheKey>, &[CacheKey], usize)> {
        let state = self.state(block_id)?;
        Ok((
            self.primary_cache_keys[block_id as usize].as_ref(),
            self.secondary_cache_keys(block_id),
            state.block_hash_num_tokens,
        ))
    }

    pub(crate) fn hash_clear_epoch(&self, block_id: u32) -> u32 {
        self.blocks.get(block_id as usize).map_or(0, |state| state.hash_clear_epoch)
    }

    pub fn hash_num_tokens(&self, block_id: u32) -> usize {
        self.blocks
            .get(block_id as usize)
            .map_or(0, |state| state.block_hash_num_tokens)
    }

    pub fn ref_count(&self, block_id: u32) -> u32 {
        self.blocks.get(block_id as usize).map_or(0, |state| state.ref_count)
    }

    pub fn evict(&mut self, block_ids: Vec<u32>) -> Result<()> {
        for &block_id in &block_ids {
            self.state(block_id)?;
        }
        for block_id in block_ids {
            self.maybe_evict_cached_block(block_id);
        }
        Ok(())
    }

    pub fn filter_unhashed_blocks(&self, blocks: &[u32], include_nulls: bool) -> Vec<u32> {
        blocks
            .iter()
            .copied()
            .filter(|&bid| {
                (include_nulls || bid != 0)
                    && !self.blocks.get(bid as usize).is_some_and(|s| s.has_cache_key)
            })
            .collect()
    }

    pub fn unhashed_block_mask(&self, blocks: &[u32]) -> Vec<bool> {
        blocks
            .iter()
            .map(|&bid| bid != 0 && !self.blocks.get(bid as usize).is_some_and(|s| s.has_cache_key))
            .collect()
    }

    pub fn count_hashed_blocks(&self, blocks: &[u32]) -> usize {
        blocks
            .iter()
            .filter(|&&bid| {
                bid != 0 && self.blocks.get(bid as usize).is_some_and(|s| s.has_cache_key)
            })
            .count()
    }

    pub(crate) fn reset_prefix_cache(&mut self, deferred_blocks: &[u32]) -> bool {
        // A shared block may still have live owners in addition to deferred frees.
        let mut deferred_refs = FxHashMap::default();
        for &id in deferred_blocks {
            if id != 0 {
                *deferred_refs.entry(id).or_insert(0usize) += 1;
            }
        }
        let covered = deferred_refs
            .into_iter()
            .filter(|&(id, count)| self.ref_count(id) as usize == count)
            .count();
        if self.num_free_blocks + covered != self.blocks.len() - 1 {
            return false;
        }
        for group_map in &mut self.cached_blocks {
            group_map.clear();
        }
        for overflow_map in &mut self.overflow_blocks {
            overflow_map.clear();
        }
        self.secondary_cache_keys.clear();
        self.clear_unmaterialized_epochs();
        for (state, key) in self.blocks.iter_mut().zip(self.primary_cache_keys.iter_mut()) {
            state.has_cache_key = false;
            state.block_hash_num_tokens = 0;
            state.hash_clear_epoch = state.hash_clear_epoch.wrapping_add(1);
            *key = None;
        }
        self.cached_head = None;
        if self.track_events {
            self.raw_events.push(RawKVCacheEvent::AllCleared);
        }
        true
    }

    pub fn num_free_blocks(&self) -> usize {
        self.num_free_blocks
    }

    pub fn next_free_block_id(&self, cursor: Option<u32>) -> Option<u32> {
        match cursor {
            None => self.free_head.map(NonZeroU32::get),
            Some(block_id) => self
                .blocks
                .get(block_id as usize)
                .and_then(|state| state.next_free.map(NonZeroU32::get)),
        }
    }

    #[cfg(test)]
    fn free_queue_block_ids(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.num_free_blocks);
        let mut cursor = self.free_head;
        while let Some(block_id) = cursor {
            let id = block_id.get();
            out.push(id);
            cursor = self.blocks[id as usize].next_free;
        }
        out
    }

    pub(crate) fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn usage(&self) -> f64 {
        let usable_blocks = self.blocks.len().saturating_sub(1);
        if usable_blocks == 0 {
            return 0.0;
        }
        1.0 - self.num_free_blocks as f64 / usable_blocks as f64
    }

    pub fn take_metrics_ops(&mut self) -> Vec<(u8, u32)> {
        std::mem::take(&mut self.metrics_ops)
    }

    pub(crate) fn raw_events_len(&self) -> usize {
        self.raw_events.len()
    }

    /// Drop uncommitted `FullStored`/`PartialStored` events added at or after
    /// `checkpoint` when an operation fails mid-way, preventing cross-request
    /// event misattribution on the next successful call.
    pub(crate) fn drop_stored_events_since(&mut self, checkpoint: usize) {
        if checkpoint >= self.raw_events.len() {
            return;
        }
        let mut idx = checkpoint;
        while idx < self.raw_events.len() {
            if matches!(
                self.raw_events[idx],
                RawKVCacheEvent::FullStored { .. } | RawKVCacheEvent::PartialStored { .. }
            ) {
                self.raw_events.remove(idx);
            } else {
                idx += 1;
            }
        }
    }

    pub fn take_raw_events(&mut self) -> Vec<RawKVCacheEvent> {
        std::mem::take(&mut self.raw_events)
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;

    use super::*;

    fn pool(num_blocks: usize) -> BlockPool {
        BlockPool::new(num_blocks, 1, true, false, false).unwrap()
    }

    #[test]
    fn errors_name_the_failure() {
        let mut pool = pool(3);
        let out_of_range = pool.touch(&[7]).unwrap_err();
        let blocks = pool.allocate_n(2).unwrap();
        let exhausted = pool.allocate().unwrap_err();
        pool.release_one(blocks[0]).unwrap();
        let double_free = pool.release_one(blocks[0]).unwrap_err();
        expect![[r#"
            [
                BlockIdOutOfRange {
                    block_id: 7,
                    num_blocks: 3,
                },
                NoFreeBlocks,
                Invariant {
                    message: "cannot free unreferenced block 1",
                },
            ]
        "#]]
        .assert_debug_eq(&[out_of_range, exhausted, double_free].map(|e| e.into_inner()));
    }

    #[test]
    fn reset_requires_all_shared_references_to_be_deferred() {
        let mut pool = pool(2);
        let id = pool.allocate().unwrap();
        pool.touch(&[id]).unwrap();
        assert!(!pool.reset_prefix_cache(&[id]));
        assert!(pool.reset_prefix_cache(&[id, id]));
        assert_eq!(pool.num_free_blocks(), 0);
        pool.release([id, id].into_iter()).unwrap();
        assert_eq!(pool.num_free_blocks(), 1);
    }

    #[test]
    fn freed_cached_block_stays_findable_until_reallocated() {
        let mut pool = pool(2);
        let block_id = pool.allocate().unwrap();
        pool.cache(
            block_id,
            CacheKey::new(0, b"h0".as_slice().into()),
            16,
            false,
        )
        .unwrap();
        pool.release_one(block_id).unwrap();
        assert_eq!(pool.find_cached(b"h0", 0), Some(block_id));

        assert_eq!(pool.allocate().unwrap(), block_id);
        assert_eq!(pool.find_cached(b"h0", 0), None);
    }

    #[test]
    fn deprioritize_cached_skips_unhashed_blocks() {
        let mut pool = pool(5);
        let blocks = pool.allocate_n(4).unwrap();
        let (u1, u2, c1, c2) = (blocks[0], blocks[1], blocks[2], blocks[3]);
        pool.cache(c1, CacheKey::new(0, b"h1".as_slice().into()), 16, false).unwrap();
        pool.cache(c2, CacheKey::new(0, b"h2".as_slice().into()), 16, false).unwrap();
        pool.cache_partial(c2, CacheKey::new(0, b"h2_alias".as_slice().into()), 8)
            .unwrap();
        pool.release([u1, u2, c1, c2].into_iter()).unwrap();
        assert_eq!(pool.free_queue_block_ids(), vec![u1, u2, c1, c2]);

        // Unhashed block u1 stays at the front; cached block c2 moves before c1.
        pool.deprioritize_cached(&[0, u1, c2]).unwrap();
        assert_eq!(pool.free_queue_block_ids(), vec![u1, u2, c2, c1]);

        let (null_primary, null_sec, null_tok) = pool.block_hash_info(0).unwrap();
        assert!(null_primary.is_none() && null_sec.is_empty() && null_tok == 0);
        let (primary, secondaries, num_tokens) = pool.block_hash_info(c2).unwrap();
        assert_eq!(primary.unwrap().block_hash.as_ref(), b"h2");
        assert_eq!(secondaries.len(), 1);
        assert_eq!(secondaries[0].block_hash.as_ref(), b"h2_alias");
        assert_eq!(num_tokens, 16);
    }

    #[test]
    fn release_is_atomic_on_invalid_or_duplicate_id() {
        let mut pool = pool(5);
        let blocks = pool.allocate_n(2).unwrap();
        let (b1, b2) = (blocks[0], blocks[1]);
        let before_fq = pool.free_queue_block_ids();

        // Out-of-range ID mid-batch must roll back b1's refcount and leave free queue untouched.
        assert!(pool.release([b1, 900].into_iter()).is_err());
        assert_eq!(pool.ref_count(b1), 1);
        assert_eq!(pool.free_queue_block_ids(), before_fq);

        // Duplicate ID exceeding refcount must roll back completely as well.
        assert!(pool.release([b1, b1].into_iter()).is_err());
        assert_eq!(pool.ref_count(b1), 1);
        assert_eq!(pool.ref_count(b2), 1);
        assert_eq!(pool.free_queue_block_ids(), before_fq);
    }

    #[test]
    fn drop_stored_events_since_retains_removed_events() {
        let mut pool = BlockPool::new(3, 1, true, false, true).unwrap();
        let b1 = pool.allocate().unwrap();
        pool.cache(b1, CacheKey::new(0, b"h1".as_slice().into()), 16, false).unwrap();
        pool.record_full_blocks_stored(0, 16, 0, 1, vec![0]);
        let checkpoint = pool.raw_events_len();
        pool.record_full_blocks_stored(0, 16, 1, 2, vec![1]);
        pool.evict(vec![b1]).unwrap();
        pool.drop_stored_events_since(checkpoint);

        let events = pool.take_raw_events();
        assert_eq!(events.len(), 2);
        assert!(matches!(events[0], RawKVCacheEvent::FullStored { .. }));
        assert!(matches!(events[1], RawKVCacheEvent::Removed { .. }));
    }

    #[test]
    fn block_state_fits_in_half_cache_line() {
        assert_eq!(std::mem::size_of::<BlockState>(), 32);
    }

    #[test]
    fn block_hash_handles_inline_and_heap_keys() {
        let mut pool = BlockPool::new(4, 1, true, false, true).unwrap();
        let blocks = pool.allocate_n(3).unwrap();
        let h_empty: &[u8] = b"";
        let h32 = [0xABu8; 32];
        let h64 = [0xCDu8; 64];

        pool.cache(
            blocks[0],
            CacheKey::new(0, BlockHash::from_slice(h_empty)),
            16,
            false,
        )
        .unwrap();
        pool.cache(
            blocks[1],
            CacheKey::new(0, BlockHash::from_slice(&h32)),
            16,
            false,
        )
        .unwrap();
        pool.cache(
            blocks[2],
            CacheKey::new(0, BlockHash::from_slice(&h64)),
            16,
            false,
        )
        .unwrap();

        assert_eq!(pool.find_cached(h_empty, 0), Some(blocks[0]));
        assert_eq!(pool.find_cached(&h32, 0), Some(blocks[1]));
        assert_eq!(pool.find_cached(&h64, 0), Some(blocks[2]));
        assert_eq!(pool.find_cached(&[0xCDu8; 32], 0), None);

        pool.evict(vec![blocks[1], blocks[2]]).unwrap();
        assert_eq!(pool.find_cached(&h32, 0), None);
        assert_eq!(pool.find_cached(&h64, 0), None);
        assert_eq!(pool.find_cached(h_empty, 0), Some(blocks[0]));

        let removed: Vec<BlockHash> = pool
            .take_raw_events()
            .into_iter()
            .filter_map(|ev| match ev {
                RawKVCacheEvent::Removed { block_hash, .. } => Some(block_hash),
                _ => None,
            })
            .collect();
        assert_eq!(
            removed,
            vec![BlockHash::from_slice(&h32), BlockHash::from_slice(&h64)]
        );
    }

    #[test]
    fn overflow_preserves_fifo_order_and_collapses_back_to_single() {
        let mut pool = pool(5);
        let blocks = pool.allocate_n(3).unwrap();
        let (b1, b2, b3) = (blocks[0], blocks[1], blocks[2]);

        for &bid in &[b1, b2, b3] {
            pool.cache(bid, CacheKey::new(0, b"dup".as_slice().into()), 16, false).unwrap();
        }
        let fp = fingerprint_block_hash(b"dup");
        assert_eq!(pool.cached_blocks[0].get(&fp), Some(&OVERFLOW_SENTINEL));
        assert_eq!(pool.find_cached(b"dup", 0), Some(b1));

        pool.evict(vec![b1]).unwrap();
        assert_eq!(pool.find_cached(b"dup", 0), Some(b2));
        assert_eq!(pool.cached_blocks[0].get(&fp), Some(&OVERFLOW_SENTINEL));

        pool.evict(vec![b2]).unwrap();
        assert_eq!(pool.find_cached(b"dup", 0), Some(b3));
        assert_eq!(pool.cached_blocks[0].get(&fp), Some(&b3));
        assert!(pool.overflow_blocks[0].is_empty());

        pool.evict(vec![b3]).unwrap();
        assert_eq!(pool.find_cached(b"dup", 0), None);
        assert!(pool.cached_blocks[0].is_empty());
    }

    #[test]
    fn fingerprint_collision_verifies_exact_hash_bytes() {
        let mut pool = pool(4);
        let blocks = pool.allocate_n(2).unwrap();
        let (b1, b2) = (blocks[0], blocks[1]);
        let forced_fp = 0x1234_5678_9ABC_DEF0;
        let k1 = CacheKey {
            group_id: 0,
            block_hash: b"key_one".as_slice().into(),
            fingerprint: forced_fp,
        };
        let k2 = CacheKey {
            group_id: 0,
            block_hash: b"key_two".as_slice().into(),
            fingerprint: forced_fp,
        };

        pool.cache(b1, k1, 16, false).unwrap();
        assert_eq!(pool.find_cached_with_fp(b"key_one", forced_fp, 0), Some(b1));
        assert_eq!(pool.find_cached_with_fp(b"key_two", forced_fp, 0), None);

        pool.cache(b2, k2, 16, false).unwrap();
        assert_eq!(pool.find_cached_with_fp(b"key_one", forced_fp, 0), Some(b1));
        assert_eq!(pool.find_cached_with_fp(b"key_two", forced_fp, 0), Some(b2));
        assert_eq!(pool.find_cached_with_fp(b"key_three", forced_fp, 0), None);

        pool.evict(vec![b1]).unwrap();
        assert_eq!(pool.find_cached_with_fp(b"key_one", forced_fp, 0), None);
        assert_eq!(pool.find_cached_with_fp(b"key_two", forced_fp, 0), Some(b2));
    }

    #[test]
    fn unmaterialized_epoch_handles_step_clear_and_wraparound() {
        let mut pool = pool(4);
        let blocks = pool.allocate_n(2).unwrap();
        let (b1, b2) = (blocks[0], blocks[1]);

        pool.cache(b1, CacheKey::new(0, b"h1".as_slice().into()), 16, false).unwrap();
        assert!(pool.is_block_unmaterialized(b1));
        assert!(!pool.is_block_unmaterialized(0));

        pool.new_step_starts();
        assert!(!pool.is_block_unmaterialized(b1));

        pool.step_epoch = u32::MAX;
        pool.cache(b2, CacheKey::new(0, b"h2".as_slice().into()), 16, false).unwrap();
        assert!(pool.is_block_unmaterialized(b2));

        pool.new_step_starts();
        assert_eq!(pool.step_epoch, 1);
        assert!(!pool.is_block_unmaterialized(b2));
        assert!(!pool.is_block_unmaterialized(b1));
    }
}
