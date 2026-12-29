// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Physical block pool: arena storage, intrusive free/LRU queue with cached-head
//! splicing, ref counts, secondary/partial hashes, CoW hash moves, unpin reuse
//! notifications, and optional metrics tracking.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::{KVCacheError, Result, bail_invalid_config, bail_invariant};

pub(crate) const METRIC_ALLOCATED: u8 = 0;
pub(crate) const METRIC_ACCESSED: u8 = 1;
pub(crate) const METRIC_EVICTED: u8 = 2;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CacheKey {
    pub group_id: usize,
    pub block_hash: Box<[u8]>,
}

impl CacheKey {
    pub(crate) fn new(group_id: usize, block_hash: Box<[u8]>) -> Self {
        Self {
            group_id,
            block_hash,
        }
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
        block_hash: Box<[u8]>,
    },
    AllCleared,
}

#[derive(Default)]
struct BlockState {
    ref_count: u32,
    hash_clear_epoch: u32,
    cache_key: Option<CacheKey>,
    block_hash_num_tokens: usize,
    previous_free: Option<u32>,
    next_free: Option<u32>,
    in_free_queue: bool,
}

pub struct BlockPool {
    enable_caching: bool,
    track_metrics: bool,
    track_events: bool,
    blocks: Vec<BlockState>,
    free_head: Option<u32>,
    free_tail: Option<u32>,
    cached_head: Option<u32>,
    num_free_blocks: usize,
    cached_blocks: Vec<FxHashMap<Box<[u8]>, Vec<u32>>>,
    secondary_cache_keys: FxHashMap<u32, Vec<CacheKey>>,
    /// Physical blocks whose cached KV/state contents are populated by the
    /// current step (via CoW or forward()) and therefore not yet materialized
    /// on device before this step's forward pass starts.
    unmaterialized_block_ids: FxHashSet<u32>,
    metrics_ops: Vec<(u8, u32)>,
    raw_events: Vec<RawKVCacheEvent>,
    reuse_watchers: FxHashMap<u32, u64>,
    next_reuse_watcher_seq: u64,
    triggered_reuse_ids: Vec<u32>,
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
            state.previous_free = (block_id > 1).then_some((block_id - 1) as u32);
            state.next_free = (block_id + 1 < num_blocks).then_some((block_id + 1) as u32);
            state.in_free_queue = true;
        }
        let (free_head, free_tail, num_free_blocks) = if num_blocks > 1 {
            (Some(1), Some((num_blocks - 1) as u32), num_blocks - 1)
        } else {
            (None, None, 0)
        };
        Ok(Self {
            enable_caching,
            track_metrics,
            track_events,
            blocks,
            free_head,
            free_tail,
            cached_head: None,
            num_free_blocks,
            cached_blocks: (0..num_groups).map(|_| FxHashMap::default()).collect(),
            secondary_cache_keys: FxHashMap::default(),
            unmaterialized_block_ids: FxHashSet::default(),
            metrics_ops: Vec::new(),
            raw_events: Vec::new(),
            reuse_watchers: FxHashMap::default(),
            next_reuse_watcher_seq: 0,
            triggered_reuse_ids: Vec::new(),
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
        let previous = state.previous_free;
        let next = state.next_free;
        if let Some(previous) = previous {
            self.blocks[previous as usize].next_free = next;
        } else {
            self.free_head = next;
        }
        if let Some(next) = next {
            self.blocks[next as usize].previous_free = previous;
        } else {
            self.free_tail = previous;
        }
        if self.cached_head == Some(block_id) {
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
        let block_id = self.free_head.ok_or_else(KVCacheError::no_free_blocks)?;
        self.remove_free(block_id)?;
        Ok(block_id)
    }

    fn link_free_slice(&mut self, block_ids: &[u32], before: Option<u32>, after: Option<u32>) {
        if block_ids.is_empty() {
            return;
        }
        let mut previous = before;
        for &block_id in block_ids {
            let state = &mut self.blocks[block_id as usize];
            state.previous_free = previous;
            state.next_free = None;
            state.in_free_queue = true;
            if let Some(prev) = previous {
                self.blocks[prev as usize].next_free = Some(block_id);
            }
            previous = Some(block_id);
        }
        let first = block_ids[0];
        let last = block_ids[block_ids.len() - 1];
        if before.is_none() {
            self.free_head = Some(first);
        }
        self.blocks[last as usize].next_free = after;
        if let Some(next) = after {
            self.blocks[next as usize].previous_free = Some(last);
        } else {
            self.free_tail = Some(last);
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
            self.cached_head = Some(block_ids[0]);
        }
    }

    fn insert_before_cached(&mut self, block_ids: &[u32]) {
        let after = self.cached_head;
        let before = after.map_or(self.free_tail, |t| self.blocks[t as usize].previous_free);
        self.link_free_slice(block_ids, before, after);
    }

    fn remove_key_entry(&mut self, cache_key: &CacheKey, block_id: u32) -> bool {
        let group_map = &mut self.cached_blocks[cache_key.group_id];
        let mut removed = false;
        let remove_entry = if let Some(block_ids) = group_map.get_mut(&cache_key.block_hash) {
            if let Some(index) = block_ids.iter().position(|&id| id == block_id) {
                block_ids.remove(index);
                removed = true;
            }
            block_ids.is_empty()
        } else {
            false
        };
        if remove_entry {
            group_map.remove(&cache_key.block_hash);
        }
        removed
    }

    fn clear_cached_hashes(&mut self, block_id: u32) -> bool {
        let Some(primary) = self.blocks[block_id as usize].cache_key.take() else {
            return false;
        };
        let mut removed = false;
        if self.remove_key_entry(&primary, block_id) {
            removed = true;
            if self.track_events {
                self.raw_events.push(RawKVCacheEvent::Removed {
                    group_id: primary.group_id,
                    block_hash: primary.block_hash,
                });
            }
        }
        if let Some(secondaries) = self.secondary_cache_keys.remove(&block_id) {
            for key in secondaries {
                if self.remove_key_entry(&key, block_id) {
                    removed = true;
                    if self.track_events {
                        self.raw_events.push(RawKVCacheEvent::Removed {
                            group_id: key.group_id,
                            block_hash: key.block_hash,
                        });
                    }
                }
            }
        }
        self.blocks[block_id as usize].block_hash_num_tokens = 0;
        self.blocks[block_id as usize].hash_clear_epoch =
            self.blocks[block_id as usize].hash_clear_epoch.wrapping_add(1);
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
        if !self.reuse_watchers.is_empty() && self.reuse_watchers.remove(&block_id).is_some() {
            self.triggered_reuse_ids.push(block_id);
        }
        if self.enable_caching {
            if self.track_metrics || self.blocks[block_id as usize].cache_key.is_some() {
                self.maybe_evict_cached_block(block_id);
            }
        } else if self.blocks[block_id as usize].cache_key.is_some() {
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

    pub fn allocate_n(&mut self, count: usize) -> Result<Vec<u32>> {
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
            .is_some_and(|s| s.ref_count == 1 && s.cache_key.is_none())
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
            if enable_caching && state.cache_key.is_some() {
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
                if enable_caching && state.cache_key.is_some() {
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

    pub fn unpin(&mut self, block_ids: &[u32]) -> Result<()> {
        let mut decremented = Vec::with_capacity(block_ids.len());
        let mut released = Vec::new();
        for &block_id in block_ids {
            if block_id == 0 {
                for prev in decremented {
                    self.blocks[prev as usize].ref_count += 1;
                }
                bail_invariant!("cannot unpin null block");
            }
            let state = match self.state_mut(block_id) {
                Ok(s) if s.ref_count > 0 => s,
                Ok(_) => {
                    for prev in decremented {
                        self.blocks[prev as usize].ref_count += 1;
                    }
                    bail_invariant!("cannot unpin unreferenced block {block_id}");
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
                released.push(block_id);
            }
        }
        for &block_id in &decremented {
            self.reuse_watchers.entry(block_id).or_insert_with(|| {
                let seq = self.next_reuse_watcher_seq;
                self.next_reuse_watcher_seq += 1;
                seq
            });
        }
        self.append_free(&released);
        Ok(())
    }

    pub fn deprioritize(&mut self, block_ids: &[u32]) -> Result<()> {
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
            if state.ref_count == 0
                && state.in_free_queue
                && (!cached_only || state.cache_key.is_some())
            {
                self.remove_free(block_id)?;
                moved.push(block_id);
            }
        }
        self.insert_before_cached(&moved);
        Ok(())
    }

    pub fn find_cached(&self, block_hash: &[u8], group_id: usize) -> Option<u32> {
        self.cached_blocks
            .get(group_id)?
            .get(block_hash)
            .and_then(|block_ids| block_ids.first().copied())
    }

    pub fn new_step_starts(&mut self) {
        self.unmaterialized_block_ids.clear();
    }

    pub fn is_block_unmaterialized(&self, block_id: u32) -> bool {
        self.unmaterialized_block_ids.contains(&block_id)
    }

    fn insert_hash_key(&mut self, block_id: u32, cache_key: CacheKey, num_tokens: usize) {
        let state = &mut self.blocks[block_id as usize];
        if state.cache_key.is_none() {
            state.cache_key = Some(cache_key.clone());
            state.block_hash_num_tokens = num_tokens;
        } else if state.cache_key.as_ref() == Some(&cache_key) {
            return;
        } else {
            let group_map = &self.cached_blocks[cache_key.group_id];
            if group_map.get(&cache_key.block_hash).is_some_and(|ids| ids.contains(&block_id)) {
                return;
            }
            self.secondary_cache_keys.entry(block_id).or_default().push(cache_key.clone());
        }
        self.cached_blocks[cache_key.group_id]
            .entry(cache_key.block_hash)
            .or_default()
            .push(block_id);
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
        if state.cache_key.is_some() {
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
            self.unmaterialized_block_ids.insert(block_id);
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
        let already_cached = state.cache_key.as_ref() == Some(&cache_key)
            || self.cached_blocks[cache_key.group_id]
                .get(&cache_key.block_hash)
                .is_some_and(|ids| ids.contains(&block_id));
        let newly_populated =
            state.block_hash_num_tokens == 0 || state.block_hash_num_tokens < num_tokens;
        if !already_cached
            && state.cache_key.is_some()
            && state.block_hash_num_tokens > 0
            && state.block_hash_num_tokens < num_tokens
        {
            self.clear_cached_hashes(block_id);
        }
        let group_id = cache_key.group_id;
        self.insert_hash_key(block_id, cache_key, num_tokens);
        if newly_populated {
            self.unmaterialized_block_ids.insert(block_id);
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
        if dst.cache_key.is_some() || self.secondary_cache_keys.contains_key(&dst_block_id) {
            bail_invariant!("destination block {dst_block_id} already has cached hashes");
        }
        self.state(src_block_id)?;
        let Some(primary) = self.blocks[src_block_id as usize].cache_key.take() else {
            return Ok(());
        };
        self.blocks[src_block_id as usize].hash_clear_epoch =
            self.blocks[src_block_id as usize].hash_clear_epoch.wrapping_add(1);
        let num_tokens =
            std::mem::take(&mut self.blocks[src_block_id as usize].block_hash_num_tokens);
        let mut moved_any = false;
        if self.remove_key_entry(&primary, src_block_id) {
            self.insert_hash_key(dst_block_id, primary, num_tokens);
            moved_any = true;
        }
        if let Some(secondaries) = self.secondary_cache_keys.remove(&src_block_id) {
            for key in secondaries {
                if self.remove_key_entry(&key, src_block_id) {
                    self.insert_hash_key(dst_block_id, key, num_tokens);
                    moved_any = true;
                }
            }
        }
        if moved_any {
            self.unmaterialized_block_ids.insert(dst_block_id);
        }
        Ok(())
    }

    pub fn cache_key(&self, block_id: u32) -> Option<&CacheKey> {
        self.blocks.get(block_id as usize).and_then(|state| state.cache_key.as_ref())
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
            state.cache_key.as_ref(),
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
            .filter(|&bid| (include_nulls || bid != 0) && self.cache_key(bid).is_none())
            .collect()
    }

    pub fn count_hashed_blocks(&self, blocks: &[u32]) -> usize {
        blocks.iter().filter(|&&bid| bid != 0 && self.cache_key(bid).is_some()).count()
    }

    pub(crate) fn reset_prefix_cache(&mut self) -> bool {
        if self.num_free_blocks != self.blocks.len() - 1 {
            return false;
        }
        for group_map in &mut self.cached_blocks {
            group_map.clear();
        }
        self.secondary_cache_keys.clear();
        self.unmaterialized_block_ids.clear();
        if !self.reuse_watchers.is_empty() {
            let mut ordered: Vec<(u64, u32)> =
                self.reuse_watchers.drain().map(|(bid, seq)| (seq, bid)).collect();
            ordered.sort_unstable_by_key(|&(seq, _)| seq);
            self.triggered_reuse_ids.extend(ordered.into_iter().map(|(_, bid)| bid));
        }
        for state in &mut self.blocks {
            state.cache_key = None;
            state.block_hash_num_tokens = 0;
            state.hash_clear_epoch = state.hash_clear_epoch.wrapping_add(1);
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
            None => self.free_head,
            Some(block_id) => self.blocks.get(block_id as usize).and_then(|state| state.next_free),
        }
    }

    #[cfg(test)]
    fn free_queue_block_ids(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.num_free_blocks);
        let mut cursor = self.free_head;
        while let Some(block_id) = cursor {
            out.push(block_id);
            cursor = self.blocks[block_id as usize].next_free;
        }
        out
    }

    pub fn num_uncached_free_blocks(&self, limit: usize) -> usize {
        let mut count = 0;
        let mut cursor = self.free_head;
        while count < limit
            && let Some(block_id) = cursor
        {
            let state = &self.blocks[block_id as usize];
            if state.cache_key.is_some() {
                break;
            }
            count += 1;
            cursor = state.next_free;
        }
        count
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

    pub fn take_triggered_reuse_ids(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.triggered_reuse_ids)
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
    fn reuse_watchers_fire_in_insertion_order_on_reset() {
        let mut pool = pool(5);
        let blocks = pool.allocate_n(4).unwrap();
        // Unpin in non-monotonic order: [3, 1, 4, 2].
        pool.unpin(&[blocks[2], blocks[0], blocks[3], blocks[1]]).unwrap();
        // Re-registering an existing watcher keeps its original position.
        pool.touch(&[blocks[0]]).unwrap();
        pool.unpin(&[blocks[0]]).unwrap();
        // Pop and free block 3 (blocks[2]), then re-unpin it so it moves to the end.
        let reused = pool.allocate().unwrap();
        assert_eq!(reused, blocks[2]);
        assert_eq!(pool.take_triggered_reuse_ids(), vec![blocks[2]]);
        pool.unpin(&[reused]).unwrap();

        assert!(pool.reset_prefix_cache());
        assert_eq!(
            pool.take_triggered_reuse_ids(),
            vec![blocks[0], blocks[3], blocks[1], blocks[2]]
        );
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
    fn unpin_is_atomic_on_invalid_id() {
        let mut pool = pool(4);
        let b1 = pool.allocate().unwrap();
        let before_fq = pool.free_queue_block_ids();

        assert!(pool.unpin(&[b1, 0]).is_err());
        assert_eq!(pool.ref_count(b1), 1);
        assert_eq!(pool.free_queue_block_ids(), before_fq);
        assert!(pool.reuse_watchers.is_empty());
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
}
