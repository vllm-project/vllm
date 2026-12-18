// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Independent `SlidingWindowManager`, `DFlashSlidingWindowManager`, and
//! `SparseSlidingWindowManager` implementations (mirroring
//! `vllm/v1/core/single_type_kv_cache_manager.py`).

use rustc_hash::{FxHashMap, FxHashSet};

use crate::block_pool::BlockPool;
use crate::block_table::{BlockHashSource, BlockTable, ReqId};
use crate::error::{Result, bail_invalid_config, bail_invariant};
use crate::managers::{
    AllocCheckContext, CacheContext, CachedBlockState, CoordConfig, LookupKey, PrefixCacheManager,
    SingleTypeManager, SkipEvictionManager, StepOutputs, adopt_local_blocks,
    allocate_external_blocks_in_table, apply_consumer_cow, cache_full_blocks_in_table,
    capped_required_blocks, estimate_table_cached_tokens, record_table_blocks_for_zeroing,
    remove_blocks_in_range_early_stop, scan_groups_forward, standard_blocks_to_allocate,
};

fn is_sliding_window_block_reachable(
    block_size: usize,
    sliding_window_reach: usize,
    alignment_tokens: usize,
    block_index: usize,
    retention_interval: Option<usize>,
    boundaries: &[usize],
) -> bool {
    if !alignment_tokens.is_multiple_of(block_size) {
        return true;
    }
    let need = sliding_window_reach.div_ceil(block_size);
    let segment_tokens = match retention_interval {
        None => Some(alignment_tokens),
        Some(0) => None,
        Some(interval) => Some(interval),
    };
    if let Some(segment_tokens) = segment_tokens {
        let per_segment = segment_tokens / block_size;
        if need >= per_segment || block_index % per_segment >= per_segment - need {
            return true;
        }
    }
    if retention_interval.is_some() {
        for &boundary_tokens in boundaries {
            let aligned = boundary_tokens / alignment_tokens * alignment_tokens;
            let end = aligned / block_size;
            if end.saturating_sub(need) <= block_index && block_index < end {
                return true;
            }
        }
    }
    false
}

pub(crate) struct SlidingWindowManager {
    group_id: usize,
    block_size: usize,
    window_size: usize,
    extra_retained_tokens: usize,
    prefix_cacheable: bool,
    same_step_hits: bool,
    max_admission_blocks: usize,
    requests: FxHashMap<ReqId, CachedBlockState>,
    partial_hits: FxHashMap<ReqId, (usize, u32)>,
    cached_block_ids_this_step: FxHashSet<u32>,
}

impl SlidingWindowManager {
    pub(crate) fn new(
        group_id: usize,
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    ) -> Result<Self> {
        if block_size == 0 {
            bail_invalid_config!("group {group_id} block size must be positive");
        }
        if window_size == 0 {
            bail_invalid_config!("sliding-window groups require a positive window size");
        }
        Ok(Self {
            group_id,
            block_size,
            window_size,
            extra_retained_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
            requests: FxHashMap::default(),
            partial_hits: FxHashMap::default(),
            cached_block_ids_this_step: FxHashSet::default(),
        })
    }

    fn sliding_window_reach(&self) -> usize {
        self.window_size.saturating_sub(1) + self.extra_retained_tokens
    }

    fn is_block_reachable(
        &self,
        coord: &CoordConfig,
        block_index: usize,
        retention_interval: Option<usize>,
        boundaries: &[usize],
    ) -> bool {
        is_sliding_window_block_reachable(
            self.block_size,
            self.sliding_window_reach(),
            coord.cache_hit_alignment_tokens,
            block_index,
            retention_interval,
            boundaries,
        )
    }

    fn record_same_step_cached(
        &mut self,
        pool: &BlockPool,
        req_id: ReqId,
        before: usize,
        after: usize,
    ) {
        if self.same_step_hits || after <= before {
            return;
        }
        if let Some(state) = self.requests.get(&req_id) {
            for idx in before..after {
                let bid = state.table.get(idx).unwrap_or(0);
                if bid != 0 && pool.cache_key(bid).is_some() {
                    self.cached_block_ids_this_step.insert(bid);
                }
            }
        }
    }

    fn skipped_tokens(&self, processed_tokens: usize) -> usize {
        processed_tokens
            .saturating_sub(self.window_size.saturating_sub(1))
            .saturating_sub(self.extra_retained_tokens)
    }

    fn allocate_new_blocks_with_unbacked(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        num_tokens: usize,
        unbacked: usize,
    ) -> Result<Option<BlockTable>> {
        let state = self.requests.entry(req_id).or_default();
        let mut allocated = Vec::new();
        if !self.partial_hits.is_empty()
            && let Some((block_idx, source_block_id)) = self.partial_hits.remove(&req_id)
        {
            let cow_bid = pool.allocate()?;
            apply_consumer_cow(
                pool,
                outputs,
                self.group_id,
                &mut state.table,
                block_idx,
                source_block_id,
                cow_bid,
                "partial-hit CoW source block invalid",
            )?;
            outputs.push_new_block_id(self.group_id, cow_bid);
            allocated.push(cow_bid);
        }

        let num_nulls = unbacked.saturating_sub(state.table.total_len());
        state.table.push_nulls(num_nulls);
        let count = num_tokens.div_ceil(self.block_size).saturating_sub(state.table.total_len());
        if count > 0 {
            let new_start = allocated.len();
            pool.allocate_into(count, &mut allocated)?;
            let new_ids = &allocated[new_start..];
            if coord.needs_kv_cache_zeroing {
                outputs.extend_new_block_ids(self.group_id, new_ids);
            }
            state.table.extend_from_slice(new_ids);
        }
        Ok((num_nulls > 0 || !allocated.is_empty())
            .then(|| BlockTable::from_tail(num_nulls, allocated)))
    }
}

impl SingleTypeManager for SlidingWindowManager {
    fn block_size(&self) -> usize {
        self.block_size
    }

    fn defers_hit(&self, computed: &BlockTable) -> bool {
        if self.cached_block_ids_this_step.is_empty() || computed.is_empty() {
            return false;
        }
        for &bid in computed.as_slice().iter().rev() {
            if bid == 0 {
                break;
            }
            if self.cached_block_ids_this_step.contains(&bid) {
                return true;
            }
        }
        false
    }

    fn new_step_starts(&mut self, _pool: &mut BlockPool) -> Result<()> {
        self.cached_block_ids_this_step.clear();
        Ok(())
    }

    fn on_prefix_cache_reset(&mut self) {
        self.cached_block_ids_this_step.clear();
    }

    fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        _coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
    ) -> Result<usize> {
        if self.defers_hit(p.computed_blocks) {
            return Ok(pool.num_blocks() + 1);
        }
        let req_opt = p.req_id.and_then(|id| self.requests.get(&id));
        let table_len = req_opt.map_or(0, |r| r.table.total_len());
        let is_cached_tracked = req_opt.is_some_and(|r| r.has_cached_entry);
        let num_skipped = self.skipped_tokens(p.total_computed_tokens) / self.block_size;
        standard_blocks_to_allocate(
            pool,
            self.block_size,
            self.max_admission_blocks,
            table_len,
            is_cached_tracked,
            p.num_tokens,
            0,
            num_skipped,
            true,
            p,
        )
    }

    fn add_local_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        req_id: ReqId,
        computed: &BlockTable,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
    ) -> Result<()> {
        let total = num_local_computed_tokens + num_external_computed_tokens;
        let num_skipped = self.skipped_tokens(total) / self.block_size;
        let state = self.requests.entry(req_id).or_default();
        let (cached_blocks, partial_hit) = adopt_local_blocks(
            pool,
            coord.enable_caching,
            self.block_size,
            computed,
            num_skipped,
            num_local_computed_tokens,
            &mut state.table,
        )?;
        state.cached_blocks = cached_blocks;
        state.has_cached_entry = true;
        if let Some(hit) = partial_hit {
            self.partial_hits.insert(req_id, hit);
        }
        Ok(())
    }

    fn allocate_external_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
        _num_tokens_main_model: usize,
        skip_zeroing: bool,
    ) -> Result<()> {
        let total = num_local_computed_tokens + num_external_computed_tokens;
        let skipped = self.skipped_tokens(total);
        let state = self.requests.entry(req_id).or_default();
        allocate_external_blocks_in_table(
            pool,
            outputs,
            self.group_id,
            &mut state.table,
            self.block_size,
            skipped,
            0,
            num_local_computed_tokens,
            num_external_computed_tokens,
            coord.needs_kv_cache_zeroing && !skip_zeroing,
        )
    }

    fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        _request_id: &str,
        num_tokens: usize,
        _num_tokens_main_model: usize,
        _num_encoder_tokens: usize,
        _reachable_boundaries: &[usize],
    ) -> Result<Option<BlockTable>> {
        self.allocate_new_blocks_with_unbacked(pool, outputs, coord, req_id, num_tokens, 0)
    }

    fn free(&mut self, pool: &mut BlockPool, req_id: ReqId) -> Result<()> {
        self.partial_hits.remove(&req_id);
        if let Some(state) = self.requests.remove(&req_id) {
            pool.release(state.table.live_slice().iter().copied().rev())?;
        }
        Ok(())
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId, out: &mut Vec<u32>) {
        self.partial_hits.remove(&req_id);
        if let Some(state) = self.requests.remove(&req_id) {
            out.extend_from_slice(state.table.live_slice());
        }
    }

    fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        self.requests.get(&req_id).map_or(&[], |r| r.table.blocks.as_slice())
    }

    fn record_blocks_for_zeroing(
        &self,
        req_id: ReqId,
        start_token: usize,
        outputs: &mut StepOutputs,
    ) -> Result<()> {
        if let Some(state) = self.requests.get(&req_id) {
            record_table_blocks_for_zeroing(
                &state.table,
                self.group_id,
                self.block_size,
                start_token,
                outputs,
            )?;
        }
        Ok(())
    }

    fn as_prefix_cache(&self) -> Option<&dyn PrefixCacheManager> {
        Some(self)
    }

    fn as_prefix_cache_mut(&mut self) -> Option<&mut dyn PrefixCacheManager> {
        Some(self)
    }

    fn as_skip_eviction_mut(&mut self) -> Option<&mut dyn SkipEvictionManager> {
        Some(self)
    }
}

impl PrefixCacheManager for SlidingWindowManager {
    fn is_prefix_cache_enabled(&self) -> bool {
        self.prefix_cacheable
    }

    fn lookup_key(&self) -> Option<LookupKey> {
        self.prefix_cacheable.then_some(LookupKey::SlidingWindow {
            block_size: self.block_size,
            window_size: self.window_size,
            extra_retained_tokens: self.extra_retained_tokens,
        })
    }

    fn needs_prompt_metadata(&self, _enable_caching: bool, _hash_block_size: usize) -> bool {
        false
    }

    fn find_longest_cache_hit_groups(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        group_ids: &[usize],
        block_hashes: &dyn BlockHashSource,
        max_length: usize,
        _num_request_tokens: Option<usize>,
        num_hashes: usize,
    ) -> Result<(Vec<BlockTable>, usize)> {
        let block_size = self.block_size;
        let alignment_tokens = coord.cache_hit_alignment_tokens;
        let max_blocks =
            (max_length / block_size).min(num_hashes * coord.hash_block_size / block_size);
        if max_blocks == 0 {
            return Ok((group_ids.iter().map(|_| BlockTable::default()).collect(), 0));
        }

        let required_contiguous = self.sliding_window_reach().div_ceil(block_size).max(1);
        let mut matched: Vec<Vec<u32>> =
            group_ids.iter().map(|_| Vec::with_capacity(required_contiguous)).collect();
        let mut cached = Vec::with_capacity(group_ids.len());
        let mut num_contiguous = 0;
        let mut match_start = 0;
        let mut match_found = false;

        for index in (0..max_blocks).rev() {
            let hash_idx = coord.group_hash_index(block_size, index);
            if block_hashes.lookup_groups(pool, hash_idx, group_ids, &mut cached)? {
                if num_contiguous == 0
                    && block_size != alignment_tokens
                    && !((index + 1) * block_size).is_multiple_of(alignment_tokens)
                {
                    continue;
                }
                for (run, &block_id) in matched.iter_mut().zip(&cached) {
                    run.push(block_id);
                }
                num_contiguous += 1;
                if num_contiguous >= required_contiguous {
                    match_start = index;
                    match_found = true;
                    break;
                }
            } else if num_contiguous > 0 {
                for run in &mut matched {
                    run.clear();
                }
                num_contiguous = 0;
            }
        }

        for run in &mut matched {
            run.reverse();
        }
        let leading_nulls = if match_found { match_start } else { 0 };
        if !match_found {
            while !matched[0].is_empty()
                && block_size != alignment_tokens
                && !(matched[0].len() * block_size).is_multiple_of(alignment_tokens)
            {
                for run in &mut matched {
                    run.pop();
                }
            }
        }

        let hit_tokens = (leading_nulls + matched[0].len()) * block_size;
        let tables = matched
            .into_iter()
            .map(|blocks| BlockTable::from_tail(leading_nulls, blocks))
            .collect();
        Ok((tables, hit_tokens))
    }

    fn has_cached_entry(&self, req_id: ReqId) -> bool {
        self.requests.get(&req_id).is_some_and(|r| r.has_cached_entry)
    }

    fn needs_caching(
        &self,
        _pool: &BlockPool,
        _coord: &CoordConfig,
        _num_groups: usize,
        req_id: ReqId,
        max_cacheable: usize,
        _processed_computed_tokens: usize,
        _num_prompt_tokens: Option<usize>,
    ) -> bool {
        if !self.prefix_cacheable {
            return false;
        }
        let cached = self.requests.get(&req_id).map_or(0, |r| r.cached_blocks);
        cached < max_cacheable / self.block_size
    }

    fn cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        _outputs: &mut StepOutputs,
        coord: &CoordConfig,
        ctx: &CacheContext<'_>,
    ) -> Result<()> {
        if !self.prefix_cacheable {
            return Ok(());
        }
        let sliding_window_reach = self.sliding_window_reach();
        let block_size = self.block_size;
        let group_id = self.group_id;
        let retention_interval = coord.retention_interval;
        let boundaries = ctx.reachable_boundaries;
        let alignment_tokens = coord.cache_hit_alignment_tokens;
        let state = self.requests.entry(ctx.req_id).or_default();
        let (before, after) = cache_full_blocks_in_table(
            pool,
            coord,
            group_id,
            block_size,
            ctx.request_id,
            &state.table,
            &mut state.cached_blocks,
            &mut state.has_cached_entry,
            ctx.block_hashes,
            ctx.effective_tokens,
            |block_index| {
                is_sliding_window_block_reachable(
                    block_size,
                    sliding_window_reach,
                    alignment_tokens,
                    block_index,
                    retention_interval,
                    boundaries,
                )
            },
        )?;
        self.record_same_step_cached(pool, ctx.req_id, before, after);
        Ok(())
    }

    fn get_num_cached_blocks(&self, req_id: ReqId) -> Option<usize> {
        self.requests
            .get(&req_id)
            .filter(|r| r.has_cached_entry)
            .map(|r| r.cached_blocks)
    }

    fn num_cached_entries(&self) -> usize {
        self.requests.values().filter(|r| r.has_cached_entry).count()
    }

    fn estimate_cached_tokens(&self, pool: &BlockPool, req_id: ReqId) -> Option<usize> {
        self.prefix_cacheable.then(|| {
            self.requests
                .get(&req_id)
                .map_or(0, |r| estimate_table_cached_tokens(pool, &r.table))
        })
    }
}

impl SkipEvictionManager for SlidingWindowManager {
    fn remove_skipped_blocks(
        &mut self,
        pool: &mut BlockPool,
        _coord: &CoordConfig,
        req_id: ReqId,
        processed_tokens: usize,
        _num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        let skipped = self.skipped_tokens(processed_tokens);
        if skipped == 0 {
            return Ok(());
        }
        let Some(state) = self.requests.get_mut(&req_id) else {
            return Ok(());
        };
        remove_blocks_in_range_early_stop(pool, &mut state.table, 0, skipped / self.block_size)
    }
}

/// Shared state and lifecycle for tail-backed sliding-window managers
/// (`DFlashSlidingWindowManager` and `SparseSlidingWindowManager`).
struct TailBackedSlidingWindow {
    inner: SlidingWindowManager,
    tail_tokens: usize,
    /// High-water null-prefix cursor (`_TailBackedSlidingWindowManager._num_null_prefix_blocks`).
    released_prefix_blocks: FxHashMap<ReqId, usize>,
}

impl TailBackedSlidingWindow {
    fn new(
        group_id: usize,
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    ) -> Result<Self> {
        Ok(Self {
            inner: SlidingWindowManager::new(
                group_id,
                block_size,
                window_size,
                extra_retained_tokens,
                prefix_cacheable,
                same_step_hits,
                max_admission_blocks,
            )?,
            tail_tokens,
            released_prefix_blocks: FxHashMap::default(),
        })
    }

    fn reserve_blocks(&self, req_id: Option<ReqId>, num_tokens: usize) -> usize {
        let req_opt = req_id.and_then(|id| self.inner.requests.get(&id));
        let released =
            req_id.and_then(|id| self.released_prefix_blocks.get(&id).copied()).unwrap_or(0);
        let num_held = req_opt.map_or(0, |r| r.table.count_nonzero_from(released));
        capped_required_blocks(
            self.inner.block_size,
            self.inner.max_admission_blocks,
            num_tokens,
            true,
        )
        .saturating_sub(num_held)
    }

    fn remove_skipped_blocks(
        &mut self,
        pool: &mut BlockPool,
        req_id: ReqId,
        processed_tokens: usize,
    ) -> Result<()> {
        let skipped = self.inner.skipped_tokens(processed_tokens);
        if skipped == 0 {
            return Ok(());
        }
        let Some(state) = self.inner.requests.get_mut(&req_id) else {
            return Ok(());
        };
        let last_block = (skipped / self.inner.block_size).min(state.table.total_len());
        let cursor = self.released_prefix_blocks.entry(req_id).or_insert(0);
        let start = *cursor;
        let mut released = Vec::new();
        state.table.clear_range_rev(start, last_block, false, None, &mut released);
        *cursor = start.max(last_block);
        if !released.is_empty() {
            pool.release(released.into_iter())?;
        }
        Ok(())
    }

    fn free(&mut self, pool: &mut BlockPool, req_id: ReqId) -> Result<()> {
        self.released_prefix_blocks.remove(&req_id);
        self.inner.free(pool, req_id)
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId, out: &mut Vec<u32>) {
        self.released_prefix_blocks.remove(&req_id);
        self.inner.pop_blocks_for_free(req_id, out);
    }
}

/// DFlash sliding-window manager: composes `TailBackedSlidingWindow`.
pub(crate) struct DFlashSlidingWindowManager {
    tb: TailBackedSlidingWindow,
}

impl DFlashSlidingWindowManager {
    pub(crate) fn new(
        group_id: usize,
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    ) -> Result<Self> {
        Ok(Self {
            tb: TailBackedSlidingWindow::new(
                group_id,
                block_size,
                window_size,
                extra_retained_tokens,
                tail_tokens,
                prefix_cacheable,
                same_step_hits,
                max_admission_blocks,
            )?,
        })
    }

    fn unbacked_leading_blocks(&self, num_tokens_main_model: usize) -> usize {
        num_tokens_main_model.saturating_sub(self.tb.tail_tokens) / self.tb.inner.block_size
    }
}

impl SingleTypeManager for DFlashSlidingWindowManager {
    fn block_size(&self) -> usize {
        self.tb.inner.block_size
    }

    fn defers_hit(&self, computed: &BlockTable) -> bool {
        self.tb.inner.defers_hit(computed)
    }

    fn new_step_starts(&mut self, pool: &mut BlockPool) -> Result<()> {
        self.tb.inner.new_step_starts(pool)
    }

    fn on_prefix_cache_reset(&mut self) {
        self.tb.inner.on_prefix_cache_reset();
    }

    fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        _coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
    ) -> Result<usize> {
        if self.tb.inner.defers_hit(p.computed_blocks) {
            return Ok(pool.num_blocks() + 1);
        }
        if p.apply_admission_cap {
            return Ok(self.tb.reserve_blocks(p.req_id, p.num_tokens));
        }
        let req_opt = p.req_id.and_then(|id| self.tb.inner.requests.get(&id));
        let table_len = req_opt.map_or(0, |r| r.table.total_len());
        let is_cached_tracked = req_opt.is_some_and(|r| r.has_cached_entry);
        let unbacked = self.unbacked_leading_blocks(p.num_tokens_main_model);
        let num_skipped =
            self.tb.inner.skipped_tokens(p.total_computed_tokens) / self.tb.inner.block_size;
        standard_blocks_to_allocate(
            pool,
            self.tb.inner.block_size,
            self.tb.inner.max_admission_blocks,
            table_len,
            is_cached_tracked,
            p.num_tokens,
            unbacked,
            num_skipped,
            true,
            p,
        )
    }

    fn add_local_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        req_id: ReqId,
        computed: &BlockTable,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
    ) -> Result<()> {
        self.tb.inner.add_local_computed_blocks(
            pool,
            coord,
            req_id,
            computed,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
    }

    fn allocate_external_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
        num_tokens_main_model: usize,
        skip_zeroing: bool,
    ) -> Result<()> {
        let total = num_local_computed_tokens + num_external_computed_tokens;
        let unbacked = self.unbacked_leading_blocks(num_tokens_main_model);
        let skipped = self.tb.inner.skipped_tokens(total);
        let state = self.tb.inner.requests.entry(req_id).or_default();
        allocate_external_blocks_in_table(
            pool,
            outputs,
            self.tb.inner.group_id,
            &mut state.table,
            self.tb.inner.block_size,
            skipped,
            unbacked,
            num_local_computed_tokens,
            num_external_computed_tokens,
            coord.needs_kv_cache_zeroing && !skip_zeroing,
        )
    }

    fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        _request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        _num_encoder_tokens: usize,
        _reachable_boundaries: &[usize],
    ) -> Result<Option<BlockTable>> {
        let unbacked = self.unbacked_leading_blocks(num_tokens_main_model);
        self.tb
            .inner
            .allocate_new_blocks_with_unbacked(pool, outputs, coord, req_id, num_tokens, unbacked)
    }

    fn free(&mut self, pool: &mut BlockPool, req_id: ReqId) -> Result<()> {
        self.tb.free(pool, req_id)
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId, out: &mut Vec<u32>) {
        self.tb.pop_blocks_for_free(req_id, out);
    }

    fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        self.tb.inner.request_block_slice(req_id)
    }

    fn record_blocks_for_zeroing(
        &self,
        req_id: ReqId,
        start_token: usize,
        outputs: &mut StepOutputs,
    ) -> Result<()> {
        self.tb.inner.record_blocks_for_zeroing(req_id, start_token, outputs)
    }

    fn as_prefix_cache(&self) -> Option<&dyn PrefixCacheManager> {
        Some(self)
    }

    fn as_prefix_cache_mut(&mut self) -> Option<&mut dyn PrefixCacheManager> {
        Some(self)
    }

    fn as_skip_eviction_mut(&mut self) -> Option<&mut dyn SkipEvictionManager> {
        Some(self)
    }
}

impl PrefixCacheManager for DFlashSlidingWindowManager {
    fn is_prefix_cache_enabled(&self) -> bool {
        self.tb.inner.prefix_cacheable
    }

    fn lookup_key(&self) -> Option<LookupKey> {
        self.tb.inner.prefix_cacheable.then_some(LookupKey::DFlashSlidingWindow {
            block_size: self.tb.inner.block_size,
            window_size: self.tb.inner.window_size,
            extra_retained_tokens: self.tb.inner.extra_retained_tokens,
        })
    }

    fn needs_prompt_metadata(&self, _enable_caching: bool, _hash_block_size: usize) -> bool {
        false
    }

    fn find_longest_cache_hit_groups(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        group_ids: &[usize],
        block_hashes: &dyn BlockHashSource,
        max_length: usize,
        num_request_tokens: Option<usize>,
        num_hashes: usize,
    ) -> Result<(Vec<BlockTable>, usize)> {
        let block_size = self.tb.inner.block_size;
        let alignment_tokens = coord.cache_hit_alignment_tokens;
        let req_len = num_request_tokens.unwrap_or(max_length);
        let max_num_blocks = max_length / block_size;
        let loop_end = max_num_blocks.min(num_hashes * coord.hash_block_size / block_size);
        let num_retained =
            self.tb.inner.window_size.saturating_sub(1) + self.tb.inner.extra_retained_tokens;
        let start = (req_len.saturating_sub(num_retained) / block_size).min(max_num_blocks);

        let matched = scan_groups_forward(
            pool,
            coord.hash_block_size,
            block_size,
            block_hashes,
            group_ids,
            start,
            loop_end,
        )?;
        let num_blocks = start + matched[0].len();

        let aligned_blocks =
            (num_blocks * block_size / alignment_tokens) * (alignment_tokens / block_size);
        let tables = matched
            .into_iter()
            .map(|tail| {
                let mut tbl = BlockTable::from_tail(start, tail);
                tbl.truncate(aligned_blocks);
                tbl
            })
            .collect();
        Ok((tables, aligned_blocks * block_size))
    }

    fn has_cached_entry(&self, req_id: ReqId) -> bool {
        self.tb.inner.has_cached_entry(req_id)
    }

    fn needs_caching(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        num_groups: usize,
        req_id: ReqId,
        max_cacheable: usize,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> bool {
        self.tb.inner.needs_caching(
            pool,
            coord,
            num_groups,
            req_id,
            max_cacheable,
            processed_computed_tokens,
            num_prompt_tokens,
        )
    }

    fn cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        _outputs: &mut StepOutputs,
        coord: &CoordConfig,
        ctx: &CacheContext<'_>,
    ) -> Result<()> {
        if !self.tb.inner.prefix_cacheable {
            return Ok(());
        }
        let group_id = self.tb.inner.group_id;
        let block_size = self.tb.inner.block_size;
        let num_retained =
            self.tb.inner.window_size.saturating_sub(1) + self.tb.inner.extra_retained_tokens;
        let alignment_tokens = coord.cache_hit_alignment_tokens;
        let retention_interval = coord.retention_interval;
        let boundaries = ctx.reachable_boundaries;
        let state = self.tb.inner.requests.entry(ctx.req_id).or_default();
        let (before, after) = cache_full_blocks_in_table(
            pool,
            coord,
            group_id,
            block_size,
            ctx.request_id,
            &state.table,
            &mut state.cached_blocks,
            &mut state.has_cached_entry,
            ctx.block_hashes,
            ctx.effective_tokens,
            |block_index| {
                if retention_interval.is_none() {
                    return true;
                }
                for &boundary_tokens in boundaries {
                    let hit_tokens = boundary_tokens / alignment_tokens * alignment_tokens;
                    let first_read = (boundary_tokens + 1).saturating_sub(num_retained);
                    let start = first_read / block_size;
                    let end = hit_tokens / block_size;
                    if start <= block_index && block_index < end {
                        return true;
                    }
                }
                false
            },
        )?;
        self.tb.inner.record_same_step_cached(pool, ctx.req_id, before, after);
        Ok(())
    }

    fn get_num_cached_blocks(&self, req_id: ReqId) -> Option<usize> {
        self.tb.inner.get_num_cached_blocks(req_id)
    }

    fn num_cached_entries(&self) -> usize {
        self.tb.inner.num_cached_entries()
    }

    fn estimate_cached_tokens(&self, pool: &BlockPool, req_id: ReqId) -> Option<usize> {
        self.tb.inner.estimate_cached_tokens(pool, req_id)
    }
}

impl SkipEvictionManager for DFlashSlidingWindowManager {
    fn remove_skipped_blocks(
        &mut self,
        pool: &mut BlockPool,
        _coord: &CoordConfig,
        req_id: ReqId,
        processed_tokens: usize,
        _num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        self.tb.remove_skipped_blocks(pool, req_id, processed_tokens)
    }
}

/// Sparse sliding-window manager: backs only step tails and reachable
/// prefix-cache tails with physical blocks (mirroring
/// `SparseSlidingWindowManager`).
pub(crate) struct SparseSlidingWindowManager {
    tb: TailBackedSlidingWindow,
}

impl SparseSlidingWindowManager {
    pub(crate) fn new(
        group_id: usize,
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    ) -> Result<Self> {
        Ok(Self {
            tb: TailBackedSlidingWindow::new(
                group_id,
                block_size,
                window_size,
                extra_retained_tokens,
                tail_tokens,
                prefix_cacheable,
                same_step_hits,
                max_admission_blocks,
            )?,
        })
    }

    fn is_slot_backed(
        &self,
        coord: &CoordConfig,
        block_index: usize,
        num_tokens_main_model: usize,
        reachable_boundaries: &[usize],
    ) -> bool {
        let tail =
            num_tokens_main_model.saturating_sub(self.tb.tail_tokens) / self.tb.inner.block_size;
        block_index >= tail
            || self
                .tb
                .inner
                .is_block_reachable(coord, block_index, Some(0), reachable_boundaries)
    }
}

impl SingleTypeManager for SparseSlidingWindowManager {
    fn block_size(&self) -> usize {
        self.tb.inner.block_size
    }

    fn defers_hit(&self, computed: &BlockTable) -> bool {
        self.tb.inner.defers_hit(computed)
    }

    fn new_step_starts(&mut self, pool: &mut BlockPool) -> Result<()> {
        self.tb.inner.new_step_starts(pool)
    }

    fn on_prefix_cache_reset(&mut self) {
        self.tb.inner.on_prefix_cache_reset();
    }

    fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
    ) -> Result<usize> {
        if self.tb.inner.defers_hit(p.computed_blocks) {
            return Ok(pool.num_blocks() + 1);
        }
        if p.apply_admission_cap {
            return Ok(self.tb.reserve_blocks(p.req_id, p.num_tokens));
        }
        let num_blocks = self.tb.inner.get_num_blocks_to_allocate(pool, coord, p)?;
        let table_len = p
            .req_id
            .and_then(|id| self.tb.inner.requests.get(&id))
            .map_or(0, |r| r.table.total_len());
        let start = (table_len + p.computed_blocks.total_len())
            .max(p.total_computed_tokens.div_ceil(self.tb.inner.block_size));
        let end = p.num_tokens.div_ceil(self.tb.inner.block_size);
        let unbacked = (start..end)
            .filter(|&idx| {
                !self.is_slot_backed(coord, idx, p.num_tokens_main_model, p.reachable_boundaries)
            })
            .count();
        Ok(num_blocks - unbacked)
    }

    fn add_local_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        req_id: ReqId,
        computed: &BlockTable,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
    ) -> Result<()> {
        self.tb.inner.add_local_computed_blocks(
            pool,
            coord,
            req_id,
            computed,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
    }

    fn allocate_external_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
        num_tokens_main_model: usize,
        skip_zeroing: bool,
    ) -> Result<()> {
        self.tb.inner.allocate_external_computed_blocks(
            pool,
            outputs,
            coord,
            req_id,
            num_local_computed_tokens,
            num_external_computed_tokens,
            num_tokens_main_model,
            skip_zeroing,
        )
    }

    fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        _request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        _num_encoder_tokens: usize,
        reachable_boundaries: &[usize],
    ) -> Result<Option<BlockTable>> {
        if self.tb.inner.partial_hits.contains_key(&req_id) {
            bail_invariant!("SparseSlidingWindowManager does not support partial hits");
        }
        let start = self.tb.inner.requests.get(&req_id).map_or(0, |r| r.table.total_len());
        let end = num_tokens.div_ceil(self.tb.inner.block_size);
        if start >= end {
            return Ok(None);
        }
        let mask: Vec<bool> = (start..end)
            .map(|idx| self.is_slot_backed(coord, idx, num_tokens_main_model, reachable_boundaries))
            .collect();
        let backed_count = mask.iter().filter(|&&b| b).count();
        let allocated = pool.allocate_n(backed_count)?;
        if coord.needs_kv_cache_zeroing && !allocated.is_empty() {
            outputs.extend_new_block_ids(self.tb.inner.group_id, &allocated);
        }
        let mut alloc_iter = allocated.into_iter();
        let entries: Vec<u32> = mask
            .into_iter()
            .map(|backed| {
                if backed {
                    alloc_iter.next().expect("exact count")
                } else {
                    0
                }
            })
            .collect();
        let state = self.tb.inner.requests.entry(req_id).or_default();
        state.table.extend_from_slice(&entries);
        Ok(Some(BlockTable::from_dense(entries)))
    }

    fn free(&mut self, pool: &mut BlockPool, req_id: ReqId) -> Result<()> {
        self.tb.free(pool, req_id)
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId, out: &mut Vec<u32>) {
        self.tb.pop_blocks_for_free(req_id, out);
    }

    fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        self.tb.inner.request_block_slice(req_id)
    }

    fn record_blocks_for_zeroing(
        &self,
        req_id: ReqId,
        start_token: usize,
        outputs: &mut StepOutputs,
    ) -> Result<()> {
        self.tb.inner.record_blocks_for_zeroing(req_id, start_token, outputs)
    }

    fn as_prefix_cache(&self) -> Option<&dyn PrefixCacheManager> {
        Some(self)
    }

    fn as_prefix_cache_mut(&mut self) -> Option<&mut dyn PrefixCacheManager> {
        Some(self)
    }

    fn as_skip_eviction_mut(&mut self) -> Option<&mut dyn SkipEvictionManager> {
        Some(self)
    }
}

impl PrefixCacheManager for SparseSlidingWindowManager {
    fn is_prefix_cache_enabled(&self) -> bool {
        self.tb.inner.prefix_cacheable
    }

    fn lookup_key(&self) -> Option<LookupKey> {
        self.tb.inner.lookup_key()
    }

    fn needs_prompt_metadata(&self, _enable_caching: bool, _hash_block_size: usize) -> bool {
        true
    }

    fn find_longest_cache_hit_groups(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        group_ids: &[usize],
        block_hashes: &dyn BlockHashSource,
        max_length: usize,
        num_request_tokens: Option<usize>,
        num_hashes: usize,
    ) -> Result<(Vec<BlockTable>, usize)> {
        self.tb.inner.find_longest_cache_hit_groups(
            pool,
            coord,
            group_ids,
            block_hashes,
            max_length,
            num_request_tokens,
            num_hashes,
        )
    }

    fn has_cached_entry(&self, req_id: ReqId) -> bool {
        self.tb.inner.has_cached_entry(req_id)
    }

    fn needs_caching(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        num_groups: usize,
        req_id: ReqId,
        max_cacheable: usize,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> bool {
        self.tb.inner.needs_caching(
            pool,
            coord,
            num_groups,
            req_id,
            max_cacheable,
            processed_computed_tokens,
            num_prompt_tokens,
        )
    }

    fn cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        ctx: &CacheContext<'_>,
    ) -> Result<()> {
        self.tb.inner.cache_blocks(pool, outputs, coord, ctx)
    }

    fn get_num_cached_blocks(&self, req_id: ReqId) -> Option<usize> {
        self.tb.inner.get_num_cached_blocks(req_id)
    }

    fn num_cached_entries(&self) -> usize {
        self.tb.inner.num_cached_entries()
    }

    fn estimate_cached_tokens(&self, pool: &BlockPool, req_id: ReqId) -> Option<usize> {
        self.tb.inner.estimate_cached_tokens(pool, req_id)
    }
}

impl SkipEvictionManager for SparseSlidingWindowManager {
    fn remove_skipped_blocks(
        &mut self,
        pool: &mut BlockPool,
        _coord: &CoordConfig,
        req_id: ReqId,
        processed_tokens: usize,
        _num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        self.tb.remove_skipped_blocks(pool, req_id, processed_tokens)
    }
}
