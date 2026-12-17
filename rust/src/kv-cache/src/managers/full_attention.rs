// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Independent `FullAttentionManager` and `RswaManager` implementations
//! (mirroring `FullAttentionManager` / `RSWAManager` in
//! `vllm/v1/core/single_type_kv_cache_manager.py`).

use rustc_hash::FxHashMap;

use crate::block_pool::{BlockPool, CacheKey};
use crate::block_table::{BlockHashSource, BlockTable, ReqId, reusable_prefix_length};
use crate::error::{Result, bail_invalid_config};
use crate::managers::{
    AllocCheckContext, CacheContext, CachedBlockState, CoordConfig, LookupKey, PrefixCacheManager,
    SingleTypeManager, SkipEvictionManager, StepOutputs, adopt_local_blocks,
    allocate_external_blocks_in_table, apply_consumer_cow, cache_full_blocks_in_table,
    estimate_table_cached_tokens, record_table_blocks_for_zeroing,
    remove_blocks_in_range_early_stop, scan_groups_forward, standard_blocks_to_allocate,
};

pub(crate) struct FullAttentionManager {
    group_id: usize,
    block_size: usize,
    max_admission_blocks: usize,
    requests: FxHashMap<ReqId, CachedBlockState>,
    partial_hits: FxHashMap<ReqId, (usize, u32)>,
}

impl FullAttentionManager {
    pub(crate) fn new(
        group_id: usize,
        block_size: usize,
        max_admission_blocks: usize,
    ) -> Result<Self> {
        if block_size == 0 {
            bail_invalid_config!("group {group_id} block size must be positive");
        }
        Ok(Self {
            group_id,
            block_size,
            max_admission_blocks,
            requests: FxHashMap::default(),
            partial_hits: FxHashMap::default(),
        })
    }
}

impl SingleTypeManager for FullAttentionManager {
    fn block_size(&self) -> usize {
        self.block_size
    }

    fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        _coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
    ) -> Result<usize> {
        let req_opt = p.req_id.and_then(|id| self.requests.get(&id));
        let table_len = req_opt.map_or(0, |r| r.table.total_len());
        let is_cached_tracked = req_opt.is_some_and(|r| r.has_cached_entry);
        standard_blocks_to_allocate(
            pool,
            self.block_size,
            self.max_admission_blocks,
            table_len,
            is_cached_tracked,
            p.num_tokens,
            0,
            0,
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
        _num_external_computed_tokens: usize,
    ) -> Result<()> {
        let state = self.requests.entry(req_id).or_default();
        let (cached_blocks, partial_hit) = adopt_local_blocks(
            pool,
            coord.enable_caching,
            self.block_size,
            computed,
            0,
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
        let state = self.requests.entry(req_id).or_default();
        allocate_external_blocks_in_table(
            pool,
            outputs,
            self.group_id,
            &mut state.table,
            self.block_size,
            0,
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
        Ok((!allocated.is_empty()).then(|| BlockTable::from_tail(0, allocated)))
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
}

impl PrefixCacheManager for FullAttentionManager {
    fn is_prefix_cache_enabled(&self) -> bool {
        true
    }

    fn lookup_key(&self) -> Option<LookupKey> {
        Some(LookupKey::FullAttention(self.block_size))
    }

    fn needs_prompt_metadata(&self, enable_caching: bool, hash_block_size: usize) -> bool {
        enable_caching && self.block_size != hash_block_size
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
        let fine_grained =
            alignment_tokens < block_size && block_size.is_multiple_of(alignment_tokens);
        let max_full_blocks =
            (max_length / block_size).min(num_hashes * coord.hash_block_size / block_size);

        let mut matched: Vec<Vec<u32>> = if max_full_blocks > 0 {
            scan_groups_forward(
                pool,
                coord.hash_block_size,
                block_size,
                block_hashes,
                group_ids,
                0,
                max_full_blocks,
            )?
        } else {
            group_ids.iter().map(|_| Vec::new()).collect()
        };

        let mut hit_length = matched[0].len() * block_size;

        if fine_grained {
            let scale_factor = block_size / alignment_tokens;
            let first_partial_idx = matched[0].len() * scale_factor;
            let max_partial_idx = (first_partial_idx + scale_factor - 1)
                .min(max_length / alignment_tokens)
                .min(num_hashes);
            let mut tail_blocks = Vec::with_capacity(group_ids.len());
            for fine_idx in (first_partial_idx..max_partial_idx).rev() {
                if block_hashes.lookup_groups(pool, fine_idx, group_ids, &mut tail_blocks)? {
                    for (dst, &bid) in matched.iter_mut().zip(&tail_blocks) {
                        dst.push(bid);
                    }
                    hit_length = (fine_idx + 1) * alignment_tokens;
                    break;
                }
            }
        }

        hit_length -= hit_length % alignment_tokens;
        let num_blocks = hit_length.div_ceil(block_size);
        for dst in &mut matched {
            dst.truncate(num_blocks);
        }
        let tables = matched
            .into_iter()
            .map(|blocks| BlockTable {
                blocks,
                first_live: 0,
            })
            .collect();
        Ok((tables, hit_length))
    }

    fn has_cached_entry(&self, req_id: ReqId) -> bool {
        self.requests.get(&req_id).is_some_and(|r| r.has_cached_entry)
    }

    fn needs_caching(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        _num_groups: usize,
        req_id: ReqId,
        max_cacheable: usize,
        _processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> bool {
        let state_opt = self.requests.get(&req_id);
        let cached = state_opt.map_or(0, |r| r.cached_blocks);
        if cached < max_cacheable / self.block_size {
            return true;
        }
        if let Some(prompt_tokens) = num_prompt_tokens
            && self.block_size != coord.hash_block_size
        {
            let boundary_tokens = reusable_prefix_length(
                prompt_tokens,
                coord.num_hash_lookahead_tokens,
                coord.hash_block_size,
            );
            if boundary_tokens > 0
                && boundary_tokens <= max_cacheable
                && !boundary_tokens.is_multiple_of(self.block_size)
                && let Some(state) = state_opt
                && let Some(block_id) =
                    state.table.get(boundary_tokens / self.block_size).filter(|&bid| bid != 0)
                && state.partial_tail_cached != Some((block_id, pool.hash_clear_epoch(block_id)))
            {
                return true;
            }
        }
        false
    }

    fn cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        _outputs: &mut StepOutputs,
        coord: &CoordConfig,
        ctx: &CacheContext<'_>,
    ) -> Result<()> {
        let state = self.requests.entry(ctx.req_id).or_default();
        cache_full_blocks_in_table(
            pool,
            coord,
            self.group_id,
            self.block_size,
            ctx.request_id,
            &state.table,
            &mut state.cached_blocks,
            &mut state.has_cached_entry,
            ctx.block_hashes,
            ctx.effective_tokens,
            |_| true,
        )?;

        if self.block_size != coord.hash_block_size
            && let Some(prompt_tokens) = ctx.num_prompt_tokens
        {
            let hash_bs = coord.hash_block_size;
            let boundary_tokens =
                reusable_prefix_length(prompt_tokens, coord.num_hash_lookahead_tokens, hash_bs)
                    .min(ctx.hash_len * hash_bs);
            if boundary_tokens > 0
                && boundary_tokens <= ctx.num_cacheable_tokens
                && !boundary_tokens.is_multiple_of(self.block_size)
            {
                let block_idx = boundary_tokens / self.block_size;
                if let Some(block_id) = state.table.get(block_idx).filter(|&bid| bid != 0) {
                    let hash_idx = coord.token_hash_index(boundary_tokens);
                    let block_hash = ctx.block_hashes.extract_boxed(hash_idx)?;
                    pool.cache_partial(
                        block_id,
                        CacheKey::new(self.group_id, block_hash),
                        boundary_tokens,
                    )?;
                    state.partial_tail_cached = Some((block_id, pool.hash_clear_epoch(block_id)));
                }
            }
        }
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
        Some(
            self.requests
                .get(&req_id)
                .map_or(0, |r| estimate_table_cached_tokens(pool, &r.table)),
        )
    }
}

/// R-SWA manager: composes `FullAttentionManager` and adds prompt-to-window
/// gap eviction on `remove_skipped_blocks`.
pub(crate) struct RswaManager {
    inner: FullAttentionManager,
    rswa_window: usize,
}

impl RswaManager {
    pub(crate) fn new(
        group_id: usize,
        block_size: usize,
        rswa_window: usize,
        max_admission_blocks: usize,
    ) -> Result<Self> {
        if rswa_window == 0 {
            bail_invalid_config!("R-SWA groups require a positive rswa_window");
        }
        Ok(Self {
            inner: FullAttentionManager::new(group_id, block_size, max_admission_blocks)?,
            rswa_window,
        })
    }
}

impl SingleTypeManager for RswaManager {
    fn block_size(&self) -> usize {
        self.inner.block_size()
    }

    fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
    ) -> Result<usize> {
        self.inner.get_num_blocks_to_allocate(pool, coord, p)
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
        self.inner.add_local_computed_blocks(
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
        self.inner.allocate_external_computed_blocks(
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
        request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        num_encoder_tokens: usize,
        reachable_boundaries: &[usize],
    ) -> Result<Option<BlockTable>> {
        self.inner.allocate_new_blocks(
            pool,
            outputs,
            coord,
            req_id,
            request_id,
            num_tokens,
            num_tokens_main_model,
            num_encoder_tokens,
            reachable_boundaries,
        )
    }

    fn free(&mut self, pool: &mut BlockPool, req_id: ReqId) -> Result<()> {
        self.inner.free(pool, req_id)
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId, out: &mut Vec<u32>) {
        self.inner.pop_blocks_for_free(req_id, out);
    }

    fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        self.inner.request_block_slice(req_id)
    }

    fn record_blocks_for_zeroing(
        &self,
        req_id: ReqId,
        start_token: usize,
        outputs: &mut StepOutputs,
    ) -> Result<()> {
        self.inner.record_blocks_for_zeroing(req_id, start_token, outputs)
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

impl PrefixCacheManager for RswaManager {
    fn is_prefix_cache_enabled(&self) -> bool {
        true
    }

    fn lookup_key(&self) -> Option<LookupKey> {
        self.inner.lookup_key()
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
        self.inner.find_longest_cache_hit_groups(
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
        self.inner.has_cached_entry(req_id)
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
        self.inner.needs_caching(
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
        self.inner.cache_blocks(pool, outputs, coord, ctx)
    }

    fn get_num_cached_blocks(&self, req_id: ReqId) -> Option<usize> {
        self.inner.get_num_cached_blocks(req_id)
    }

    fn num_cached_entries(&self) -> usize {
        self.inner.num_cached_entries()
    }

    fn estimate_cached_tokens(&self, pool: &BlockPool, req_id: ReqId) -> Option<usize> {
        self.inner.estimate_cached_tokens(pool, req_id)
    }
}

impl SkipEvictionManager for RswaManager {
    fn remove_skipped_blocks(
        &mut self,
        pool: &mut BlockPool,
        _coord: &CoordConfig,
        req_id: ReqId,
        processed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        let Some(prompt_tokens) = num_prompt_tokens else {
            return Ok(());
        };
        let Some(state) = self.inner.requests.get_mut(&req_id) else {
            return Ok(());
        };
        let bs = self.inner.block_size;
        let first_gap = prompt_tokens.div_ceil(bs);
        let last_gap = prompt_tokens.max(processed_tokens.saturating_sub(self.rswa_window)) / bs;
        remove_blocks_in_range_early_stop(pool, &mut state.table, first_gap, last_gap)
    }
}
