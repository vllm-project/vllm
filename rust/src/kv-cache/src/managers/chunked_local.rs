// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Independent `ChunkedLocalManager` implementation (mirroring
//! `ChunkedLocalAttentionManager` in
//! `vllm/v1/core/single_type_kv_cache_manager.py`).

use rustc_hash::FxHashMap;

use crate::block_pool::BlockPool;
use crate::block_table::{BlockHashSource, BlockTable, ReqId};
use crate::error::{Result, bail_invalid_config};
use crate::managers::{
    AllocCheckContext, CacheContext, CachedBlockState, CoordConfig, LookupKey, PrefixCacheManager,
    SingleTypeManager, SkipEvictionManager, StepOutputs, adopt_local_blocks,
    allocate_external_blocks_in_table, apply_consumer_cow, cache_full_blocks_in_table,
    estimate_table_cached_tokens, record_table_blocks_for_zeroing,
    remove_blocks_in_range_early_stop, scan_groups_forward, standard_blocks_to_allocate,
};

pub(crate) struct ChunkedLocalManager {
    group_id: usize,
    block_size: usize,
    chunk_size: usize,
    max_admission_blocks: usize,
    requests: FxHashMap<ReqId, CachedBlockState>,
    partial_hits: FxHashMap<ReqId, (usize, u32)>,
}

impl ChunkedLocalManager {
    pub(crate) fn new(
        group_id: usize,
        block_size: usize,
        chunk_size: usize,
        max_admission_blocks: usize,
    ) -> Result<Self> {
        if block_size == 0 {
            bail_invalid_config!("group {group_id} block size must be positive");
        }
        if chunk_size == 0 {
            bail_invalid_config!(
                "chunked-local attention groups require a positive attention_chunk_size"
            );
        }
        Ok(Self {
            group_id,
            block_size,
            chunk_size,
            max_admission_blocks,
            requests: FxHashMap::default(),
            partial_hits: FxHashMap::default(),
        })
    }

    fn skipped_tokens(&self, processed_tokens: usize) -> usize {
        processed_tokens / self.chunk_size * self.chunk_size
    }
}

impl SingleTypeManager for ChunkedLocalManager {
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

    fn as_skip_eviction_mut(&mut self) -> Option<&mut dyn SkipEvictionManager> {
        Some(self)
    }
}

impl PrefixCacheManager for ChunkedLocalManager {
    fn is_prefix_cache_enabled(&self) -> bool {
        true
    }

    fn lookup_key(&self) -> Option<LookupKey> {
        Some(LookupKey::ChunkedLocal {
            block_size: self.block_size,
            chunk_size: self.chunk_size,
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
        let max_num_blocks = max_length / block_size;
        let loop_end = max_num_blocks.min(num_hashes * coord.hash_block_size / block_size);
        let local_start_block =
            (max_length / self.chunk_size * self.chunk_size / block_size).min(max_num_blocks);

        let matched = scan_groups_forward(
            pool,
            coord.hash_block_size,
            block_size,
            block_hashes,
            group_ids,
            local_start_block,
            loop_end,
        )?;
        let hit_tokens = (local_start_block + matched[0].len()) * block_size;
        let tables = matched
            .into_iter()
            .map(|tail| BlockTable::from_tail(local_start_block, tail))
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

impl SkipEvictionManager for ChunkedLocalManager {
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
