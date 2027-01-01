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
    AllocCheckContext, CacheContext, CachePlan, CachedBlockState, CoordConfig, LookupKey,
    SingleTypeManager, StepOutputs, adopt_local_blocks, allocate_external_blocks_in_table,
    estimate_table_cached_tokens, record_table_blocks_for_zeroing, scan_groups_forward,
    standard_blocks_to_allocate,
};

pub(crate) struct ChunkedLocalManager {
    group_id: usize,
    block_size: usize,
    chunk_size: usize,
    max_admission_blocks: usize,
    requests: FxHashMap<ReqId, CachedBlockState>,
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
        })
    }
}

impl SingleTypeManager for ChunkedLocalManager {
    fn block_size(&self) -> usize {
        self.block_size
    }

    fn max_admission_blocks(&self) -> usize {
        self.max_admission_blocks
    }

    fn num_skipped_tokens(&self, num_computed_tokens: usize) -> usize {
        num_computed_tokens / self.chunk_size * self.chunk_size
    }

    fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        _coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
        computed_blocks: &BlockTable,
    ) -> Result<usize> {
        let req_opt = p.req_id.and_then(|id| self.requests.get(&id));
        let held = req_opt.map_or(&[][..], |r| r.table.as_slice());
        let is_cached_tracked = req_opt.is_some_and(|r| r.cached_blocks.is_some());
        let num_skipped = self.num_skipped_tokens(p.total_computed_tokens) / self.block_size;
        standard_blocks_to_allocate(
            pool,
            self.block_size,
            self.max_admission_blocks,
            held,
            is_cached_tracked,
            p.num_tokens,
            0,
            num_skipped,
            true,
            p,
            computed_blocks,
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
        let num_skipped = self.num_skipped_tokens(total) / self.block_size;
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
        state.cached_blocks = Some(cached_blocks);
        state.partial_hit = partial_hit;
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
        let skipped = self.num_skipped_tokens(total);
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
        state.allocate_new_blocks(
            pool,
            outputs,
            coord,
            self.group_id,
            self.block_size,
            num_tokens,
            0,
        )
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId) -> BlockTable {
        self.requests.remove(&req_id).map_or_else(BlockTable::default, |s| s.table)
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

    fn request_table_mut(&mut self, req_id: ReqId) -> Option<&mut BlockTable> {
        self.requests.get_mut(&req_id).map(|state| &mut state.table)
    }

    fn lookup_key(&self) -> Option<LookupKey> {
        Some(LookupKey::ChunkedLocal {
            block_size: self.block_size,
            chunk_size: self.chunk_size,
        })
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
            (self.num_skipped_tokens(max_length) / block_size).min(max_num_blocks);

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
        self.requests.get(&req_id).is_some_and(|r| r.cached_blocks.is_some())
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
        let cached = self.requests.get(&req_id).and_then(|r| r.cached_blocks).unwrap_or(0);
        cached < max_cacheable / self.block_size
    }

    fn prepare_cache(
        &mut self,
        _pool: &BlockPool,
        plan: &mut CachePlan,
        coord: &CoordConfig,
        ctx: &CacheContext<'_>,
    ) -> Result<()> {
        let state = self.requests.entry(ctx.req_id).or_default();
        plan.prepare_full(
            coord,
            ctx,
            self.block_size,
            &state.table,
            state.cached_blocks,
            |_| true,
        )
    }

    fn cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        _outputs: &mut StepOutputs,
        plan: &mut CachePlan,
        ctx: &CacheContext<'_>,
    ) -> Result<()> {
        let state = self.requests.entry(ctx.req_id).or_default();
        plan.store_full(
            pool,
            ctx,
            self.group_id,
            self.block_size,
            &mut state.cached_blocks,
        )?;
        Ok(())
    }

    fn estimate_cached_tokens(&self, pool: &BlockPool, req_id: ReqId) -> Option<usize> {
        Some(
            self.requests
                .get(&req_id)
                .map_or(0, |r| estimate_table_cached_tokens(pool, &r.table)),
        )
    }
}
