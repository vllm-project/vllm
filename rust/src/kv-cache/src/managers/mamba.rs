// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Self-contained `MambaManager` implementation: owns all Mamba-specific
//! per-request and per-group state (prefix caching, rolling prefill checkpoints,
//! producer/consumer CoW, tip-chain LRU deprioritization, same-step dedup, and
//! boundary state offloads) with zero leakage into other cache managers or the
//! coordinator.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::block_pool::{BlockPool, CacheKey};
use crate::block_table::{BlockHashSource, BlockTable, ReqId, reusable_prefix_length};
use crate::error::{Result, bail_invalid_config, bail_invariant};
use crate::managers::{
    AllocCheckContext, CacheContext, CoordConfig, FreeContext, LookupKey, PrefixCacheManager,
    SingleTypeManager, SkipEvictionManager, StepOutputs, adopt_local_blocks,
    allocate_external_blocks_in_table, apply_consumer_cow, cache_full_blocks_in_table,
    estimate_table_cached_tokens, remove_blocks_in_range_early_stop, standard_blocks_to_allocate,
    truncate_computed_table,
};

pub type PendingCheckpointGroup = (usize, Vec<(String, usize, u32)>);

type MambaTipMap = FxHashMap<Box<[u8]>, Option<Box<[u8]>>>;

#[derive(Default)]
struct MambaReqState {
    table: BlockTable,
    cached_blocks: usize,
    has_cached_entry: bool,
    partial_hit: Option<(usize, u32)>,
    allocated: bool,
    last_state_block_idx: Option<usize>,
    num_retired_blocks: usize,
    decode_resume_block_idx: Option<usize>,
    mid_block_states: FxHashSet<usize>,
    producer_partial_tail: Option<(u32, usize)>,
    req_hit: Option<Box<[u8]>>,
    req_tip: Option<(usize, Box<[u8]>)>,
}

fn is_mamba_prefill_checkpoint_valid(
    query_start: usize,
    query_end: usize,
    checkpoint_position: usize,
    hash_block_size: usize,
    checkpoint_alignment: Option<usize>,
) -> bool {
    let Some(alignment) = checkpoint_alignment else {
        return false;
    };
    alignment > 0
        && query_start.is_multiple_of(hash_block_size)
        && query_start + hash_block_size <= checkpoint_position
        && checkpoint_position < query_end
        && (checkpoint_position - query_start).is_multiple_of(alignment)
}

fn is_prefill_chunk(
    query_start: usize,
    query_end: usize,
    prefill_end: usize,
    num_prompt_tokens: Option<usize>,
) -> bool {
    query_end > query_start + 1
        && (prefill_end == 0 || query_start < prefill_end)
        && !num_prompt_tokens.is_some_and(|p| query_start + 1 == p && p == prefill_end)
}

pub(crate) struct MambaManager {
    group_id: usize,
    block_size: usize,
    enable_prefix_caching: bool,
    num_speculative_blocks: usize,
    num_prefill_checkpoint_blocks: usize,
    prefill_checkpoint_alignment: Option<usize>,
    shared_prefix_checkpoint: bool,
    max_admission_blocks: usize,
    requests: FxHashMap<ReqId, MambaReqState>,
    /// Per-group Mamba tip chains (`None` = root tip, `Some(b"")` = `_FALLBACK_TIP`,
    /// `Some(prev_hash)` = t-1 fallback hash).
    tips: MambaTipMap,
    pending_prefill_checkpoints: Vec<(String, usize, u32)>,
}

impl MambaManager {
    pub(crate) fn new(
        group_id: usize,
        block_size: usize,
        enable_prefix_caching: bool,
        num_speculative_blocks: usize,
        num_prefill_checkpoint_blocks: usize,
        prefill_checkpoint_alignment: Option<usize>,
        shared_prefix_checkpoint: bool,
        max_admission_blocks: usize,
    ) -> Result<Self> {
        if block_size == 0 {
            bail_invalid_config!("group {group_id} block size must be positive");
        }
        Ok(Self {
            group_id,
            block_size,
            enable_prefix_caching,
            num_speculative_blocks,
            num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment,
            shared_prefix_checkpoint,
            max_admission_blocks,
            requests: FxHashMap::default(),
            tips: FxHashMap::default(),
            pending_prefill_checkpoints: Vec::new(),
        })
    }

    fn skipped_tokens(processed_tokens: usize) -> usize {
        processed_tokens.saturating_sub(1)
    }

    fn keep_decode_resume_state(&self, coord: &CoordConfig) -> bool {
        coord.enable_caching && self.enable_prefix_caching && coord.retention_interval == Some(0)
    }

    fn select_prefill_checkpoint(
        &self,
        coord: &CoordConfig,
        query_start: usize,
        query_end: usize,
        prefill_end: usize,
        num_prompt_tokens: Option<usize>,
    ) -> usize {
        if !self.enable_prefix_caching
            || !coord.enable_caching
            || self.num_prefill_checkpoint_blocks == 0
            || !is_prefill_chunk(query_start, query_end, prefill_end, num_prompt_tokens)
        {
            return 0;
        }
        let lookahead = coord.num_hash_lookahead_tokens;
        let hash_bs = coord.hash_block_size;
        let mut best = 0usize;
        let candidates = [
            reusable_prefix_length(
                num_prompt_tokens.unwrap_or(query_end),
                lookahead,
                coord.cache_hit_alignment_tokens,
            ),
            if coord.retention_interval.is_none() {
                reusable_prefix_length(query_end, lookahead, self.block_size)
            } else {
                0
            },
        ];
        for pos in candidates {
            if pos > best
                && is_mamba_prefill_checkpoint_valid(
                    query_start,
                    query_end,
                    pos,
                    hash_bs,
                    self.prefill_checkpoint_alignment,
                )
            {
                best = pos;
            }
        }
        best
    }

    fn decode_resume_block_idx(
        &self,
        coord: &CoordConfig,
        req_id: ReqId,
        processed_tokens: usize,
        num_prompt_tokens: usize,
    ) -> Option<usize> {
        let sched_bs = coord.scheduler_block_size;
        let idx = (processed_tokens / sched_bs * sched_bs / self.block_size).checked_sub(1)?;
        if idx < num_prompt_tokens / self.block_size {
            return None;
        }
        let state = self.requests.get(&req_id)?;
        if (idx < state.table.total_len() && state.table.get(idx) == Some(0))
            || state.mid_block_states.contains(&idx)
        {
            return None;
        }
        Some(idx)
    }

    fn record_tip(state: &mut MambaReqState, num_tokens: usize, block_hash: Box<[u8]>) {
        if num_tokens == 0 {
            return;
        }
        if state.req_tip.as_ref().is_none_or(|(prev, _)| num_tokens > *prev) {
            state.req_tip = Some((num_tokens, block_hash));
        }
    }

    fn cache_partial_tail(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        ctx: &CacheContext<'_>,
        num_prompt_tokens: usize,
    ) -> Result<()> {
        let hash_bs = coord.hash_block_size;
        let num_cacheable_tokens = ctx.num_cacheable_tokens;
        if num_cacheable_tokens == 0
            || !num_cacheable_tokens.is_multiple_of(hash_bs)
            || num_cacheable_tokens > ctx.hash_len * hash_bs
        {
            return Ok(());
        }
        let latest_prompt_boundary =
            reusable_prefix_length(num_prompt_tokens, coord.num_hash_lookahead_tokens, hash_bs);
        let is_allowed = num_cacheable_tokens == latest_prompt_boundary
            || (self.shared_prefix_checkpoint
                && num_cacheable_tokens == ctx.shared_prefix_boundary
                && ctx.req_num_computed_tokens < num_cacheable_tokens
                && num_cacheable_tokens <= num_prompt_tokens);
        if !is_allowed {
            return Ok(());
        }
        let block_idx = num_cacheable_tokens.div_ceil(self.block_size) - 1;
        let Some(source_bid) = self.requests[&ctx.req_id]
            .table
            .get(block_idx)
            .filter(|&bid| bid != 0 && pool.hash_num_tokens(bid) != num_cacheable_tokens)
        else {
            return Ok(());
        };
        let hash_idx = coord.token_hash_index(num_cacheable_tokens);
        let block_hash = ctx.block_hashes.extract_boxed(hash_idx)?;
        let cache_key = CacheKey::new(self.group_id, block_hash.clone());
        pool.cache_partial(source_bid, cache_key, num_cacheable_tokens)?;
        let state = self.requests.get_mut(&ctx.req_id).expect("request exists");
        Self::record_tip(state, num_cacheable_tokens, block_hash);
        if !num_cacheable_tokens.is_multiple_of(self.block_size) {
            state.partial_hit = Some((block_idx, source_bid));
            state.cached_blocks = block_idx;
            state.has_cached_entry = true;
            state.producer_partial_tail = Some((source_bid, num_cacheable_tokens));
        }
        Ok(())
    }

    fn deprioritize_superseded_state(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        ctx: &FreeContext<'_>,
    ) -> Result<()> {
        let Some(state) = self.requests.get_mut(&ctx.req_id) else {
            return Ok(());
        };
        let hit_hash = state.req_hit.take();
        let tip = state.req_tip.take();
        if !ctx.is_finished_normally {
            return Ok(());
        }
        let hash_bs = coord.hash_block_size;
        let align = coord.cache_hit_alignment_tokens;
        let j_tokens = ctx.shared_prefix_boundary / align * align;
        let junction_hash = if j_tokens >= hash_bs
            && let Some(bh) = ctx.block_hashes
        {
            let j_idx = j_tokens / hash_bs - 1;
            (j_idx < ctx.hash_len).then(|| bh.extract_boxed(j_idx)).transpose()?
        } else {
            None
        };
        if let Some(jh) = &junction_hash {
            self.tips.remove(jh);
        }
        let Some((_, tip_hash)) = tip else {
            return Ok(());
        };
        if hit_hash.as_ref() == Some(&tip_hash) || junction_hash.as_ref() == Some(&tip_hash) {
            return Ok(());
        }

        let mut to_deprioritize: Option<u32> = None;
        match hit_hash {
            Some(hh) => match self.tips.get(&hh) {
                None => {
                    self.tips.insert(tip_hash, None);
                }
                Some(Some(val)) if val.is_empty() => {
                    self.tips.remove(&hh);
                    self.tips.insert(tip_hash, None);
                }
                Some(_) => {
                    let prev = self.tips.insert(hh.clone(), Some(Box::new([]))).flatten();
                    self.tips.insert(tip_hash, Some(hh));
                    if let Some(prev_hash) = prev
                        && self.tips.remove(&prev_hash).flatten().is_some()
                    {
                        to_deprioritize = pool.find_cached(&prev_hash, self.group_id);
                    }
                }
            },
            None => {
                self.tips.insert(tip_hash, None);
            }
        }
        if self.tips.len() > pool.num_blocks() {
            self.tips.retain(|h, _| pool.find_cached(h, self.group_id).is_some());
        }
        if let Some(stale_bid) = to_deprioritize {
            pool.deprioritize(&[stale_bid])?;
        }
        Ok(())
    }
}

impl SingleTypeManager for MambaManager {
    fn block_size(&self) -> usize {
        self.block_size
    }

    fn max_admission_blocks(&self) -> usize {
        self.max_admission_blocks
    }

    fn num_skipped_tokens(&self, num_computed_tokens: usize) -> i64 {
        num_computed_tokens as i64 - 1
    }

    fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
    ) -> Result<usize> {
        let req_opt = p.req_id.and_then(|id| self.requests.get(&id));
        let held = req_opt.map_or(&[][..], |r| r.table.as_slice());
        let table_len = held.len();

        if !self.enable_prefix_caching {
            let is_cached_tracked = req_opt.is_some_and(|r| r.has_cached_entry);
            let eff_tokens = p.num_tokens + self.block_size * self.num_speculative_blocks;
            let num_skipped = Self::skipped_tokens(p.total_computed_tokens) / self.block_size;
            return standard_blocks_to_allocate(
                pool,
                self.block_size,
                self.max_admission_blocks,
                held,
                is_cached_tracked,
                eff_tokens,
                0,
                num_skipped,
                false,
                p,
            );
        }

        let req = p.num_tokens_main_model.div_ceil(self.block_size) + self.num_speculative_blocks;
        let allocated = req_opt.is_some_and(|r| r.allocated);
        let cap = if allocated {
            1
        } else {
            1 + self.num_speculative_blocks
        };
        let mut skip_in_group = 0usize;
        let mut num_hit_blocks = p.computed_blocks.total_len() + table_len;
        let mut num_external_blocks = 0usize;
        if p.total_computed_tokens > p.num_local_computed_tokens && table_len == 0 {
            skip_in_group = Self::skipped_tokens(p.total_computed_tokens) / self.block_size;
            let num_local_blocks = skip_in_group.max(p.computed_blocks.total_len());
            num_hit_blocks =
                num_local_blocks.max(p.total_computed_tokens.div_ceil(self.block_size));
            num_external_blocks = num_hit_blocks - num_local_blocks;
        }
        let remaining_computed_len = p.computed_blocks.total_len().saturating_sub(skip_in_group);
        let num_table_new = req.saturating_sub(num_hit_blocks).min(cap);
        let has_partial = (remaining_computed_len > 0
            && !p.num_local_computed_tokens.is_multiple_of(self.block_size))
            || req_opt.is_some_and(|r| r.partial_hit.is_some());
        let ckpt_pos = self.select_prefill_checkpoint(
            coord,
            p.total_computed_tokens,
            p.num_tokens_main_model,
            p.prefill_end,
            p.num_prompt_tokens,
        );
        Ok(num_table_new
            + usize::from(has_partial)
            + usize::from(ckpt_pos > 0)
            + num_external_blocks
            + pool.count_evictable(p.computed_blocks.live_from(skip_in_group))?)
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
        let num_skipped = Self::skipped_tokens(total) / self.block_size;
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
        let hit_hash = if self.enable_prefix_caching
            && coord.enable_caching
            && !computed.is_empty()
            && let Some(last_bid) = computed.get(computed.total_len() - 1)
            && last_bid != 0
        {
            pool.cache_key(last_bid).map(|k| k.block_hash.clone())
        } else {
            None
        };
        state.cached_blocks = cached_blocks;
        state.has_cached_entry = true;
        state.partial_hit = partial_hit;
        if let Some(hash) = hit_hash {
            state.req_hit = Some(hash);
        }
        Ok(())
    }

    fn allocate_external_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        _coord: &CoordConfig,
        req_id: ReqId,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
        _num_tokens_main_model: usize,
        _skip_zeroing: bool,
    ) -> Result<()> {
        let total = num_local_computed_tokens + num_external_computed_tokens;
        let state = self.requests.entry(req_id).or_default();
        allocate_external_blocks_in_table(
            pool,
            outputs,
            self.group_id,
            &mut state.table,
            self.block_size,
            Self::skipped_tokens(total),
            0,
            num_local_computed_tokens,
            num_external_computed_tokens,
            false,
        )
    }

    fn has_unmaterialized_hit(
        &self,
        pool: &BlockPool,
        computed: &BlockTable,
        _num_local_computed_tokens: usize,
    ) -> bool {
        // Mamba reads its initial state before other requests in the same step
        // write theirs, so neither full nor partial hits can consume a block
        // cached in the current step.
        !computed.is_empty()
            && computed
                .get(computed.total_len() - 1)
                .is_some_and(|bid| bid != 0 && pool.is_block_unmaterialized(bid))
    }

    fn new_step_starts(&mut self, pool: &mut BlockPool) -> Result<()> {
        if !self.pending_prefill_checkpoints.is_empty() {
            let to_free: Vec<u32> =
                self.pending_prefill_checkpoints.drain(..).map(|(_, _, bid)| bid).collect();
            pool.release(to_free.into_iter())?;
        }
        Ok(())
    }

    fn on_prefix_cache_reset(&mut self) {
        self.tips.clear();
        for state in self.requests.values_mut() {
            state.req_hit = None;
            state.req_tip = None;
        }
    }

    fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        _coord: &CoordConfig,
        req_id: ReqId,
        request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        _num_encoder_tokens: usize,
        _reachable_boundaries: &[usize],
    ) -> Result<Option<BlockTable>> {
        let state = self.requests.entry(req_id).or_default();
        if !self.enable_prefix_caching {
            let eff_tokens = num_tokens + self.block_size * self.num_speculative_blocks;
            let mut allocated = Vec::new();
            if let Some((block_idx, source_block_id)) = state.partial_hit.take() {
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
            let count =
                eff_tokens.div_ceil(self.block_size).saturating_sub(state.table.total_len());
            if count > 0 {
                let new_start = allocated.len();
                pool.allocate_into(count, &mut allocated)?;
                state.table.extend_from_slice(&allocated[new_start..]);
            }
            return Ok((!allocated.is_empty()).then(|| BlockTable::from_tail(0, allocated)));
        }

        let num_required_blocks =
            num_tokens_main_model.div_ceil(self.block_size) + self.num_speculative_blocks;
        let partial_hit = state.partial_hit;
        let prev_block_len = state.table.total_len();
        let blocks_allocated = state.allocated;

        let num_table_new = if num_required_blocks > prev_block_len {
            if blocks_allocated {
                state.last_state_block_idx =
                    prev_block_len.checked_sub(1 + self.num_speculative_blocks);
            } else if prev_block_len > 0 {
                state.last_state_block_idx = Some(prev_block_len - 1);
            }
            let num_skipped_blocks = num_required_blocks - self.num_speculative_blocks - 1;
            if prev_block_len < num_skipped_blocks {
                state.table.push_nulls(num_skipped_blocks - prev_block_len);
            }
            if blocks_allocated && self.num_speculative_blocks > 0 {
                let spec_start = prev_block_len.saturating_sub(self.num_speculative_blocks);
                for block_idx in spec_start..prev_block_len {
                    if block_idx >= num_skipped_blocks {
                        break;
                    }
                    let bid = state.table.get(block_idx).unwrap_or(0);
                    if !pool.is_block_writable(bid) {
                        bail_invariant!(
                            "Speculative Mamba blocks must be exclusively owned and unhashed before relocation"
                        );
                    }
                    state.table.push(bid);
                    state.table.set(block_idx, 0)?;
                }
            }
            num_required_blocks.saturating_sub(state.table.total_len())
        } else {
            0
        };

        let num_new_blocks = num_table_new + usize::from(partial_hit.is_some());
        if num_new_blocks == 0 {
            state.allocated = true;
            return Ok(None);
        }
        let max_table_new = if blocks_allocated {
            1
        } else {
            1 + self.num_speculative_blocks
        };
        if num_table_new > max_table_new {
            bail_invariant!(
                "Mamba allocated {num_table_new} table blocks, exceeding max {max_table_new}"
            );
        }

        let allocated = pool.allocate_n(num_new_blocks)?;
        let mut returned = state.table.slice_from(prev_block_len);
        let mut table_slice = &allocated[..];

        if let Some((block_idx, source_block_id)) = partial_hit {
            let cow_block_id = allocated[0];
            table_slice = &allocated[1..];
            if blocks_allocated {
                if state.table.get(block_idx) != Some(source_block_id) {
                    bail_invariant!("Mamba producer CoW source block mismatch");
                }
                pool.move_block_hashes(source_block_id, cow_block_id)?;
                outputs.push_cow_copy(self.group_id, source_block_id, cow_block_id);
                pool.inc_ref(source_block_id)?;
                if let Some((marker_bid, boundary_tokens)) = state.producer_partial_tail.take() {
                    if marker_bid != source_block_id {
                        bail_invariant!("Mamba producer tail marker mismatch");
                    }
                    outputs.push_boundary_state_offload(
                        request_id.to_owned(),
                        self.group_id,
                        cow_block_id,
                        boundary_tokens,
                    );
                }
            } else {
                apply_consumer_cow(
                    pool,
                    outputs,
                    self.group_id,
                    &mut state.table,
                    block_idx,
                    source_block_id,
                    cow_block_id,
                    "Mamba consumer CoW source block invalid",
                )?;
                returned.prepend(cow_block_id);
            }
        }

        state.table.extend_from_slice(table_slice);
        state.partial_hit = None;
        state.allocated = true;
        returned.extend_from_slice(table_slice);
        Ok((!returned.is_empty()).then_some(returned))
    }

    fn cache_retained_blocks(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        ctx: &FreeContext<'_>,
    ) -> Result<()> {
        if !self.enable_prefix_caching
            || !coord.enable_caching
            || !self.requests.contains_key(&ctx.req_id)
        {
            return Ok(());
        }
        let hash_bs = coord.hash_block_size;
        let num_hashed_tokens = ctx.hash_len * hash_bs;
        if self.keep_decode_resume_state(coord)
            && let (Some(bh), Some(prompt_tokens)) = (ctx.block_hashes, ctx.num_prompt_tokens)
            && let Some(idx) = self.decode_resume_block_idx(
                coord,
                ctx.req_id,
                ctx.processed_computed_tokens,
                prompt_tokens,
            )
        {
            let block_id = self.requests[&ctx.req_id].table.get(idx).unwrap_or(0);
            if block_id != 0
                && pool.cache_key(block_id).is_none()
                && num_hashed_tokens >= (idx + 1) * self.block_size
            {
                let hash_idx = coord.group_hash_index(self.block_size, idx);
                let block_hash = bh.extract_boxed(hash_idx)?;
                pool.cache(
                    block_id,
                    CacheKey::new(self.group_id, block_hash.clone()),
                    (idx + 1) * self.block_size,
                    true,
                )?;
                if pool.tracks_events() {
                    pool.record_full_blocks_stored(
                        self.group_id,
                        self.block_size,
                        idx,
                        idx + 1,
                        vec![idx],
                    );
                }
                if let Some(state) = self.requests.get_mut(&ctx.req_id) {
                    Self::record_tip(state, (idx + 1) * self.block_size, block_hash);
                }
            }
        }
        Ok(())
    }

    fn cache_blocks_on_free(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        ctx: &FreeContext<'_>,
    ) -> Result<()> {
        if !self.enable_prefix_caching {
            return Ok(());
        }
        self.cache_retained_blocks(pool, coord, ctx)?;
        if coord.enable_caching && self.requests.contains_key(&ctx.req_id) {
            self.deprioritize_superseded_state(pool, coord, ctx)?;
        }

        outputs.drop_boundary_offloads_for_request(self.group_id, ctx.request_id);
        if let Some(pos) = self
            .pending_prefill_checkpoints
            .iter()
            .position(|(id, _, _)| id == ctx.request_id)
        {
            let (_, _, ckpt_bid) = self.pending_prefill_checkpoints.remove(pos);
            pool.maybe_evict_cached_block(ckpt_bid);
            pool.release_one(ckpt_bid)?;
        }
        Ok(())
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId) -> BlockTable {
        self.requests.remove(&req_id).map_or_else(BlockTable::default, |s| s.table)
    }

    fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        self.requests.get(&req_id).map_or(&[], |r| r.table.blocks.as_slice())
    }

    fn record_blocks_for_zeroing(
        &self,
        _req_id: ReqId,
        _start_token: usize,
        _outputs: &mut StepOutputs,
    ) -> Result<()> {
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

    fn as_mamba(&self) -> Option<&MambaManager> {
        Some(self)
    }

    fn as_mamba_mut(&mut self) -> Option<&mut MambaManager> {
        Some(self)
    }
}

impl PrefixCacheManager for MambaManager {
    fn is_prefix_cache_enabled(&self) -> bool {
        self.enable_prefix_caching
    }

    fn lookup_key(&self) -> Option<LookupKey> {
        self.enable_prefix_caching.then_some(LookupKey::Mamba(self.block_size))
    }

    fn needs_prompt_metadata(&self, _enable_caching: bool, _hash_block_size: usize) -> bool {
        self.enable_prefix_caching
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
        if !self.enable_prefix_caching {
            return Ok((group_ids.iter().map(|_| BlockTable::default()).collect(), 0));
        }
        let block_size = self.block_size;
        let alignment_tokens = coord.cache_hit_alignment_tokens;
        let fine_grained =
            alignment_tokens < block_size && block_size.is_multiple_of(alignment_tokens);
        let step_tokens = if fine_grained {
            alignment_tokens
        } else {
            block_size
        };
        let max_steps =
            (max_length / step_tokens).min(num_hashes * coord.hash_block_size / step_tokens);
        let mut cached = Vec::with_capacity(group_ids.len());

        for step in (0..max_steps).rev() {
            let tokens = (step + 1) * step_tokens;
            if !fine_grained
                && step_tokens != alignment_tokens
                && !tokens.is_multiple_of(alignment_tokens)
            {
                continue;
            }
            let hash_idx = tokens / coord.hash_block_size - 1;
            if block_hashes.lookup_groups(pool, hash_idx, group_ids, &mut cached)? {
                let block_idx = (tokens - 1) / block_size;
                let tables =
                    cached.iter().map(|&bid| BlockTable::from_tail(block_idx, vec![bid])).collect();
                return Ok((tables, tokens));
            }
        }
        Ok((group_ids.iter().map(|_| BlockTable::default()).collect(), 0))
    }

    fn truncate_computed(
        &self,
        group: &BlockTable,
        num_computed_tokens: usize,
    ) -> Result<BlockTable> {
        truncate_computed_table(
            group,
            self.block_size,
            self.enable_prefix_caching,
            true,
            num_computed_tokens,
        )
    }

    fn has_cached_entry(&self, req_id: ReqId) -> bool {
        self.requests.get(&req_id).is_some_and(|r| r.has_cached_entry)
    }

    fn needs_caching(
        &self,
        _pool: &BlockPool,
        coord: &CoordConfig,
        num_groups: usize,
        req_id: ReqId,
        max_cacheable: usize,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> bool {
        if !self.enable_prefix_caching {
            return false;
        }
        let cached = self.requests.get(&req_id).map_or(0, |r| r.cached_blocks);
        if cached < max_cacheable / self.block_size {
            return true;
        }
        if let Some(prompt_tokens) = num_prompt_tokens
            && coord.get_num_cacheable_tokens(num_groups, processed_computed_tokens)
                <= prompt_tokens
        {
            return true;
        }
        false
    }

    fn cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        ctx: &CacheContext<'_>,
    ) -> Result<()> {
        if !self.enable_prefix_caching {
            return Ok(());
        }
        let group_id = self.group_id;
        let block_size = self.block_size;
        let alignment_tokens = coord.cache_hit_alignment_tokens;
        let retention_interval = coord.retention_interval;
        let boundaries = ctx.reachable_boundaries;

        let (num_cached_before, num_cached_after) = {
            let state = self.requests.entry(ctx.req_id).or_default();
            cache_full_blocks_in_table(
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
                        let aligned = boundary_tokens / alignment_tokens * alignment_tokens;
                        if aligned / block_size == block_index + 1 {
                            return true;
                        }
                    }
                    false
                },
            )?
        };

        if let Some(prompt_tokens) = ctx.num_prompt_tokens {
            self.cache_partial_tail(pool, coord, ctx, prompt_tokens)?;
        }

        for idx in num_cached_before..num_cached_after {
            let bid = self.requests[&ctx.req_id].table.get(idx).unwrap_or(0);
            if bid != 0
                && let Some(cache_key) = pool.cache_key(bid)
            {
                let hash_tokens = pool.hash_num_tokens(bid);
                let hash_clone = cache_key.block_hash.clone();
                if let Some(state) = self.requests.get_mut(&ctx.req_id) {
                    Self::record_tip(state, hash_tokens, hash_clone);
                }
                outputs.push_boundary_state_offload(
                    ctx.request_id.to_owned(),
                    group_id,
                    bid,
                    hash_tokens,
                );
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
        if !self.enable_prefix_caching {
            return None;
        }
        let Some(state) = self.requests.get(&req_id) else {
            return Some(0);
        };
        let mut group_cached = estimate_table_cached_tokens(pool, &state.table);
        if let Some((tip_tokens, tip_hash)) = &state.req_tip
            && pool.find_cached(tip_hash, self.group_id).is_some()
        {
            group_cached = group_cached.max(*tip_tokens);
        }
        Some(group_cached)
    }
}

impl SkipEvictionManager for MambaManager {
    fn remove_skipped_blocks(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        req_id: ReqId,
        processed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        if !self.enable_prefix_caching {
            let skipped = Self::skipped_tokens(processed_tokens);
            if skipped == 0 {
                return Ok(());
            }
            if let Some(state) = self.requests.get_mut(&req_id) {
                remove_blocks_in_range_early_stop(
                    pool,
                    &mut state.table,
                    0,
                    skipped / self.block_size,
                )?;
            }
            return Ok(());
        }

        let keep_resume = self.keep_decode_resume_state(coord);
        let sched_bs = coord.scheduler_block_size;
        let block_size = self.block_size;
        let Some(state) = self.requests.get_mut(&req_id) else {
            return Ok(());
        };
        if keep_resume
            && let Some(prompt_tokens) = num_prompt_tokens
            && let Some(resume_idx) =
                (processed_tokens / sched_bs * sched_bs / block_size).checked_sub(1)
            && resume_idx >= prompt_tokens / block_size
            && !state.mid_block_states.contains(&resume_idx)
            && state.table.get(resume_idx).is_some_and(|bid| bid != 0)
        {
            state.decode_resume_block_idx = Some(resume_idx);
        }

        let skipped_tokens = Self::skipped_tokens(processed_tokens);
        if skipped_tokens > 0 {
            let skipped_blocks = skipped_tokens / block_size;
            let resume_idx = state.decode_resume_block_idx;
            let start = state.num_retired_blocks;
            let end = skipped_blocks.min(state.table.total_len());
            if start < end {
                let mut released = Vec::new();
                state.table.clear_range_rev(start, end, false, resume_idx, &mut released);
                state.num_retired_blocks = match resume_idx {
                    Some(idx) if start <= idx && idx < end => idx,
                    _ => end,
                };
                if !released.is_empty() {
                    pool.release(released.into_iter())?;
                }
            }
        }

        let first_required_block = processed_tokens.div_ceil(block_size).saturating_sub(1);
        if let Some(block_idx) = state.last_state_block_idx
            && Some(block_idx) != state.decode_resume_block_idx
            && block_idx < first_required_block
            && block_idx < state.table.total_len()
        {
            let bid = state.table.set_zero(block_idx);
            if bid != 0 {
                pool.release_one(bid)?;
            }
        }
        Ok(())
    }
}

impl MambaManager {
    pub(crate) fn is_prefix_cached(&self) -> bool {
        self.enable_prefix_caching
    }

    pub(crate) fn prepare_prefill_checkpoints(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        request_id: &str,
        block_hashes: Option<&dyn BlockHashSource>,
        total_computed_tokens: usize,
        num_tokens_main_model: usize,
        prefill_end: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        if !self.enable_prefix_caching
            || !is_prefill_chunk(
                total_computed_tokens,
                num_tokens_main_model,
                prefill_end,
                num_prompt_tokens,
            )
        {
            return Ok(());
        }
        if !total_computed_tokens.is_multiple_of(self.block_size)
            && num_tokens_main_model
                > (total_computed_tokens / self.block_size + 1) * self.block_size
        {
            let start_idx = total_computed_tokens / self.block_size;
            if let Some(state) = self.requests.get_mut(&req_id) {
                state.cached_blocks = state.cached_blocks.max(start_idx + 1);
                state.has_cached_entry = true;
                state.mid_block_states.insert(start_idx);
            }
        }
        let ckpt_pos = self.select_prefill_checkpoint(
            coord,
            total_computed_tokens,
            num_tokens_main_model,
            prefill_end,
            num_prompt_tokens,
        );
        if ckpt_pos == 0 {
            return Ok(());
        }
        let block_id = pool.allocate()?;
        let offset = ckpt_pos - total_computed_tokens;
        if let Some(block_hashes) = block_hashes {
            let hash_idx = coord.token_hash_index(ckpt_pos);
            let block_hash = block_hashes.extract_boxed(hash_idx)?;
            let cache_key = CacheKey::new(self.group_id, block_hash.clone());
            pool.cache_partial(block_id, cache_key, ckpt_pos)?;
            if let Some(state) = self.requests.get_mut(&req_id) {
                Self::record_tip(state, ckpt_pos, block_hash);
            }
            outputs.push_boundary_state_offload(
                request_id.to_owned(),
                self.group_id,
                block_id,
                ckpt_pos,
            );
        }
        if let Some(entry) =
            self.pending_prefill_checkpoints.iter_mut().find(|(id, _, _)| id == request_id)
        {
            entry.1 = offset;
            entry.2 = block_id;
        } else {
            self.pending_prefill_checkpoints.push((request_id.to_owned(), offset, block_id));
        }
        Ok(())
    }

    pub(crate) fn take_pending_prefill_checkpoints(&mut self) -> Option<PendingCheckpointGroup> {
        if self.pending_prefill_checkpoints.is_empty() {
            return None;
        }
        Some((
            self.group_id,
            std::mem::take(&mut self.pending_prefill_checkpoints),
        ))
    }

    pub(crate) fn finalize_partial_tail_offload(
        &mut self,
        req_id: ReqId,
        num_computed_tokens: usize,
        num_in_flight_tokens: usize,
    ) -> Option<(usize, u32, usize)> {
        if !self.enable_prefix_caching {
            return None;
        }
        let state = self.requests.get_mut(&req_id)?;
        let (source_bid, boundary_tokens) = state.producer_partial_tail.take()?;
        (num_in_flight_tokens == 0 && num_computed_tokens == boundary_tokens).then_some((
            self.group_id,
            source_bid,
            boundary_tokens,
        ))
    }
}
