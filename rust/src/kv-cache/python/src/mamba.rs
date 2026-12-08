// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Mamba prefix-caching, prefill checkpoints, producer/consumer CoW, tip-chain
//! LRU deprioritization, and boundary state offload logic for `KVCacheEngine`.

use pyo3::exceptions::PyAssertionError;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::allocator::{CacheContext, FreeContext, KVCacheEngine, reusable_prefix_length};
use crate::block_pool::CacheKey;
use crate::prefix_index::{GroupPolicy, SparseBlockTable, extract_hash_boxed};

pub(crate) type MambaTipMap = FxHashMap<Box<[u8]>, Option<Box<[u8]>>>;

#[derive(Default)]
pub(crate) struct MambaRequestState {
    pub(crate) allocated: bool,
    pub(crate) last_state_block_idx: Option<usize>,
    pub(crate) num_retired_blocks: usize,
    pub(crate) decode_resume_block_idx: Option<usize>,
    pub(crate) mid_block_states: FxHashSet<usize>,
    pub(crate) producer_partial_tail: Option<(u32, usize)>,
    pub(crate) req_hit: Option<Box<[u8]>>,
    pub(crate) req_tip: Option<(usize, Box<[u8]>)>,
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

impl KVCacheEngine {
    pub(crate) fn keep_decode_resume_state(&self) -> bool {
        self.prefix_index.enable_caching
            && self.has_mamba_prefix_cached
            && self.prefix_index.retention_interval == Some(0)
    }

    pub(crate) fn select_mamba_prefill_checkpoint(
        &self,
        group_id: usize,
        query_start: usize,
        query_end: usize,
        prefill_end: usize,
        num_prompt_tokens: Option<usize>,
    ) -> usize {
        let GroupPolicy::Mamba {
            enable_prefix_caching: true,
            num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment,
            ..
        } = self.prefix_index.group_policies[group_id]
        else {
            return 0;
        };
        if !self.prefix_index.enable_caching
            || num_prefill_checkpoint_blocks == 0
            || !is_prefill_chunk(query_start, query_end, prefill_end, num_prompt_tokens)
        {
            return 0;
        }
        let lookahead = self.num_hash_lookahead_tokens;
        let hash_bs = self.prefix_index.hash_block_size;
        let block_size = self.prefix_index.group_block_sizes[group_id];
        let mut best = 0usize;
        let candidates = [
            reusable_prefix_length(
                num_prompt_tokens.unwrap_or(query_end),
                lookahead,
                self.prefix_index.cache_hit_alignment_tokens,
            ),
            if self.prefix_index.retention_interval.is_none() {
                reusable_prefix_length(query_end, lookahead, block_size)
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
                    prefill_checkpoint_alignment,
                )
            {
                best = pos;
            }
        }
        best
    }

    pub(crate) fn mamba_decode_resume_block_idx(
        &self,
        request_id: &str,
        group_id: usize,
        processed_tokens: usize,
        num_prompt_tokens: usize,
    ) -> Option<usize> {
        let block_size = self.prefix_index.group_block_sizes[group_id];
        let sched_bs = self.prefix_index.scheduler_block_size;
        let idx = (processed_tokens / sched_bs * sched_bs / block_size).checked_sub(1)?;
        if idx < num_prompt_tokens / block_size {
            return None;
        }
        let state = self.requests.get(request_id)?;
        let table = &state.groups[group_id].table;
        if (idx < table.total_len() && table.get(idx) == Some(0))
            || state.mamba(group_id).mid_block_states.contains(&idx)
        {
            return None;
        }
        Some(idx)
    }

    pub(crate) fn record_mamba_tip(
        &mut self,
        request_id: &str,
        group_id: usize,
        num_tokens: usize,
        block_hash: Box<[u8]>,
    ) {
        if num_tokens == 0 {
            return;
        }
        if let Some(state) = self.requests.get_mut(request_id) {
            let slot = &mut state.mamba_mut(group_id).req_tip;
            if slot.as_ref().is_none_or(|(prev, _)| num_tokens > *prev) {
                *slot = Some((num_tokens, block_hash));
            }
        }
    }

    pub(crate) fn record_mamba_cached_boundary(
        &mut self,
        request_id: &str,
        group_id: usize,
        block_id: u32,
        num_tokens: usize,
        cache_key: CacheKey,
    ) {
        let hash_clone = cache_key.block_hash.clone();
        self.prefix_index.record_mamba_cached(cache_key);
        self.record_mamba_tip(request_id, group_id, num_tokens, hash_clone);
        self.pending_boundary_state_offloads.push((
            request_id.to_owned(),
            group_id,
            block_id,
            num_tokens,
        ));
    }

    pub(crate) fn remove_skipped_mamba_cached(
        &mut self,
        request_id: &str,
        group_id: usize,
        processed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> PyResult<()> {
        let block_size = self.prefix_index.group_block_sizes[group_id];
        if self.keep_decode_resume_state()
            && let Some(prompt_tokens) = num_prompt_tokens
            && let Some(resume_idx) = self.mamba_decode_resume_block_idx(
                request_id,
                group_id,
                processed_tokens,
                prompt_tokens,
            )
            && self.requests[request_id].groups[group_id]
                .table
                .get(resume_idx)
                .is_some_and(|bid| bid != 0)
        {
            self.req_mut(request_id).mamba_mut(group_id).decode_resume_block_idx = Some(resume_idx);
        }

        let state = self.requests.get_mut(request_id).expect("request exists");
        let skipped_tokens = processed_tokens.saturating_sub(1);
        if skipped_tokens > 0 {
            let skipped_blocks = skipped_tokens / block_size;
            let resume_idx = state.mamba(group_id).decode_resume_block_idx;
            let start = state.mamba(group_id).num_retired_blocks;
            let table = &mut state.groups[group_id].table;
            let end = skipped_blocks.min(table.total_len());
            if start < end {
                let mut released = Vec::new();
                table.clear_range_rev(start, end, false, resume_idx, &mut released);
                state.mamba_mut(group_id).num_retired_blocks = match resume_idx {
                    Some(idx) if start <= idx && idx < end => idx,
                    _ => end,
                };
                if !released.is_empty() {
                    self.pool.release(released.into_iter())?;
                }
            }
        }

        let first_required_block = processed_tokens.div_ceil(block_size).saturating_sub(1);
        let mamba = state.mamba(group_id);
        if let Some(block_idx) = mamba.last_state_block_idx
            && Some(block_idx) != mamba.decode_resume_block_idx
            && block_idx < first_required_block
        {
            let table = &mut state.groups[group_id].table;
            if block_idx < table.total_len() {
                let bid = table.set_zero(block_idx);
                if bid != 0 {
                    table.compact_leading_nulls();
                    self.pool.release_one(bid)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn allocate_mamba_cached_group(
        &mut self,
        request_id: &str,
        group_id: usize,
        num_tokens_main_model: usize,
        num_speculative_blocks: usize,
    ) -> PyResult<Option<SparseBlockTable>> {
        let block_size = self.prefix_index.group_block_sizes[group_id];
        let num_required_blocks =
            num_tokens_main_model.div_ceil(block_size) + num_speculative_blocks;
        let state = self.requests.get_mut(request_id).expect("request exists");
        let partial_hit = state.groups[group_id].partial_hit;
        let prev_block_len = state.groups[group_id].table.total_len();
        let blocks_allocated = state.mamba(group_id).allocated;

        let num_table_new = if num_required_blocks > prev_block_len {
            if blocks_allocated {
                state.mamba_mut(group_id).last_state_block_idx =
                    prev_block_len.checked_sub(1 + num_speculative_blocks);
            } else if prev_block_len > 0 {
                state.mamba_mut(group_id).last_state_block_idx = Some(prev_block_len - 1);
            }
            let num_skipped_blocks = num_required_blocks - num_speculative_blocks - 1;
            let table = &mut state.groups[group_id].table;
            if prev_block_len < num_skipped_blocks {
                table.push_nulls(num_skipped_blocks - prev_block_len);
            }
            if blocks_allocated && num_speculative_blocks > 0 {
                let spec_start = prev_block_len.saturating_sub(num_speculative_blocks);
                for block_idx in spec_start..prev_block_len {
                    if block_idx >= num_skipped_blocks {
                        break;
                    }
                    let bid = table.get(block_idx).unwrap_or(0);
                    if !self.pool.is_block_writable(bid) {
                        return Err(PyAssertionError::new_err(
                            "Speculative Mamba blocks must be exclusively owned and unhashed before relocation",
                        ));
                    }
                    table.push(bid);
                    table.set(block_idx, 0)?;
                }
            }
            num_required_blocks.saturating_sub(table.total_len())
        } else {
            0
        };

        let num_new_blocks = num_table_new + usize::from(partial_hit.is_some());
        if num_new_blocks == 0 {
            state.mamba_mut(group_id).allocated = true;
            return Ok(None);
        }
        let max_table_new = if blocks_allocated {
            1
        } else {
            1 + num_speculative_blocks
        };
        if num_table_new > max_table_new {
            return Err(PyAssertionError::new_err(format!(
                "Mamba allocated {num_table_new} table blocks, exceeding max {max_table_new}"
            )));
        }

        let allocated = self.pool.allocate_n(num_new_blocks)?;
        let mut returned = state.groups[group_id].table.slice_from(prev_block_len);
        let mut table_slice = &allocated[..];

        if let Some((block_idx, source_block_id)) = partial_hit {
            let cow_block_id = allocated[0];
            table_slice = &allocated[1..];
            if blocks_allocated {
                if state.groups[group_id].table.get(block_idx) != Some(source_block_id) {
                    return Err(PyAssertionError::new_err(
                        "Mamba producer CoW source block mismatch",
                    ));
                }
                self.pool.move_block_hashes(source_block_id, cow_block_id)?;
                self.pending_cow_copies.push((source_block_id, cow_block_id));
                self.pool.inc_ref(source_block_id)?;
                if let Some((marker_bid, boundary_tokens)) =
                    state.mamba_mut(group_id).producer_partial_tail.take()
                {
                    if marker_bid != source_block_id {
                        return Err(PyAssertionError::new_err(
                            "Mamba producer tail marker mismatch",
                        ));
                    }
                    self.pending_boundary_state_offloads.push((
                        request_id.to_owned(),
                        group_id,
                        cow_block_id,
                        boundary_tokens,
                    ));
                }
                if let Some(cache_key) = self.pool.cache_key(cow_block_id).cloned() {
                    self.prefix_index.record_mamba_cached(cache_key);
                }
            } else {
                Self::apply_consumer_cow(
                    &mut self.pool,
                    &mut self.pending_cow_copies,
                    &mut state.groups[group_id].table,
                    block_idx,
                    source_block_id,
                    cow_block_id,
                    "Mamba consumer CoW source block invalid",
                )?;
                returned.prepend(cow_block_id);
            }
        }

        state.groups[group_id].table.extend_from_slice(table_slice);
        state.groups[group_id].partial_hit = None;
        state.mamba_mut(group_id).allocated = true;
        returned.extend_from_slice(table_slice);
        Ok((!returned.is_empty()).then_some(returned))
    }

    pub(crate) fn prepare_mamba_prefill_checkpoints(
        &mut self,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        total_computed_tokens: usize,
        num_tokens_main_model: usize,
        prefill_end: usize,
        num_prompt_tokens: Option<usize>,
    ) -> PyResult<()> {
        if !self.has_mamba_prefix_cached
            || !is_prefill_chunk(
                total_computed_tokens,
                num_tokens_main_model,
                prefill_end,
                num_prompt_tokens,
            )
        {
            return Ok(());
        }
        for group_id in 0..self.num_groups() {
            if !self.prefix_index.group_policies[group_id].is_mamba_prefix_cached() {
                continue;
            }
            let block_size = self.prefix_index.group_block_sizes[group_id];
            if !total_computed_tokens.is_multiple_of(block_size)
                && num_tokens_main_model > (total_computed_tokens / block_size + 1) * block_size
            {
                let start_idx = total_computed_tokens / block_size;
                if let Some(state) = self.requests.get_mut(request_id) {
                    let grp = &mut state.groups[group_id];
                    grp.cached_blocks = grp.cached_blocks.max(start_idx + 1);
                    grp.has_cached_entry = true;
                    state.mamba_mut(group_id).mid_block_states.insert(start_idx);
                }
            }
            let ckpt_pos = self.select_mamba_prefill_checkpoint(
                group_id,
                total_computed_tokens,
                num_tokens_main_model,
                prefill_end,
                num_prompt_tokens,
            );
            if ckpt_pos == 0 {
                continue;
            }
            let block_id = self.pool.allocate()?;
            let offset = ckpt_pos - total_computed_tokens;
            if let Some(block_hashes) = block_hashes {
                let hash_idx = self.prefix_index.token_hash_index(ckpt_pos);
                let block_hash = extract_hash_boxed(block_hashes, hash_idx)?;
                let cache_key = CacheKey::new(group_id, block_hash);
                self.pool.cache_partial(block_id, cache_key.clone(), ckpt_pos)?;
                self.record_mamba_cached_boundary(
                    request_id, group_id, block_id, ckpt_pos, cache_key,
                );
            }
            self.pending_prefill_checkpoints[group_id]
                .insert(request_id.to_owned(), (offset, block_id));
        }
        Ok(())
    }

    pub(crate) fn cache_mamba_partial_tail(
        &mut self,
        ctx: &CacheContext<'_>,
        group_id: usize,
        hash_len: usize,
        num_cacheable_tokens: usize,
        num_prompt_tokens: usize,
        shared_prefix_checkpoint: bool,
    ) -> PyResult<()> {
        let hash_bs = self.prefix_index.hash_block_size;
        let block_size = self.prefix_index.group_block_sizes[group_id];
        if num_cacheable_tokens == 0
            || !num_cacheable_tokens.is_multiple_of(hash_bs)
            || num_cacheable_tokens > hash_len * hash_bs
        {
            return Ok(());
        }
        let latest_prompt_boundary =
            reusable_prefix_length(num_prompt_tokens, self.num_hash_lookahead_tokens, hash_bs);
        let is_allowed = num_cacheable_tokens == latest_prompt_boundary
            || (shared_prefix_checkpoint
                && num_cacheable_tokens == ctx.shared_prefix_boundary
                && ctx.req_num_computed_tokens < num_cacheable_tokens
                && num_cacheable_tokens <= num_prompt_tokens);
        if !is_allowed {
            return Ok(());
        }
        let block_idx = num_cacheable_tokens.div_ceil(block_size) - 1;
        let Some(source_bid) = self.requests[ctx.request_id].groups[group_id]
            .table
            .get(block_idx)
            .filter(|&bid| bid != 0 && self.pool.hash_num_tokens(bid) != num_cacheable_tokens)
        else {
            return Ok(());
        };
        let hash_idx = self.prefix_index.token_hash_index(num_cacheable_tokens);
        let block_hash = extract_hash_boxed(ctx.block_hashes, hash_idx)?;
        let cache_key = CacheKey::new(group_id, block_hash.clone());
        self.pool.cache_partial(source_bid, cache_key.clone(), num_cacheable_tokens)?;
        self.prefix_index.record_mamba_cached(cache_key);
        self.record_mamba_tip(ctx.request_id, group_id, num_cacheable_tokens, block_hash);
        if !num_cacheable_tokens.is_multiple_of(block_size) {
            let state = self.req_mut(ctx.request_id);
            let grp = &mut state.groups[group_id];
            grp.partial_hit = Some((block_idx, source_bid));
            grp.cached_blocks = block_idx;
            grp.has_cached_entry = true;
            state.mamba_mut(group_id).producer_partial_tail =
                Some((source_bid, num_cacheable_tokens));
        }
        Ok(())
    }

    pub(crate) fn deprioritize_superseded_mamba_state(
        &mut self,
        ctx: &FreeContext<'_>,
        group_id: usize,
        hash_len: usize,
    ) -> PyResult<()> {
        let mamba = self.req_mut(ctx.request_id).mamba_mut(group_id);
        let hit_hash = mamba.req_hit.take();
        let tip = mamba.req_tip.take();
        if !ctx.is_finished_normally {
            return Ok(());
        }
        let hash_bs = self.prefix_index.hash_block_size;
        let align = self.prefix_index.cache_hit_alignment_tokens;
        let j_tokens = ctx.shared_prefix_boundary / align * align;
        let junction_hash = if j_tokens >= hash_bs
            && let Some(bh) = ctx.block_hashes
        {
            let j_idx = j_tokens / hash_bs - 1;
            (j_idx < hash_len).then(|| extract_hash_boxed(bh, j_idx)).transpose()?
        } else {
            None
        };
        if let Some(jh) = &junction_hash {
            self.mamba_tips[group_id].remove(jh);
        }
        let Some((_, tip_hash)) = tip else {
            return Ok(());
        };
        if hit_hash.as_ref() == Some(&tip_hash) || junction_hash.as_ref() == Some(&tip_hash) {
            return Ok(());
        }

        let mut to_deprioritize: Option<u32> = None;
        {
            let tips = &mut self.mamba_tips[group_id];
            match hit_hash {
                Some(hh) => match tips.get(&hh) {
                    None => {
                        tips.insert(tip_hash, None);
                    }
                    Some(Some(val)) if val.is_empty() => {
                        tips.remove(&hh);
                        tips.insert(tip_hash, None);
                    }
                    Some(_) => {
                        let prev = tips.insert(hh.clone(), Some(Box::new([]))).flatten();
                        tips.insert(tip_hash, Some(hh));
                        if let Some(prev_hash) = prev
                            && tips.remove(&prev_hash).is_some()
                        {
                            to_deprioritize = self.pool.find_cached(&prev_hash, group_id);
                        }
                    }
                },
                None => {
                    tips.insert(tip_hash, None);
                }
            }
            if tips.len() > self.pool.num_blocks() {
                tips.retain(|h, _| self.pool.find_cached(h, group_id).is_some());
            }
        }
        if let Some(stale_bid) = to_deprioritize {
            self.pool.deprioritize(&[stale_bid])?;
        }
        Ok(())
    }

    pub(crate) fn run_cache_blocks_on_free(&mut self, ctx: &FreeContext<'_>) -> PyResult<()> {
        if !self.has_mamba_prefix_cached
            || !self.prefix_index.enable_caching
            || !self.requests.contains_key(ctx.request_id)
        {
            return Ok(());
        }
        let hash_bs = self.prefix_index.hash_block_size;
        let hash_len = match ctx.block_hashes {
            Some(bh) => bh.len()?,
            None => 0,
        };
        let num_hashed_tokens = hash_len * hash_bs;

        for group_id in 0..self.num_groups() {
            if !self.prefix_index.group_policies[group_id].is_mamba_prefix_cached() {
                continue;
            }
            if self.keep_decode_resume_state()
                && let (Some(bh), Some(prompt_tokens)) = (ctx.block_hashes, ctx.num_prompt_tokens)
                && let Some(idx) = self.mamba_decode_resume_block_idx(
                    ctx.request_id,
                    group_id,
                    ctx.processed_computed_tokens,
                    prompt_tokens,
                )
            {
                let block_size = self.prefix_index.group_block_sizes[group_id];
                let block_id =
                    self.requests[ctx.request_id].groups[group_id].table.get(idx).unwrap_or(0);
                if block_id != 0
                    && self.pool.cache_key(block_id).is_none()
                    && num_hashed_tokens >= (idx + 1) * block_size
                {
                    let hash_idx = self.prefix_index.group_hash_index(group_id, idx);
                    let block_hash = extract_hash_boxed(bh, hash_idx)?;
                    self.pool.cache(
                        block_id,
                        CacheKey::new(group_id, block_hash.clone()),
                        (idx + 1) * block_size,
                        None,
                    )?;
                    self.record_mamba_tip(
                        ctx.request_id,
                        group_id,
                        (idx + 1) * block_size,
                        block_hash,
                    );
                }
            }

            self.deprioritize_superseded_mamba_state(ctx, group_id, hash_len)?;
        }
        Ok(())
    }
}
