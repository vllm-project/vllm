// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Independent per-policy `SingleTypeManager` implementations, mirroring
//! `vllm/v1/core/single_type_kv_cache_manager.py`. Each manager owns its own
//! typed configuration, per-request state, and policy logic while sharing the
//! unified lower-level `BlockPool`.

pub(crate) mod chunked_local;
pub(crate) mod circular_buffer;
pub(crate) mod cross_attention;
pub(crate) mod full_attention;
pub(crate) mod mamba;
pub(crate) mod sliding_window;

pub use mamba::PendingCheckpointGroup;

use crate::block_pool::{BlockHash, BlockPool, CacheKey};
use crate::block_table::{BlockHashSource, BlockTable, ReqId};
use crate::error::{Result, bail_invalid_argument, bail_invariant};
use crate::managers::chunked_local::ChunkedLocalManager;
use crate::managers::circular_buffer::CircularBufferManager;
use crate::managers::cross_attention::CrossAttentionManager;
use crate::managers::full_attention::FullAttentionManager;
use crate::managers::mamba::MambaManager;
use crate::managers::sliding_window::{
    DFlashSlidingWindowManager, SlidingWindowManager, SparseSlidingWindowManager,
};

/// Shared read-only coordinator parameters passed into per-policy managers.
#[derive(Clone, Copy)]
pub(crate) struct CoordConfig {
    pub(crate) scheduler_block_size: usize,
    pub(crate) hash_block_size: usize,
    pub(crate) cache_hit_alignment_tokens: usize,
    pub(crate) num_hash_lookahead_tokens: usize,
    pub(crate) enable_caching: bool,
    pub(crate) enable_partial_hash_hits: bool,
    pub(crate) needs_kv_cache_zeroing: bool,
    pub(crate) retention_interval: Option<usize>,
}

impl CoordConfig {
    pub(crate) fn group_hash_index(&self, block_size: usize, block_index: usize) -> usize {
        (block_index + 1) * block_size / self.hash_block_size - 1
    }

    pub(crate) fn token_hash_index(&self, num_tokens: usize) -> usize {
        num_tokens / self.hash_block_size - 1
    }

    pub(crate) fn get_num_cacheable_tokens(
        &self,
        num_groups: usize,
        num_computed_tokens: usize,
    ) -> usize {
        if num_groups > 1 && !self.enable_partial_hash_hits {
            num_computed_tokens / self.scheduler_block_size * self.scheduler_block_size
        } else {
            num_computed_tokens
        }
    }
}

#[derive(Default)]
struct GroupOutputs {
    new_attention_block_ids: Vec<u32>,
    pending_cow_copies: Vec<(u32, u32)>,
    pending_boundary_state_offloads: Vec<(String, usize, u32, usize)>,
}

/// Step-local per-group output queues populated by managers and drained by `Scheduler`.
pub(crate) struct StepOutputs {
    groups: Box<[GroupOutputs]>,
}

impl StepOutputs {
    pub fn with_groups(num_groups: usize) -> Self {
        Self {
            groups: (0..num_groups).map(|_| GroupOutputs::default()).collect(),
        }
    }

    pub(crate) fn push_new_block_id(&mut self, group_id: usize, block_id: u32) {
        self.groups[group_id].new_attention_block_ids.push(block_id);
    }

    pub(crate) fn extend_new_block_ids(&mut self, group_id: usize, block_ids: &[u32]) {
        self.groups[group_id].new_attention_block_ids.extend_from_slice(block_ids);
    }

    pub fn push_cow_copy(&mut self, group_id: usize, src_block_id: u32, dst_block_id: u32) {
        self.groups[group_id].pending_cow_copies.push((src_block_id, dst_block_id));
    }

    pub(crate) fn push_boundary_state_offload(
        &mut self,
        request_id: String,
        group_id: usize,
        block_id: u32,
        num_tokens: usize,
    ) {
        self.groups[group_id]
            .pending_boundary_state_offloads
            .push((request_id, group_id, block_id, num_tokens));
    }

    pub(crate) fn drop_boundary_offloads_for_request(&mut self, group_id: usize, request_id: &str) {
        self.groups[group_id]
            .pending_boundary_state_offloads
            .retain(|entry| entry.0 != request_id);
    }

    pub fn take_new_block_ids(&mut self) -> Vec<u32> {
        let total: usize = self.groups.iter().map(|g| g.new_attention_block_ids.len()).sum();
        if total == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(total);
        for group in &mut self.groups {
            out.append(&mut group.new_attention_block_ids);
        }
        out
    }

    pub fn take_pending_cow_copies(&mut self) -> Vec<(u32, u32)> {
        let total: usize = self.groups.iter().map(|g| g.pending_cow_copies.len()).sum();
        if total == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(total);
        for group in &mut self.groups {
            out.append(&mut group.pending_cow_copies);
        }
        out
    }

    pub fn take_pending_boundary_state_offloads(&mut self) -> Vec<(String, usize, u32, usize)> {
        let total: usize =
            self.groups.iter().map(|g| g.pending_boundary_state_offloads.len()).sum();
        if total == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(total);
        for group in &mut self.groups {
            out.append(&mut group.pending_boundary_state_offloads);
        }
        out
    }
}

pub(crate) struct AllocCheckContext<'a> {
    pub req_id: Option<ReqId>,
    pub num_tokens: usize,
    pub num_tokens_main_model: usize,
    pub num_encoder_tokens: usize,
    pub total_computed_tokens: usize,
    pub num_local_computed_tokens: usize,
    pub prefill_end: usize,
    pub num_prompt_tokens: Option<usize>,
    pub apply_admission_cap: bool,
    pub reachable_boundaries: &'a [usize],
}

pub(crate) struct CacheContext<'a> {
    pub(crate) req_id: ReqId,
    pub(crate) request_id: &'a str,
    pub(crate) block_hashes: &'a dyn BlockHashSource,
    pub(crate) hash_len: usize,
    pub(crate) num_cacheable_tokens: usize,
    pub(crate) effective_tokens: usize,
    pub(crate) num_prompt_tokens: Option<usize>,
    pub(crate) shared_prefix_boundary: usize,
    pub(crate) req_num_computed_tokens: usize,
    pub(crate) reachable_boundaries: &'a [usize],
}

pub(crate) struct FreeContext<'a> {
    pub(crate) req_id: ReqId,
    pub(crate) request_id: &'a str,
    pub(crate) block_hashes: Option<&'a dyn BlockHashSource>,
    pub(crate) hash_len: usize,
    pub(crate) processed_computed_tokens: usize,
    pub(crate) num_prompt_tokens: Option<usize>,
    pub(crate) junction_hash: Option<BlockHash>,
    pub(crate) is_finished_normally: bool,
}

/// Equivalence key used by `KVCacheCoordinator` during startup to group
/// cacheable managers with identical lookup semantics so each block hash is
/// read from Python once per equivalence class.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LookupKey {
    FullAttention(usize),
    SlidingWindow {
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
    },
    DFlashSlidingWindow {
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
    },
    ChunkedLocal {
        block_size: usize,
        chunk_size: usize,
    },
    Mamba(usize),
}

/// Typed per-policy configuration passed at engine construction.
#[derive(Clone, Debug)]
pub enum ManagerConfig {
    FullAttention {
        block_size: usize,
        max_admission_blocks: usize,
    },
    Rswa {
        block_size: usize,
        rswa_window: usize,
        max_admission_blocks: usize,
    },
    SlidingWindow {
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    },
    DFlashSlidingWindow {
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    },
    SparseSlidingWindow {
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
        same_step_hits: bool,
        max_admission_blocks: usize,
    },
    ChunkedLocal {
        block_size: usize,
        chunk_size: usize,
        max_admission_blocks: usize,
    },
    CircularBuffer {
        block_size: usize,
    },
    CrossAttention {
        block_size: usize,
        max_admission_blocks: usize,
    },
    Mamba {
        block_size: usize,
        enable_prefix_caching: bool,
        num_speculative_blocks: usize,
        num_prefill_checkpoint_blocks: usize,
        prefill_checkpoint_alignment: Option<usize>,
        shared_prefix_checkpoint: bool,
        max_admission_blocks: usize,
    },
}

/// Per-request block table + prefix-cache cursor used by standard attention
/// managers (`FullAttentionManager`, `SlidingWindowManager`, `ChunkedLocalManager`).
#[derive(Default)]
pub(crate) struct CachedBlockState {
    pub(crate) table: BlockTable,
    /// Some(0) means prefix adoption ran with no full blocks.
    pub(crate) cached_blocks: Option<usize>,
    pub(crate) partial_hit: Option<(usize, u32)>,
    pub(crate) partial_tail_cached: Option<(u32, u32)>,
}

impl CachedBlockState {
    fn adopt_local_blocks(
        &mut self,
        pool: &mut BlockPool,
        enable_caching: bool,
        block_size: usize,
        computed: &BlockTable,
        num_skipped_blocks: usize,
        num_local_computed_tokens: usize,
    ) -> Result<()> {
        let (cached_blocks, partial_hit) = adopt_local_blocks(
            pool,
            enable_caching,
            block_size,
            computed,
            num_skipped_blocks,
            num_local_computed_tokens,
            &mut self.table,
        )?;
        self.cached_blocks = Some(cached_blocks);
        self.partial_hit = partial_hit;
        Ok(())
    }

    fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        group_id: usize,
        block_size: usize,
        num_tokens: usize,
        unbacked: usize,
    ) -> Result<Option<BlockTable>> {
        let mut allocated = Vec::new();
        if let Some((block_idx, source_block_id)) = self.partial_hit.take() {
            let cow_bid = pool.allocate()?;
            apply_consumer_cow(
                pool,
                outputs,
                group_id,
                &mut self.table,
                block_idx,
                source_block_id,
                cow_bid,
                "partial-hit CoW source block invalid",
            )?;
            outputs.push_new_block_id(group_id, cow_bid);
            allocated.push(cow_bid);
        }

        let num_nulls = unbacked.saturating_sub(self.table.total_len());
        self.table.push_nulls(num_nulls);
        let count = num_tokens.div_ceil(block_size).saturating_sub(self.table.total_len());
        if count > 0 {
            let new_start = allocated.len();
            pool.allocate_into(count, &mut allocated)?;
            let new_ids = &allocated[new_start..];
            if coord.needs_kv_cache_zeroing {
                outputs.extend_new_block_ids(group_id, new_ids);
            }
            self.table.extend_from_slice(new_ids);
        }
        Ok((num_nulls > 0 || !allocated.is_empty())
            .then(|| BlockTable::from_tail(num_nulls, allocated)))
    }
}

// ---------------------------------------------------------------------------
// Small shared low-level helpers used across independent manager modules
// ---------------------------------------------------------------------------

pub(crate) fn capped_required_blocks(
    block_size: usize,
    max_admission_blocks: usize,
    num_tokens: usize,
    apply_admission_cap: bool,
) -> usize {
    let mut req = num_tokens.div_ceil(block_size);
    if apply_admission_cap && max_admission_blocks > 0 {
        req = req.min(max_admission_blocks);
    }
    req
}

pub(crate) fn scan_groups_forward(
    pool: &BlockPool,
    hash_block_size: usize,
    block_size: usize,
    block_hashes: &dyn BlockHashSource,
    group_ids: &[usize],
    start_block: usize,
    end_block: usize,
) -> Result<Vec<Vec<u32>>> {
    let mut matched: Vec<Vec<u32>> = group_ids.iter().map(|_| Vec::new()).collect();
    let mut step_blocks = Vec::with_capacity(group_ids.len());
    for index in start_block..end_block {
        let hash_idx = (index + 1) * block_size / hash_block_size - 1;
        if !block_hashes.lookup_groups(pool, hash_idx, group_ids, &mut step_blocks)? {
            break;
        }
        for (dst, &bid) in matched.iter_mut().zip(&step_blocks) {
            dst.push(bid);
        }
    }
    Ok(matched)
}

pub(crate) fn apply_consumer_cow(
    pool: &mut BlockPool,
    outputs: &mut StepOutputs,
    group_id: usize,
    table: &mut BlockTable,
    block_idx: usize,
    source_block_id: u32,
    cow_bid: u32,
    err_msg: &'static str,
) -> Result<()> {
    let valid = table.get(block_idx) == Some(source_block_id)
        && source_block_id != 0
        && pool.ref_count(source_block_id) > 0;
    if !valid {
        bail_invariant!("{err_msg}");
    }
    if pool.is_block_unmaterialized(source_block_id) {
        bail_invariant!("CoW source block is not yet materialized on device");
    }
    table.set(block_idx, cow_bid)?;
    outputs.push_cow_copy(group_id, source_block_id, cow_bid);
    pool.inc_ref(cow_bid)
}

fn remove_blocks_in_range(
    pool: &mut BlockPool,
    table: &mut BlockTable,
    first_block: usize,
    last_block: usize,
) -> Result<()> {
    let mut released = Vec::new();
    table.clear_range_rev(first_block, last_block, true, None, &mut released);
    if !released.is_empty() {
        pool.release(released.into_iter())?;
    }
    Ok(())
}

/// Count live (non-null suffix) blocks that one request holds alone.
pub(crate) fn num_recyclable_blocks(pool: &BlockPool, blocks: &[u32]) -> usize {
    let mut count = 0usize;
    for &bid in blocks.iter().rev() {
        if bid == 0 {
            break;
        }
        if pool.ref_count(bid) == 1 {
            count += 1;
        }
    }
    count
}

fn standard_blocks_to_allocate(
    manager: &impl SingleTypeManager,
    pool: &BlockPool,
    p: &AllocCheckContext<'_>,
    computed_blocks: &BlockTable,
    state: Option<&CachedBlockState>,
    unbacked: usize,
) -> Result<usize> {
    blocks_to_allocate(
        manager,
        pool,
        p,
        computed_blocks,
        state.map_or(&[], |r| r.table.as_slice()),
        state.is_some_and(|r| r.cached_blocks.is_some()),
        p.num_tokens,
        unbacked,
        true,
    )
}

/// Shared by standard attention and Mamba without prefix caching.
fn blocks_to_allocate(
    manager: &impl SingleTypeManager,
    pool: &BlockPool,
    p: &AllocCheckContext<'_>,
    computed_blocks: &BlockTable,
    held_blocks: &[u32],
    is_cached_tracked: bool,
    eff_tokens: usize,
    unbacked: usize,
    count_partial_cow: bool,
) -> Result<usize> {
    let block_size = manager.block_size();
    let max_admission_blocks = manager.max_admission_blocks();
    let req = eff_tokens.div_ceil(block_size);
    let table_len = held_blocks.len();
    let uncapped = if is_cached_tracked {
        if !computed_blocks.is_empty() {
            bail_invariant!("a running request cannot add prefix-cache hits");
        }
        req.saturating_sub(table_len.max(unbacked))
    } else {
        let num_skipped_blocks = manager.num_skipped_tokens(p.total_computed_tokens) / block_size;
        let mut new_blocks = req.saturating_sub(
            num_skipped_blocks.max(computed_blocks.total_len() + table_len).max(unbacked),
        );
        let skip_in_group = num_skipped_blocks.saturating_sub(table_len);
        let evictable = pool.count_evictable(computed_blocks.live_from(skip_in_group))?;
        if count_partial_cow
            && !computed_blocks.is_empty()
            && !p.num_local_computed_tokens.is_multiple_of(block_size)
        {
            new_blocks += 1;
        }
        new_blocks + evictable
    };
    if p.apply_admission_cap && max_admission_blocks > 0 {
        Ok(uncapped
            .min(max_admission_blocks.saturating_sub(num_recyclable_blocks(pool, held_blocks))))
    } else {
        Ok(uncapped)
    }
}

/// Phase 1 helper for standard managers adopting local prefix-cache hits.
pub(crate) fn adopt_local_blocks(
    pool: &mut BlockPool,
    enable_caching: bool,
    block_size: usize,
    computed: &BlockTable,
    num_skipped_blocks: usize,
    num_local_computed_tokens: usize,
    target_table: &mut BlockTable,
) -> Result<(usize, Option<(usize, u32)>)> {
    if !target_table.is_empty() {
        bail_invariant!("add_local_computed_blocks called on non-empty request group");
    }
    let remaining_len = computed.total_len().saturating_sub(num_skipped_blocks);
    let mut table = computed.clone();
    if num_skipped_blocks > 0 {
        table.skip_prefix(num_skipped_blocks);
    }
    if enable_caching {
        pool.touch(table.live_slice())?;
    } else if table.live_slice().iter().any(|&bid| bid != 0) {
        bail_invariant!("Computed blocks should be empty when prefix caching is disabled");
    }
    let table_len = table.total_len();
    let mut cached_blocks = table_len;
    let mut partial_hit = None;
    if remaining_len > 0 && !num_local_computed_tokens.is_multiple_of(block_size) {
        let block_idx = num_local_computed_tokens / block_size;
        let source_bid = table.get(table_len - 1).unwrap_or(0);
        partial_hit = Some((block_idx, source_bid));
        cached_blocks = block_idx;
    }
    *target_table = table;
    Ok((cached_blocks, partial_hit))
}

/// Phase 2 helper for managers allocating external (KV-connector) computed blocks.
pub(crate) fn allocate_external_blocks_in_table(
    pool: &mut BlockPool,
    outputs: &mut StepOutputs,
    group_id: usize,
    table: &mut BlockTable,
    block_size: usize,
    num_skipped_tokens: usize,
    unbacked: usize,
    num_local_computed_tokens: usize,
    num_external_computed_tokens: usize,
    zero_new_blocks: bool,
) -> Result<()> {
    let num_total_computed_tokens = num_local_computed_tokens + num_external_computed_tokens;
    let ext_tokens = if num_skipped_tokens > 0 {
        num_external_computed_tokens
            .min(num_total_computed_tokens.saturating_sub(num_skipped_tokens))
    } else {
        num_external_computed_tokens
    };
    if ext_tokens == 0 {
        return Ok(());
    }
    let num_computed_blocks = num_total_computed_tokens.div_ceil(block_size);
    let num_nulls = unbacked.min(num_computed_blocks).saturating_sub(table.total_len());
    table.push_nulls(num_nulls);
    let num_new = num_computed_blocks.saturating_sub(table.total_len());
    if num_new == 0 {
        return Ok(());
    }
    let allocated = pool.allocate_n(num_new)?;
    table.extend_from_slice(&allocated);
    if zero_new_blocks {
        outputs.extend_new_block_ids(group_id, &allocated);
    }
    Ok(())
}

/// Resolve fallible request hashes for all groups before publishing any hits.
#[derive(Default)]
pub(crate) struct CachePlan {
    full: Vec<(usize, u32, BlockHash)>,
    partial: Option<(u32, usize, BlockHash)>,
    checkpoint: Option<(usize, usize, BlockHash)>,
}

impl CachePlan {
    pub(crate) fn prepare_full(
        &mut self,
        coord: &CoordConfig,
        ctx: &CacheContext<'_>,
        block_size: usize,
        table: &BlockTable,
        before: Option<usize>,
        should_cache: impl Fn(usize) -> bool,
    ) -> Result<()> {
        let end = ctx.effective_tokens / block_size;
        if table.total_len() < end {
            bail_invariant!(
                "request {:?} does not have {end} cacheable blocks",
                ctx.request_id
            );
        }
        for index in before.unwrap_or(0).max(table.first_live)..end {
            let block_id = table.get(index).unwrap_or(0);
            if block_id != 0 && should_cache(index) {
                let hash_idx = coord.group_hash_index(block_size, index);
                self.full.push((index, block_id, ctx.block_hashes.extract_hash(hash_idx)?));
            }
        }
        Ok(())
    }

    pub(crate) fn store_full(
        &mut self,
        pool: &mut BlockPool,
        ctx: &CacheContext<'_>,
        group_id: usize,
        block_size: usize,
        cached_blocks: &mut Option<usize>,
    ) -> Result<(usize, usize)> {
        let before = cached_blocks.unwrap_or(0);
        let end = ctx.effective_tokens / block_size;
        if before < end {
            let mut stored_indices = Vec::new();
            for (index, block_id, block_hash) in self.full.drain(..) {
                pool.cache(
                    block_id,
                    CacheKey::new(group_id, block_hash),
                    (index + 1) * block_size,
                    false,
                )?;
                if pool.tracks_events() {
                    stored_indices.push(index);
                }
            }
            pool.record_full_blocks_stored(group_id, block_size, before, end, stored_indices);
            *cached_blocks = Some(end);
        }
        Ok((before, before.max(end)))
    }
}

pub(crate) fn truncate_computed_table(
    group: &BlockTable,
    block_size: usize,
    is_cacheable: bool,
    clamp_to_len: bool,
    num_computed_tokens: usize,
) -> Result<BlockTable> {
    if !is_cacheable {
        if !group.is_empty() {
            bail_invariant!("non-cacheable group must have no computed blocks");
        }
        return Ok(BlockTable::default());
    }
    if !num_computed_tokens.is_multiple_of(block_size) {
        bail_invalid_argument!("num_computed_tokens must be block aligned");
    }
    let num_blocks = num_computed_tokens / block_size;
    let target = if clamp_to_len {
        num_blocks.min(group.total_len())
    } else {
        if num_blocks > group.total_len() {
            bail_invariant!("truncated block count exceeds computed blocks");
        }
        num_blocks
    };
    let mut copy = group.clone();
    copy.truncate(target);
    Ok(copy)
}

pub(crate) fn estimate_table_cached_tokens(pool: &BlockPool, table: &BlockTable) -> usize {
    table
        .blocks
        .iter()
        .rev()
        .filter(|&&block_id| block_id != 0)
        .find_map(|&block_id| {
            let tokens = pool.hash_num_tokens(block_id);
            (tokens > 0).then_some(tokens)
        })
        .unwrap_or(0)
}

pub(crate) fn record_table_blocks_for_zeroing(
    table: &BlockTable,
    group_id: usize,
    block_size: usize,
    start_token: usize,
    outputs: &mut StepOutputs,
) -> Result<()> {
    if !start_token.is_multiple_of(block_size) {
        bail_invalid_argument!(
            "start_token {start_token} must be aligned to group {group_id} block size {block_size}"
        );
    }
    let start_idx = start_token / block_size;
    for &block_id in table.blocks.get(start_idx..).unwrap_or(&[]) {
        outputs.push_new_block_id(group_id, block_id);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Core SingleTypeManager trait and factory
// ---------------------------------------------------------------------------

/// Core per-request block lifecycle implemented by every cache manager.
pub(crate) trait SingleTypeManager: Send + Sync {
    fn block_size(&self) -> usize;

    fn max_admission_blocks(&self) -> usize {
        0
    }

    fn num_skipped_tokens(&self, _num_computed_tokens: usize) -> usize {
        0
    }

    fn request_table_mut(&mut self, _req_id: ReqId) -> Option<&mut BlockTable> {
        None
    }

    fn remove_skipped_blocks(
        &mut self,
        pool: &mut BlockPool,
        _coord: &CoordConfig,
        req_id: ReqId,
        processed_tokens: usize,
        _num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        let skipped = self.num_skipped_tokens(processed_tokens);
        if skipped == 0 {
            return Ok(());
        }
        let end = skipped / self.block_size();
        if let Some(table) = self.request_table_mut(req_id) {
            remove_blocks_in_range(pool, table, 0, end)?;
        }
        Ok(())
    }

    fn is_cross_attention(&self) -> bool {
        false
    }

    fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
        computed_blocks: &BlockTable,
    ) -> Result<usize>;

    fn add_local_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        req_id: ReqId,
        computed: &BlockTable,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
    ) -> Result<()>;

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
    ) -> Result<()>;

    fn has_unmaterialized_hit(
        &self,
        pool: &BlockPool,
        computed: &BlockTable,
        num_local_computed_tokens: usize,
    ) -> bool {
        !computed.is_empty()
            && !num_local_computed_tokens.is_multiple_of(self.block_size())
            && computed
                .get(computed.total_len() - 1)
                .is_some_and(|bid| bid != 0 && pool.is_block_unmaterialized(bid))
    }

    fn defers_hit(&self, _computed: &BlockTable) -> bool {
        false
    }

    fn new_step_starts(&mut self, _pool: &mut BlockPool) -> Result<()> {
        Ok(())
    }

    fn on_prefix_cache_reset(&mut self) {}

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
    ) -> Result<Option<BlockTable>>;

    fn pop_blocks_for_free(&mut self, req_id: ReqId) -> BlockTable;

    fn request_block_slice(&self, req_id: ReqId) -> &[u32];

    fn record_blocks_for_zeroing(
        &self,
        req_id: ReqId,
        start_token: usize,
        outputs: &mut StepOutputs,
    ) -> Result<()>;

    fn as_mamba_mut(&mut self) -> Option<&mut MambaManager> {
        None
    }

    /// Non-cacheable groups have no lookup key.
    fn lookup_key(&self) -> Option<LookupKey> {
        None
    }

    fn needs_prompt_metadata(&self, _enable_caching: bool, _hash_block_size: usize) -> bool {
        false
    }

    fn find_longest_cache_hit_groups(
        &self,
        _pool: &BlockPool,
        _coord: &CoordConfig,
        _group_ids: &[usize],
        _block_hashes: &dyn BlockHashSource,
        _max_length: usize,
        _num_request_tokens: Option<usize>,
        _num_hashes: usize,
    ) -> Result<(Vec<BlockTable>, usize)> {
        bail_invariant!("lookup group representative does not support prefix lookup")
    }

    fn truncate_computed(
        &self,
        group: &BlockTable,
        num_computed_tokens: usize,
    ) -> Result<BlockTable> {
        truncate_computed_table(
            group,
            self.block_size(),
            self.lookup_key().is_some(),
            false,
            num_computed_tokens,
        )
    }

    fn has_cached_entry(&self, _req_id: ReqId) -> bool {
        false
    }

    fn needs_caching(
        &self,
        _pool: &BlockPool,
        _coord: &CoordConfig,
        _num_groups: usize,
        _req_id: ReqId,
        _max_cacheable: usize,
        _processed_computed_tokens: usize,
        _num_prompt_tokens: Option<usize>,
    ) -> bool {
        false
    }

    fn prepare_cache(
        &mut self,
        _pool: &BlockPool,
        _plan: &mut CachePlan,
        _coord: &CoordConfig,
        _ctx: &CacheContext<'_>,
    ) -> Result<()> {
        Ok(())
    }

    fn cache_blocks(
        &mut self,
        _pool: &mut BlockPool,
        _outputs: &mut StepOutputs,
        _plan: &mut CachePlan,
        _ctx: &CacheContext<'_>,
    ) -> Result<()> {
        Ok(())
    }

    fn estimate_cached_tokens(&self, _pool: &BlockPool, _req_id: ReqId) -> Option<usize> {
        None
    }
}

pub(crate) fn create_manager(
    group_id: usize,
    cfg: ManagerConfig,
) -> Result<Box<dyn SingleTypeManager>> {
    match cfg {
        ManagerConfig::FullAttention {
            block_size,
            max_admission_blocks,
        } => Ok(Box::new(FullAttentionManager::new(
            group_id,
            block_size,
            max_admission_blocks,
            None,
        )?)),
        ManagerConfig::Rswa {
            block_size,
            rswa_window,
            max_admission_blocks,
        } => Ok(Box::new(FullAttentionManager::new(
            group_id,
            block_size,
            max_admission_blocks,
            Some(rswa_window),
        )?)),
        ManagerConfig::SlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
        } => Ok(Box::new(SlidingWindowManager::new(
            group_id,
            block_size,
            window_size,
            extra_retained_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
        )?)),
        ManagerConfig::DFlashSlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
        } => Ok(Box::new(DFlashSlidingWindowManager::new(
            group_id,
            block_size,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
        )?)),
        ManagerConfig::SparseSlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
        } => Ok(Box::new(SparseSlidingWindowManager::new(
            group_id,
            block_size,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            prefix_cacheable,
            same_step_hits,
            max_admission_blocks,
        )?)),
        ManagerConfig::ChunkedLocal {
            block_size,
            chunk_size,
            max_admission_blocks,
        } => Ok(Box::new(ChunkedLocalManager::new(
            group_id,
            block_size,
            chunk_size,
            max_admission_blocks,
        )?)),
        ManagerConfig::CircularBuffer { block_size } => {
            Ok(Box::new(CircularBufferManager::new(group_id, block_size)?))
        }
        ManagerConfig::CrossAttention {
            block_size,
            max_admission_blocks,
        } => Ok(Box::new(CrossAttentionManager::new(
            group_id,
            block_size,
            max_admission_blocks,
        )?)),
        ManagerConfig::Mamba {
            block_size,
            enable_prefix_caching,
            num_speculative_blocks,
            num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment,
            shared_prefix_checkpoint,
            max_admission_blocks,
        } => Ok(Box::new(MambaManager::new(
            group_id,
            block_size,
            enable_prefix_caching,
            num_speculative_blocks,
            num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment,
            shared_prefix_checkpoint,
            max_admission_blocks,
        )?)),
    }
}
