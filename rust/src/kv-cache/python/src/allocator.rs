// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Unified KV cache engine: owns the physical `BlockPool`, `PrefixIndex`, and
//! per-request sparse block tables across all standard vLLM KV cache managers
//! (FullAttention, SinkFullAttention, R-SWA, SlidingWindow, DFlashSlidingWindow,
//! ChunkedLocalAttention, CircularBuffer, CrossAttention, and Mamba).

use pyo3::exceptions::{PyAssertionError, PyKeyError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyList, PyString};
use rustc_hash::FxHashMap;

use crate::block_pool::{BlockPool, CacheKey};
use crate::mamba::{MambaRequestState, MambaTipMap};
use crate::prefix_index::{
    GroupConfig, GroupPolicy, NativeBlockView, PrefixIndex, SparseBlockTable, extract_hash_boxed,
    pack_sparse_groups_to_pybytes,
};

type BatchAllocResult<'py> = (usize, Vec<usize>, Bound<'py, PyBytes>, Vec<usize>);
type BlockMetadata = (u32, Option<(usize, Py<PyBytes>)>, usize);
type PendingCheckpoints = Vec<(usize, Vec<(String, usize, u32)>)>;

#[derive(Default)]
pub(crate) struct GroupRequestState {
    pub(crate) table: SparseBlockTable,
    pub(crate) cached_blocks: usize,
    /// Mirrors `req_id in single_type_manager.num_cached_block`.
    pub(crate) has_cached_entry: bool,
    /// High-water null-prefix cursor (`DFlashSlidingWindow._num_null_prefix_blocks`).
    pub(crate) released_prefix_blocks: usize,
    /// `(block_idx, source_block_id)` pending CoW redirect.
    pub(crate) partial_hit: Option<(usize, u32)>,
}

impl AsRef<SparseBlockTable> for GroupRequestState {
    fn as_ref(&self) -> &SparseBlockTable {
        &self.table
    }
}

pub(crate) struct RequestState {
    pub(crate) groups: Vec<GroupRequestState>,
    /// Allocated only when the engine has prefix-cached Mamba groups.
    pub(crate) mamba: Option<Vec<MambaRequestState>>,
}

impl RequestState {
    fn new(group_count: usize, has_mamba_prefix_cached: bool) -> Self {
        Self {
            groups: (0..group_count).map(|_| GroupRequestState::default()).collect(),
            mamba: has_mamba_prefix_cached
                .then(|| (0..group_count).map(|_| MambaRequestState::default()).collect()),
        }
    }

    fn has_any_cached_entry(&self) -> bool {
        self.groups.iter().any(|g| g.has_cached_entry)
    }

    pub(crate) fn mamba(&self, group_id: usize) -> &MambaRequestState {
        &self.mamba.as_ref().expect("mamba state initialized")[group_id]
    }

    pub(crate) fn mamba_mut(&mut self, group_id: usize) -> &mut MambaRequestState {
        &mut self.mamba.as_mut().expect("mamba state initialized")[group_id]
    }
}

enum ComputedGroups<'a> {
    Borrowed(&'a [SparseBlockTable]),
    Owned(Vec<SparseBlockTable>),
}

impl ComputedGroups<'_> {
    fn as_slice(&self) -> &[SparseBlockTable] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Owned(vec) => vec,
        }
    }
}

/// Optional per-call parameters for `KVCacheEngine::allocate_slots`.
/// Omitted (`None`) on the common admission/decode hot path for zero overhead.
#[pyclass]
pub(crate) struct AllocOptions {
    pub(crate) num_external_computed_tokens: usize,
    pub(crate) num_encoder_tokens: usize,
    pub(crate) computed_groups: Option<Vec<SparseBlockTable>>,
    pub(crate) delay_cache_blocks: bool,
    pub(crate) num_prompt_tokens: Option<usize>,
    pub(crate) prefill_end: usize,
    pub(crate) shared_prefix_boundary: usize,
    pub(crate) req_num_computed_tokens: usize,
    pub(crate) reserved_blocks: usize,
    pub(crate) watermark_blocks: usize,
    pub(crate) full_num_tokens: Option<usize>,
    pub(crate) skip_zeroing_group_ids: Vec<usize>,
    pub(crate) reclaim_callback: Option<Py<PyAny>>,
}

#[pymethods]
impl AllocOptions {
    #[new]
    #[pyo3(signature = (
        *,
        num_external_computed_tokens=0,
        num_encoder_tokens=0,
        computed_lists=None,
        delay_cache_blocks=false,
        num_prompt_tokens=None,
        prefill_end=0,
        shared_prefix_boundary=0,
        req_num_computed_tokens=0,
        reserved_blocks=0,
        watermark_blocks=0,
        full_num_tokens=None,
        skip_zeroing_group_ids=vec![],
        reclaim_callback=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_external_computed_tokens: usize,
        num_encoder_tokens: usize,
        computed_lists: Option<Vec<Vec<u32>>>,
        delay_cache_blocks: bool,
        num_prompt_tokens: Option<usize>,
        prefill_end: usize,
        shared_prefix_boundary: usize,
        req_num_computed_tokens: usize,
        reserved_blocks: usize,
        watermark_blocks: usize,
        full_num_tokens: Option<usize>,
        skip_zeroing_group_ids: Vec<usize>,
        reclaim_callback: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            num_external_computed_tokens,
            num_encoder_tokens,
            computed_groups: computed_lists
                .map(|lists| lists.into_iter().map(SparseBlockTable::from_dense).collect()),
            delay_cache_blocks,
            num_prompt_tokens,
            prefill_end,
            shared_prefix_boundary,
            req_num_computed_tokens,
            reserved_blocks,
            watermark_blocks,
            full_num_tokens,
            skip_zeroing_group_ids,
            reclaim_callback,
        }
    }
}

struct AllocCheckParams<'a> {
    request_id: &'a str,
    num_tokens: usize,
    num_tokens_main_model: usize,
    num_encoder_tokens: usize,
    total_computed_tokens: usize,
    num_local_computed_tokens: usize,
    computed_groups: &'a [SparseBlockTable],
    prefill_end: usize,
    num_prompt_tokens: Option<usize>,
    apply_admission_cap: bool,
}

pub(crate) struct CacheContext<'a> {
    pub(crate) request_id: &'a str,
    pub(crate) block_hashes: &'a Bound<'a, PyAny>,
    pub(crate) num_tokens: usize,
    pub(crate) num_prompt_tokens: Option<usize>,
    pub(crate) shared_prefix_boundary: usize,
    pub(crate) req_num_computed_tokens: usize,
}

pub(crate) struct FreeContext<'a> {
    pub(crate) request_id: &'a str,
    pub(crate) block_hashes: Option<&'a Bound<'a, PyAny>>,
    pub(crate) processed_computed_tokens: usize,
    pub(crate) num_prompt_tokens: Option<usize>,
    pub(crate) shared_prefix_boundary: usize,
    pub(crate) is_finished_normally: bool,
}

pub(crate) fn reusable_prefix_length(
    num_tokens: usize,
    num_hash_lookahead_tokens: usize,
    alignment_tokens: usize,
) -> usize {
    let token_limit = num_tokens.saturating_sub(num_hash_lookahead_tokens.max(1));
    token_limit / alignment_tokens * alignment_tokens
}

/// Self-contained KV cache metadata engine combining `BlockPool`, `PrefixIndex`,
/// and per-request block-table allocation across all standard vLLM policies.
#[pyclass(module = "vllm._rust_kv_cache")]
pub(crate) struct KVCacheEngine {
    max_model_len: usize,
    pub(crate) num_hash_lookahead_tokens: usize,
    needs_kv_cache_zeroing: bool,
    has_remove_skipped: bool,
    has_rswa: bool,
    pub(crate) has_mamba_prefix_cached: bool,
    has_mamba_prefill_checkpoints: bool,
    max_admission_blocks: Vec<usize>,
    pub(crate) pool: BlockPool,
    pub(crate) prefix_index: PrefixIndex,
    pub(crate) requests: FxHashMap<String, RequestState>,
    new_attention_block_ids: Vec<u32>,
    pub(crate) pending_cow_copies: Vec<(u32, u32)>,
    pub(crate) pending_prefill_checkpoints: Vec<FxHashMap<String, (usize, u32)>>,
    pub(crate) pending_boundary_state_offloads: Vec<(String, usize, u32, usize)>,
    /// Per-group Mamba tip chains (`None` = root tip, `Some(b"")` = `_FALLBACK_TIP`,
    /// `Some(prev_hash)` = t-1 fallback hash).
    pub(crate) mamba_tips: Vec<MambaTipMap>,
}

impl KVCacheEngine {
    pub(crate) fn num_groups(&self) -> usize {
        self.prefix_index.group_policies.len()
    }

    pub(crate) fn req_mut(&mut self, request_id: &str) -> &mut RequestState {
        self.requests.get_mut(request_id).expect("request exists")
    }

    fn ensure_request(&mut self, request_id: &str) -> &mut RequestState {
        let group_count = self.num_groups();
        let has_mamba = self.has_mamba_prefix_cached;
        self.requests
            .entry(request_id.to_owned())
            .or_insert_with(|| RequestState::new(group_count, has_mamba))
    }

    fn resolve_computed_groups<'a>(
        &self,
        computed_view: Option<&'a NativeBlockView>,
        computed_slice: Option<&'a [SparseBlockTable]>,
        computed_lists: Option<Vec<Vec<u32>>>,
    ) -> ComputedGroups<'a> {
        if let Some(view) = computed_view {
            ComputedGroups::Borrowed(&view.groups)
        } else if let Some(slice) = computed_slice {
            ComputedGroups::Borrowed(slice)
        } else if let Some(lists) = computed_lists {
            ComputedGroups::Owned(lists.into_iter().map(SparseBlockTable::from_dense).collect())
        } else {
            ComputedGroups::Owned(self.prefix_index.empty_groups())
        }
    }

    fn validate_group_count(&self, len: usize) -> PyResult<()> {
        if len != self.num_groups() {
            return Err(PyValueError::new_err(format!(
                "KV cache engine requires {} block groups, got {len}",
                self.num_groups(),
            )));
        }
        Ok(())
    }

    fn capped_required_blocks(
        &self,
        group_id: usize,
        num_tokens: usize,
        apply_admission_cap: bool,
    ) -> usize {
        let mut req = num_tokens.div_ceil(self.prefix_index.group_block_sizes[group_id]);
        if apply_admission_cap && self.max_admission_blocks[group_id] > 0 {
            req = req.min(self.max_admission_blocks[group_id]);
        }
        req
    }

    fn get_num_cacheable_tokens(&self, num_computed_tokens: usize) -> usize {
        if self.num_groups() > 1 && !self.prefix_index.enable_partial_hash_hits {
            let sched_bs = self.prefix_index.scheduler_block_size;
            num_computed_tokens / sched_bs * sched_bs
        } else {
            num_computed_tokens
        }
    }

    fn compute_reachable_boundaries(
        &self,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
    ) -> ([usize; 3], usize) {
        let mut out = [0usize; 3];
        let mut len = 0;
        if let Some(prompt_tokens) = num_prompt_tokens {
            out[len] = reusable_prefix_length(prompt_tokens, self.num_hash_lookahead_tokens, 1);
            len += 1;
            out[len] = prompt_tokens;
            len += 1;
        }
        if shared_prefix_boundary > 0 {
            out[len] = shared_prefix_boundary;
            len += 1;
        }
        (out, len)
    }

    pub(crate) fn apply_consumer_cow(
        pool: &mut BlockPool,
        pending_cow_copies: &mut Vec<(u32, u32)>,
        table: &mut SparseBlockTable,
        block_idx: usize,
        source_block_id: u32,
        cow_bid: u32,
        err_msg: &'static str,
    ) -> PyResult<()> {
        let valid = table.get(block_idx) == Some(source_block_id)
            && source_block_id != 0
            && pool.ref_count(source_block_id) > 0;
        if !valid {
            return Err(PyAssertionError::new_err(err_msg));
        }
        table.set(block_idx, cow_bid)?;
        pending_cow_copies.push((source_block_id, cow_bid));
        pool.inc_ref(cow_bid)
    }

    /// Tight allocation-count check for `allocate_running_batch` (no admission
    /// cap, no CrossAttention, no detached prefill checkpoints, no partial hits).
    fn running_blocks_to_allocate(
        &self,
        state: &RequestState,
        num_tokens: usize,
        num_tokens_main_model: usize,
    ) -> usize {
        let mut needed = 0usize;
        for (group_id, grp) in state.groups.iter().enumerate() {
            let policy = self.prefix_index.group_policies[group_id];
            let block_size = self.prefix_index.group_block_sizes[group_id];
            let len = grp.table.total_len();
            needed += match policy {
                GroupPolicy::CircularBuffer => usize::from(len == 0),
                GroupPolicy::Mamba {
                    enable_prefix_caching: true,
                    num_speculative_blocks,
                    ..
                } => {
                    let req = num_tokens_main_model.div_ceil(block_size) + num_speculative_blocks;
                    let diff = req.saturating_sub(len);
                    let cap = if state.mamba(group_id).allocated {
                        1
                    } else {
                        1 + num_speculative_blocks
                    };
                    diff.min(cap)
                }
                GroupPolicy::Mamba {
                    enable_prefix_caching: false,
                    num_speculative_blocks,
                    ..
                } => (num_tokens + block_size * num_speculative_blocks)
                    .div_ceil(block_size)
                    .saturating_sub(len),
                _ => {
                    let unbacked =
                        policy.unbacked_leading_blocks(num_tokens_main_model, block_size);
                    num_tokens.div_ceil(block_size).saturating_sub(len.max(unbacked))
                }
            };
        }
        needed
    }

    fn blocks_to_allocate(&self, p: &AllocCheckParams<'_>) -> PyResult<usize> {
        self.validate_group_count(p.computed_groups.len())?;

        if self.has_mamba_prefix_cached {
            for (group_id, group) in p.computed_groups.iter().enumerate() {
                if self.prefix_index.group_policies[group_id].is_mamba()
                    && !group.is_empty()
                    && let Some(last_bid) = group.get(group.total_len() - 1)
                    && last_bid != 0
                    && let Some(cache_key) = self.pool.cache_key(last_bid)
                    && self.prefix_index.is_mamba_cached_this_step(cache_key)
                {
                    return Ok(self.pool.num_blocks() + 1);
                }
            }
        }

        let state_opt = self.requests.get(p.request_id);
        let mut needed = 0usize;
        for (group_id, group) in p.computed_groups.iter().enumerate() {
            let policy = self.prefix_index.group_policies[group_id];
            let block_size = self.prefix_index.group_block_sizes[group_id];
            let grp_opt = state_opt.map(|s| &s.groups[group_id]);
            let table_len = grp_opt.map_or(0, |g| g.table.total_len());
            let is_cached_tracked = grp_opt.is_some_and(|g| g.has_cached_entry);

            needed += match policy {
                GroupPolicy::CircularBuffer => usize::from(table_len == 0),
                GroupPolicy::CrossAttention => self
                    .capped_required_blocks(group_id, p.num_encoder_tokens, p.apply_admission_cap)
                    .saturating_sub(table_len),
                GroupPolicy::DFlashSlidingWindow { .. } if p.apply_admission_cap => {
                    let num_held =
                        grp_opt.map_or(0, |g| g.table.count_nonzero_from(g.released_prefix_blocks));
                    self.capped_required_blocks(group_id, p.num_tokens, true)
                        .saturating_sub(num_held)
                }
                GroupPolicy::Mamba {
                    enable_prefix_caching: true,
                    num_speculative_blocks,
                    ..
                } => {
                    let req = p.num_tokens_main_model.div_ceil(block_size) + num_speculative_blocks;
                    let allocated = state_opt.is_some_and(|s| s.mamba(group_id).allocated);
                    let cap = if allocated {
                        1
                    } else {
                        1 + num_speculative_blocks
                    };
                    let mut skip_in_group = 0usize;
                    let mut num_hit_blocks = group.total_len() + table_len;
                    let mut num_external_blocks = 0usize;
                    if p.total_computed_tokens > p.num_local_computed_tokens && table_len == 0 {
                        // Adopting an external hit: blocks before its last state are
                        // nulled, and the block holding that state is taken on top of
                        // the chunk's own blocks, so it stays outside the per-step cap.
                        skip_in_group = policy.skipped_tokens(p.total_computed_tokens) / block_size;
                        let num_local_blocks = skip_in_group.max(group.total_len());
                        num_hit_blocks =
                            num_local_blocks.max(p.total_computed_tokens.div_ceil(block_size));
                        num_external_blocks = num_hit_blocks - num_local_blocks;
                    }
                    let remaining_computed_len = group.total_len().saturating_sub(skip_in_group);
                    let num_table_new = req.saturating_sub(num_hit_blocks).min(cap);
                    let has_partial = (remaining_computed_len > 0
                        && !p.num_local_computed_tokens.is_multiple_of(block_size))
                        || grp_opt.is_some_and(|g| g.partial_hit.is_some());
                    let ckpt_pos = self.select_mamba_prefill_checkpoint(
                        group_id,
                        p.total_computed_tokens,
                        p.num_tokens_main_model,
                        p.prefill_end,
                        p.num_prompt_tokens,
                    );
                    num_table_new
                        + usize::from(has_partial)
                        + usize::from(ckpt_pos > 0)
                        + num_external_blocks
                        + self.pool.count_evictable(group.live_from(skip_in_group))?
                }
                _ => {
                    let eff_tokens = match policy {
                        GroupPolicy::Mamba {
                            enable_prefix_caching: false,
                            num_speculative_blocks,
                            ..
                        } => p.num_tokens + block_size * num_speculative_blocks,
                        _ => p.num_tokens,
                    };
                    let req =
                        self.capped_required_blocks(group_id, eff_tokens, p.apply_admission_cap);
                    let unbacked =
                        policy.unbacked_leading_blocks(p.num_tokens_main_model, block_size);
                    if is_cached_tracked {
                        if !group.is_empty() {
                            return Err(PyAssertionError::new_err(
                                "a running request cannot add prefix-cache hits",
                            ));
                        }
                        req.saturating_sub(table_len.max(unbacked))
                    } else {
                        let num_skipped =
                            policy.skipped_tokens(p.total_computed_tokens) / block_size;
                        let mut new_blocks = req.saturating_sub(
                            num_skipped.max(group.total_len() + table_len).max(unbacked),
                        );
                        let skip_in_group = num_skipped.saturating_sub(table_len);
                        let evictable =
                            self.pool.count_evictable(group.live_from(skip_in_group))?;
                        if !policy.is_mamba()
                            && !group.is_empty()
                            && !p.num_local_computed_tokens.is_multiple_of(block_size)
                        {
                            new_blocks += 1;
                        }
                        new_blocks + evictable
                    }
                }
            };
        }
        Ok(needed)
    }

    fn remove_blocks_in_range_early_stop(
        &mut self,
        request_id: &str,
        group_id: usize,
        first_block: usize,
        last_block: usize,
    ) -> PyResult<()> {
        let Some(state) = self.requests.get_mut(request_id) else {
            return Ok(());
        };
        let mut released = Vec::new();
        state.groups[group_id].table.clear_range_rev(
            first_block,
            last_block,
            true,
            None,
            &mut released,
        );
        if !released.is_empty() {
            self.pool.release(released.into_iter())?;
        }
        Ok(())
    }

    fn remove_skipped(
        &mut self,
        request_id: &str,
        processed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> PyResult<()> {
        if !self.has_remove_skipped || !self.requests.contains_key(request_id) {
            return Ok(());
        }
        for group_id in 0..self.num_groups() {
            let policy = self.prefix_index.group_policies[group_id];
            if !policy.needs_remove_skipped() {
                continue;
            }
            let block_size = self.prefix_index.group_block_sizes[group_id];
            match policy {
                GroupPolicy::Rswa { rswa_window } => {
                    if let Some(prompt_tokens) = num_prompt_tokens {
                        let first_gap = prompt_tokens.div_ceil(block_size);
                        let last_gap = prompt_tokens
                            .max(processed_tokens.saturating_sub(rswa_window))
                            / block_size;
                        self.remove_blocks_in_range_early_stop(
                            request_id, group_id, first_gap, last_gap,
                        )?;
                    }
                }
                GroupPolicy::SlidingWindow { .. }
                | GroupPolicy::ChunkedLocal { .. }
                | GroupPolicy::Mamba {
                    enable_prefix_caching: false,
                    ..
                } => {
                    let skipped = policy.skipped_tokens(processed_tokens);
                    if skipped > 0 {
                        self.remove_blocks_in_range_early_stop(
                            request_id,
                            group_id,
                            0,
                            skipped / block_size,
                        )?;
                    }
                }
                GroupPolicy::DFlashSlidingWindow { .. } => {
                    let skipped = policy.skipped_tokens(processed_tokens);
                    if skipped > 0 {
                        let grp = &mut self.req_mut(request_id).groups[group_id];
                        let last_block = (skipped / block_size).min(grp.table.total_len());
                        let start = grp.released_prefix_blocks;
                        let mut released = Vec::new();
                        grp.table.clear_range_rev(start, last_block, false, None, &mut released);
                        grp.released_prefix_blocks = start.max(last_block);
                        if !released.is_empty() {
                            self.pool.release(released.into_iter())?;
                        }
                    }
                }
                GroupPolicy::Mamba {
                    enable_prefix_caching: true,
                    ..
                } => self.remove_skipped_mamba_cached(
                    request_id,
                    group_id,
                    processed_tokens,
                    num_prompt_tokens,
                )?,
                _ => {}
            }
        }
        Ok(())
    }

    /// Two-phase adoption of local cache hits and external connector tokens
    /// (mirrors `KVCacheCoordinator.allocate_new_computed_blocks`).
    fn allocate_new_computed_blocks(
        &mut self,
        request_id: &str,
        computed_groups: &[SparseBlockTable],
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
        num_tokens_main_model: usize,
        skip_zeroing_group_ids: &[usize],
    ) -> PyResult<()> {
        if let Some(state) = self.requests.get(request_id)
            && state.has_any_cached_entry()
        {
            if computed_groups.iter().any(|g| !g.is_empty()) {
                return Err(PyAssertionError::new_err(
                    "a running request cannot add prefix-cache hits",
                ));
            }
            return Ok(());
        }

        let group_count = self.num_groups();
        let has_mamba = self.has_mamba_prefix_cached;
        let state = self
            .requests
            .entry(request_id.to_owned())
            .or_insert_with(|| RequestState::new(group_count, has_mamba));
        let num_total_computed_tokens = num_local_computed_tokens + num_external_computed_tokens;

        // Phase 1: touch every group's local cache hits before any external
        // allocation can evict a later group's blocks (issue #33775).
        for (group_id, group) in computed_groups.iter().enumerate() {
            let policy = self.prefix_index.group_policies[group_id];
            if policy.is_circular_buffer() {
                continue;
            }
            if policy.is_cross_attention() {
                if !group.is_empty() {
                    return Err(PyAssertionError::new_err(
                        "CrossAttentionManager cannot receive computed blocks",
                    ));
                }
                continue;
            }
            if !state.groups[group_id].table.is_empty() {
                return Err(PyAssertionError::new_err(
                    "add_local_computed_blocks called on non-empty request group",
                ));
            }
            let block_size = self.prefix_index.group_block_sizes[group_id];
            let num_skipped_blocks = policy.skipped_tokens(num_total_computed_tokens) / block_size;
            let remaining_len = group.total_len().saturating_sub(num_skipped_blocks);

            let mut table = group.clone();
            if num_skipped_blocks > 0 {
                table.skip_prefix(num_skipped_blocks);
            }
            if self.prefix_index.enable_caching {
                self.pool.touch(&table.blocks)?;
            } else if table.blocks.iter().any(|&bid| bid != 0) {
                return Err(PyAssertionError::new_err(
                    "Computed blocks should be empty when prefix caching is disabled",
                ));
            }

            let table_len = table.total_len();
            let hit_hash = if policy.is_mamba_prefix_cached()
                && self.prefix_index.enable_caching
                && !group.is_empty()
                && let Some(last_bid) = group.get(group.total_len() - 1)
                && last_bid != 0
            {
                self.pool.cache_key(last_bid).map(|k| k.block_hash.clone())
            } else {
                None
            };

            let grp = &mut state.groups[group_id];
            grp.cached_blocks = table_len;
            grp.has_cached_entry = true;
            if remaining_len > 0 && !num_local_computed_tokens.is_multiple_of(block_size) {
                let block_idx = num_local_computed_tokens / block_size;
                let source_bid = table.get(table_len - 1).unwrap_or(0);
                grp.partial_hit = Some((block_idx, source_bid));
                grp.cached_blocks = block_idx;
            }
            grp.table = table;
            if let Some(hash) = hit_hash {
                state.mamba_mut(group_id).req_hit = Some(hash);
            }
        }

        // Phase 2: allocate external (KV-connector) computed blocks.
        if num_external_computed_tokens > 0 {
            for group_id in 0..group_count {
                let policy = self.prefix_index.group_policies[group_id];
                if policy.is_cross_attention() {
                    continue;
                }
                let table = &mut state.groups[group_id].table;
                if policy.is_circular_buffer() {
                    if table.is_empty() {
                        table.push(self.pool.allocate()?);
                    }
                    continue;
                }
                let num_skipped = policy.skipped_tokens(num_total_computed_tokens);
                let ext_tokens = if num_skipped > 0 {
                    num_external_computed_tokens
                        .min(num_total_computed_tokens.saturating_sub(num_skipped))
                } else {
                    num_external_computed_tokens
                };
                if ext_tokens == 0 {
                    continue;
                }
                let block_size = self.prefix_index.group_block_sizes[group_id];
                let num_computed_blocks = num_total_computed_tokens.div_ceil(block_size);
                let unbacked = policy.unbacked_leading_blocks(num_tokens_main_model, block_size);
                let num_nulls = unbacked.min(num_computed_blocks).saturating_sub(table.total_len());
                table.push_nulls(num_nulls);
                let num_new = num_computed_blocks.saturating_sub(table.total_len());
                if num_new == 0 {
                    continue;
                }
                let allocated = self.pool.allocate_n(num_new)?;
                table.extend_from_slice(&allocated);
                if self.needs_kv_cache_zeroing
                    && policy.zeroes_new_blocks()
                    && !skip_zeroing_group_ids.contains(&group_id)
                {
                    self.new_attention_block_ids.extend_from_slice(&allocated);
                }
            }
        }
        Ok(())
    }

    fn allocate_standard_group(
        &mut self,
        request_id: &str,
        group_id: usize,
        policy: GroupPolicy,
        num_tokens: usize,
        num_tokens_main_model: usize,
        num_encoder_tokens: usize,
    ) -> PyResult<Option<SparseBlockTable>> {
        let block_size = self.prefix_index.group_block_sizes[group_id];
        let eff_tokens = match policy {
            GroupPolicy::CrossAttention => num_encoder_tokens,
            GroupPolicy::Mamba {
                enable_prefix_caching: false,
                num_speculative_blocks,
                ..
            } => num_tokens + block_size * num_speculative_blocks,
            _ => num_tokens,
        };

        let grp = &mut self.requests.get_mut(request_id).expect("request exists").groups[group_id];
        let mut allocated = Vec::new();
        if let Some((block_idx, source_block_id)) = grp.partial_hit.take() {
            let cow_bid = self.pool.allocate()?;
            Self::apply_consumer_cow(
                &mut self.pool,
                &mut self.pending_cow_copies,
                &mut grp.table,
                block_idx,
                source_block_id,
                cow_bid,
                "partial-hit CoW source block invalid",
            )?;
            self.new_attention_block_ids.push(cow_bid);
            allocated.push(cow_bid);
        }

        let unbacked = policy.unbacked_leading_blocks(num_tokens_main_model, block_size);
        let num_nulls = unbacked.saturating_sub(grp.table.total_len());
        grp.table.push_nulls(num_nulls);
        let count = eff_tokens.div_ceil(block_size).saturating_sub(grp.table.total_len());

        if count > 0 {
            let new_start = allocated.len();
            self.pool.allocate_into(count, &mut allocated)?;
            let new_ids = &allocated[new_start..];
            if self.needs_kv_cache_zeroing && policy.zeroes_new_blocks() {
                self.new_attention_block_ids.extend_from_slice(new_ids);
            }
            grp.table.extend_from_slice(new_ids);
        }
        Ok((num_nulls > 0 || !allocated.is_empty())
            .then(|| SparseBlockTable::from_tail(num_nulls, allocated)))
    }

    fn allocate_request_blocks(
        &mut self,
        request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        num_encoder_tokens: usize,
    ) -> PyResult<(Vec<SparseBlockTable>, bool)> {
        self.ensure_request(request_id);
        let num_groups = self.num_groups();
        let mut new_groups = self.prefix_index.empty_groups();
        let mut allocated_any = false;

        for (group_id, new_group) in new_groups.iter_mut().enumerate().take(num_groups) {
            let policy = self.prefix_index.group_policies[group_id];
            let allocated = match policy {
                GroupPolicy::CircularBuffer => {
                    let table =
                        &mut self.requests.get_mut(request_id).expect("request exists").groups
                            [group_id]
                            .table;
                    if table.is_empty() {
                        let block_id = self.pool.allocate()?;
                        table.push(block_id);
                        Some(SparseBlockTable::from_tail(0, vec![block_id]))
                    } else {
                        None
                    }
                }
                GroupPolicy::Mamba {
                    enable_prefix_caching: true,
                    num_speculative_blocks,
                    ..
                } => self.allocate_mamba_cached_group(
                    request_id,
                    group_id,
                    num_tokens_main_model,
                    num_speculative_blocks,
                )?,
                _ => self.allocate_standard_group(
                    request_id,
                    group_id,
                    policy,
                    num_tokens,
                    num_tokens_main_model,
                    num_encoder_tokens,
                )?,
            };
            if let Some(tbl) = allocated {
                *new_group = tbl;
                allocated_any = true;
            }
        }
        Ok((new_groups, allocated_any))
    }

    fn has_uncached_full_blocks(&self, state: &RequestState, cacheable_tokens: usize) -> bool {
        if !self.prefix_index.enable_caching || cacheable_tokens == 0 {
            return false;
        }
        self.prefix_index.group_policies.iter().enumerate().any(|(gid, policy)| {
            policy.is_prefix_cacheable()
                && state.groups[gid].cached_blocks
                    < cacheable_tokens / self.prefix_index.group_block_sizes[gid]
        })
    }

    fn cache_full_attention_partial_tail(
        &mut self,
        ctx: &CacheContext<'_>,
        group_id: usize,
        hash_len: usize,
        num_cacheable_tokens: usize,
        num_prompt_tokens: usize,
    ) -> PyResult<()> {
        let block_size = self.prefix_index.group_block_sizes[group_id];
        let hash_bs = self.prefix_index.hash_block_size;
        let boundary_tokens =
            reusable_prefix_length(num_prompt_tokens, self.num_hash_lookahead_tokens, hash_bs)
                .min(hash_len * hash_bs);
        if boundary_tokens == 0
            || boundary_tokens > num_cacheable_tokens
            || boundary_tokens.is_multiple_of(block_size)
        {
            return Ok(());
        }
        let block_idx = boundary_tokens / block_size;
        let Some(block_id) = self.requests[ctx.request_id].groups[group_id]
            .table
            .get(block_idx)
            .filter(|&bid| bid != 0)
        else {
            return Ok(());
        };
        let hash_idx = self.prefix_index.token_hash_index(boundary_tokens);
        let block_hash = extract_hash_boxed(ctx.block_hashes, hash_idx)?;
        self.pool.cache_partial(
            block_id,
            CacheKey::new(group_id, block_hash),
            boundary_tokens,
        )
    }

    fn cache_request_blocks(&mut self, ctx: &CacheContext<'_>) -> PyResult<()> {
        if !self.prefix_index.enable_caching || ctx.num_tokens == 0 {
            return Ok(());
        }
        let num_cacheable_tokens = self.get_num_cacheable_tokens(ctx.num_tokens);
        let hash_len = ctx.block_hashes.len()?;
        let hash_bs = self.prefix_index.hash_block_size;
        let effective_tokens = num_cacheable_tokens.min(hash_len * hash_bs);
        let (boundaries_buf, boundaries_len) = if self.prefix_index.retention_interval.is_some() {
            self.compute_reachable_boundaries(ctx.num_prompt_tokens, ctx.shared_prefix_boundary)
        } else {
            ([0; 3], 0)
        };
        let reachable_boundaries = &boundaries_buf[..boundaries_len];

        for group_id in 0..self.num_groups() {
            let policy = self.prefix_index.group_policies[group_id];
            if !policy.is_prefix_cacheable() {
                continue;
            }
            let block_size = self.prefix_index.group_block_sizes[group_id];
            let num_full_blocks = effective_tokens / block_size;

            let (num_cached_before, num_cached_after) = {
                let state = self.requests.get_mut(ctx.request_id).ok_or_else(|| {
                    PyKeyError::new_err(format!(
                        "request {:?} has no allocated blocks",
                        ctx.request_id
                    ))
                })?;
                let grp = &mut state.groups[group_id];
                if grp.table.total_len() < num_full_blocks {
                    return Err(PyAssertionError::new_err(format!(
                        "request {:?} group {group_id} does not have {num_full_blocks} cacheable blocks",
                        ctx.request_id
                    )));
                }
                let before = grp.cached_blocks;
                if before < num_full_blocks {
                    let range_start = before.max(grp.table.leading_nulls);
                    for index in range_start..num_full_blocks {
                        let block_id = grp.table.get(index).unwrap_or(0);
                        if block_id == 0
                            || !self.prefix_index.should_cache_block(
                                group_id,
                                index,
                                reachable_boundaries,
                            )
                        {
                            continue;
                        }
                        let hash_idx = self.prefix_index.group_hash_index(group_id, index);
                        let block_hash = extract_hash_boxed(ctx.block_hashes, hash_idx)?;
                        let parent_block_id = policy
                            .is_full_attention_family()
                            .then(|| index.checked_sub(1))
                            .flatten()
                            .and_then(|parent_idx| grp.table.get(parent_idx))
                            .filter(|&pid| pid != 0 && self.pool.cache_key(pid).is_some());
                        self.pool.cache(
                            block_id,
                            CacheKey::new(group_id, block_hash),
                            (index + 1) * block_size,
                            parent_block_id,
                        )?;
                    }
                    grp.cached_blocks = num_full_blocks;
                    grp.has_cached_entry = true;
                }
                (before, grp.cached_blocks)
            };

            if policy.is_full_attention_family()
                && block_size != hash_bs
                && let Some(prompt_tokens) = ctx.num_prompt_tokens
            {
                self.cache_full_attention_partial_tail(
                    ctx,
                    group_id,
                    hash_len,
                    num_cacheable_tokens,
                    prompt_tokens,
                )?;
            }

            if let GroupPolicy::Mamba {
                enable_prefix_caching: true,
                shared_prefix_checkpoint,
                ..
            } = policy
            {
                if let Some(prompt_tokens) = ctx.num_prompt_tokens {
                    self.cache_mamba_partial_tail(
                        ctx,
                        group_id,
                        hash_len,
                        num_cacheable_tokens,
                        prompt_tokens,
                        shared_prefix_checkpoint,
                    )?;
                }
                for idx in num_cached_before..num_cached_after {
                    let bid =
                        self.requests[ctx.request_id].groups[group_id].table.get(idx).unwrap_or(0);
                    if bid != 0
                        && let Some(cache_key) = self.pool.cache_key(bid).cloned()
                    {
                        let hash_tokens = self.pool.hash_num_tokens(bid);
                        self.record_mamba_cached_boundary(
                            ctx.request_id,
                            group_id,
                            bid,
                            hash_tokens,
                            cache_key,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    fn pop_request_state_for_free(
        &mut self,
        ctx: &FreeContext<'_>,
    ) -> PyResult<Option<RequestState>> {
        self.run_cache_blocks_on_free(ctx)?;
        let state = self.requests.remove(ctx.request_id);
        if self.has_mamba_prefix_cached {
            if !self.pending_boundary_state_offloads.is_empty() {
                self.pending_boundary_state_offloads.retain(|entry| entry.0 != ctx.request_id);
            }
            for ckpts in &mut self.pending_prefill_checkpoints {
                if let Some((_, ckpt_bid)) = ckpts.remove(ctx.request_id) {
                    self.pool.maybe_evict_cached_block(ckpt_bid);
                    self.pool.release_one(ckpt_bid)?;
                }
            }
        }
        Ok(state)
    }
}

#[pymethods]
impl KVCacheEngine {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_blocks: usize,
        max_model_len: usize,
        scheduler_block_size: usize,
        hash_block_size: usize,
        num_hash_lookahead_tokens: usize,
        enable_caching: bool,
        enable_partial_hash_hits: bool,
        needs_kv_cache_zeroing: bool,
        track_metrics: bool,
        retention_interval: Option<usize>,
        group_configs: Vec<GroupConfig>,
    ) -> PyResult<Self> {
        if scheduler_block_size == 0
            || hash_block_size == 0
            || !scheduler_block_size.is_multiple_of(hash_block_size)
        {
            return Err(PyValueError::new_err(
                "scheduler and hash block sizes must be positive with hash dividing scheduler",
            ));
        }

        let group_count = group_configs.len();
        let mut group_policies = Vec::with_capacity(group_count);
        let mut group_block_sizes = Vec::with_capacity(group_count);
        let mut max_admission_blocks = Vec::with_capacity(group_count);

        for (group_id, cfg) in group_configs.into_iter().enumerate() {
            let (policy, block_size, admission_cap) = GroupPolicy::from_config(group_id, cfg)?;
            if enable_caching
                && policy.is_prefix_cacheable()
                && !block_size.is_multiple_of(hash_block_size)
            {
                return Err(PyValueError::new_err(format!(
                    "cacheable group {group_id} block size {block_size} must be divisible by hash block size {hash_block_size}"
                )));
            }
            group_policies.push(policy);
            group_block_sizes.push(block_size);
            max_admission_blocks.push(admission_cap);
        }

        let has_remove_skipped = group_policies.iter().any(|p| p.needs_remove_skipped());
        let has_rswa = group_policies.iter().any(|p| p.is_rswa());
        let has_mamba_prefix_cached = group_policies.iter().any(|p| p.is_mamba_prefix_cached());
        let has_mamba_prefill_checkpoints = group_policies.iter().any(|p| {
            matches!(
                p,
                GroupPolicy::Mamba {
                    enable_prefix_caching: true,
                    num_prefill_checkpoint_blocks,
                    ..
                } if *num_prefill_checkpoint_blocks > 0
            )
        });

        let pool = BlockPool::new(num_blocks, group_count, enable_caching, track_metrics)?;
        let prefix_index = PrefixIndex::new(
            scheduler_block_size,
            hash_block_size,
            enable_caching,
            enable_partial_hash_hits,
            retention_interval,
            group_policies,
            group_block_sizes,
        );
        let mamba_slots = if has_mamba_prefix_cached {
            group_count
        } else {
            0
        };
        Ok(Self {
            max_model_len,
            num_hash_lookahead_tokens,
            needs_kv_cache_zeroing,
            has_remove_skipped,
            has_rswa,
            has_mamba_prefix_cached,
            has_mamba_prefill_checkpoints,
            max_admission_blocks,
            pool,
            prefix_index,
            requests: FxHashMap::default(),
            new_attention_block_ids: Vec::new(),
            pending_cow_copies: Vec::new(),
            pending_prefill_checkpoints: (0..mamba_slots).map(|_| FxHashMap::default()).collect(),
            pending_boundary_state_offloads: Vec::new(),
            mamba_tips: (0..mamba_slots).map(|_| FxHashMap::default()).collect(),
        })
    }

    #[pyo3(signature = (block_hashes, max_cache_hit_length, num_request_tokens=None))]
    fn match_prefix(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> PyResult<(NativeBlockView, usize, usize)> {
        self.prefix_index.match_prefix(
            &self.pool,
            block_hashes,
            max_cache_hit_length,
            num_request_tokens,
        )
    }

    #[pyo3(signature = (block_hashes, max_cache_hit_length, num_request_tokens=None))]
    fn match_prefix_per_group(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> PyResult<(NativeBlockView, Vec<usize>)> {
        self.prefix_index.match_prefix_per_group(
            &self.pool,
            block_hashes,
            max_cache_hit_length,
            num_request_tokens,
        )
    }

    #[pyo3(signature = (block_hashes, max_cache_hit_length, num_request_tokens=None))]
    fn probe_prefix(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> PyResult<usize> {
        self.prefix_index.probe_prefix(
            &self.pool,
            block_hashes,
            max_cache_hit_length,
            num_request_tokens,
        )
    }

    fn probe_prefix_batch(
        &self,
        py: Python<'_>,
        requests: &Bound<'_, PyList>,
    ) -> PyResult<Vec<usize>> {
        let batch_len = requests.len();
        let mut hits = Vec::with_capacity(batch_len);
        if !self.prefix_index.enable_caching {
            hits.resize(batch_len, 0);
            return Ok(hits);
        }
        let attr_hit_limit = intern!(py, "prefix_cache_hit_limit");
        let attr_num_tokens = intern!(py, "num_tokens");
        let attr_block_hashes = intern!(py, "block_hashes");
        for i in 0..batch_len {
            let req = requests.get_item(i)?;
            let hit_limit: Option<usize> = req.getattr(attr_hit_limit)?.extract()?;
            if hit_limit == Some(0) {
                hits.push(0);
                continue;
            }
            let block_hashes = req.getattr(attr_block_hashes)?;
            let num_tokens: usize = req.getattr(attr_num_tokens)?.extract()?;
            let max_len = num_tokens.saturating_sub(1);
            if max_len == 0 || block_hashes.len()? == 0 {
                hits.push(0);
                continue;
            }
            hits.push(self.prefix_index.probe_prefix(&self.pool, &block_hashes, max_len, None)?);
        }
        Ok(hits)
    }

    fn extend_cached_prefix(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        num_tokens: usize,
        max_tokens: usize,
    ) -> PyResult<usize> {
        self.prefix_index
            .extend_cached_prefix(&self.pool, block_hashes, num_tokens, max_tokens)
    }

    fn truncate_view(
        &self,
        view: &NativeBlockView,
        num_computed_tokens: usize,
    ) -> PyResult<NativeBlockView> {
        self.prefix_index.truncate_view(view, num_computed_tokens)
    }

    #[pyo3(signature = (
        request_id,
        num_tokens,
        num_tokens_main_model,
        num_local_computed_tokens,
        computed_view=None,
        block_hashes=None,
        num_tokens_to_cache=0,
        processed_computed_tokens=0,
        options=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn allocate_slots(
        &mut self,
        py: Python<'_>,
        request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        num_local_computed_tokens: usize,
        computed_view: Option<&NativeBlockView>,
        block_hashes: Option<&Bound<'_, PyAny>>,
        num_tokens_to_cache: usize,
        processed_computed_tokens: usize,
        options: Option<&AllocOptions>,
    ) -> PyResult<Option<NativeBlockView>> {
        let num_external_computed_tokens = options.map_or(0, |o| o.num_external_computed_tokens);
        let num_encoder_tokens = options.map_or(0, |o| o.num_encoder_tokens);
        let opt_computed = options.and_then(|o| o.computed_groups.as_deref());
        let delay_cache_blocks = options.is_some_and(|o| o.delay_cache_blocks);
        let num_prompt_tokens = options.and_then(|o| o.num_prompt_tokens);
        let prefill_end = options.map_or(0, |o| o.prefill_end);
        let shared_prefix_boundary = options.map_or(0, |o| o.shared_prefix_boundary);
        let req_num_computed_tokens = options.map_or(0, |o| o.req_num_computed_tokens);
        let reserved_blocks = options.map_or(0, |o| o.reserved_blocks);
        let watermark_blocks = options.map_or(0, |o| o.watermark_blocks);
        let full_num_tokens = options.and_then(|o| o.full_num_tokens);
        let skip_zeroing_group_ids: &[usize] =
            options.map_or(&[], |o| o.skip_zeroing_group_ids.as_slice());
        let reclaim_callback = options.and_then(|o| o.reclaim_callback.as_ref());

        let has_explicit_computed = computed_view.is_some() || opt_computed.is_some();
        let resolved = self.resolve_computed_groups(computed_view, opt_computed, None);
        let computed_groups = resolved.as_slice();

        let unclamped_total = num_local_computed_tokens + num_external_computed_tokens;
        let clamped_total = unclamped_total.min(self.max_model_len);

        let mut full_shortfall: isize = 0;
        if let Some(full_num_tokens) = full_num_tokens {
            let full_required = self.blocks_to_allocate(&AllocCheckParams {
                request_id,
                num_tokens: full_num_tokens,
                num_tokens_main_model: full_num_tokens,
                num_encoder_tokens,
                total_computed_tokens: clamped_total,
                num_local_computed_tokens,
                computed_groups,
                prefill_end,
                num_prompt_tokens,
                apply_admission_cap: true,
            })?;
            full_shortfall =
                (full_required + watermark_blocks) as isize - self.pool.num_free_blocks() as isize;
            if full_shortfall > 0 && reclaim_callback.is_none() {
                return Ok(None);
            }
        }

        self.remove_skipped(request_id, processed_computed_tokens, num_prompt_tokens)?;

        let needed = self.blocks_to_allocate(&AllocCheckParams {
            request_id,
            num_tokens,
            num_tokens_main_model,
            num_encoder_tokens,
            total_computed_tokens: unclamped_total,
            num_local_computed_tokens,
            computed_groups,
            prefill_end,
            num_prompt_tokens,
            apply_admission_cap: false,
        })?;
        let available = self.pool.num_free_blocks() as isize - reserved_blocks as isize;
        let deficit = ((needed + watermark_blocks) as isize - available).max(full_shortfall);
        if deficit > 0 {
            let any_computed = computed_groups.iter().any(|g| !g.is_empty());
            let reclaimed = if !any_computed && let Some(cb) = reclaim_callback {
                cb.bind(py)
                    .call1((request_id, deficit, available - watermark_blocks as isize))?
                    .is_truthy()?
            } else {
                false
            };
            if !reclaimed {
                return Ok(None);
            }
        }

        if has_explicit_computed || num_external_computed_tokens > 0 {
            self.validate_group_count(computed_groups.len())?;
            self.allocate_new_computed_blocks(
                request_id,
                computed_groups,
                num_local_computed_tokens,
                num_external_computed_tokens,
                num_tokens_main_model,
                skip_zeroing_group_ids,
            )?;
        }

        let (new_groups, _) = self.allocate_request_blocks(
            request_id,
            num_tokens,
            num_tokens_main_model,
            num_encoder_tokens,
        )?;

        if delay_cache_blocks {
            return Ok(Some(NativeBlockView::new(new_groups)));
        }

        if self.has_mamba_prefix_cached {
            self.prepare_mamba_prefill_checkpoints(
                request_id,
                block_hashes,
                unclamped_total,
                num_tokens_main_model,
                prefill_end,
                num_prompt_tokens,
            )?;
        }

        if num_tokens_to_cache > 0
            && let Some(block_hashes) = block_hashes
        {
            self.cache_request_blocks(&CacheContext {
                request_id,
                block_hashes,
                num_tokens: num_tokens_to_cache,
                num_prompt_tokens,
                shared_prefix_boundary,
                req_num_computed_tokens,
            })?;
        }
        Ok(Some(NativeBlockView::new(new_groups)))
    }

    /// Speculative batched slot allocation for already-running requests in one
    /// FFI call. Stops before mutating the first request that cannot fit so the
    /// scheduler's existing preemption loop can resume at that exact index.
    fn allocate_running_batch<'py>(
        &mut self,
        py: Python<'py>,
        requests: &Bound<'py, PyList>,
        num_new_tokens_list: &Bound<'py, PyList>,
        num_lookahead_tokens: usize,
    ) -> PyResult<BatchAllocResult<'py>> {
        let batch_len = requests.len();
        if batch_len != num_new_tokens_list.len() {
            return Err(PyValueError::new_err(
                "requests and num_new_tokens_list must have equal length",
            ));
        }

        let attr_request_id = intern!(py, "request_id");
        let attr_num_computed_tokens = intern!(py, "num_computed_tokens");
        let attr_num_in_flight_tokens = intern!(py, "num_in_flight_tokens");
        let attr_num_tokens = intern!(py, "num_tokens");
        let attr_block_hashes = intern!(py, "block_hashes");
        let attr_num_prompt_tokens = intern!(py, "num_prompt_tokens");
        let attr_shared_prefix_boundary = intern!(py, "shared_prefix_boundary");

        let mut allocated_count = 0usize;
        let mut non_empty_indices: Vec<usize> = Vec::new();
        let mut non_empty_groups: Vec<SparseBlockTable> = Vec::new();

        for i in 0..batch_len {
            let req = requests.get_item(i)?;
            let num_new_tokens: usize = num_new_tokens_list.get_item(i)?.extract()?;
            let req_id_obj = req.getattr(attr_request_id)?;
            let req_id = req_id_obj.cast::<PyString>()?.to_str()?;
            let num_computed_tokens: usize = req.getattr(attr_num_computed_tokens)?.extract()?;

            let total_computed_tokens = num_computed_tokens.min(self.max_model_len);
            let num_tokens_main_model = total_computed_tokens + num_new_tokens;
            let num_tokens_need_slot =
                (num_tokens_main_model + num_lookahead_tokens).min(self.max_model_len);

            let mut prompt_tokens_opt: Option<usize> = None;
            if self.has_remove_skipped {
                let in_flight: usize = req.getattr(attr_num_in_flight_tokens)?.extract()?;
                let processed = total_computed_tokens.saturating_sub(in_flight);
                if self.has_rswa || self.has_mamba_prefix_cached {
                    prompt_tokens_opt = Some(req.getattr(attr_num_prompt_tokens)?.extract()?);
                }
                self.remove_skipped(req_id, processed, prompt_tokens_opt)?;
            }

            let Some(state) = self.requests.get(req_id) else {
                return Err(PyKeyError::new_err(format!(
                    "running request {req_id:?} has no allocated blocks"
                )));
            };
            let needed =
                self.running_blocks_to_allocate(state, num_tokens_need_slot, num_tokens_main_model);
            if needed > self.pool.num_free_blocks() {
                break;
            }

            if needed > 0 {
                let (new_groups, allocated_any) = self.allocate_request_blocks(
                    req_id,
                    num_tokens_need_slot,
                    num_tokens_main_model,
                    0,
                )?;
                if allocated_any {
                    non_empty_indices.push(i);
                    non_empty_groups.extend(new_groups);
                }
            }

            let cacheable_main = self.get_num_cacheable_tokens(num_tokens_main_model);
            let state = &self.requests[req_id];
            if self.has_uncached_full_blocks(state, cacheable_main) {
                let req_num_tokens: usize = req.getattr(attr_num_tokens)?.extract()?;
                let num_tokens_to_cache = num_tokens_main_model.min(req_num_tokens);
                if self.has_uncached_full_blocks(
                    state,
                    self.get_num_cacheable_tokens(num_tokens_to_cache),
                ) {
                    let block_hashes = req.getattr(attr_block_hashes)?;
                    let shared_prefix_boundary = if self.prefix_index.retention_interval.is_some() {
                        if prompt_tokens_opt.is_none() {
                            prompt_tokens_opt =
                                Some(req.getattr(attr_num_prompt_tokens)?.extract()?);
                        }
                        req.getattr(attr_shared_prefix_boundary)?.extract()?
                    } else {
                        0
                    };
                    if self.has_mamba_prefix_cached && prompt_tokens_opt.is_none() {
                        prompt_tokens_opt = Some(req.getattr(attr_num_prompt_tokens)?.extract()?);
                    }
                    self.cache_request_blocks(&CacheContext {
                        request_id: req_id,
                        block_hashes: &block_hashes,
                        num_tokens: num_tokens_to_cache,
                        num_prompt_tokens: prompt_tokens_opt,
                        shared_prefix_boundary,
                        req_num_computed_tokens: num_computed_tokens,
                    })?;
                }
            }

            allocated_count += 1;
        }

        let (raw, flat_lens) = if non_empty_groups.is_empty() {
            (PyBytes::new(py, &[]), Vec::new())
        } else {
            pack_sparse_groups_to_pybytes(py, &non_empty_groups)?
        };
        Ok((allocated_count, non_empty_indices, raw, flat_lens))
    }

    #[pyo3(signature = (
        request_id,
        block_hashes,
        num_tokens,
        num_prompt_tokens=None,
        shared_prefix_boundary=0,
        req_num_computed_tokens=0,
    ))]
    fn cache_blocks(
        &mut self,
        request_id: &str,
        block_hashes: &Bound<'_, PyAny>,
        num_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        req_num_computed_tokens: usize,
    ) -> PyResult<()> {
        self.cache_request_blocks(&CacheContext {
            request_id,
            block_hashes,
            num_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            req_num_computed_tokens,
        })
    }

    #[pyo3(signature = (request_id, processed_computed_tokens, num_prompt_tokens=None))]
    fn remove_skipped_blocks(
        &mut self,
        request_id: &str,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> PyResult<()> {
        self.remove_skipped(request_id, processed_computed_tokens, num_prompt_tokens)
    }

    #[pyo3(signature = (
        request_id,
        block_hashes=None,
        processed_computed_tokens=0,
        num_prompt_tokens=None,
        shared_prefix_boundary=0,
        is_finished_normally=false,
    ))]
    fn free(
        &mut self,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> PyResult<()> {
        let Some(state) = self.pop_request_state_for_free(&FreeContext {
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        })?
        else {
            return Ok(());
        };
        for grp in state.groups {
            self.pool.release(grp.table.blocks.into_iter().rev())?;
        }
        Ok(())
    }

    #[pyo3(signature = (
        request_id,
        block_hashes=None,
        processed_computed_tokens=0,
        num_prompt_tokens=None,
        shared_prefix_boundary=0,
        is_finished_normally=false,
    ))]
    fn pop_blocks_for_free(
        &mut self,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> PyResult<Vec<u32>> {
        let Some(state) = self.pop_request_state_for_free(&FreeContext {
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        })?
        else {
            return Ok(Vec::new());
        };
        let total: usize = state.groups.iter().map(|g| g.table.blocks.len()).sum();
        let mut popped = Vec::with_capacity(total);
        for grp in state.groups {
            popped.extend_from_slice(&grp.table.blocks);
        }
        Ok(popped)
    }

    #[pyo3(signature = (block_ids, evict_first=false))]
    fn free_block_ids(&mut self, block_ids: Vec<u32>, evict_first: bool) -> PyResult<()> {
        self.pool.release_with_policy(block_ids.into_iter(), evict_first)
    }

    fn touch_block_ids(&mut self, block_ids: Vec<u32>) -> PyResult<()> {
        self.pool.touch(&block_ids)
    }

    fn unpin_block_ids(&mut self, block_ids: Vec<u32>) -> PyResult<()> {
        self.pool.unpin(&block_ids)
    }

    fn deprioritize_block_ids(&mut self, block_ids: Vec<u32>) -> PyResult<()> {
        self.pool.deprioritize(&block_ids)
    }

    fn get_cached_block(&self, block_hash: &[u8], group_ids: Vec<usize>) -> Option<Vec<u32>> {
        group_ids
            .into_iter()
            .map(|gid| self.pool.find_cached(block_hash, gid))
            .collect()
    }

    fn num_uncached_free_blocks(&self, limit: usize) -> usize {
        self.pool.num_uncached_free_blocks(limit)
    }

    fn export_request_blocks<'py>(
        &self,
        py: Python<'py>,
        request_id: &str,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>)> {
        let Some(state) = self.requests.get(request_id) else {
            return Ok((PyBytes::new(py, &[]), vec![0; self.num_groups()]));
        };
        pack_sparse_groups_to_pybytes(py, &state.groups)
    }

    fn get_block_ids(&self, request_id: &str) -> Vec<Vec<u32>> {
        let Some(state) = self.requests.get(request_id) else {
            return (0..self.num_groups()).map(|_| Vec::new()).collect();
        };
        state.groups.iter().map(|g| g.table.to_dense_vec()).collect()
    }

    fn get_group_block_ids(&self, request_id: &str, group_id: usize) -> Option<Vec<u32>> {
        self.requests
            .get(request_id)
            .and_then(|s| s.groups.get(group_id))
            .map(|g| g.table.to_dense_vec())
    }

    fn has_request(&self, request_id: &str) -> bool {
        self.requests.contains_key(request_id)
    }

    fn num_requests(&self) -> usize {
        self.requests.len()
    }

    fn get_num_cached_blocks(&self, request_id: &str, group_id: usize) -> Option<usize> {
        self.requests
            .get(request_id)
            .and_then(|s| s.groups.get(group_id))
            .filter(|g| g.has_cached_entry)
            .map(|g| g.cached_blocks)
    }

    fn num_cached_entries(&self, group_id: usize) -> usize {
        self.requests
            .values()
            .filter(|s| s.groups.get(group_id).is_some_and(|g| g.has_cached_entry))
            .count()
    }

    fn allocate_raw_blocks(&mut self, count: usize) -> PyResult<Vec<u32>> {
        if count > self.pool.num_free_blocks() {
            return Err(PyValueError::new_err(format!(
                "Cannot get {count} free blocks from the pool"
            )));
        }
        self.pool.allocate_n(count)
    }

    fn add_pending_cow_copy(&mut self, src_block_id: u32, dst_block_id: u32) {
        self.pending_cow_copies.push((src_block_id, dst_block_id));
    }

    fn get_block_metadata(&self, py: Python<'_>, block_id: u32) -> BlockMetadata {
        let ref_cnt = self.pool.ref_count(block_id);
        let cache_key = self
            .pool
            .cache_key(block_id)
            .map(|k| (k.group_id, PyBytes::new(py, &k.block_hash).unbind()));
        let num_tokens = self.pool.hash_num_tokens(block_id);
        (ref_cnt, cache_key, num_tokens)
    }

    #[pyo3(signature = (
        request_id,
        num_tokens,
        num_tokens_main_model,
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_local_computed_tokens=0,
        computed_view=None,
        computed_lists=None,
        prefill_end=0,
        num_prompt_tokens=None,
        apply_admission_cap=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn get_num_blocks_to_allocate(
        &self,
        request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        num_encoder_tokens: usize,
        total_computed_tokens: usize,
        num_local_computed_tokens: usize,
        computed_view: Option<&NativeBlockView>,
        computed_lists: Option<Vec<Vec<u32>>>,
        prefill_end: usize,
        num_prompt_tokens: Option<usize>,
        apply_admission_cap: bool,
    ) -> PyResult<usize> {
        let resolved = self.resolve_computed_groups(computed_view, None, computed_lists);
        self.blocks_to_allocate(&AllocCheckParams {
            request_id,
            num_tokens,
            num_tokens_main_model,
            num_encoder_tokens,
            total_computed_tokens,
            num_local_computed_tokens,
            computed_groups: resolved.as_slice(),
            prefill_end,
            num_prompt_tokens,
            apply_admission_cap,
        })
    }

    fn estimate_cached_tokens(&self, request_id: &str) -> usize {
        let Some(state) = self.requests.get(request_id) else {
            return 0;
        };
        let mut result: Option<usize> = None;
        for (group_id, policy) in self.prefix_index.group_policies.iter().enumerate() {
            if !policy.is_prefix_cacheable() || policy.is_cross_attention() {
                continue;
            }
            let mut group_cached = state.groups[group_id]
                .table
                .blocks
                .iter()
                .rev()
                .filter(|&&block_id| block_id != 0)
                .find_map(|&block_id| {
                    let tokens = self.pool.hash_num_tokens(block_id);
                    (tokens > 0).then_some(tokens)
                })
                .unwrap_or(0);
            if policy.is_mamba_prefix_cached()
                && let Some((tip_tokens, tip_hash)) = &state.mamba(group_id).req_tip
                && self.pool.find_cached(tip_hash, group_id).is_some()
            {
                group_cached = group_cached.max(*tip_tokens);
            }
            result = Some(match result {
                None => group_cached,
                Some(current) => current.min(group_cached),
            });
        }
        result.unwrap_or(0)
    }

    fn evict_blocks(&mut self, block_ids: Vec<u32>) -> PyResult<()> {
        self.pool.evict(block_ids)
    }

    fn reset_prefix_cache(&mut self) -> bool {
        let reset = self.pool.reset_prefix_cache();
        if reset {
            self.prefix_index.clear_step_state();
            for tips in &mut self.mamba_tips {
                tips.clear();
            }
            for state in self.requests.values_mut() {
                if let Some(mambas) = &mut state.mamba {
                    for m in mambas {
                        m.req_hit = None;
                        m.req_tip = None;
                    }
                }
            }
        }
        reset
    }

    fn new_step_starts(&mut self) -> PyResult<()> {
        self.prefix_index.clear_step_state();
        if self.has_mamba_prefill_checkpoints {
            let mut to_free = Vec::new();
            for ckpts in &mut self.pending_prefill_checkpoints {
                to_free.extend(ckpts.drain().map(|(_, (_, bid))| bid));
            }
            if !to_free.is_empty() {
                self.pool.release(to_free.into_iter())?;
            }
        }
        Ok(())
    }

    fn take_new_block_ids(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.new_attention_block_ids)
    }

    fn take_pending_cow_copies(&mut self) -> Vec<(u32, u32)> {
        std::mem::take(&mut self.pending_cow_copies)
    }

    fn take_pending_prefill_checkpoints(&mut self) -> PendingCheckpoints {
        self.pending_prefill_checkpoints
            .iter_mut()
            .enumerate()
            .filter(|(_, ckpts)| !ckpts.is_empty())
            .map(|(gid, ckpts)| {
                let entries =
                    ckpts.drain().map(|(req_id, (offset, bid))| (req_id, offset, bid)).collect();
                (gid, entries)
            })
            .collect()
    }

    fn take_pending_boundary_state_offloads(&mut self) -> Vec<(String, usize, u32, usize)> {
        std::mem::take(&mut self.pending_boundary_state_offloads)
    }

    fn finalize_partial_tail_offloads(
        &mut self,
        request_id: &str,
        num_computed_tokens: usize,
        num_in_flight_tokens: usize,
    ) -> Vec<(usize, u32, usize)> {
        if !self.has_mamba_prefix_cached {
            return Vec::new();
        }
        let Some(state) = self.requests.get_mut(request_id) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (group_id, policy) in self.prefix_index.group_policies.iter().enumerate() {
            if policy.is_mamba_prefix_cached()
                && let Some((source_bid, boundary_tokens)) =
                    state.mamba_mut(group_id).producer_partial_tail.take()
                && num_in_flight_tokens == 0
                && num_computed_tokens == boundary_tokens
            {
                out.push((group_id, source_bid, boundary_tokens));
            }
        }
        out
    }

    fn take_metrics_ops(&mut self) -> Vec<(u8, u32)> {
        self.pool.take_metrics_ops()
    }

    fn take_triggered_reuse_ids(&mut self) -> Vec<u32> {
        self.pool.take_triggered_reuse_ids()
    }

    fn record_blocks_for_zeroing(&mut self, request_id: &str, start_token: usize) -> PyResult<()> {
        if !self.needs_kv_cache_zeroing {
            return Ok(());
        }
        let state = self
            .requests
            .get(request_id)
            .ok_or_else(|| PyKeyError::new_err(format!("request {request_id:?} has no blocks")))?;
        for (group_id, grp) in state.groups.iter().enumerate() {
            let policy = self.prefix_index.group_policies[group_id];
            if !policy.zeroes_new_blocks() {
                continue;
            }
            let block_size = self.prefix_index.group_block_sizes[group_id];
            if !start_token.is_multiple_of(block_size) {
                return Err(PyValueError::new_err(format!(
                    "start_token {start_token} must be aligned to group {group_id} block size {block_size}"
                )));
            }
            let start_idx = start_token / block_size;
            self.new_attention_block_ids.extend(
                grp.table.live_from(start_idx).iter().copied().filter(|&block_id| block_id != 0),
            );
        }
        Ok(())
    }

    #[getter]
    fn full_attention_group_id(&self) -> Option<usize> {
        self.prefix_index.full_attention_group_id
    }

    #[getter]
    fn num_free_blocks(&self) -> usize {
        self.pool.num_free_blocks()
    }

    #[getter]
    fn usage(&self) -> f64 {
        self.pool.usage()
    }
}
