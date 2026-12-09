// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prefix-cache lookup index, unified per-group caching policy covering all
//! standard vLLM attention/state managers, and compact sparse block tables.

use pyo3::exceptions::{PyAssertionError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyList};
use rustc_hash::FxHashSet;

use crate::block_pool::{BlockPool, CacheKey};

pub(crate) const FULL_ATTENTION: u8 = 0;
pub(crate) const MAMBA: u8 = 1;
pub(crate) const SLIDING_WINDOW: u8 = 2;
pub(crate) const CIRCULAR_BUFFER: u8 = 3;
pub(crate) const RSWA: u8 = 4;
pub(crate) const DFLASH_SLIDING_WINDOW: u8 = 5;
pub(crate) const CHUNKED_LOCAL: u8 = 6;
pub(crate) const CROSS_ATTENTION: u8 = 7;

/// Per-group policy and sizing parameters passed once at engine construction.
#[pyclass(from_py_object)]
#[derive(Clone, Debug)]
pub(crate) struct GroupConfig {
    pub(crate) kind: u8,
    pub(crate) block_size: usize,
    pub(crate) cacheable: bool,
    pub(crate) window_size: usize,
    pub(crate) extra_retained_tokens: usize,
    pub(crate) tail_tokens: usize,
    pub(crate) max_admission_blocks: usize,
    pub(crate) num_speculative_blocks: usize,
    pub(crate) num_prefill_checkpoint_blocks: usize,
    pub(crate) prefill_checkpoint_alignment: Option<usize>,
    pub(crate) shared_prefix_checkpoint: bool,
}

#[pymethods]
impl GroupConfig {
    #[new]
    #[pyo3(signature = (
        kind,
        block_size,
        *,
        cacheable=true,
        window_size=0,
        extra_retained_tokens=0,
        tail_tokens=0,
        max_admission_blocks=0,
        num_speculative_blocks=0,
        num_prefill_checkpoint_blocks=0,
        prefill_checkpoint_alignment=None,
        shared_prefix_checkpoint=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        kind: u8,
        block_size: usize,
        cacheable: bool,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        max_admission_blocks: usize,
        num_speculative_blocks: usize,
        num_prefill_checkpoint_blocks: usize,
        prefill_checkpoint_alignment: Option<usize>,
        shared_prefix_checkpoint: bool,
    ) -> Self {
        Self {
            kind,
            block_size,
            cacheable,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            max_admission_blocks,
            num_speculative_blocks,
            num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment,
            shared_prefix_checkpoint,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GroupPolicy {
    FullAttention,
    Rswa {
        rswa_window: usize,
    },
    SlidingWindow {
        window_size: usize,
        extra_retained_tokens: usize,
        prefix_cacheable: bool,
    },
    DFlashSlidingWindow {
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
    },
    ChunkedLocal {
        chunk_size: usize,
    },
    CircularBuffer,
    CrossAttention,
    Mamba {
        enable_prefix_caching: bool,
        num_speculative_blocks: usize,
        num_prefill_checkpoint_blocks: usize,
        prefill_checkpoint_alignment: Option<usize>,
        shared_prefix_checkpoint: bool,
    },
}

impl GroupPolicy {
    pub(crate) fn from_config(
        group_id: usize,
        config: GroupConfig,
    ) -> PyResult<(Self, usize, usize)> {
        let GroupConfig {
            kind,
            block_size,
            cacheable: prefix_cacheable,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            max_admission_blocks: admission_cap,
            num_speculative_blocks,
            num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment,
            shared_prefix_checkpoint,
        } = config;
        if block_size == 0 {
            return Err(PyValueError::new_err(format!(
                "group {group_id} block size must be positive"
            )));
        }
        let policy = match kind {
            FULL_ATTENTION => Self::FullAttention,
            RSWA if window_size > 0 => Self::Rswa {
                rswa_window: window_size,
            },
            RSWA => {
                return Err(PyValueError::new_err(
                    "R-SWA groups require a positive rswa_window",
                ));
            }
            MAMBA => Self::Mamba {
                enable_prefix_caching: prefix_cacheable,
                num_speculative_blocks,
                num_prefill_checkpoint_blocks,
                prefill_checkpoint_alignment,
                shared_prefix_checkpoint,
            },
            SLIDING_WINDOW if window_size > 0 => Self::SlidingWindow {
                window_size,
                extra_retained_tokens,
                prefix_cacheable,
            },
            SLIDING_WINDOW => {
                return Err(PyValueError::new_err(
                    "sliding-window groups require a positive window size",
                ));
            }
            DFLASH_SLIDING_WINDOW if window_size > 0 => Self::DFlashSlidingWindow {
                window_size,
                extra_retained_tokens,
                tail_tokens,
                prefix_cacheable,
            },
            DFLASH_SLIDING_WINDOW => {
                return Err(PyValueError::new_err(
                    "DFlash sliding-window groups require a positive window size",
                ));
            }
            CHUNKED_LOCAL if window_size > 0 => Self::ChunkedLocal {
                chunk_size: window_size,
            },
            CHUNKED_LOCAL => {
                return Err(PyValueError::new_err(
                    "chunked-local attention groups require a positive attention_chunk_size",
                ));
            }
            CIRCULAR_BUFFER => Self::CircularBuffer,
            CROSS_ATTENTION => Self::CrossAttention,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown KV cache group policy {kind}"
                )));
            }
        };
        Ok((policy, block_size, admission_cap))
    }

    /// True for `FullAttentionManager` and its downward-closed subclasses
    /// (`SinkFullAttentionManager`, `RSWAManager`).
    pub(crate) fn is_full_attention_family(self) -> bool {
        matches!(self, Self::FullAttention | Self::Rswa { .. })
    }

    pub(crate) fn is_rswa(self) -> bool {
        matches!(self, Self::Rswa { .. })
    }

    pub(crate) fn is_mamba(self) -> bool {
        matches!(self, Self::Mamba { .. })
    }

    pub(crate) fn is_mamba_prefix_cached(self) -> bool {
        matches!(
            self,
            Self::Mamba {
                enable_prefix_caching: true,
                ..
            }
        )
    }

    pub(crate) fn is_circular_buffer(self) -> bool {
        matches!(self, Self::CircularBuffer)
    }

    pub(crate) fn is_cross_attention(self) -> bool {
        matches!(self, Self::CrossAttention)
    }

    pub(crate) fn is_prefix_cacheable(self) -> bool {
        match self {
            Self::FullAttention | Self::Rswa { .. } | Self::ChunkedLocal { .. } => true,
            Self::SlidingWindow {
                prefix_cacheable, ..
            }
            | Self::DFlashSlidingWindow {
                prefix_cacheable, ..
            } => prefix_cacheable,
            Self::Mamba {
                enable_prefix_caching,
                ..
            } => enable_prefix_caching,
            Self::CircularBuffer | Self::CrossAttention => false,
        }
    }

    pub(crate) fn zeroes_new_blocks(self) -> bool {
        !matches!(self, Self::CircularBuffer | Self::Mamba { .. })
    }

    pub(crate) fn skipped_tokens(self, processed_tokens: usize) -> usize {
        match self {
            Self::SlidingWindow {
                window_size,
                extra_retained_tokens,
                ..
            }
            | Self::DFlashSlidingWindow {
                window_size,
                extra_retained_tokens,
                ..
            } => processed_tokens
                .saturating_sub(window_size.saturating_sub(1))
                .saturating_sub(extra_retained_tokens),
            Self::ChunkedLocal { chunk_size } => processed_tokens / chunk_size * chunk_size,
            Self::Mamba { .. } => processed_tokens.saturating_sub(1),
            _ => 0,
        }
    }

    pub(crate) fn unbacked_leading_blocks(
        self,
        num_tokens_main_model: usize,
        block_size: usize,
    ) -> usize {
        match self {
            Self::DFlashSlidingWindow { tail_tokens, .. } => {
                num_tokens_main_model.saturating_sub(tail_tokens) / block_size
            }
            _ => 0,
        }
    }

    pub(crate) fn needs_remove_skipped(self) -> bool {
        matches!(
            self,
            Self::Rswa { .. }
                | Self::SlidingWindow { .. }
                | Self::DFlashSlidingWindow { .. }
                | Self::ChunkedLocal { .. }
                | Self::Mamba { .. }
        )
    }
}

/// Flat per-group block table with a `first_live` cursor tracking the prefix
/// of skipped null blocks (`blocks[..first_live]` are all 0).
#[derive(Clone, Debug, Default)]
pub(crate) struct BlockTable {
    pub(crate) blocks: Vec<u32>,
    pub(crate) first_live: usize,
}

impl BlockTable {
    pub(crate) fn from_dense(blocks: Vec<u32>) -> Self {
        let first_live = blocks.iter().take_while(|&&id| id == 0).count();
        Self { blocks, first_live }
    }

    pub(crate) fn from_tail(leading_nulls: usize, tail: Vec<u32>) -> Self {
        if leading_nulls == 0 {
            return Self::from_dense(tail);
        }
        let mut blocks = Vec::with_capacity(leading_nulls + tail.len());
        blocks.resize(leading_nulls, 0);
        blocks.extend_from_slice(&tail);
        let first_live = leading_nulls + tail.iter().take_while(|&&id| id == 0).count();
        Self { blocks, first_live }
    }

    pub(crate) fn total_len(&self) -> usize {
        self.blocks.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub(crate) fn get(&self, idx: usize) -> Option<u32> {
        self.blocks.get(idx).copied()
    }

    pub(crate) fn advance_first_live(&mut self) {
        while self.first_live < self.blocks.len() && self.blocks[self.first_live] == 0 {
            self.first_live += 1;
        }
    }

    pub(crate) fn set(&mut self, idx: usize, block_id: u32) -> PyResult<u32> {
        let total = self.blocks.len();
        let Some(slot) = self.blocks.get_mut(idx) else {
            return Err(PyAssertionError::new_err(format!(
                "block index {idx} out of bounds for table length {total}"
            )));
        };
        let prev = std::mem::replace(slot, block_id);
        if block_id != 0 && idx < self.first_live {
            self.first_live = idx;
        } else if block_id == 0 && idx == self.first_live {
            self.advance_first_live();
        }
        Ok(prev)
    }

    pub(crate) fn set_zero(&mut self, idx: usize) -> u32 {
        if idx < self.first_live {
            return 0;
        }
        let prev = self.blocks.get_mut(idx).map_or(0, |slot| std::mem::replace(slot, 0));
        if prev != 0 && idx == self.first_live {
            self.advance_first_live();
        }
        prev
    }

    /// Zero non-null slots in `[start..end)` in reverse order, appending freed
    /// block IDs to `released`. When `stop_on_null` is set, stops at the first
    /// null slot (matching `SingleTypeKVCacheManager._remove_blocks_in_range`).
    pub(crate) fn clear_range_rev(
        &mut self,
        start: usize,
        end: usize,
        stop_on_null: bool,
        skip_idx: Option<usize>,
        released: &mut Vec<u32>,
    ) {
        let end = end.min(self.blocks.len());
        let live_start = start.max(self.first_live);
        if live_start >= end {
            return;
        }
        for idx in (live_start..end).rev() {
            if skip_idx == Some(idx) {
                continue;
            }
            let bid = std::mem::replace(&mut self.blocks[idx], 0);
            if bid == 0 {
                if stop_on_null {
                    break;
                }
                continue;
            }
            released.push(bid);
        }
        self.advance_first_live();
    }

    pub(crate) fn extend_from_slice(&mut self, slice: &[u32]) {
        if self.first_live == self.blocks.len() {
            self.first_live += slice.iter().take_while(|&&id| id == 0).count();
        }
        self.blocks.extend_from_slice(slice);
    }

    pub(crate) fn push(&mut self, block_id: u32) {
        if block_id == 0 && self.first_live == self.blocks.len() {
            self.first_live += 1;
        }
        self.blocks.push(block_id);
    }

    pub(crate) fn prepend(&mut self, block_id: u32) {
        self.blocks.insert(0, block_id);
        if block_id == 0 {
            self.first_live += 1;
        } else {
            self.first_live = 0;
        }
    }

    pub(crate) fn slice_from(&self, start: usize) -> Self {
        Self::from_dense(self.blocks[start.min(self.blocks.len())..].to_vec())
    }

    pub(crate) fn push_nulls(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        if self.first_live == self.blocks.len() {
            self.first_live += count;
        }
        self.blocks.resize(self.blocks.len() + count, 0);
    }

    pub(crate) fn truncate(&mut self, new_len: usize) {
        self.blocks.truncate(new_len);
        self.first_live = self.first_live.min(new_len);
    }

    /// Replace `[0..skip)` with null blocks (padding if `skip > len`).
    pub(crate) fn skip_prefix(&mut self, skip: usize) {
        if skip <= self.first_live {
            return;
        }
        let end = skip.min(self.blocks.len());
        self.blocks[self.first_live..end].fill(0);
        if skip > self.blocks.len() {
            self.blocks.resize(skip, 0);
        }
        self.first_live = skip;
        self.advance_first_live();
    }

    pub(crate) fn live_slice(&self) -> &[u32] {
        &self.blocks[self.first_live..]
    }

    /// Live slice covering indices `>= start`.
    pub(crate) fn live_from(&self, start: usize) -> &[u32] {
        let idx = start.max(self.first_live).min(self.blocks.len());
        &self.blocks[idx..]
    }

    pub(crate) fn count_nonzero_from(&self, start: usize) -> usize {
        self.live_from(start).iter().filter(|&&id| id != 0).count()
    }

    pub(crate) fn write_i32_bytes(&self, out: &mut [u8]) {
        for (dst, &block_id) in out.chunks_exact_mut(4).zip(&self.blocks) {
            dst.copy_from_slice(&block_id.to_ne_bytes());
        }
    }
}

impl AsRef<BlockTable> for BlockTable {
    fn as_ref(&self) -> &BlockTable {
        self
    }
}

pub(crate) fn pack_block_tables_to_pybytes<'py, T: AsRef<BlockTable>>(
    py: Python<'py>,
    groups: &[T],
) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>)> {
    let lens: Vec<usize> = groups.iter().map(|g| g.as_ref().total_len()).collect();
    let total_elems: usize = lens.iter().sum();
    let total_bytes = total_elems * std::mem::size_of::<u32>();
    let raw = PyBytes::new_with(py, total_bytes, |buf| {
        let mut byte_offset = 0;
        for group in groups {
            let tbl = group.as_ref();
            let group_bytes = tbl.total_len() * std::mem::size_of::<u32>();
            tbl.write_i32_bytes(&mut buf[byte_offset..byte_offset + group_bytes]);
            byte_offset += group_bytes;
        }
        Ok(())
    })?;
    Ok((raw, lens))
}

/// Immutable native handle carrying per-group block IDs across the
/// Python boundary without eagerly materializing `list[int]` or `PyInt`s.
#[pyclass(module = "vllm._rust_kv_cache", frozen)]
pub(crate) struct NativeBlockView {
    pub(crate) groups: Vec<BlockTable>,
}

impl NativeBlockView {
    pub(crate) fn new(groups: Vec<BlockTable>) -> Self {
        Self { groups }
    }
}

#[pymethods]
impl NativeBlockView {
    fn is_empty(&self) -> bool {
        self.groups.iter().all(BlockTable::is_empty)
    }

    fn num_groups(&self) -> usize {
        self.groups.len()
    }

    fn to_packed_bytes<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>)> {
        pack_block_tables_to_pybytes(py, &self.groups)
    }

    fn to_lists(&self) -> Vec<Vec<u32>> {
        self.groups.iter().map(|g| g.blocks.clone()).collect()
    }
}

/// Borrow a block hash slice from a Python sequence of `bytes` without copying.
pub(crate) fn with_hash_slice<R, F>(
    block_hashes: &Bound<'_, PyAny>,
    index: usize,
    f: F,
) -> PyResult<R>
where
    F: FnOnce(&[u8]) -> R,
{
    let item = if let Ok(list) = block_hashes.cast::<PyList>() {
        list.get_item(index)?
    } else {
        block_hashes.get_item(index)?
    };
    if let Ok(py_bytes) = item.cast::<PyBytes>() {
        Ok(f(py_bytes.as_bytes()))
    } else {
        let owned = item.extract::<Vec<u8>>()?;
        Ok(f(&owned))
    }
}

pub(crate) fn extract_hash_boxed(
    block_hashes: &Bound<'_, PyAny>,
    index: usize,
) -> PyResult<Box<[u8]>> {
    with_hash_slice(block_hashes, index, |slice| {
        slice.to_vec().into_boxed_slice()
    })
}

/// Equivalence class of cacheable groups sharing `(policy, effective_block_size)`.
struct LookupClass {
    policy: GroupPolicy,
    block_size: usize,
    group_ids: Vec<usize>,
}

/// Pure prefix-cache matcher and retention policy evaluator supporting all
/// standard vLLM group policies and arbitrary hybrid combinations.
pub(crate) struct PrefixIndex {
    pub(crate) scheduler_block_size: usize,
    pub(crate) hash_block_size: usize,
    pub(crate) cache_hit_alignment_tokens: usize,
    pub(crate) enable_caching: bool,
    pub(crate) enable_partial_hash_hits: bool,
    pub(crate) retention_interval: Option<usize>,
    pub(crate) group_policies: Vec<GroupPolicy>,
    /// Effective per-group block size (`group.block_size * group_dcp_world_size`).
    pub(crate) group_block_sizes: Vec<usize>,
    lookup_classes: Vec<LookupClass>,
    pub(crate) full_attention_group_id: Option<usize>,
    prefix_probe_group_ids: Vec<usize>,
    mamba_cached_this_step: FxHashSet<CacheKey>,
}

impl PrefixIndex {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        scheduler_block_size: usize,
        hash_block_size: usize,
        enable_caching: bool,
        enable_partial_hash_hits: bool,
        retention_interval: Option<usize>,
        group_policies: Vec<GroupPolicy>,
        group_block_sizes: Vec<usize>,
    ) -> Self {
        let cache_hit_alignment_tokens = if group_policies.len() == 1 {
            group_block_sizes[0]
        } else if enable_partial_hash_hits {
            hash_block_size
        } else {
            scheduler_block_size
        };

        let mut lookup_classes: Vec<LookupClass> = Vec::new();
        for (gid, (&policy, &block_size)) in
            group_policies.iter().zip(&group_block_sizes).enumerate()
        {
            if !policy.is_prefix_cacheable() {
                continue;
            }
            if let Some(class) = lookup_classes
                .iter_mut()
                .find(|c| c.policy == policy && c.block_size == block_size)
            {
                class.group_ids.push(gid);
            } else {
                lookup_classes.push(LookupClass {
                    policy,
                    block_size,
                    group_ids: vec![gid],
                });
            }
        }
        // Full-attention classes first: downward-closed left-to-right scan bounds
        // every subsequent group cleanly (matches HybridKVCacheCoordinator).
        lookup_classes.sort_by_key(|c| !c.policy.is_full_attention_family());

        let full_attention_group_id = lookup_classes
            .first()
            .filter(|c| c.policy.is_full_attention_family())
            .map(|c| c.group_ids[0]);

        let prefix_probe_group_ids = group_policies
            .iter()
            .enumerate()
            .filter_map(|(gid, policy)| {
                (policy.is_full_attention_family()
                    && policy.is_prefix_cacheable()
                    && group_block_sizes[gid] == hash_block_size)
                    .then_some(gid)
            })
            .collect();

        Self {
            scheduler_block_size,
            hash_block_size,
            cache_hit_alignment_tokens,
            enable_caching,
            enable_partial_hash_hits,
            retention_interval,
            group_policies,
            group_block_sizes,
            lookup_classes,
            full_attention_group_id,
            prefix_probe_group_ids,
            mamba_cached_this_step: FxHashSet::default(),
        }
    }

    pub(crate) fn empty_groups(&self) -> Vec<BlockTable> {
        (0..self.group_policies.len()).map(|_| BlockTable::default()).collect()
    }

    pub(crate) fn group_hash_index(&self, group_id: usize, block_index: usize) -> usize {
        (block_index + 1) * self.group_block_sizes[group_id] / self.hash_block_size - 1
    }

    pub(crate) fn token_hash_index(&self, num_tokens: usize) -> usize {
        num_tokens / self.hash_block_size - 1
    }

    pub(crate) fn record_mamba_cached(&mut self, cache_key: CacheKey) {
        self.mamba_cached_this_step.insert(cache_key);
    }

    pub(crate) fn is_mamba_cached_this_step(&self, cache_key: &CacheKey) -> bool {
        self.mamba_cached_this_step.contains(cache_key)
    }

    pub(crate) fn clear_step_state(&mut self) {
        self.mamba_cached_this_step.clear();
    }

    pub(crate) fn truncate_view(
        &self,
        view: &NativeBlockView,
        num_computed_tokens: usize,
    ) -> PyResult<NativeBlockView> {
        if view.groups.len() != self.group_policies.len() {
            return Err(PyValueError::new_err(
                "NativeBlockView group count must match engine group count",
            ));
        }
        let mut truncated = Vec::with_capacity(view.groups.len());
        for (gid, group) in view.groups.iter().enumerate() {
            let policy = self.group_policies[gid];
            let block_size = self.group_block_sizes[gid];
            if !policy.is_prefix_cacheable() {
                if !group.is_empty() {
                    return Err(PyAssertionError::new_err(
                        "non-cacheable group must have no computed blocks",
                    ));
                }
                truncated.push(BlockTable::default());
                continue;
            }
            if !num_computed_tokens.is_multiple_of(block_size) {
                return Err(PyValueError::new_err(
                    "num_computed_tokens must be block aligned",
                ));
            }
            let num_blocks = num_computed_tokens / block_size;
            let target = if policy.is_mamba() {
                num_blocks.min(group.total_len())
            } else {
                if num_blocks > group.total_len() {
                    return Err(PyAssertionError::new_err(
                        "truncated block count exceeds computed blocks",
                    ));
                }
                num_blocks
            };
            let mut copy = group.clone();
            copy.truncate(target);
            truncated.push(copy);
        }
        Ok(NativeBlockView::new(truncated))
    }

    pub(crate) fn should_cache_block(
        &self,
        group_id: usize,
        block_index: usize,
        reachable_boundaries: &[usize],
    ) -> bool {
        let policy = self.group_policies[group_id];
        if !policy.is_prefix_cacheable() {
            return false;
        }
        let block_size = self.group_block_sizes[group_id];
        let alignment_tokens = self.cache_hit_alignment_tokens;
        match policy {
            GroupPolicy::FullAttention
            | GroupPolicy::Rswa { .. }
            | GroupPolicy::ChunkedLocal { .. } => true,
            GroupPolicy::SlidingWindow { window_size, .. } => {
                if !alignment_tokens.is_multiple_of(block_size) {
                    return true;
                }
                let need = window_size.saturating_sub(1).div_ceil(block_size);
                let segment_tokens = match self.retention_interval {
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
                if self.retention_interval.is_some() {
                    for &boundary_tokens in reachable_boundaries {
                        let aligned = boundary_tokens / alignment_tokens * alignment_tokens;
                        let end = aligned / block_size;
                        if end.saturating_sub(need) <= block_index && block_index < end {
                            return true;
                        }
                    }
                }
                false
            }
            GroupPolicy::DFlashSlidingWindow {
                window_size,
                extra_retained_tokens,
                ..
            } => {
                if self.retention_interval.is_none() {
                    return true;
                }
                let num_retained = window_size.saturating_sub(1) + extra_retained_tokens;
                for &boundary_tokens in reachable_boundaries {
                    let hit_tokens = boundary_tokens / alignment_tokens * alignment_tokens;
                    let first_read = (boundary_tokens + 1).saturating_sub(num_retained);
                    let start = first_read / block_size;
                    let end = hit_tokens / block_size;
                    if start <= block_index && block_index < end {
                        return true;
                    }
                }
                false
            }
            GroupPolicy::Mamba { .. } => {
                if self.retention_interval.is_none() {
                    return true;
                }
                for &boundary_tokens in reachable_boundaries {
                    let aligned = boundary_tokens / alignment_tokens * alignment_tokens;
                    if aligned / block_size == block_index + 1 {
                        return true;
                    }
                }
                false
            }
            GroupPolicy::CircularBuffer | GroupPolicy::CrossAttention => false,
        }
    }

    fn lookup_class_at(
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        hash_idx: usize,
        group_ids: &[usize],
        out: &mut Vec<u32>,
    ) -> PyResult<bool> {
        out.clear();
        with_hash_slice(block_hashes, hash_idx, |hash| {
            for &gid in group_ids {
                let Some(bid) = pool.find_cached(hash, gid) else {
                    return false;
                };
                out.push(bid);
            }
            true
        })
    }

    fn empty_class_tables(class: &LookupClass) -> Vec<BlockTable> {
        (0..class.group_ids.len()).map(|_| BlockTable::default()).collect()
    }

    fn find_full_attention_class_hits(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        class: &LookupClass,
        max_length: usize,
        num_hashes: usize,
    ) -> PyResult<(Vec<BlockTable>, usize)> {
        let block_size = class.block_size;
        let alignment_tokens = self.cache_hit_alignment_tokens;
        let fine_grained =
            alignment_tokens < block_size && block_size.is_multiple_of(alignment_tokens);
        let max_full_blocks =
            (max_length / block_size).min(num_hashes * self.hash_block_size / block_size);

        let mut matched: Vec<Vec<u32>> = if max_full_blocks > 0 {
            self.scan_class_forward(pool, block_hashes, class, 0, max_full_blocks)?
        } else {
            class.group_ids.iter().map(|_| Vec::new()).collect()
        };

        let mut hit_length = matched[0].len() * block_size;

        if fine_grained {
            let scale_factor = block_size / alignment_tokens;
            let first_partial_idx = matched[0].len() * scale_factor;
            let max_partial_idx = (first_partial_idx + scale_factor - 1)
                .min(max_length / alignment_tokens)
                .min(num_hashes);
            let mut tail_blocks = Vec::with_capacity(class.group_ids.len());
            for fine_idx in (first_partial_idx..max_partial_idx).rev() {
                if Self::lookup_class_at(
                    pool,
                    block_hashes,
                    fine_idx,
                    &class.group_ids,
                    &mut tail_blocks,
                )? {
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

    fn scan_class_forward(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        class: &LookupClass,
        start_block: usize,
        end_block: usize,
    ) -> PyResult<Vec<Vec<u32>>> {
        let block_size = class.block_size;
        let mut matched: Vec<Vec<u32>> = class.group_ids.iter().map(|_| Vec::new()).collect();
        let mut step_blocks = Vec::with_capacity(class.group_ids.len());
        for index in start_block..end_block {
            let hash_idx = (index + 1) * block_size / self.hash_block_size - 1;
            if !Self::lookup_class_at(
                pool,
                block_hashes,
                hash_idx,
                &class.group_ids,
                &mut step_blocks,
            )? {
                break;
            }
            for (dst, &bid) in matched.iter_mut().zip(&step_blocks) {
                dst.push(bid);
            }
        }
        Ok(matched)
    }

    fn find_sliding_window_class_hits(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        class: &LookupClass,
        max_length: usize,
        num_hashes: usize,
    ) -> PyResult<(Vec<BlockTable>, usize)> {
        let GroupPolicy::SlidingWindow { window_size, .. } = class.policy else {
            return Err(PyAssertionError::new_err(
                "sliding-window lookup requires a sliding-window class",
            ));
        };
        let block_size = class.block_size;
        let alignment_tokens = self.cache_hit_alignment_tokens;
        let max_blocks =
            (max_length / block_size).min(num_hashes * self.hash_block_size / block_size);
        if max_blocks == 0 {
            return Ok((Self::empty_class_tables(class), 0));
        }

        let required_contiguous = window_size.saturating_sub(1).div_ceil(block_size).max(1);
        let mut matched: Vec<Vec<u32>> = class
            .group_ids
            .iter()
            .map(|_| Vec::with_capacity(required_contiguous))
            .collect();
        let mut cached = Vec::with_capacity(class.group_ids.len());
        let mut num_contiguous = 0;
        let mut match_start = 0;
        let mut match_found = false;

        for index in (0..max_blocks).rev() {
            let hash_idx = (index + 1) * block_size / self.hash_block_size - 1;
            if Self::lookup_class_at(pool, block_hashes, hash_idx, &class.group_ids, &mut cached)? {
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

    fn find_dflash_class_hits(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        class: &LookupClass,
        max_length: usize,
        num_request_tokens: Option<usize>,
        num_hashes: usize,
    ) -> PyResult<(Vec<BlockTable>, usize)> {
        let GroupPolicy::DFlashSlidingWindow {
            window_size,
            extra_retained_tokens,
            ..
        } = class.policy
        else {
            return Err(PyAssertionError::new_err(
                "DFlash lookup requires a DFlashSlidingWindow class",
            ));
        };
        let block_size = class.block_size;
        let alignment_tokens = self.cache_hit_alignment_tokens;
        let req_len = num_request_tokens.unwrap_or(max_length);
        let max_num_blocks = max_length / block_size;
        let loop_end = max_num_blocks.min(num_hashes * self.hash_block_size / block_size);
        let num_retained = window_size.saturating_sub(1) + extra_retained_tokens;
        let start = (req_len.saturating_sub(num_retained) / block_size).min(max_num_blocks);

        let matched = self.scan_class_forward(pool, block_hashes, class, start, loop_end)?;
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

    fn find_chunked_local_class_hits(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        class: &LookupClass,
        max_length: usize,
        num_hashes: usize,
    ) -> PyResult<(Vec<BlockTable>, usize)> {
        let GroupPolicy::ChunkedLocal { chunk_size } = class.policy else {
            return Err(PyAssertionError::new_err(
                "chunked-local lookup requires a ChunkedLocal class",
            ));
        };
        let block_size = class.block_size;
        let max_num_blocks = max_length / block_size;
        let loop_end = max_num_blocks.min(num_hashes * self.hash_block_size / block_size);
        let local_start_block =
            (max_length / chunk_size * chunk_size / block_size).min(max_num_blocks);

        let matched =
            self.scan_class_forward(pool, block_hashes, class, local_start_block, loop_end)?;
        let hit_tokens = (local_start_block + matched[0].len()) * block_size;
        let tables = matched
            .into_iter()
            .map(|tail| BlockTable::from_tail(local_start_block, tail))
            .collect();
        Ok((tables, hit_tokens))
    }

    fn find_mamba_class_hits(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        class: &LookupClass,
        max_length: usize,
        num_hashes: usize,
    ) -> PyResult<(Vec<BlockTable>, usize)> {
        let block_size = class.block_size;
        let alignment_tokens = self.cache_hit_alignment_tokens;
        let fine_grained =
            alignment_tokens < block_size && block_size.is_multiple_of(alignment_tokens);
        let step_tokens = if fine_grained {
            alignment_tokens
        } else {
            block_size
        };
        let max_steps =
            (max_length / step_tokens).min(num_hashes * self.hash_block_size / step_tokens);
        let mut cached = Vec::with_capacity(class.group_ids.len());

        for step in (0..max_steps).rev() {
            let tokens = (step + 1) * step_tokens;
            if !fine_grained
                && step_tokens != alignment_tokens
                && !tokens.is_multiple_of(alignment_tokens)
            {
                continue;
            }
            let hash_idx = tokens / self.hash_block_size - 1;
            if Self::lookup_class_at(pool, block_hashes, hash_idx, &class.group_ids, &mut cached)? {
                let block_idx = (tokens - 1) / block_size;
                let tables =
                    cached.iter().map(|&bid| BlockTable::from_tail(block_idx, vec![bid])).collect();
                return Ok((tables, tokens));
            }
        }
        Ok((Self::empty_class_tables(class), 0))
    }

    fn lookup_class(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        class: &LookupClass,
        max_length: usize,
        num_request_tokens: Option<usize>,
        num_hashes: usize,
    ) -> PyResult<(Vec<BlockTable>, usize)> {
        match class.policy {
            GroupPolicy::FullAttention | GroupPolicy::Rswa { .. } => self
                .find_full_attention_class_hits(pool, block_hashes, class, max_length, num_hashes),
            GroupPolicy::SlidingWindow { .. } => self.find_sliding_window_class_hits(
                pool,
                block_hashes,
                class,
                max_length,
                num_hashes,
            ),
            GroupPolicy::DFlashSlidingWindow { .. } => self.find_dflash_class_hits(
                pool,
                block_hashes,
                class,
                max_length,
                num_request_tokens,
                num_hashes,
            ),
            GroupPolicy::ChunkedLocal { .. } => self.find_chunked_local_class_hits(
                pool,
                block_hashes,
                class,
                max_length,
                num_hashes,
            ),
            GroupPolicy::Mamba {
                enable_prefix_caching: true,
                ..
            } => self.find_mamba_class_hits(pool, block_hashes, class, max_length, num_hashes),
            _ => Ok((Self::empty_class_tables(class), 0)),
        }
    }

    /// General fixed-point prefix-cache lookup mirroring `UnitaryKVCacheCoordinator`
    /// and `HybridKVCacheCoordinator.find_longest_cache_hit`.
    pub(crate) fn match_prefix(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> PyResult<(NativeBlockView, usize, usize)> {
        if !self.enable_caching || self.lookup_classes.is_empty() {
            return Ok((NativeBlockView::new(self.empty_groups()), 0, 0));
        }
        let num_hashes = block_hashes.len()?;
        let num_groups = self.group_policies.len();
        let req_len = num_request_tokens.or(Some(max_cache_hit_length + 1));

        // Single-group fast path (mirrors UnitaryKVCacheCoordinator when
        // num_groups == 1, or HybridKVCacheCoordinator with 1 cacheable class).
        if self.lookup_classes.len() == 1 {
            let class = &self.lookup_classes[0];
            let effective_req_len = if num_groups == 1 {
                num_request_tokens
            } else {
                req_len
            };
            let (tables, hit_len) = self.lookup_class(
                pool,
                block_hashes,
                class,
                max_cache_hit_length,
                effective_req_len,
                num_hashes,
            )?;
            let mut out = self.empty_groups();
            for (&gid, tbl) in class.group_ids.iter().zip(tables) {
                out[gid] = tbl;
            }
            return Ok((NativeBlockView::new(out), hit_len, 0));
        }

        let mut hit_length = max_cache_hit_length;
        let mut longest_hit_length = 0usize;
        let mut hit_blocks_by_group: Vec<Option<BlockTable>> = vec![None; num_groups];
        let is_simple_hybrid = self.lookup_classes.len() == 2
            && self.lookup_classes[0].policy.is_full_attention_family();

        loop {
            let mut curr_hit_length = hit_length;
            for class in &self.lookup_classes {
                let first_gid = class.group_ids[0];
                if class.policy.is_full_attention_family()
                    && hit_blocks_by_group[first_gid].is_some()
                {
                    continue;
                }
                let (tables, new_hit_len) = self.lookup_class(
                    pool,
                    block_hashes,
                    class,
                    curr_hit_length,
                    req_len,
                    num_hashes,
                )?;
                curr_hit_length = new_hit_len;
                for (&gid, tbl) in class.group_ids.iter().zip(tables) {
                    hit_blocks_by_group[gid] = Some(tbl);
                }
                longest_hit_length = longest_hit_length.max(curr_hit_length);
            }
            if curr_hit_length >= hit_length {
                break;
            }
            hit_length = curr_hit_length;
            if is_simple_hybrid {
                break;
            }
        }

        for class in &self.lookup_classes {
            if !class.policy.is_full_attention_family() {
                continue;
            }
            let num_blocks = hit_length.div_ceil(class.block_size);
            for &gid in &class.group_ids {
                if let Some(tbl) = &mut hit_blocks_by_group[gid] {
                    tbl.truncate(num_blocks);
                }
            }
        }

        let num_uncached = longest_hit_length.saturating_sub(hit_length);
        let groups = hit_blocks_by_group.into_iter().map(Option::unwrap_or_default).collect();
        Ok((NativeBlockView::new(groups), hit_length, num_uncached))
    }

    /// Independent per-group prefix-cache lookup for hybrid KV connectors
    /// (mirrors `HybridKVCacheCoordinator.find_longest_cache_hit_per_group`).
    pub(crate) fn match_prefix_per_group(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> PyResult<(NativeBlockView, Vec<usize>)> {
        let num_groups = self.group_policies.len();
        if !self.enable_caching || self.lookup_classes.is_empty() {
            return Ok((
                NativeBlockView::new(self.empty_groups()),
                vec![0; num_groups],
            ));
        }
        let num_hashes = block_hashes.len()?;
        let req_len = num_request_tokens.or(Some(max_cache_hit_length + 1));
        let mut out = self.empty_groups();
        let mut hit_lengths = vec![0usize; num_groups];

        for class in &self.lookup_classes {
            let (tables, group_hit) = self.lookup_class(
                pool,
                block_hashes,
                class,
                max_cache_hit_length,
                req_len,
                num_hashes,
            )?;
            for (&gid, tbl) in class.group_ids.iter().zip(tables) {
                out[gid] = tbl;
                hit_lengths[gid] = group_hit;
            }
        }
        Ok((NativeBlockView::new(out), hit_lengths))
    }

    pub(crate) fn probe_prefix(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> PyResult<usize> {
        let (_, hit_tokens, _) =
            self.match_prefix(pool, block_hashes, max_cache_hit_length, num_request_tokens)?;
        Ok(hit_tokens)
    }

    pub(crate) fn extend_cached_prefix(
        &self,
        pool: &BlockPool,
        block_hashes: &Bound<'_, PyAny>,
        num_tokens: usize,
        max_tokens: usize,
    ) -> PyResult<usize> {
        if !self.enable_caching || self.prefix_probe_group_ids.is_empty() {
            return Ok(num_tokens);
        }
        let max_blocks = block_hashes.len()?.min(max_tokens / self.hash_block_size);
        let mut num_blocks = num_tokens / self.hash_block_size;
        while num_blocks < max_blocks {
            let all_hit = with_hash_slice(block_hashes, num_blocks, |hash| {
                self.prefix_probe_group_ids
                    .iter()
                    .all(|&gid| pool.find_cached(hash, gid).is_some())
            })?;
            if !all_hit {
                break;
            }
            num_blocks += 1;
        }
        Ok(num_blocks * self.hash_block_size)
    }
}
