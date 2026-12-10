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

use pyo3::exceptions::{PyAssertionError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyAny;

use crate::block_pool::{BlockPool, CacheKey};
use crate::block_table::{BlockTable, ReqId, extract_hash_boxed, with_hash_slice};
use crate::managers::chunked_local::ChunkedLocalManager;
use crate::managers::circular_buffer::CircularBufferManager;
use crate::managers::cross_attention::CrossAttentionManager;
use crate::managers::full_attention::{FullAttentionManager, RswaManager};
use crate::managers::mamba::MambaManager;
use crate::managers::sliding_window::{DFlashSlidingWindowManager, SlidingWindowManager};

pub(crate) type PendingCheckpointGroup = (usize, Vec<(String, usize, u32)>);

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

/// Step-local output queues populated by managers and drained by `Scheduler`.
#[derive(Default)]
pub(crate) struct StepOutputs {
    pub(crate) new_attention_block_ids: Vec<u32>,
    pub(crate) pending_cow_copies: Vec<(u32, u32)>,
    pub(crate) pending_boundary_state_offloads: Vec<(String, usize, u32, usize)>,
}

pub(crate) struct AllocCheckContext<'a> {
    pub(crate) req_id: Option<ReqId>,
    pub(crate) num_tokens: usize,
    pub(crate) num_tokens_main_model: usize,
    pub(crate) num_encoder_tokens: usize,
    pub(crate) total_computed_tokens: usize,
    pub(crate) num_local_computed_tokens: usize,
    pub(crate) computed_blocks: &'a BlockTable,
    pub(crate) prefill_end: usize,
    pub(crate) num_prompt_tokens: Option<usize>,
    pub(crate) apply_admission_cap: bool,
}

pub(crate) struct CacheContext<'a> {
    pub(crate) req_id: ReqId,
    pub(crate) request_id: &'a str,
    pub(crate) block_hashes: &'a Bound<'a, PyAny>,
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
    pub(crate) block_hashes: Option<&'a Bound<'a, PyAny>>,
    pub(crate) hash_len: usize,
    pub(crate) processed_computed_tokens: usize,
    pub(crate) num_prompt_tokens: Option<usize>,
    pub(crate) shared_prefix_boundary: usize,
    pub(crate) is_finished_normally: bool,
}

/// Equivalence key used solely by `KVCacheCoordinator` during startup to group
/// cacheable managers with identical lookup semantics so each block hash is
/// read from Python once per equivalence class.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LookupKey {
    FullAttention(usize),
    SlidingWindow {
        block_size: usize,
        window_size: usize,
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

/// Typed per-policy configuration passed from Python at engine construction.
/// Each policy has its own strongly-typed constructor with only its parameters.
#[derive(Clone, Debug)]
pub(crate) enum ManagerConfigKind {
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
        max_admission_blocks: usize,
    },
    DFlashSlidingWindow {
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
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

#[pyclass(module = "vllm._rust_kv_cache", from_py_object)]
#[derive(Clone, Debug)]
pub(crate) struct ManagerConfig(pub(crate) ManagerConfigKind);

#[pymethods]
impl ManagerConfig {
    #[staticmethod]
    #[pyo3(signature = (block_size, *, max_admission_blocks=0))]
    fn full_attention(block_size: usize, max_admission_blocks: usize) -> Self {
        Self(ManagerConfigKind::FullAttention {
            block_size,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (block_size, rswa_window, *, max_admission_blocks=0))]
    fn rswa(block_size: usize, rswa_window: usize, max_admission_blocks: usize) -> Self {
        Self(ManagerConfigKind::Rswa {
            block_size,
            rswa_window,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        block_size,
        window_size,
        *,
        extra_retained_tokens=0,
        prefix_cacheable=true,
        max_admission_blocks=0,
    ))]
    fn sliding_window(
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        prefix_cacheable: bool,
        max_admission_blocks: usize,
    ) -> Self {
        Self(ManagerConfigKind::SlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            prefix_cacheable,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        block_size,
        window_size,
        *,
        extra_retained_tokens=0,
        tail_tokens=0,
        prefix_cacheable=true,
        max_admission_blocks=0,
    ))]
    fn dflash_sliding_window(
        block_size: usize,
        window_size: usize,
        extra_retained_tokens: usize,
        tail_tokens: usize,
        prefix_cacheable: bool,
        max_admission_blocks: usize,
    ) -> Self {
        Self(ManagerConfigKind::DFlashSlidingWindow {
            block_size,
            window_size,
            extra_retained_tokens,
            tail_tokens,
            prefix_cacheable,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (block_size, chunk_size, *, max_admission_blocks=0))]
    fn chunked_local(block_size: usize, chunk_size: usize, max_admission_blocks: usize) -> Self {
        Self(ManagerConfigKind::ChunkedLocal {
            block_size,
            chunk_size,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    fn circular_buffer(block_size: usize) -> Self {
        Self(ManagerConfigKind::CircularBuffer { block_size })
    }

    #[staticmethod]
    #[pyo3(signature = (block_size, *, max_admission_blocks=0))]
    fn cross_attention(block_size: usize, max_admission_blocks: usize) -> Self {
        Self(ManagerConfigKind::CrossAttention {
            block_size,
            max_admission_blocks,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        block_size,
        *,
        enable_prefix_caching=false,
        num_speculative_blocks=0,
        num_prefill_checkpoint_blocks=0,
        prefill_checkpoint_alignment=None,
        shared_prefix_checkpoint=false,
        max_admission_blocks=0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn mamba(
        block_size: usize,
        enable_prefix_caching: bool,
        num_speculative_blocks: usize,
        num_prefill_checkpoint_blocks: usize,
        prefill_checkpoint_alignment: Option<usize>,
        shared_prefix_checkpoint: bool,
        max_admission_blocks: usize,
    ) -> Self {
        Self(ManagerConfigKind::Mamba {
            block_size,
            enable_prefix_caching,
            num_speculative_blocks,
            num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment,
            shared_prefix_checkpoint,
            max_admission_blocks,
        })
    }
}

/// Per-request block table + prefix-cache cursor used by standard attention
/// managers (`SlidingWindowManager`, `ChunkedLocalManager`).
#[derive(Default)]
pub(crate) struct CachedBlockState {
    pub(crate) table: BlockTable,
    pub(crate) cached_blocks: usize,
    pub(crate) has_cached_entry: bool,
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

pub(crate) fn lookup_groups_at(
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

pub(crate) fn scan_groups_forward(
    pool: &BlockPool,
    hash_block_size: usize,
    block_size: usize,
    block_hashes: &Bound<'_, PyAny>,
    group_ids: &[usize],
    start_block: usize,
    end_block: usize,
) -> PyResult<Vec<Vec<u32>>> {
    let mut matched: Vec<Vec<u32>> = group_ids.iter().map(|_| Vec::new()).collect();
    let mut step_blocks = Vec::with_capacity(group_ids.len());
    for index in start_block..end_block {
        let hash_idx = (index + 1) * block_size / hash_block_size - 1;
        if !lookup_groups_at(pool, block_hashes, hash_idx, group_ids, &mut step_blocks)? {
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
    table: &mut BlockTable,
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
    outputs.pending_cow_copies.push((source_block_id, cow_bid));
    pool.inc_ref(cow_bid)
}

pub(crate) fn remove_blocks_in_range_early_stop(
    pool: &mut BlockPool,
    table: &mut BlockTable,
    first_block: usize,
    last_block: usize,
) -> PyResult<()> {
    let mut released = Vec::new();
    table.clear_range_rev(first_block, last_block, true, None, &mut released);
    if !released.is_empty() {
        pool.release(released.into_iter())?;
    }
    Ok(())
}

/// Standard `blocks_to_allocate` formula shared by `FullAttention`, `Rswa`,
/// `SlidingWindow`, `DFlashSlidingWindow` (non-capped), `ChunkedLocal`, and
/// non-cached `Mamba`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn standard_blocks_to_allocate(
    pool: &BlockPool,
    block_size: usize,
    max_admission_blocks: usize,
    table_len: usize,
    is_cached_tracked: bool,
    eff_tokens: usize,
    unbacked: usize,
    num_skipped_blocks: usize,
    count_partial_cow: bool,
    p: &AllocCheckContext<'_>,
) -> PyResult<usize> {
    let req = capped_required_blocks(
        block_size,
        max_admission_blocks,
        eff_tokens,
        p.apply_admission_cap,
    );
    if is_cached_tracked {
        if !p.computed_blocks.is_empty() {
            return Err(PyAssertionError::new_err(
                "a running request cannot add prefix-cache hits",
            ));
        }
        Ok(req.saturating_sub(table_len.max(unbacked)))
    } else {
        let mut new_blocks = req.saturating_sub(
            num_skipped_blocks.max(p.computed_blocks.total_len() + table_len).max(unbacked),
        );
        let skip_in_group = num_skipped_blocks.saturating_sub(table_len);
        let evictable = pool.count_evictable(p.computed_blocks.live_from(skip_in_group))?;
        if count_partial_cow
            && !p.computed_blocks.is_empty()
            && !p.num_local_computed_tokens.is_multiple_of(block_size)
        {
            new_blocks += 1;
        }
        Ok(new_blocks + evictable)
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
) -> PyResult<(usize, Option<(usize, u32)>)> {
    if !target_table.is_empty() {
        return Err(PyAssertionError::new_err(
            "add_local_computed_blocks called on non-empty request group",
        ));
    }
    let remaining_len = computed.total_len().saturating_sub(num_skipped_blocks);
    let mut table = computed.clone();
    if num_skipped_blocks > 0 {
        table.skip_prefix(num_skipped_blocks);
    }
    if enable_caching {
        pool.touch(table.live_slice())?;
    } else if table.live_slice().iter().any(|&bid| bid != 0) {
        return Err(PyAssertionError::new_err(
            "Computed blocks should be empty when prefix caching is disabled",
        ));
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn allocate_external_blocks_in_table(
    pool: &mut BlockPool,
    outputs: &mut StepOutputs,
    table: &mut BlockTable,
    block_size: usize,
    num_skipped_tokens: usize,
    unbacked: usize,
    num_local_computed_tokens: usize,
    num_external_computed_tokens: usize,
    zero_new_blocks: bool,
) -> PyResult<()> {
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
        outputs.new_attention_block_ids.extend_from_slice(&allocated);
    }
    Ok(())
}

/// Standard full-block prefix caching loop shared across cacheable managers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cache_full_blocks_in_table<F>(
    pool: &mut BlockPool,
    coord: &CoordConfig,
    group_id: usize,
    block_size: usize,
    request_id: &str,
    table: &BlockTable,
    cached_blocks: &mut usize,
    has_cached_entry: &mut bool,
    block_hashes: &Bound<'_, PyAny>,
    effective_tokens: usize,
    should_cache: F,
) -> PyResult<(usize, usize)>
where
    F: Fn(usize) -> bool,
{
    let num_full_blocks = effective_tokens / block_size;
    if table.total_len() < num_full_blocks {
        return Err(PyAssertionError::new_err(format!(
            "request {request_id:?} group {group_id} does not have {num_full_blocks} cacheable blocks",
        )));
    }
    let before = *cached_blocks;
    if before < num_full_blocks {
        let range_start = before.max(table.first_live);
        for index in range_start..num_full_blocks {
            let block_id = table.get(index).unwrap_or(0);
            if block_id == 0 || !should_cache(index) {
                continue;
            }
            let hash_idx = coord.group_hash_index(block_size, index);
            let block_hash = extract_hash_boxed(block_hashes, hash_idx)?;
            pool.cache(
                block_id,
                CacheKey::new(group_id, block_hash),
                (index + 1) * block_size,
            )?;
        }
        *cached_blocks = num_full_blocks;
        *has_cached_entry = true;
    }
    Ok((before, *cached_blocks))
}

pub(crate) fn truncate_computed_table(
    group: &BlockTable,
    block_size: usize,
    is_cacheable: bool,
    clamp_to_len: bool,
    num_computed_tokens: usize,
) -> PyResult<BlockTable> {
    if !is_cacheable {
        if !group.is_empty() {
            return Err(PyAssertionError::new_err(
                "non-cacheable group must have no computed blocks",
            ));
        }
        return Ok(BlockTable::default());
    }
    if !num_computed_tokens.is_multiple_of(block_size) {
        return Err(PyValueError::new_err(
            "num_computed_tokens must be block aligned",
        ));
    }
    let num_blocks = num_computed_tokens / block_size;
    let target = if clamp_to_len {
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
) -> PyResult<()> {
    if !start_token.is_multiple_of(block_size) {
        return Err(PyValueError::new_err(format!(
            "start_token {start_token} must be aligned to group {group_id} block size {block_size}"
        )));
    }
    let start_idx = start_token / block_size;
    outputs
        .new_attention_block_ids
        .extend(table.live_from(start_idx).iter().copied().filter(|&block_id| block_id != 0));
    Ok(())
}

// ---------------------------------------------------------------------------
// Static-dispatch enum of independent SingleTypeManager implementations
// ---------------------------------------------------------------------------

pub(crate) enum SingleTypeManager {
    FullAttention(FullAttentionManager),
    Rswa(RswaManager),
    SlidingWindow(SlidingWindowManager),
    DFlashSlidingWindow(DFlashSlidingWindowManager),
    ChunkedLocal(ChunkedLocalManager),
    CircularBuffer(CircularBufferManager),
    CrossAttention(CrossAttentionManager),
    Mamba(MambaManager),
}

impl SingleTypeManager {
    pub(crate) fn from_config(group_id: usize, cfg: ManagerConfig) -> PyResult<Self> {
        match cfg.0 {
            ManagerConfigKind::FullAttention {
                block_size,
                max_admission_blocks,
            } => Ok(Self::FullAttention(FullAttentionManager::new(
                group_id,
                block_size,
                max_admission_blocks,
            )?)),
            ManagerConfigKind::Rswa {
                block_size,
                rswa_window,
                max_admission_blocks,
            } => Ok(Self::Rswa(RswaManager::new(
                group_id,
                block_size,
                rswa_window,
                max_admission_blocks,
            )?)),
            ManagerConfigKind::SlidingWindow {
                block_size,
                window_size,
                extra_retained_tokens,
                prefix_cacheable,
                max_admission_blocks,
            } => Ok(Self::SlidingWindow(SlidingWindowManager::new(
                group_id,
                block_size,
                window_size,
                extra_retained_tokens,
                prefix_cacheable,
                max_admission_blocks,
            )?)),
            ManagerConfigKind::DFlashSlidingWindow {
                block_size,
                window_size,
                extra_retained_tokens,
                tail_tokens,
                prefix_cacheable,
                max_admission_blocks,
            } => Ok(Self::DFlashSlidingWindow(DFlashSlidingWindowManager::new(
                group_id,
                block_size,
                window_size,
                extra_retained_tokens,
                tail_tokens,
                prefix_cacheable,
                max_admission_blocks,
            )?)),
            ManagerConfigKind::ChunkedLocal {
                block_size,
                chunk_size,
                max_admission_blocks,
            } => Ok(Self::ChunkedLocal(ChunkedLocalManager::new(
                group_id,
                block_size,
                chunk_size,
                max_admission_blocks,
            )?)),
            ManagerConfigKind::CircularBuffer { block_size } => Ok(Self::CircularBuffer(
                CircularBufferManager::new(group_id, block_size)?,
            )),
            ManagerConfigKind::CrossAttention {
                block_size,
                max_admission_blocks,
            } => Ok(Self::CrossAttention(CrossAttentionManager::new(
                group_id,
                block_size,
                max_admission_blocks,
            )?)),
            ManagerConfigKind::Mamba {
                block_size,
                enable_prefix_caching,
                num_speculative_blocks,
                num_prefill_checkpoint_blocks,
                prefill_checkpoint_alignment,
                shared_prefix_checkpoint,
                max_admission_blocks,
            } => Ok(Self::Mamba(MambaManager::new(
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

    pub(crate) fn block_size(&self) -> usize {
        match self {
            Self::FullAttention(m) => m.block_size,
            Self::Rswa(m) => m.inner.block_size,
            Self::SlidingWindow(m) => m.block_size,
            Self::DFlashSlidingWindow(m) => m.inner.block_size,
            Self::ChunkedLocal(m) => m.block_size,
            Self::CircularBuffer(m) => m.block_size,
            Self::CrossAttention(m) => m.block_size,
            Self::Mamba(m) => m.block_size,
        }
    }

    pub(crate) fn is_prefix_cacheable(&self) -> bool {
        match self {
            Self::FullAttention(_) | Self::Rswa(_) | Self::ChunkedLocal(_) => true,
            Self::SlidingWindow(m) => m.prefix_cacheable,
            Self::DFlashSlidingWindow(m) => m.inner.prefix_cacheable,
            Self::Mamba(m) => m.enable_prefix_caching,
            Self::CircularBuffer(_) | Self::CrossAttention(_) => false,
        }
    }

    pub(crate) fn is_full_attention_family(&self) -> bool {
        matches!(self, Self::FullAttention(_) | Self::Rswa(_))
    }

    pub(crate) fn is_mamba_prefix_cached(&self) -> bool {
        matches!(self, Self::Mamba(m) if m.enable_prefix_caching)
    }

    pub(crate) fn needs_remove_skipped(&self) -> bool {
        !matches!(
            self,
            Self::FullAttention(_) | Self::CircularBuffer(_) | Self::CrossAttention(_)
        )
    }

    pub(crate) fn needs_prompt_metadata(
        &self,
        enable_caching: bool,
        hash_block_size: usize,
    ) -> bool {
        match self {
            Self::FullAttention(m) => enable_caching && m.block_size != hash_block_size,
            Self::Rswa(_) => true,
            Self::Mamba(m) => m.enable_prefix_caching,
            _ => false,
        }
    }

    pub(crate) fn lookup_key(&self) -> Option<LookupKey> {
        if !self.is_prefix_cacheable() {
            return None;
        }
        match self {
            Self::FullAttention(m) => Some(LookupKey::FullAttention(m.block_size)),
            Self::Rswa(m) => Some(LookupKey::FullAttention(m.inner.block_size)),
            Self::SlidingWindow(m) => Some(LookupKey::SlidingWindow {
                block_size: m.block_size,
                window_size: m.window_size,
            }),
            Self::DFlashSlidingWindow(m) => Some(LookupKey::DFlashSlidingWindow {
                block_size: m.inner.block_size,
                window_size: m.inner.window_size,
                extra_retained_tokens: m.inner.extra_retained_tokens,
            }),
            Self::ChunkedLocal(m) => Some(LookupKey::ChunkedLocal {
                block_size: m.block_size,
                chunk_size: m.chunk_size,
            }),
            Self::Mamba(m) => Some(LookupKey::Mamba(m.block_size)),
            Self::CircularBuffer(_) | Self::CrossAttention(_) => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_longest_cache_hit_groups(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        group_ids: &[usize],
        block_hashes: &Bound<'_, PyAny>,
        max_length: usize,
        num_request_tokens: Option<usize>,
        num_hashes: usize,
    ) -> PyResult<(Vec<BlockTable>, usize)> {
        match self {
            Self::FullAttention(m) => m.find_longest_cache_hit_groups(
                pool,
                coord,
                group_ids,
                block_hashes,
                max_length,
                num_hashes,
            ),
            Self::Rswa(m) => m.inner.find_longest_cache_hit_groups(
                pool,
                coord,
                group_ids,
                block_hashes,
                max_length,
                num_hashes,
            ),
            Self::SlidingWindow(m) => m.find_longest_cache_hit_groups(
                pool,
                coord,
                group_ids,
                block_hashes,
                max_length,
                num_hashes,
            ),
            Self::DFlashSlidingWindow(m) => m.find_longest_cache_hit_groups(
                pool,
                coord,
                group_ids,
                block_hashes,
                max_length,
                num_request_tokens,
                num_hashes,
            ),
            Self::ChunkedLocal(m) => m.find_longest_cache_hit_groups(
                pool,
                coord,
                group_ids,
                block_hashes,
                max_length,
                num_hashes,
            ),
            Self::Mamba(m) => m.find_longest_cache_hit_groups(
                pool,
                coord,
                group_ids,
                block_hashes,
                max_length,
                num_hashes,
            ),
            Self::CircularBuffer(_) | Self::CrossAttention(_) => {
                Ok((group_ids.iter().map(|_| BlockTable::default()).collect(), 0))
            }
        }
    }

    pub(crate) fn truncate_computed(
        &self,
        group: &BlockTable,
        num_computed_tokens: usize,
    ) -> PyResult<BlockTable> {
        truncate_computed_table(
            group,
            self.block_size(),
            self.is_prefix_cacheable(),
            matches!(self, Self::Mamba(_)),
            num_computed_tokens,
        )
    }

    pub(crate) fn remove_skipped_blocks(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        req_id: ReqId,
        processed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> PyResult<()> {
        match self {
            Self::FullAttention(_) | Self::CircularBuffer(_) | Self::CrossAttention(_) => Ok(()),
            Self::Rswa(m) => {
                m.remove_skipped_blocks(pool, req_id, processed_tokens, num_prompt_tokens)
            }
            Self::SlidingWindow(m) => m.remove_skipped_blocks(pool, req_id, processed_tokens),
            Self::DFlashSlidingWindow(m) => m.remove_skipped_blocks(pool, req_id, processed_tokens),
            Self::ChunkedLocal(m) => m.remove_skipped_blocks(pool, req_id, processed_tokens),
            Self::Mamba(m) => {
                m.remove_skipped_blocks(pool, coord, req_id, processed_tokens, num_prompt_tokens)
            }
        }
    }

    pub(crate) fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
    ) -> PyResult<usize> {
        match self {
            Self::FullAttention(m) => m.get_num_blocks_to_allocate(pool, p),
            Self::Rswa(m) => m.inner.get_num_blocks_to_allocate(pool, p),
            Self::SlidingWindow(m) => m.get_num_blocks_to_allocate(pool, p),
            Self::DFlashSlidingWindow(m) => m.get_num_blocks_to_allocate(pool, p),
            Self::ChunkedLocal(m) => m.get_num_blocks_to_allocate(pool, p),
            Self::CircularBuffer(m) => Ok(m.get_num_blocks_to_allocate(p.req_id)),
            Self::CrossAttention(m) => Ok(m.get_num_blocks_to_allocate(p)),
            Self::Mamba(m) => m.get_num_blocks_to_allocate(pool, coord, p),
        }
    }

    pub(crate) fn has_cached_entry(&self, req_id: ReqId) -> bool {
        match self {
            Self::FullAttention(m) => m.has_cached_entry(req_id),
            Self::Rswa(m) => m.inner.has_cached_entry(req_id),
            Self::SlidingWindow(m) => m.has_cached_entry(req_id),
            Self::DFlashSlidingWindow(m) => m.inner.has_cached_entry(req_id),
            Self::ChunkedLocal(m) => m.has_cached_entry(req_id),
            Self::CircularBuffer(_) | Self::CrossAttention(_) => false,
            Self::Mamba(m) => m.has_cached_entry(req_id),
        }
    }

    pub(crate) fn add_local_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        req_id: ReqId,
        computed: &BlockTable,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
    ) -> PyResult<()> {
        match self {
            Self::FullAttention(m) => m.add_local_computed_blocks(
                pool,
                coord,
                req_id,
                computed,
                num_local_computed_tokens,
                num_external_computed_tokens,
            ),
            Self::Rswa(m) => m.inner.add_local_computed_blocks(
                pool,
                coord,
                req_id,
                computed,
                num_local_computed_tokens,
                num_external_computed_tokens,
            ),
            Self::SlidingWindow(m) => m.add_local_computed_blocks(
                pool,
                coord,
                req_id,
                computed,
                num_local_computed_tokens,
                num_external_computed_tokens,
            ),
            Self::DFlashSlidingWindow(m) => m.inner.add_local_computed_blocks(
                pool,
                coord,
                req_id,
                computed,
                num_local_computed_tokens,
                num_external_computed_tokens,
            ),
            Self::ChunkedLocal(m) => m.add_local_computed_blocks(
                pool,
                coord,
                req_id,
                computed,
                num_local_computed_tokens,
                num_external_computed_tokens,
            ),
            Self::CircularBuffer(_) => Ok(()),
            Self::CrossAttention(m) => m.add_local_computed_blocks(computed),
            Self::Mamba(m) => m.add_local_computed_blocks(
                pool,
                coord,
                req_id,
                computed,
                num_local_computed_tokens,
                num_external_computed_tokens,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_external_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
        num_tokens_main_model: usize,
        skip_zeroing: bool,
    ) -> PyResult<()> {
        match self {
            Self::FullAttention(m) => m.allocate_external_computed_blocks(
                pool,
                outputs,
                coord,
                req_id,
                num_local_computed_tokens,
                num_external_computed_tokens,
                skip_zeroing,
            ),
            Self::Rswa(m) => m.inner.allocate_external_computed_blocks(
                pool,
                outputs,
                coord,
                req_id,
                num_local_computed_tokens,
                num_external_computed_tokens,
                skip_zeroing,
            ),
            Self::SlidingWindow(m) => m.allocate_external_computed_blocks(
                pool,
                outputs,
                coord,
                req_id,
                num_local_computed_tokens,
                num_external_computed_tokens,
                skip_zeroing,
            ),
            Self::DFlashSlidingWindow(m) => m.allocate_external_computed_blocks(
                pool,
                outputs,
                coord,
                req_id,
                num_local_computed_tokens,
                num_external_computed_tokens,
                num_tokens_main_model,
                skip_zeroing,
            ),
            Self::ChunkedLocal(m) => m.allocate_external_computed_blocks(
                pool,
                outputs,
                coord,
                req_id,
                num_local_computed_tokens,
                num_external_computed_tokens,
                skip_zeroing,
            ),
            Self::CircularBuffer(m) => m.allocate_external_computed_blocks(pool, req_id),
            Self::CrossAttention(_) => Ok(()),
            Self::Mamba(m) => m.allocate_external_computed_blocks(
                pool,
                outputs,
                req_id,
                num_local_computed_tokens,
                num_external_computed_tokens,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        num_encoder_tokens: usize,
    ) -> PyResult<Option<BlockTable>> {
        match self {
            Self::FullAttention(m) => {
                m.allocate_new_blocks(pool, outputs, coord, req_id, num_tokens)
            }
            Self::Rswa(m) => m.inner.allocate_new_blocks(pool, outputs, coord, req_id, num_tokens),
            Self::SlidingWindow(m) => {
                m.allocate_new_blocks(pool, outputs, coord, req_id, num_tokens)
            }
            Self::DFlashSlidingWindow(m) => m.allocate_new_blocks(
                pool,
                outputs,
                coord,
                req_id,
                num_tokens,
                num_tokens_main_model,
            ),
            Self::ChunkedLocal(m) => {
                m.allocate_new_blocks(pool, outputs, coord, req_id, num_tokens)
            }
            Self::CircularBuffer(m) => m.allocate_new_blocks(pool, req_id),
            Self::CrossAttention(m) => {
                m.allocate_new_blocks(pool, outputs, coord, req_id, num_encoder_tokens)
            }
            Self::Mamba(m) => m.allocate_new_blocks(
                pool,
                outputs,
                req_id,
                request_id,
                num_tokens,
                num_tokens_main_model,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_prefill_checkpoints(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        total_computed_tokens: usize,
        num_tokens_main_model: usize,
        prefill_end: usize,
        num_prompt_tokens: Option<usize>,
    ) -> PyResult<()> {
        if let Self::Mamba(m) = self {
            m.prepare_prefill_checkpoints(
                pool,
                outputs,
                coord,
                req_id,
                request_id,
                block_hashes,
                total_computed_tokens,
                num_tokens_main_model,
                prefill_end,
                num_prompt_tokens,
            )?;
        }
        Ok(())
    }

    pub(crate) fn needs_caching(
        &self,
        coord: &CoordConfig,
        num_groups: usize,
        req_id: ReqId,
        max_cacheable: usize,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> bool {
        match self {
            Self::FullAttention(m) => {
                m.needs_caching(coord, req_id, max_cacheable, num_prompt_tokens)
            }
            Self::Rswa(m) => m.inner.needs_caching(coord, req_id, max_cacheable, num_prompt_tokens),
            Self::SlidingWindow(m) => m.needs_caching(req_id, max_cacheable),
            Self::DFlashSlidingWindow(m) => m.inner.needs_caching(req_id, max_cacheable),
            Self::ChunkedLocal(m) => m.needs_caching(req_id, max_cacheable),
            Self::CircularBuffer(_) | Self::CrossAttention(_) => false,
            Self::Mamba(m) => m.needs_caching(
                coord,
                num_groups,
                req_id,
                max_cacheable,
                processed_computed_tokens,
                num_prompt_tokens,
            ),
        }
    }

    pub(crate) fn cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        ctx: &CacheContext<'_>,
    ) -> PyResult<()> {
        match self {
            Self::FullAttention(m) => m.cache_blocks(pool, coord, ctx),
            Self::Rswa(m) => m.inner.cache_blocks(pool, coord, ctx),
            Self::SlidingWindow(m) => m.cache_blocks(pool, coord, ctx),
            Self::DFlashSlidingWindow(m) => m.cache_blocks(pool, coord, ctx),
            Self::ChunkedLocal(m) => m.cache_blocks(pool, coord, ctx),
            Self::CircularBuffer(_) | Self::CrossAttention(_) => Ok(()),
            Self::Mamba(m) => m.cache_blocks(pool, outputs, coord, ctx),
        }
    }

    pub(crate) fn on_free_before_release(
        &mut self,
        pool: &mut BlockPool,
        coord: &CoordConfig,
        ctx: &FreeContext<'_>,
    ) -> PyResult<()> {
        if let Self::Mamba(m) = self {
            m.on_free_before_release(pool, coord, ctx)?;
        }
        Ok(())
    }

    pub(crate) fn free(&mut self, pool: &mut BlockPool, req_id: ReqId) -> PyResult<()> {
        match self {
            Self::FullAttention(m) => m.free(pool, req_id),
            Self::Rswa(m) => m.inner.free(pool, req_id),
            Self::SlidingWindow(m) => m.free(pool, req_id),
            Self::DFlashSlidingWindow(m) => m.free(pool, req_id),
            Self::ChunkedLocal(m) => m.free(pool, req_id),
            Self::CircularBuffer(m) => m.free(pool, req_id),
            Self::CrossAttention(m) => m.free(pool, req_id),
            Self::Mamba(m) => m.free(pool, req_id),
        }
    }

    pub(crate) fn pop_blocks_for_free(&mut self, req_id: ReqId, out: &mut Vec<u32>) {
        match self {
            Self::FullAttention(m) => m.pop_blocks_for_free(req_id, out),
            Self::Rswa(m) => m.inner.pop_blocks_for_free(req_id, out),
            Self::SlidingWindow(m) => m.pop_blocks_for_free(req_id, out),
            Self::DFlashSlidingWindow(m) => m.pop_blocks_for_free(req_id, out),
            Self::ChunkedLocal(m) => m.pop_blocks_for_free(req_id, out),
            Self::CircularBuffer(m) => m.pop_blocks_for_free(req_id, out),
            Self::CrossAttention(m) => m.pop_blocks_for_free(req_id, out),
            Self::Mamba(m) => m.pop_blocks_for_free(req_id, out),
        }
    }

    pub(crate) fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        match self {
            Self::FullAttention(m) => m.request_block_slice(req_id),
            Self::Rswa(m) => m.inner.request_block_slice(req_id),
            Self::SlidingWindow(m) => m.request_block_slice(req_id),
            Self::DFlashSlidingWindow(m) => m.inner.request_block_slice(req_id),
            Self::ChunkedLocal(m) => m.request_block_slice(req_id),
            Self::CircularBuffer(m) => m.request_block_slice(req_id),
            Self::CrossAttention(m) => m.request_block_slice(req_id),
            Self::Mamba(m) => m.request_block_slice(req_id),
        }
    }

    pub(crate) fn get_num_cached_blocks(&self, req_id: ReqId) -> Option<usize> {
        match self {
            Self::FullAttention(m) => m.get_num_cached_blocks(req_id),
            Self::Rswa(m) => m.inner.get_num_cached_blocks(req_id),
            Self::SlidingWindow(m) => m.get_num_cached_blocks(req_id),
            Self::DFlashSlidingWindow(m) => m.inner.get_num_cached_blocks(req_id),
            Self::ChunkedLocal(m) => m.get_num_cached_blocks(req_id),
            Self::CircularBuffer(_) | Self::CrossAttention(_) => None,
            Self::Mamba(m) => m.get_num_cached_blocks(req_id),
        }
    }

    pub(crate) fn num_cached_entries(&self) -> usize {
        match self {
            Self::FullAttention(m) => m.num_cached_entries(),
            Self::Rswa(m) => m.inner.num_cached_entries(),
            Self::SlidingWindow(m) => m.num_cached_entries(),
            Self::DFlashSlidingWindow(m) => m.inner.num_cached_entries(),
            Self::ChunkedLocal(m) => m.num_cached_entries(),
            Self::CircularBuffer(_) | Self::CrossAttention(_) => 0,
            Self::Mamba(m) => m.num_cached_entries(),
        }
    }

    pub(crate) fn estimate_cached_tokens(&self, pool: &BlockPool, req_id: ReqId) -> Option<usize> {
        match self {
            Self::FullAttention(m) => Some(m.estimate_cached_tokens(pool, req_id)),
            Self::Rswa(m) => Some(m.inner.estimate_cached_tokens(pool, req_id)),
            Self::SlidingWindow(m) => m.estimate_cached_tokens(pool, req_id),
            Self::DFlashSlidingWindow(m) => m.inner.estimate_cached_tokens(pool, req_id),
            Self::ChunkedLocal(m) => Some(m.estimate_cached_tokens(pool, req_id)),
            Self::CircularBuffer(_) | Self::CrossAttention(_) => None,
            Self::Mamba(m) => m.estimate_cached_tokens(pool, req_id),
        }
    }

    pub(crate) fn record_blocks_for_zeroing(
        &self,
        req_id: ReqId,
        start_token: usize,
        outputs: &mut StepOutputs,
    ) -> PyResult<()> {
        match self {
            Self::FullAttention(m) => m.record_blocks_for_zeroing(req_id, start_token, outputs),
            Self::Rswa(m) => m.inner.record_blocks_for_zeroing(req_id, start_token, outputs),
            Self::SlidingWindow(m) => m.record_blocks_for_zeroing(req_id, start_token, outputs),
            Self::DFlashSlidingWindow(m) => {
                m.inner.record_blocks_for_zeroing(req_id, start_token, outputs)
            }
            Self::ChunkedLocal(m) => m.record_blocks_for_zeroing(req_id, start_token, outputs),
            Self::CrossAttention(m) => m.record_blocks_for_zeroing(req_id, start_token, outputs),
            Self::CircularBuffer(_) | Self::Mamba(_) => Ok(()),
        }
    }

    pub(crate) fn new_step_starts(&mut self, pool: &mut BlockPool) -> PyResult<()> {
        if let Self::Mamba(m) = self {
            m.new_step_starts(pool)?;
        }
        Ok(())
    }

    pub(crate) fn on_prefix_cache_reset(&mut self) {
        if let Self::Mamba(m) = self {
            m.on_prefix_cache_reset();
        }
    }

    pub(crate) fn take_pending_prefill_checkpoints(&mut self) -> Option<PendingCheckpointGroup> {
        match self {
            Self::Mamba(m) => m.take_pending_prefill_checkpoints(),
            _ => None,
        }
    }

    pub(crate) fn finalize_partial_tail_offload(
        &mut self,
        req_id: ReqId,
        num_computed_tokens: usize,
        num_in_flight_tokens: usize,
    ) -> Option<(usize, u32, usize)> {
        match self {
            Self::Mamba(m) => {
                m.finalize_partial_tail_offload(req_id, num_computed_tokens, num_in_flight_tokens)
            }
            _ => None,
        }
    }
}
