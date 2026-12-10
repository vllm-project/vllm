// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Internal `KVCacheCoordinator` mirroring `vllm/v1/core/kv_cache_coordinator.py`:
//! owns the unified `BlockPool` resource layer and a `Vec<SingleTypeManager>` of
//! independent per-policy managers, coordinating multi-group prefix-hit
//! reconciliation and two-phase block adoption without touching any policy's
//! private per-request state.

use pyo3::exceptions::{PyAssertionError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes};

use crate::block_pool::BlockPool;
use crate::block_table::{
    BlockTable, NativeBlockView, ReqId, ReqIdInterner, pack_slices_to_pybytes,
    reusable_prefix_length, with_hash_slice,
};
use crate::managers::mamba::{MambaManager, PendingCheckpointGroup};
use crate::managers::{
    AllocCheckContext, CacheContext, CoordConfig, FreeContext, LookupKey, ManagerConfig,
    PrefixCacheManager, SingleTypeManager, StepOutputs, create_manager, truncate_computed_table,
};

struct LookupGroup {
    key: LookupKey,
    representative_gid: usize,
    is_full_attention_family: bool,
    block_size: usize,
    group_ids: Vec<usize>,
}

pub(crate) struct CoordAllocCheck<'a> {
    pub(crate) req_id: Option<ReqId>,
    pub(crate) num_tokens: usize,
    pub(crate) num_tokens_main_model: usize,
    pub(crate) num_encoder_tokens: usize,
    pub(crate) total_computed_tokens: usize,
    pub(crate) num_local_computed_tokens: usize,
    pub(crate) computed_groups: &'a [BlockTable],
    pub(crate) prefill_end: usize,
    pub(crate) num_prompt_tokens: Option<usize>,
    pub(crate) apply_admission_cap: bool,
}

pub(crate) struct KVCacheCoordinator {
    pub(crate) config: CoordConfig,
    pub(crate) pool: BlockPool,
    pub(crate) managers: Vec<Box<dyn SingleTypeManager>>,
    pub(crate) req_ids: ReqIdInterner,
    pub(crate) has_remove_skipped: bool,
    pub(crate) has_mamba_prefix_cached: bool,
    pub(crate) needs_prompt_metadata: bool,
    pub(crate) full_attention_group_id: Option<usize>,
    pub(crate) empty_groups: Vec<BlockTable>,
    lookup_groups: Vec<LookupGroup>,
    prefix_probe_group_ids: Vec<usize>,
}

impl KVCacheCoordinator {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        num_blocks: usize,
        scheduler_block_size: usize,
        hash_block_size: usize,
        num_hash_lookahead_tokens: usize,
        enable_caching: bool,
        enable_partial_hash_hits: bool,
        needs_kv_cache_zeroing: bool,
        track_metrics: bool,
        retention_interval: Option<usize>,
        manager_configs: Vec<ManagerConfig>,
    ) -> PyResult<Self> {
        if scheduler_block_size == 0
            || hash_block_size == 0
            || !scheduler_block_size.is_multiple_of(hash_block_size)
        {
            return Err(PyValueError::new_err(
                "scheduler and hash block sizes must be positive with hash dividing scheduler",
            ));
        }

        let group_count = manager_configs.len();
        let mut managers = Vec::with_capacity(group_count);
        for (group_id, cfg) in manager_configs.into_iter().enumerate() {
            let mgr = create_manager(group_id, cfg)?;
            if enable_caching
                && mgr.as_prefix_cache().is_some_and(PrefixCacheManager::is_prefix_cache_enabled)
                && !mgr.block_size().is_multiple_of(hash_block_size)
            {
                return Err(PyValueError::new_err(format!(
                    "cacheable group {group_id} block size {} must be divisible by hash block size {hash_block_size}",
                    mgr.block_size(),
                )));
            }
            managers.push(mgr);
        }

        let cache_hit_alignment_tokens = if group_count == 1 {
            managers[0].block_size()
        } else if enable_partial_hash_hits {
            hash_block_size
        } else {
            scheduler_block_size
        };

        let mut lookup_groups: Vec<LookupGroup> = Vec::new();
        for (gid, mgr) in managers.iter().enumerate() {
            let Some(key) = mgr.as_prefix_cache().and_then(PrefixCacheManager::lookup_key) else {
                continue;
            };
            if let Some(group) = lookup_groups.iter_mut().find(|g| g.key == key) {
                group.group_ids.push(gid);
            } else {
                lookup_groups.push(LookupGroup {
                    key,
                    representative_gid: gid,
                    is_full_attention_family: matches!(key, LookupKey::FullAttention(_)),
                    block_size: mgr.block_size(),
                    group_ids: vec![gid],
                });
            }
        }
        // Full-attention classes first: downward-closed left-to-right scan bounds
        // every subsequent group cleanly (matches HybridKVCacheCoordinator).
        lookup_groups.sort_by_key(|g| !g.is_full_attention_family);

        let full_attention_group_id = lookup_groups
            .first()
            .filter(|g| g.is_full_attention_family)
            .map(|g| g.group_ids[0]);

        let prefix_probe_group_ids = managers
            .iter()
            .enumerate()
            .filter_map(|(gid, mgr)| {
                matches!(
                    mgr.as_prefix_cache().and_then(PrefixCacheManager::lookup_key),
                    Some(LookupKey::FullAttention(bs)) if bs == hash_block_size
                )
                .then_some(gid)
            })
            .collect();

        let has_remove_skipped = managers.iter_mut().any(|m| m.as_skip_eviction_mut().is_some());
        let has_mamba_prefix_cached = managers
            .iter()
            .any(|m| m.as_mamba().is_some_and(MambaManager::is_prefix_cached));
        let needs_prompt_metadata = retention_interval.is_some()
            || managers.iter().any(|m| {
                m.as_prefix_cache()
                    .is_some_and(|pc| pc.needs_prompt_metadata(enable_caching, hash_block_size))
            });

        let pool = BlockPool::new(num_blocks, group_count, enable_caching, track_metrics)?;
        let empty_groups = (0..group_count).map(|_| BlockTable::default()).collect();
        let config = CoordConfig {
            scheduler_block_size,
            hash_block_size,
            cache_hit_alignment_tokens,
            num_hash_lookahead_tokens,
            enable_caching,
            enable_partial_hash_hits,
            needs_kv_cache_zeroing,
            retention_interval,
        };

        Ok(Self {
            config,
            pool,
            managers,
            req_ids: ReqIdInterner::default(),
            has_remove_skipped,
            has_mamba_prefix_cached,
            needs_prompt_metadata,
            full_attention_group_id,
            empty_groups,
            lookup_groups,
            prefix_probe_group_ids,
        })
    }

    pub(crate) fn empty_group_tables(&self) -> Vec<BlockTable> {
        (0..self.managers.len()).map(|_| BlockTable::default()).collect()
    }

    fn validate_group_count(&self, len: usize) -> PyResult<()> {
        if len != self.managers.len() {
            return Err(PyValueError::new_err(format!(
                "KV cache engine requires {} block groups, got {len}",
                self.managers.len(),
            )));
        }
        Ok(())
    }

    fn compute_reachable_boundaries(
        &self,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
    ) -> ([usize; 3], usize) {
        let mut out = [0usize; 3];
        let mut len = 0;
        if let Some(prompt_tokens) = num_prompt_tokens {
            out[len] =
                reusable_prefix_length(prompt_tokens, self.config.num_hash_lookahead_tokens, 1);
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

    // -----------------------------------------------------------------------
    // Prefix-cache lookup & hybrid reconciliation
    // -----------------------------------------------------------------------

    pub(crate) fn find_longest_cache_hit(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> PyResult<(NativeBlockView, usize, usize)> {
        if !self.config.enable_caching || self.lookup_groups.is_empty() {
            return Ok((NativeBlockView::new(self.empty_group_tables()), 0, 0));
        }
        let num_hashes = block_hashes.len()?;
        let num_groups = self.managers.len();
        let req_len = num_request_tokens.or(Some(max_cache_hit_length + 1));

        // Single lookup class fast path (Unitary / single cacheable class).
        if self.lookup_groups.len() == 1 {
            let lg = &self.lookup_groups[0];
            let effective_req_len = if num_groups == 1 {
                num_request_tokens
            } else {
                req_len
            };
            let (tables, hit_len) = self.managers[lg.representative_gid]
                .as_prefix_cache()
                .expect("lookup group representative is prefix-cacheable")
                .find_longest_cache_hit_groups(
                    &self.pool,
                    &self.config,
                    &lg.group_ids,
                    block_hashes,
                    max_cache_hit_length,
                    effective_req_len,
                    num_hashes,
                )?;
            let mut out = self.empty_group_tables();
            for (&gid, tbl) in lg.group_ids.iter().zip(tables) {
                out[gid] = tbl;
            }
            return Ok((NativeBlockView::new(out), hit_len, 0));
        }

        let mut hit_length = max_cache_hit_length;
        let mut longest_hit_length = 0usize;
        let mut hit_blocks_by_group: Vec<Option<BlockTable>> = vec![None; num_groups];
        let is_simple_hybrid =
            self.lookup_groups.len() == 2 && self.lookup_groups[0].is_full_attention_family;

        loop {
            let mut curr_hit_length = hit_length;
            for lg in &self.lookup_groups {
                let first_gid = lg.group_ids[0];
                if lg.is_full_attention_family && hit_blocks_by_group[first_gid].is_some() {
                    continue;
                }
                let (tables, new_hit_len) = self.managers[lg.representative_gid]
                    .as_prefix_cache()
                    .expect("lookup group representative is prefix-cacheable")
                    .find_longest_cache_hit_groups(
                        &self.pool,
                        &self.config,
                        &lg.group_ids,
                        block_hashes,
                        curr_hit_length,
                        req_len,
                        num_hashes,
                    )?;
                curr_hit_length = new_hit_len;
                for (&gid, tbl) in lg.group_ids.iter().zip(tables) {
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

        for lg in &self.lookup_groups {
            if !lg.is_full_attention_family {
                continue;
            }
            let num_blocks = hit_length.div_ceil(lg.block_size);
            for &gid in &lg.group_ids {
                if let Some(tbl) = &mut hit_blocks_by_group[gid] {
                    tbl.truncate(num_blocks);
                }
            }
        }

        let num_uncached = longest_hit_length.saturating_sub(hit_length);
        let groups = hit_blocks_by_group.into_iter().map(Option::unwrap_or_default).collect();
        Ok((NativeBlockView::new(groups), hit_length, num_uncached))
    }

    pub(crate) fn find_longest_cache_hit_per_group(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> PyResult<(NativeBlockView, Vec<usize>)> {
        let num_groups = self.managers.len();
        if !self.config.enable_caching || self.lookup_groups.is_empty() {
            return Ok((
                NativeBlockView::new(self.empty_group_tables()),
                vec![0; num_groups],
            ));
        }
        let num_hashes = block_hashes.len()?;
        let req_len = num_request_tokens.or(Some(max_cache_hit_length + 1));
        let mut out = self.empty_group_tables();
        let mut hit_lengths = vec![0usize; num_groups];

        for lg in &self.lookup_groups {
            let (tables, group_hit) = self.managers[lg.representative_gid]
                .as_prefix_cache()
                .expect("lookup group representative is prefix-cacheable")
                .find_longest_cache_hit_groups(
                    &self.pool,
                    &self.config,
                    &lg.group_ids,
                    block_hashes,
                    max_cache_hit_length,
                    req_len,
                    num_hashes,
                )?;
            for (&gid, tbl) in lg.group_ids.iter().zip(tables) {
                out[gid] = tbl;
                hit_lengths[gid] = group_hit;
            }
        }
        Ok((NativeBlockView::new(out), hit_lengths))
    }

    pub(crate) fn extend_cached_prefix(
        &self,
        block_hashes: &Bound<'_, PyAny>,
        num_tokens: usize,
        max_tokens: usize,
    ) -> PyResult<usize> {
        if !self.config.enable_caching || self.prefix_probe_group_ids.is_empty() {
            return Ok(num_tokens);
        }
        let hash_bs = self.config.hash_block_size;
        let max_blocks = block_hashes.len()?.min(max_tokens / hash_bs);
        let mut num_blocks = num_tokens / hash_bs;
        while num_blocks < max_blocks {
            let all_hit = with_hash_slice(block_hashes, num_blocks, |hash| {
                self.prefix_probe_group_ids
                    .iter()
                    .all(|&gid| self.pool.find_cached(hash, gid).is_some())
            })?;
            if !all_hit {
                break;
            }
            num_blocks += 1;
        }
        Ok(num_blocks * hash_bs)
    }

    pub(crate) fn truncate_view(
        &self,
        view: &NativeBlockView,
        num_computed_tokens: usize,
    ) -> PyResult<NativeBlockView> {
        if view.groups.len() != self.managers.len() {
            return Err(PyValueError::new_err(
                "NativeBlockView group count must match engine group count",
            ));
        }
        let mut truncated = Vec::with_capacity(view.groups.len());
        for (mgr, group) in self.managers.iter().zip(&view.groups) {
            let tbl = match mgr.as_prefix_cache() {
                Some(pc) => pc.truncate_computed(group, num_computed_tokens)?,
                None => truncate_computed_table(
                    group,
                    mgr.block_size(),
                    false,
                    false,
                    num_computed_tokens,
                )?,
            };
            truncated.push(tbl);
        }
        Ok(NativeBlockView::new(truncated))
    }

    // -----------------------------------------------------------------------
    // Allocation / skip / caching / teardown coordination across managers
    // -----------------------------------------------------------------------

    pub(crate) fn get_num_blocks_to_allocate(&self, p: &CoordAllocCheck<'_>) -> PyResult<usize> {
        self.validate_group_count(p.computed_groups.len())?;
        let pool_blocks = self.pool.num_blocks();
        let mut needed = 0usize;
        for (mgr, computed_blocks) in self.managers.iter().zip(p.computed_groups) {
            let group_needed = mgr.get_num_blocks_to_allocate(
                &self.pool,
                &self.config,
                &AllocCheckContext {
                    req_id: p.req_id,
                    num_tokens: p.num_tokens,
                    num_tokens_main_model: p.num_tokens_main_model,
                    num_encoder_tokens: p.num_encoder_tokens,
                    total_computed_tokens: p.total_computed_tokens,
                    num_local_computed_tokens: p.num_local_computed_tokens,
                    computed_blocks,
                    prefill_end: p.prefill_end,
                    num_prompt_tokens: p.num_prompt_tokens,
                    apply_admission_cap: p.apply_admission_cap,
                },
            )?;
            if group_needed > pool_blocks {
                return Ok(pool_blocks + 1);
            }
            needed += group_needed;
        }
        Ok(needed)
    }

    pub(crate) fn remove_skipped_blocks_by_id(
        &mut self,
        req_id: ReqId,
        processed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> PyResult<()> {
        if !self.has_remove_skipped {
            return Ok(());
        }
        for mgr in &mut self.managers {
            if let Some(evictor) = mgr.as_skip_eviction_mut() {
                evictor.remove_skipped_blocks(
                    &mut self.pool,
                    &self.config,
                    req_id,
                    processed_tokens,
                    num_prompt_tokens,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn remove_skipped_blocks(
        &mut self,
        request_id: &str,
        processed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> PyResult<()> {
        if !self.has_remove_skipped {
            return Ok(());
        }
        let Some(req_id) = self.req_ids.get(request_id) else {
            return Ok(());
        };
        self.remove_skipped_blocks_by_id(req_id, processed_tokens, num_prompt_tokens)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_new_computed_blocks(
        &mut self,
        outputs: &mut StepOutputs,
        req_id: Option<ReqId>,
        request_id: &str,
        computed_groups: Option<&[BlockTable]>,
        num_local_computed_tokens: usize,
        num_external_computed_tokens: usize,
        num_tokens_main_model: usize,
        skip_zeroing_group_ids: &[usize],
    ) -> PyResult<ReqId> {
        static EMPTY_TABLE: BlockTable = BlockTable {
            blocks: Vec::new(),
            first_live: 0,
        };
        if let Some(groups) = computed_groups {
            self.validate_group_count(groups.len())?;
        }
        if let Some(req_id) = req_id
            && self
                .managers
                .iter()
                .any(|m| m.as_prefix_cache().is_some_and(|pc| pc.has_cached_entry(req_id)))
        {
            if computed_groups.is_some_and(|groups| groups.iter().any(|g| !g.is_empty())) {
                return Err(PyAssertionError::new_err(
                    "a running request cannot add prefix-cache hits",
                ));
            }
            return Ok(req_id);
        }

        let req_id = req_id.unwrap_or_else(|| self.req_ids.intern(request_id));

        // Phase 1: touch every group's local cache hits before any external
        // allocation can evict a later group's blocks (issue #33775).
        for (group_id, mgr) in self.managers.iter_mut().enumerate() {
            let group = computed_groups.map_or(&EMPTY_TABLE, |g| &g[group_id]);
            mgr.add_local_computed_blocks(
                &mut self.pool,
                &self.config,
                req_id,
                group,
                num_local_computed_tokens,
                num_external_computed_tokens,
            )?;
        }

        // Phase 2: allocate external (KV-connector) computed blocks.
        if num_external_computed_tokens > 0 {
            for (group_id, mgr) in self.managers.iter_mut().enumerate() {
                mgr.allocate_external_computed_blocks(
                    &mut self.pool,
                    outputs,
                    &self.config,
                    req_id,
                    num_local_computed_tokens,
                    num_external_computed_tokens,
                    num_tokens_main_model,
                    skip_zeroing_group_ids.contains(&group_id),
                )?;
            }
        }
        Ok(req_id)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_new_blocks(
        &mut self,
        outputs: &mut StepOutputs,
        req_id: Option<ReqId>,
        request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        num_encoder_tokens: usize,
    ) -> PyResult<(ReqId, Option<Vec<BlockTable>>)> {
        let req_id = req_id.unwrap_or_else(|| self.req_ids.intern(request_id));
        let num_groups = self.managers.len();
        let mut new_groups: Option<Vec<BlockTable>> = None;

        for (group_id, mgr) in self.managers.iter_mut().enumerate() {
            if let Some(tbl) = mgr.allocate_new_blocks(
                &mut self.pool,
                outputs,
                &self.config,
                req_id,
                request_id,
                num_tokens,
                num_tokens_main_model,
                num_encoder_tokens,
            )? {
                new_groups.get_or_insert_with(|| {
                    (0..num_groups).map(|_| BlockTable::default()).collect()
                })[group_id] = tbl;
            }
        }
        Ok((req_id, new_groups))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_prefill_checkpoints(
        &mut self,
        outputs: &mut StepOutputs,
        req_id: ReqId,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        total_computed_tokens: usize,
        num_tokens_main_model: usize,
        prefill_end: usize,
        num_prompt_tokens: Option<usize>,
    ) -> PyResult<()> {
        for mgr in &mut self.managers {
            if let Some(mamba) = mgr.as_mamba_mut() {
                mamba.prepare_prefill_checkpoints(
                    &mut self.pool,
                    outputs,
                    &self.config,
                    req_id,
                    request_id,
                    block_hashes,
                    total_computed_tokens,
                    num_tokens_main_model,
                    prefill_end,
                    num_prompt_tokens,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn needs_caching(
        &self,
        req_id: ReqId,
        num_tokens_main_model: usize,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> bool {
        if !self.config.enable_caching || num_tokens_main_model == 0 {
            return false;
        }
        let num_groups = self.managers.len();
        let max_cacheable = self.config.get_num_cacheable_tokens(num_groups, num_tokens_main_model);
        self.managers.iter().any(|mgr| {
            mgr.as_prefix_cache().is_some_and(|pc| {
                pc.needs_caching(
                    &self.config,
                    num_groups,
                    req_id,
                    max_cacheable,
                    processed_computed_tokens,
                    num_prompt_tokens,
                )
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cache_blocks_by_id(
        &mut self,
        outputs: &mut StepOutputs,
        req_id: ReqId,
        request_id: &str,
        block_hashes: &Bound<'_, PyAny>,
        num_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        req_num_computed_tokens: usize,
    ) -> PyResult<()> {
        if !self.config.enable_caching || num_tokens == 0 {
            return Ok(());
        }
        let num_cacheable_tokens =
            self.config.get_num_cacheable_tokens(self.managers.len(), num_tokens);
        let hash_len = block_hashes.len()?;
        let effective_tokens = num_cacheable_tokens.min(hash_len * self.config.hash_block_size);
        let (boundaries_buf, boundaries_len) = if self.config.retention_interval.is_some() {
            self.compute_reachable_boundaries(num_prompt_tokens, shared_prefix_boundary)
        } else {
            ([0; 3], 0)
        };
        let ctx = CacheContext {
            req_id,
            request_id,
            block_hashes,
            hash_len,
            num_cacheable_tokens,
            effective_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            req_num_computed_tokens,
            reachable_boundaries: &boundaries_buf[..boundaries_len],
        };
        for mgr in &mut self.managers {
            if let Some(pc) = mgr.as_prefix_cache_mut()
                && pc.is_prefix_cache_enabled()
            {
                pc.cache_blocks(&mut self.pool, outputs, &self.config, &ctx)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cache_blocks(
        &mut self,
        outputs: &mut StepOutputs,
        request_id: &str,
        block_hashes: &Bound<'_, PyAny>,
        num_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        req_num_computed_tokens: usize,
    ) -> PyResult<()> {
        if !self.config.enable_caching || num_tokens == 0 {
            return Ok(());
        }
        let req_id = self.req_ids.get(request_id).ok_or_else(|| {
            PyKeyError::new_err(format!("request {request_id:?} has no allocated blocks"))
        })?;
        self.cache_blocks_by_id(
            outputs,
            req_id,
            request_id,
            block_hashes,
            num_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            req_num_computed_tokens,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_free(
        &mut self,
        outputs: &mut StepOutputs,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> PyResult<Option<ReqId>> {
        let Some(req_id) = self.req_ids.get(request_id) else {
            return Ok(None);
        };
        if self.has_mamba_prefix_cached {
            let hash_len = match block_hashes {
                Some(bh) => bh.len()?,
                None => 0,
            };
            let ctx = FreeContext {
                req_id,
                request_id,
                block_hashes,
                hash_len,
                processed_computed_tokens,
                num_prompt_tokens,
                shared_prefix_boundary,
                is_finished_normally,
            };
            for mgr in &mut self.managers {
                if let Some(mamba) = mgr.as_mamba_mut() {
                    mamba.on_free_before_release(&mut self.pool, &self.config, &ctx)?;
                }
            }
            if !outputs.pending_boundary_state_offloads.is_empty() {
                outputs.pending_boundary_state_offloads.retain(|entry| entry.0 != request_id);
            }
        }
        Ok(Some(req_id))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn free(
        &mut self,
        outputs: &mut StepOutputs,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> PyResult<()> {
        let Some(req_id) = self.prepare_free(
            outputs,
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        )?
        else {
            return Ok(());
        };
        for mgr in &mut self.managers {
            mgr.free(&mut self.pool, req_id)?;
        }
        // Only unmap and recycle ReqId after all managers have succeeded.
        self.req_ids.remove(request_id);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pop_blocks_for_free(
        &mut self,
        outputs: &mut StepOutputs,
        request_id: &str,
        block_hashes: Option<&Bound<'_, PyAny>>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> PyResult<Vec<u32>> {
        let Some(req_id) = self.prepare_free(
            outputs,
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        )?
        else {
            return Ok(Vec::new());
        };
        let mut popped = Vec::new();
        for mgr in &mut self.managers {
            mgr.pop_blocks_for_free(req_id, &mut popped);
        }
        // Only unmap and recycle ReqId after all managers have succeeded.
        self.req_ids.remove(request_id);
        Ok(popped)
    }

    pub(crate) fn export_request_blocks<'py>(
        &self,
        py: Python<'py>,
        request_id: &str,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>)> {
        let Some(req_id) = self.req_ids.get(request_id) else {
            return Ok((PyBytes::new(py, &[]), vec![0; self.managers.len()]));
        };
        let slices: Vec<&[u32]> =
            self.managers.iter().map(|mgr| mgr.request_block_slice(req_id)).collect();
        pack_slices_to_pybytes(py, &slices)
    }

    pub(crate) fn get_block_ids(&self, request_id: &str) -> Vec<Vec<u32>> {
        let Some(req_id) = self.req_ids.get(request_id) else {
            return (0..self.managers.len()).map(|_| Vec::new()).collect();
        };
        self.managers
            .iter()
            .map(|mgr| mgr.request_block_slice(req_id).to_vec())
            .collect()
    }

    pub(crate) fn get_group_block_ids(
        &self,
        request_id: &str,
        group_id: usize,
    ) -> Option<Vec<u32>> {
        let req_id = self.req_ids.get(request_id)?;
        self.managers.get(group_id).map(|mgr| mgr.request_block_slice(req_id).to_vec())
    }

    pub(crate) fn get_num_cached_blocks(&self, request_id: &str, group_id: usize) -> Option<usize> {
        let req_id = self.req_ids.get(request_id)?;
        self.managers.get(group_id)?.as_prefix_cache()?.get_num_cached_blocks(req_id)
    }

    pub(crate) fn num_cached_entries(&self, group_id: usize) -> usize {
        self.managers
            .get(group_id)
            .and_then(|m| m.as_prefix_cache())
            .map_or(0, PrefixCacheManager::num_cached_entries)
    }

    pub(crate) fn estimate_cached_tokens(&self, request_id: &str) -> usize {
        let Some(req_id) = self.req_ids.get(request_id) else {
            return 0;
        };
        let mut result: Option<usize> = None;
        for mgr in &self.managers {
            let Some(group_cached) = mgr
                .as_prefix_cache()
                .and_then(|pc| pc.estimate_cached_tokens(&self.pool, req_id))
            else {
                continue;
            };
            result = Some(match result {
                None => group_cached,
                Some(current) => current.min(group_cached),
            });
        }
        result.unwrap_or(0)
    }

    pub(crate) fn record_blocks_for_zeroing(
        &self,
        outputs: &mut StepOutputs,
        request_id: &str,
        start_token: usize,
    ) -> PyResult<()> {
        if !self.config.needs_kv_cache_zeroing {
            return Ok(());
        }
        let req_id = self
            .req_ids
            .get(request_id)
            .ok_or_else(|| PyKeyError::new_err(format!("request {request_id:?} has no blocks")))?;
        for mgr in &self.managers {
            mgr.record_blocks_for_zeroing(req_id, start_token, outputs)?;
        }
        Ok(())
    }

    pub(crate) fn reset_prefix_cache(&mut self) -> bool {
        let reset = self.pool.reset_prefix_cache();
        if reset {
            for mgr in &mut self.managers {
                if let Some(mamba) = mgr.as_mamba_mut() {
                    mamba.on_prefix_cache_reset();
                }
            }
        }
        reset
    }

    pub(crate) fn new_step_starts(&mut self) -> PyResult<()> {
        for mgr in &mut self.managers {
            if let Some(mamba) = mgr.as_mamba_mut() {
                mamba.new_step_starts(&mut self.pool)?;
            }
        }
        Ok(())
    }

    pub(crate) fn take_pending_prefill_checkpoints(&mut self) -> Vec<PendingCheckpointGroup> {
        self.managers
            .iter_mut()
            .filter_map(|m| m.as_mamba_mut()?.take_pending_prefill_checkpoints())
            .collect()
    }

    pub(crate) fn finalize_partial_tail_offloads(
        &mut self,
        request_id: &str,
        num_computed_tokens: usize,
        num_in_flight_tokens: usize,
    ) -> Vec<(usize, u32, usize)> {
        if !self.has_mamba_prefix_cached {
            return Vec::new();
        }
        let Some(req_id) = self.req_ids.get(request_id) else {
            return Vec::new();
        };
        self.managers
            .iter_mut()
            .filter_map(|mgr| {
                mgr.as_mamba_mut()?.finalize_partial_tail_offload(
                    req_id,
                    num_computed_tokens,
                    num_in_flight_tokens,
                )
            })
            .collect()
    }
}
