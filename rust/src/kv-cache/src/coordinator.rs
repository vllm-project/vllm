// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Internal `KVCacheCoordinator` mirroring `vllm/v1/core/kv_cache_coordinator.py`:
//! owns the unified `BlockPool` resource layer and a `Vec<SingleTypeManager>` of
//! independent per-policy managers, coordinating multi-group prefix-hit
//! reconciliation and two-phase block adoption without touching any policy's
//! private per-request state.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::block_pool::BlockPool;
use crate::block_table::{
    BlockHashSource, BlockTable, ReqId, ReqIdInterner, reusable_prefix_length,
};
use crate::error::{
    KVCacheError, Result, bail_invalid_argument, bail_invalid_config, bail_invariant,
};
use crate::managers::mamba::{MambaManager, PendingCheckpointGroup};
use crate::managers::{
    AllocCheckContext, CacheContext, CoordConfig, FreeContext, LookupKey, ManagerConfig,
    PrefixCacheManager, SingleTypeManager, StepOutputs, create_manager, num_recyclable_blocks,
    truncate_computed_table,
};

struct LookupGroup {
    key: LookupKey,
    representative_gid: usize,
    is_full_attention_family: bool,
    block_size: usize,
    group_ids: Vec<usize>,
}

pub struct CoordAllocCheck<'a> {
    pub req_id: Option<ReqId>,
    pub num_tokens: usize,
    pub num_tokens_main_model: usize,
    pub num_encoder_tokens: usize,
    pub total_computed_tokens: usize,
    pub num_local_computed_tokens: usize,
    pub computed_groups: &'a [BlockTable],
    pub prefill_end: usize,
    pub num_prompt_tokens: Option<usize>,
    pub apply_admission_cap: bool,
    pub reachable_boundaries: &'a [usize],
}

pub struct KVCacheCoordinator {
    pub(crate) config: CoordConfig,
    pub(crate) max_model_len: usize,
    pub pool: BlockPool,
    pub(crate) managers: Vec<Box<dyn SingleTypeManager>>,
    pub(crate) req_ids: ReqIdInterner,
    pub(crate) has_remove_skipped: bool,
    pub(crate) has_mamba_prefix_cached: bool,
    pub(crate) has_sparse_swa: bool,
    pub(crate) needs_prompt_metadata: bool,
    pub(crate) full_attention_group_id: Option<usize>,
    pub(crate) empty_groups: Vec<BlockTable>,
    lookup_groups: Vec<LookupGroup>,
    prefix_probe_group_ids: Vec<usize>,
    block_table_version: u64,
}

impl KVCacheCoordinator {
    pub fn new(
        num_blocks: usize,
        max_model_len: usize,
        scheduler_block_size: usize,
        hash_block_size: usize,
        num_hash_lookahead_tokens: usize,
        enable_caching: bool,
        enable_partial_hash_hits: bool,
        needs_kv_cache_zeroing: bool,
        track_metrics: bool,
        track_events: bool,
        retention_interval: Option<usize>,
        manager_configs: Vec<ManagerConfig>,
        lookup_group_ids: Option<Vec<Option<usize>>>,
    ) -> Result<Self> {
        if scheduler_block_size == 0
            || hash_block_size == 0
            || !scheduler_block_size.is_multiple_of(hash_block_size)
        {
            bail_invalid_config!(
                "scheduler and hash block sizes must be positive with hash dividing scheduler"
            );
        }

        let group_count = manager_configs.len();
        let has_sparse_swa = manager_configs
            .iter()
            .any(|c| matches!(c, ManagerConfig::SparseSlidingWindow { .. }));
        let has_remove_skipped = manager_configs.iter().any(|c| match c {
            ManagerConfig::FullAttention { .. }
            | ManagerConfig::CircularBuffer { .. }
            | ManagerConfig::CrossAttention { .. } => false,
            ManagerConfig::Rswa { .. }
            | ManagerConfig::SlidingWindow { .. }
            | ManagerConfig::DFlashSlidingWindow { .. }
            | ManagerConfig::SparseSlidingWindow { .. }
            | ManagerConfig::ChunkedLocal { .. }
            | ManagerConfig::Mamba { .. } => true,
        });
        if has_sparse_swa && enable_caching && retention_interval != Some(0) {
            bail_invalid_config!(
                "SparseSlidingWindowManager requires retention_interval == 0 when caching is enabled"
            );
        }
        let mut managers = Vec::with_capacity(group_count);
        for (group_id, cfg) in manager_configs.into_iter().enumerate() {
            let mgr = create_manager(group_id, cfg)?;
            if enable_caching
                && mgr.as_prefix_cache().is_some_and(PrefixCacheManager::is_prefix_cache_enabled)
                && !mgr.block_size().is_multiple_of(hash_block_size)
            {
                bail_invalid_config!(
                    "cacheable group {group_id} block size {} must be divisible by hash block size {hash_block_size}",
                    mgr.block_size()
                );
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
        if let Some(partition_ids) = lookup_group_ids {
            if partition_ids.len() != group_count {
                bail_invalid_config!(
                    "lookup_group_ids length {} does not match group count {group_count}",
                    partition_ids.len()
                );
            }
            let mut partition_to_slot: FxHashMap<usize, usize> = FxHashMap::default();
            for (gid, (mgr, part_opt)) in managers.iter().zip(partition_ids).enumerate() {
                let key_opt = mgr.as_prefix_cache().and_then(PrefixCacheManager::lookup_key);
                match (key_opt, part_opt) {
                    (Some(key), Some(part_id)) => {
                        if let Some(&slot) = partition_to_slot.get(&part_id) {
                            if lookup_groups[slot].key != key {
                                bail_invalid_config!(
                                    "incompatible lookup policies in lookup partition {part_id}"
                                );
                            }
                            lookup_groups[slot].group_ids.push(gid);
                        } else {
                            let slot = lookup_groups.len();
                            partition_to_slot.insert(part_id, slot);
                            lookup_groups.push(LookupGroup {
                                key,
                                representative_gid: gid,
                                is_full_attention_family: matches!(
                                    key,
                                    LookupKey::FullAttention(_)
                                ),
                                block_size: mgr.block_size(),
                                group_ids: vec![gid],
                            });
                        }
                    }
                    (None, None) => {}
                    _ => {
                        bail_invalid_config!(
                            "lookup_group_ids[{gid}] cacheability does not match manager policy"
                        );
                    }
                }
            }
        } else {
            for (gid, mgr) in managers.iter().enumerate() {
                let Some(key) = mgr.as_prefix_cache().and_then(PrefixCacheManager::lookup_key)
                else {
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

        let has_mamba_prefix_cached = managers
            .iter()
            .any(|m| m.as_mamba().is_some_and(MambaManager::is_prefix_cached));
        let needs_prompt_metadata = has_sparse_swa
            || retention_interval.is_some()
            || managers.iter().any(|m| {
                m.as_prefix_cache()
                    .is_some_and(|pc| pc.needs_prompt_metadata(enable_caching, hash_block_size))
            });

        let pool = BlockPool::new(
            num_blocks,
            group_count,
            enable_caching,
            track_metrics,
            track_events,
        )?;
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
            max_model_len,
            pool,
            managers,
            req_ids: ReqIdInterner::default(),
            has_remove_skipped,
            has_mamba_prefix_cached,
            has_sparse_swa,
            needs_prompt_metadata,
            full_attention_group_id,
            empty_groups,
            lookup_groups,
            prefix_probe_group_ids,
            block_table_version: 0,
        })
    }

    pub fn block_table_version(&self) -> u64 {
        self.block_table_version
    }

    fn bump_block_table_version(&mut self) {
        self.block_table_version = self.block_table_version.wrapping_add(1);
    }

    pub fn req_ids(&self) -> &ReqIdInterner {
        &self.req_ids
    }

    pub fn num_groups(&self) -> usize {
        self.managers.len()
    }

    pub fn full_attention_group_id(&self) -> Option<usize> {
        self.full_attention_group_id
    }

    pub fn empty_groups(&self) -> &[BlockTable] {
        &self.empty_groups
    }

    pub(crate) fn empty_group_tables(&self) -> Vec<BlockTable> {
        (0..self.managers.len()).map(|_| BlockTable::default()).collect()
    }

    fn validate_group_count(&self, len: usize) -> Result<()> {
        if len != self.managers.len() {
            bail_invalid_argument!(
                "KV cache engine requires {} block groups, got {len}",
                self.managers.len()
            );
        }
        Ok(())
    }

    pub(crate) fn compute_reachable_boundaries(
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

    pub fn find_longest_cache_hit(
        &self,
        block_hashes: &dyn BlockHashSource,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> Result<(Vec<BlockTable>, usize, usize)> {
        if !self.config.enable_caching || self.lookup_groups.is_empty() {
            return Ok((self.empty_group_tables(), 0, 0));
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
            return Ok((out, hit_len, 0));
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

        let mut fallback_buf = Vec::with_capacity(1);
        for lg in &self.lookup_groups {
            if !lg.is_full_attention_family {
                continue;
            }
            let num_blocks = hit_length.div_ceil(lg.block_size);
            let partial_hash_idx = (hit_length > 0 && !hit_length.is_multiple_of(lg.block_size))
                .then(|| self.config.token_hash_index(hit_length));
            for &gid in &lg.group_ids {
                if let Some(tbl) = &mut hit_blocks_by_group[gid] {
                    tbl.truncate(num_blocks);
                    if let Some(hash_idx) = partial_hash_idx
                        && !tbl.is_empty()
                        && let Some(last_bid) = tbl.get(tbl.total_len() - 1)
                        && last_bid != 0
                        && self.pool.is_block_unmaterialized(last_bid)
                        && block_hashes.lookup_groups(
                            &self.pool,
                            hash_idx,
                            &[gid],
                            &mut fallback_buf,
                        )?
                        && !self.pool.is_block_unmaterialized(fallback_buf[0])
                    {
                        let last_idx = tbl.total_len() - 1;
                        tbl.set(last_idx, fallback_buf[0])?;
                    }
                }
            }
        }

        let num_uncached = longest_hit_length.saturating_sub(hit_length);
        let groups = hit_blocks_by_group.into_iter().map(Option::unwrap_or_default).collect();
        Ok((groups, hit_length, num_uncached))
    }

    pub fn find_longest_cache_hit_per_group(
        &self,
        block_hashes: &dyn BlockHashSource,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> Result<(Vec<BlockTable>, Vec<usize>)> {
        let num_groups = self.managers.len();
        if !self.config.enable_caching || self.lookup_groups.is_empty() {
            return Ok((self.empty_group_tables(), vec![0; num_groups]));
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
        Ok((out, hit_lengths))
    }

    pub fn extend_cached_prefix(
        &self,
        block_hashes: &dyn BlockHashSource,
        num_tokens: usize,
        max_tokens: usize,
    ) -> Result<usize> {
        if !self.config.enable_caching || self.prefix_probe_group_ids.is_empty() {
            return Ok(num_tokens);
        }
        let hash_bs = self.config.hash_block_size;
        let max_blocks = block_hashes.len()?.min(max_tokens / hash_bs);
        let mut num_blocks = num_tokens / hash_bs;
        let mut scratch = Vec::with_capacity(self.prefix_probe_group_ids.len());
        while num_blocks < max_blocks {
            if !block_hashes.lookup_groups(
                &self.pool,
                num_blocks,
                &self.prefix_probe_group_ids,
                &mut scratch,
            )? {
                break;
            }
            num_blocks += 1;
        }
        Ok(num_blocks * hash_bs)
    }

    pub fn truncate_groups(
        &self,
        groups: &[BlockTable],
        num_computed_tokens: usize,
    ) -> Result<Vec<BlockTable>> {
        if groups.len() != self.managers.len() {
            bail_invalid_argument!("NativeBlockView group count must match engine group count");
        }
        let mut truncated = Vec::with_capacity(groups.len());
        for (mgr, group) in self.managers.iter().zip(groups) {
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
        Ok(truncated)
    }

    // -----------------------------------------------------------------------
    // Allocation / skip / caching / teardown coordination across managers
    // -----------------------------------------------------------------------

    pub fn has_unmaterialized_hit(
        &self,
        computed_groups: &[BlockTable],
        num_local_computed_tokens: usize,
    ) -> Result<bool> {
        self.validate_group_count(computed_groups.len())?;
        Ok(self.managers.iter().zip(computed_groups).any(|(mgr, tbl)| {
            mgr.has_unmaterialized_hit(&self.pool, tbl, num_local_computed_tokens)
        }))
    }

    pub fn defers_hit(&self, computed_groups: &[BlockTable]) -> Result<bool> {
        self.validate_group_count(computed_groups.len())?;
        Ok(self.managers.iter().zip(computed_groups).any(|(mgr, tbl)| mgr.defers_hit(tbl)))
    }

    pub fn num_recyclable_hit_blocks(&self, computed_groups: &[BlockTable]) -> Result<usize> {
        self.validate_group_count(computed_groups.len())?;
        Ok(self
            .managers
            .iter()
            .zip(computed_groups)
            .filter(|(mgr, _)| mgr.max_admission_blocks() > 0)
            .map(|(_, tbl)| num_recyclable_blocks(&self.pool, tbl.as_slice()))
            .sum())
    }

    pub fn get_num_blocks_to_allocate(&self, p: &CoordAllocCheck<'_>) -> Result<usize> {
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
                    reachable_boundaries: p.reachable_boundaries,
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
    ) -> Result<()> {
        if !self.has_remove_skipped {
            return Ok(());
        }
        for mgr in &mut self.managers {
            mgr.remove_skipped_blocks(
                &mut self.pool,
                &self.config,
                req_id,
                processed_tokens,
                num_prompt_tokens,
            )?;
        }
        self.bump_block_table_version();
        Ok(())
    }

    pub fn remove_skipped_blocks(
        &mut self,
        request_id: &str,
        processed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        if !self.has_remove_skipped {
            return Ok(());
        }
        let Some(req_id) = self.req_ids.get(request_id) else {
            return Ok(());
        };
        self.remove_skipped_blocks_by_id(req_id, processed_tokens, num_prompt_tokens)
    }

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
    ) -> Result<ReqId> {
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
                bail_invariant!("a running request cannot add prefix-cache hits");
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
        self.bump_block_table_version();
        Ok(req_id)
    }

    pub(crate) fn allocate_new_blocks(
        &mut self,
        outputs: &mut StepOutputs,
        req_id: Option<ReqId>,
        request_id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
        num_encoder_tokens: usize,
        reachable_boundaries: &[usize],
    ) -> Result<(ReqId, Option<Vec<BlockTable>>)> {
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
                reachable_boundaries,
            )? {
                new_groups.get_or_insert_with(|| {
                    (0..num_groups).map(|_| BlockTable::default()).collect()
                })[group_id] = tbl;
            }
        }
        self.bump_block_table_version();
        Ok((req_id, new_groups))
    }

    pub(crate) fn prepare_prefill_checkpoints(
        &mut self,
        outputs: &mut StepOutputs,
        req_id: ReqId,
        request_id: &str,
        block_hashes: Option<&dyn BlockHashSource>,
        total_computed_tokens: usize,
        num_tokens_main_model: usize,
        prefill_end: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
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
                    &self.pool,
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

    pub(crate) fn cache_blocks_by_id(
        &mut self,
        outputs: &mut StepOutputs,
        req_id: ReqId,
        request_id: &str,
        block_hashes: &dyn BlockHashSource,
        num_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        req_num_computed_tokens: usize,
    ) -> Result<()> {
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
        let event_checkpoint = self.pool.raw_events_len();
        for mgr in &mut self.managers {
            if let Some(pc) = mgr.as_prefix_cache_mut()
                && pc.is_prefix_cache_enabled()
                && let Err(err) = pc.cache_blocks(&mut self.pool, outputs, &self.config, &ctx)
            {
                self.pool.drop_stored_events_since(event_checkpoint);
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn cache_blocks(
        &mut self,
        outputs: &mut StepOutputs,
        request_id: &str,
        block_hashes: &dyn BlockHashSource,
        num_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        req_num_computed_tokens: usize,
    ) -> Result<()> {
        if !self.config.enable_caching || num_tokens == 0 {
            return Ok(());
        }
        let req_id = self
            .req_ids
            .get(request_id)
            .ok_or_else(|| KVCacheError::unknown_request(request_id))?;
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

    fn build_free_context<'a>(
        &self,
        req_id: ReqId,
        request_id: &'a str,
        block_hashes: Option<&'a dyn BlockHashSource>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> Result<FreeContext<'a>> {
        let hash_len = if self.has_mamba_prefix_cached {
            match block_hashes {
                Some(bh) => bh.len()?,
                None => 0,
            }
        } else {
            0
        };
        Ok(FreeContext {
            req_id,
            request_id,
            block_hashes,
            hash_len,
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        })
    }

    fn order_blocks_for_free(&self, tables: &[BlockTable]) -> Vec<u32> {
        let total: usize = tables.iter().map(|t| t.live_slice().len()).sum();
        let mut ordered = Vec::with_capacity(total);
        if !self.config.enable_caching || tables.len() <= 1 {
            for table in tables {
                ordered.extend(table.live_slice().iter().copied().rev());
            }
            return ordered;
        }
        // Matches HybridKVCacheCoordinator._order_blocks_for_free: evict later
        // token positions first across all groups. Strict `>` breaks ties in
        // favor of the first group, matching Python's `max(range(n), key=...)`.
        let mut base = 0;
        let mut best_live = tables[0].live_slice().len();
        for (i, table) in tables.iter().enumerate().skip(1) {
            let live = table.live_slice().len();
            if live > best_live {
                best_live = live;
                base = i;
            }
        }
        let base_table = &tables[base].blocks;
        let base_start = tables[base].first_live;
        let base_size = self.managers[base].block_size();
        let mut inserts: Vec<(usize, u32)> = Vec::new();
        for (group, table) in tables.iter().enumerate() {
            if group == base {
                continue;
            }
            let group_bs = self.managers[group].block_size();
            for i in table.first_live..table.blocks.len() {
                let bid = table.blocks[i];
                if bid != 0 {
                    inserts.push(((i + 1) * group_bs, bid));
                }
            }
        }
        // Stable descending sort by end-token position.
        inserts.sort_by_key(|&(end, _)| std::cmp::Reverse(end));

        let mut hi = base_table.len();
        for (end, block_id) in inserts {
            let lo = base_start.max(end / base_size);
            if lo < hi {
                ordered.extend(base_table[lo..hi].iter().copied().rev());
                hi = lo;
            }
            ordered.push(block_id);
        }
        ordered.extend(base_table[base_start..hi].iter().copied().rev());
        ordered
    }

    pub fn cache_retained_blocks(
        &mut self,
        request_id: &str,
        block_hashes: Option<&dyn BlockHashSource>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        if !self.config.enable_caching {
            return Ok(());
        }
        let Some(req_id) = self.req_ids.get(request_id) else {
            return Ok(());
        };
        let ctx = self.build_free_context(
            req_id,
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
            0,
            false,
        )?;
        for mgr in &mut self.managers {
            mgr.cache_retained_blocks(&mut self.pool, &self.config, &ctx)?;
        }
        Ok(())
    }

    pub fn free(
        &mut self,
        outputs: &mut StepOutputs,
        request_id: &str,
        block_hashes: Option<&dyn BlockHashSource>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> Result<()> {
        let ordered = self.pop_blocks_for_free(
            outputs,
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        )?;
        self.pool.release(ordered.into_iter())
    }

    pub fn pop_blocks_for_free(
        &mut self,
        outputs: &mut StepOutputs,
        request_id: &str,
        block_hashes: Option<&dyn BlockHashSource>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> Result<Vec<u32>> {
        let Some(req_id) = self.req_ids.get(request_id) else {
            return Ok(Vec::new());
        };
        let ctx = self.build_free_context(
            req_id,
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        )?;
        let event_checkpoint = self.pool.raw_events_len();
        let mut tables = Vec::with_capacity(self.managers.len());
        for mgr in &mut self.managers {
            if let Err(err) = mgr.cache_blocks_on_free(&mut self.pool, outputs, &self.config, &ctx)
            {
                self.pool.drop_stored_events_since(event_checkpoint);
                return Err(err);
            }
            tables.push(mgr.pop_blocks_for_free(req_id));
        }
        // Only unmap and recycle ReqId after all managers have succeeded.
        self.req_ids.remove(request_id);
        self.bump_block_table_version();
        Ok(self.order_blocks_for_free(&tables))
    }

    pub fn request_block_slices(
        &self,
        request_id: &str,
        expected_generation: Option<u64>,
    ) -> Option<Vec<&[u32]>> {
        let req_id = self.req_ids.get_checked(request_id, expected_generation)?;
        Some(self.managers.iter().map(|mgr| mgr.request_block_slice(req_id)).collect())
    }

    pub fn get_block_ids(
        &self,
        request_id: &str,
        expected_generation: Option<u64>,
    ) -> Vec<Vec<u32>> {
        let Some(req_id) = self.req_ids.get_checked(request_id, expected_generation) else {
            return (0..self.managers.len()).map(|_| Vec::new()).collect();
        };
        self.managers
            .iter()
            .map(|mgr| mgr.request_block_slice(req_id).to_vec())
            .collect()
    }

    pub fn request_unhashed_block_ids(
        &self,
        request_id: &str,
        include_nulls: bool,
        expected_generation: Option<u64>,
    ) -> Vec<Vec<u32>> {
        let Some(req_id) = self.req_ids.get_checked(request_id, expected_generation) else {
            return (0..self.managers.len()).map(|_| Vec::new()).collect();
        };
        self.managers
            .iter()
            .map(|mgr| {
                self.pool.filter_unhashed_blocks(mgr.request_block_slice(req_id), include_nulls)
            })
            .collect()
    }

    pub fn request_hashed_block_counts(
        &self,
        request_id: &str,
        expected_generation: Option<u64>,
    ) -> Vec<usize> {
        let Some(req_id) = self.req_ids.get_checked(request_id, expected_generation) else {
            return vec![0; self.managers.len()];
        };
        self.managers
            .iter()
            .map(|mgr| self.pool.count_hashed_blocks(mgr.request_block_slice(req_id)))
            .collect()
    }

    pub fn get_block_ids_from_token(&self, request_id: &str, start_token: usize) -> Vec<Vec<u32>> {
        let Some(req_id) = self.req_ids.get(request_id) else {
            return (0..self.managers.len()).map(|_| Vec::new()).collect();
        };
        self.managers
            .iter()
            .map(|mgr| {
                let slice = mgr.request_block_slice(req_id);
                let start_idx = if mgr.is_cross_attention() {
                    0
                } else {
                    (start_token / mgr.block_size()).min(slice.len())
                };
                slice[start_idx..].iter().copied().filter(|&id| id != 0).collect()
            })
            .collect()
    }

    pub fn get_block_ids_from_first_of(
        &self,
        request_id: &str,
        block_ids: &[Vec<u32>],
    ) -> Option<Vec<Vec<u32>>> {
        let req_id = self.req_ids.get(request_id)?;
        let mut first_token: Option<usize> = None;
        for (mgr, group_ids) in self.managers.iter().zip(block_ids.iter()) {
            if group_ids.is_empty() {
                continue;
            }
            let set =
                (group_ids.len() > 8).then(|| group_ids.iter().copied().collect::<FxHashSet<_>>());
            let slice = mgr.request_block_slice(req_id);
            for (idx, &bid) in slice.iter().enumerate() {
                if bid == 0 {
                    continue;
                }
                let matched = match &set {
                    Some(s) => s.contains(&bid),
                    None => group_ids.contains(&bid),
                };
                if !matched {
                    continue;
                }
                let token = if mgr.is_cross_attention() {
                    0
                } else {
                    idx * mgr.block_size()
                };
                if first_token.is_none_or(|t| token < t) {
                    first_token = Some(token);
                }
                break;
            }
        }
        first_token.map(|token| self.get_block_ids_from_token(request_id, token))
    }

    pub fn get_group_block_ids(
        &self,
        request_id: &str,
        group_id: usize,
        expected_generation: Option<u64>,
    ) -> Option<Vec<u32>> {
        let req_id = self.req_ids.get_checked(request_id, expected_generation)?;
        self.managers.get(group_id).map(|mgr| mgr.request_block_slice(req_id).to_vec())
    }

    pub fn get_num_cached_blocks(&self, request_id: &str, group_id: usize) -> Option<usize> {
        let req_id = self.req_ids.get(request_id)?;
        self.managers.get(group_id)?.as_prefix_cache()?.get_num_cached_blocks(req_id)
    }

    pub fn num_cached_entries(&self, group_id: usize) -> usize {
        self.managers
            .get(group_id)
            .and_then(|m| m.as_prefix_cache())
            .map_or(0, PrefixCacheManager::num_cached_entries)
    }

    pub fn estimate_cached_tokens(&self, request_id: &str) -> usize {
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

    pub fn record_blocks_for_zeroing(
        &self,
        outputs: &mut StepOutputs,
        request_id: &str,
        start_token: usize,
    ) -> Result<()> {
        if !self.config.needs_kv_cache_zeroing {
            return Ok(());
        }
        let req_id = self
            .req_ids
            .get(request_id)
            .ok_or_else(|| KVCacheError::unknown_request(request_id))?;
        for mgr in &self.managers {
            mgr.record_blocks_for_zeroing(req_id, start_token, outputs)?;
        }
        Ok(())
    }

    pub fn evict_uncomputed_blocks(&mut self, request_id: &str, num_computed_tokens: usize) {
        let Some(req_id) = self.req_ids.get(request_id) else {
            return;
        };
        let mut group_to_evict = Vec::new();
        for mgr in &self.managers {
            group_to_evict.clear();
            for &block_id in mgr.request_block_slice(req_id) {
                if block_id != 0
                    && self.pool.is_block_unmaterialized(block_id)
                    && self.pool.hash_num_tokens(block_id) > num_computed_tokens
                {
                    group_to_evict.push(block_id);
                }
            }
            group_to_evict.sort_unstable();
            group_to_evict.dedup();
            for &block_id in &group_to_evict {
                self.pool.maybe_evict_cached_block(block_id);
            }
        }
    }

    pub fn reset_prefix_cache(&mut self) -> bool {
        let reset = self.pool.reset_prefix_cache();
        if reset {
            for mgr in &mut self.managers {
                mgr.on_prefix_cache_reset();
            }
        }
        reset
    }

    pub fn new_step_starts(&mut self) -> Result<()> {
        self.pool.new_step_starts();
        for mgr in &mut self.managers {
            mgr.new_step_starts(&mut self.pool)?;
        }
        Ok(())
    }

    pub fn take_pending_prefill_checkpoints(&mut self) -> Vec<PendingCheckpointGroup> {
        self.managers
            .iter_mut()
            .filter_map(|m| m.as_mamba_mut()?.take_pending_prefill_checkpoints())
            .collect()
    }

    pub fn get_num_skipped_tokens(
        &self,
        group_id: usize,
        num_computed_tokens: usize,
    ) -> Result<i64> {
        let Some(mgr) = self.managers.get(group_id) else {
            bail_invalid_argument!(
                "group_id {group_id} out of range for {} groups",
                self.managers.len()
            );
        };
        Ok(mgr.num_skipped_tokens(num_computed_tokens))
    }

    pub fn finalize_partial_tail_offloads(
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
