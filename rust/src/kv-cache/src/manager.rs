// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Request lifecycle and scheduler-facing operations of the KV cache.

use crate::allocation::AllocRequest;
use crate::block_pool::{CacheKey, RawKVCacheEvent};
use crate::block_table::{BlockHashSource, BlockTable};
use crate::coordinator::KVCacheCoordinator;
use crate::error::{KVCacheError, Result};
use crate::managers::{
    AllocCheckContext, LookupKey, ManagerConfig, PendingCheckpointGroup, StepOutputs,
};

pub struct KVCacheConfig {
    pub num_blocks: usize,
    pub max_model_len: usize,
    pub scheduler_block_size: usize,
    pub hash_block_size: usize,
    pub num_hash_lookahead_tokens: usize,
    pub enable_caching: bool,
    pub enable_partial_hash_hits: bool,
    pub needs_kv_cache_zeroing: bool,
    pub track_metrics: bool,
    pub track_events: bool,
    pub retention_interval: Option<usize>,
    pub manager_configs: Vec<ManagerConfig>,
    pub lookup_group_ids: Option<Vec<Option<usize>>>,
}

pub struct KVCacheManager {
    pub(crate) coordinator: KVCacheCoordinator,
    pub(crate) outputs: StepOutputs,
    pub(crate) max_model_len: usize,
}

impl KVCacheManager {
    pub fn new(config: KVCacheConfig) -> Result<Self> {
        let max_model_len = config.max_model_len;
        let outputs = StepOutputs::with_groups(config.manager_configs.len());
        let coordinator = KVCacheCoordinator::new(config)?;
        Ok(Self {
            coordinator,
            outputs,
            max_model_len,
        })
    }

    pub fn get_request_remaining_blocks(
        &self,
        request: &impl AllocRequest,
        num_extra_tokens: usize,
    ) -> Result<usize> {
        let num_tokens = request.num_tokens()?;
        let full = num_tokens.min(self.max_model_len);
        let computed = request.num_computed_tokens()?;
        let prompt = request.num_prompt_tokens()?;
        let context = AllocCheckContext {
            req_id: self.coordinator.req_ids.get(request.request_id()?),
            num_tokens: full.saturating_add(num_extra_tokens).min(self.max_model_len),
            num_tokens_main_model: full,
            num_encoder_tokens: 0,
            total_computed_tokens: computed,
            num_local_computed_tokens: computed,
            prefill_end: prompt.max(num_tokens.saturating_sub(1)),
            num_prompt_tokens: Some(prompt),
            apply_admission_cap: true,
            reachable_boundaries: &[],
        };
        self.coordinator
            .get_num_blocks_to_allocate(&context, &self.coordinator.empty_groups)
    }

    pub fn state_checkpoint_alignment(&self) -> Option<usize> {
        let coord = &self.coordinator;
        coord.has_mamba_prefix_cached.then_some(coord.config.cache_hit_alignment_tokens)
    }

    pub fn find_longest_cache_hit(
        &self,
        block_hashes: &dyn BlockHashSource,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> Result<(Vec<BlockTable>, usize, usize)> {
        self.coordinator.find_longest_cache_hit(
            block_hashes,
            max_cache_hit_length,
            num_request_tokens,
        )
    }

    pub fn find_longest_cache_hit_per_group(
        &self,
        block_hashes: &dyn BlockHashSource,
        max_cache_hit_length: usize,
        num_request_tokens: Option<usize>,
    ) -> Result<(Vec<BlockTable>, Vec<usize>)> {
        self.coordinator.find_longest_cache_hit_per_group(
            block_hashes,
            max_cache_hit_length,
            num_request_tokens,
        )
    }

    /// None requests a reconciled lookup, including its normal cache events.
    pub fn find_connector_cache_hit(
        &self,
        block_hashes: &dyn BlockHashSource,
        max_cache_hit_length: usize,
        num_request_tokens: usize,
    ) -> Result<Option<(Vec<BlockTable>, usize, bool)>> {
        let coord = &self.coordinator;
        let Some(fa_group_id) = coord.full_attention_group_id else {
            return Ok(None);
        };
        if !coord.has_mamba_prefix_cached {
            return Ok(None);
        }
        let (groups, hits) = self.find_longest_cache_hit_per_group(
            block_hashes,
            max_cache_hit_length,
            Some(num_request_tokens),
        )?;
        let fa_hit = hits[fa_group_id];
        let mut diverged = false;
        for (hit, manager) in hits.into_iter().zip(&coord.managers) {
            if hit == fa_hit {
                continue;
            }
            // Only Mamba state can be supplied by the connector at the local boundary.
            let can_lag = match manager.lookup_key() {
                Some(LookupKey::Mamba(_)) => true,
                None => !manager.is_cross_attention(),
                _ => false,
            };
            if hit > fa_hit || !can_lag {
                return Ok(None);
            }
            diverged = true;
        }
        Ok(Some((groups, fa_hit, diverged)))
    }

    pub fn extend_cached_prefix(
        &self,
        block_hashes: &dyn BlockHashSource,
        num_tokens: usize,
        max_tokens: usize,
    ) -> Result<usize> {
        self.coordinator.extend_cached_prefix(block_hashes, num_tokens, max_tokens)
    }

    pub fn truncate_groups(
        &self,
        groups: &[BlockTable],
        num_computed_tokens: usize,
    ) -> Result<Vec<BlockTable>> {
        self.coordinator.truncate_groups(groups, num_computed_tokens)
    }

    pub fn defers_hit(&self, computed_groups: &[BlockTable]) -> Result<bool> {
        self.coordinator.defers_hit(computed_groups)
    }

    pub fn num_recyclable_hit_blocks(&self, computed_groups: &[BlockTable]) -> Result<usize> {
        self.coordinator.num_recyclable_hit_blocks(computed_groups)
    }

    pub fn remove_skipped_blocks(
        &mut self,
        request_id: &str,
        processed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        self.coordinator
            .remove_skipped_blocks(request_id, processed_tokens, num_prompt_tokens)
    }

    pub fn cache_blocks(
        &mut self,
        request_id: &str,
        block_hashes: &dyn BlockHashSource,
        num_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        req_num_computed_tokens: usize,
    ) -> Result<()> {
        let coord = &mut self.coordinator;
        if !coord.config.enable_caching || num_tokens == 0 {
            return Ok(());
        }
        let req_id = coord
            .req_ids
            .get(request_id)
            .ok_or_else(|| KVCacheError::unknown_request(request_id))?;
        coord.with_stored_events(|coord| {
            coord.cache_blocks_by_id(
                &mut self.outputs,
                req_id,
                request_id,
                block_hashes,
                num_tokens,
                num_prompt_tokens,
                shared_prefix_boundary,
                req_num_computed_tokens,
            )
        })
    }

    pub fn cache_retained_blocks(
        &mut self,
        request_id: &str,
        block_hashes: Option<&dyn BlockHashSource>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
    ) -> Result<()> {
        self.coordinator.cache_retained_blocks(
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
        )
    }

    pub fn free(
        &mut self,
        request_id: &str,
        block_hashes: Option<&dyn BlockHashSource>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> Result<()> {
        let ordered = self.pop_blocks_for_free(
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        )?;
        self.free_block_ids(ordered)
    }

    pub fn pop_blocks_for_free(
        &mut self,
        request_id: &str,
        block_hashes: Option<&dyn BlockHashSource>,
        processed_computed_tokens: usize,
        num_prompt_tokens: Option<usize>,
        shared_prefix_boundary: usize,
        is_finished_normally: bool,
    ) -> Result<Vec<u32>> {
        self.coordinator.pop_blocks_for_free(
            &mut self.outputs,
            request_id,
            block_hashes,
            processed_computed_tokens,
            num_prompt_tokens,
            shared_prefix_boundary,
            is_finished_normally,
        )
    }

    pub fn get_block_ids(&self, request_id: &str) -> Vec<Vec<u32>> {
        self.coordinator.get_block_ids(request_id)
    }

    pub fn get_block_ids_from_token(&self, request_id: &str, start_token: usize) -> Vec<Vec<u32>> {
        self.coordinator.get_block_ids_from_token(request_id, start_token)
    }

    pub fn get_block_ids_from_first_of(
        &self,
        request_id: &str,
        block_ids: &[Vec<u32>],
    ) -> Option<Vec<Vec<u32>>> {
        self.coordinator.get_block_ids_from_first_of(request_id, block_ids)
    }

    pub fn estimate_cached_tokens(&self, request_id: &str) -> usize {
        self.coordinator.estimate_cached_tokens(request_id)
    }

    pub fn record_blocks_for_zeroing(
        &mut self,
        request_id: &str,
        start_token: usize,
    ) -> Result<()> {
        self.coordinator
            .record_blocks_for_zeroing(&mut self.outputs, request_id, start_token)
    }

    pub fn evict_uncomputed_blocks(&mut self, request_id: &str, num_computed_tokens: usize) {
        self.coordinator.evict_uncomputed_blocks(request_id, num_computed_tokens)
    }

    pub fn reset_prefix_cache(&mut self, deferred_blocks: &[u32]) -> bool {
        self.coordinator.reset_prefix_cache(deferred_blocks)
    }

    pub fn new_step_starts(&mut self) -> Result<()> {
        self.coordinator.new_step_starts()
    }

    pub fn take_pending_prefill_checkpoints(&mut self) -> Vec<PendingCheckpointGroup> {
        self.coordinator.take_pending_prefill_checkpoints()
    }

    pub fn get_num_skipped_blocks(&self, num_computed_tokens: usize) -> Vec<usize> {
        self.coordinator.get_num_skipped_blocks(num_computed_tokens)
    }

    pub fn finalize_partial_tail_offloads(
        &mut self,
        request_id: &str,
        num_computed_tokens: usize,
        num_in_flight_tokens: usize,
    ) -> Vec<(usize, u32, usize)> {
        self.coordinator.finalize_partial_tail_offloads(
            request_id,
            num_computed_tokens,
            num_in_flight_tokens,
        )
    }

    pub fn take_new_block_ids(&mut self) -> Vec<u32> {
        self.outputs.take_new_block_ids()
    }

    pub fn take_pending_cow_copies(&mut self) -> Vec<(u32, u32)> {
        self.outputs.take_pending_cow_copies()
    }

    pub fn take_pending_boundary_state_offloads(&mut self) -> Vec<(String, usize, u32, usize)> {
        self.outputs.take_pending_boundary_state_offloads()
    }

    pub fn num_free_blocks(&self) -> usize {
        self.coordinator.pool.num_free_blocks()
    }

    pub fn usage(&self) -> f64 {
        self.coordinator.pool.usage()
    }

    pub fn free_block_ids(&mut self, block_ids: Vec<u32>) -> Result<()> {
        self.coordinator.pool.release(block_ids.into_iter())
    }

    pub fn touch_block_ids(&mut self, block_ids: &[u32]) -> Result<()> {
        self.coordinator.pool.touch(block_ids)
    }

    pub fn deprioritize_block_ids(&mut self, block_ids: &[u32]) -> Result<()> {
        self.coordinator.pool.deprioritize_cached(block_ids)
    }

    pub fn evict_blocks(&mut self, block_ids: Vec<u32>) -> Result<()> {
        self.coordinator.pool.evict(block_ids)
    }

    pub fn get_cached_block_id(&self, block_hash: &[u8], group_id: usize) -> Option<u32> {
        self.coordinator.pool.find_cached(block_hash, group_id)
    }

    pub fn is_block_unmaterialized(&self, block_id: u32) -> bool {
        self.coordinator.pool.is_block_unmaterialized(block_id)
    }

    pub fn get_block_ref_count(&self, block_id: u32) -> u32 {
        self.coordinator.pool.ref_count(block_id)
    }

    pub fn get_block_hash_info(
        &self,
        block_id: u32,
    ) -> Result<(Option<&CacheKey>, &[CacheKey], usize)> {
        self.coordinator.pool.block_hash_info(block_id)
    }

    pub fn next_free_block_id(&self, cursor: Option<u32>) -> Option<u32> {
        self.coordinator.pool.next_free_block_id(cursor)
    }

    pub fn take_metrics_ops(&mut self) -> Vec<(u8, u32)> {
        self.coordinator.pool.take_metrics_ops()
    }

    pub fn take_raw_events(&mut self) -> Vec<RawKVCacheEvent> {
        self.coordinator.pool.take_raw_events()
    }

    pub fn filter_unhashed_view(
        &self,
        groups: &[BlockTable],
        include_nulls: bool,
    ) -> Vec<Vec<u32>> {
        groups
            .iter()
            .map(|tbl| {
                let slice = if include_nulls {
                    tbl.as_slice()
                } else {
                    tbl.live_slice()
                };
                self.coordinator.pool.filter_unhashed_blocks(slice, include_nulls)
            })
            .collect()
    }

    pub fn count_hashed_view(&self, groups: &[BlockTable]) -> Vec<usize> {
        groups
            .iter()
            .map(|tbl| self.coordinator.pool.count_hashed_blocks(tbl.live_slice()))
            .collect()
    }

    pub fn unhashed_block_mask(&self, groups: &[BlockTable]) -> Vec<Vec<bool>> {
        groups
            .iter()
            .map(|tbl| self.coordinator.pool.unhashed_block_mask(tbl.as_slice()))
            .collect()
    }
}
