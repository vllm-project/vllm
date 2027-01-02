// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Independent `CrossAttentionManager` implementation: allocates encoder-token
//! blocks with no prefix-caching state.

use rustc_hash::FxHashMap;

use crate::block_pool::BlockPool;
use crate::block_table::{BlockTable, ReqId};
use crate::error::{Result, bail_invalid_config, bail_invariant};
use crate::managers::{
    AllocCheckContext, CoordConfig, SingleTypeManager, StepOutputs, num_recyclable_blocks,
    record_table_blocks_for_zeroing,
};

pub(crate) struct CrossAttentionManager {
    group_id: usize,
    block_size: usize,
    max_admission_blocks: usize,
    req_to_blocks: FxHashMap<ReqId, BlockTable>,
}

impl CrossAttentionManager {
    pub(crate) fn new(
        group_id: usize,
        block_size: usize,
        max_admission_blocks: usize,
    ) -> Result<Self> {
        if block_size == 0 {
            bail_invalid_config!("group {group_id} block size must be positive");
        }
        Ok(Self {
            group_id,
            block_size,
            max_admission_blocks,
            req_to_blocks: FxHashMap::default(),
        })
    }
}

impl SingleTypeManager for CrossAttentionManager {
    fn block_size(&self) -> usize {
        self.block_size
    }

    fn max_admission_blocks(&self) -> usize {
        self.max_admission_blocks
    }

    fn is_cross_attention(&self) -> bool {
        true
    }

    fn get_num_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        _coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
        _computed_blocks: &BlockTable,
    ) -> Result<usize> {
        let held = p
            .req_id
            .and_then(|id| self.req_to_blocks.get(&id))
            .map_or(&[][..], BlockTable::as_slice);
        let uncapped = p.num_encoder_tokens.div_ceil(self.block_size).saturating_sub(held.len());
        if p.apply_admission_cap && self.max_admission_blocks > 0 {
            Ok(uncapped
                .min(self.max_admission_blocks.saturating_sub(num_recyclable_blocks(pool, held))))
        } else {
            Ok(uncapped)
        }
    }

    fn add_local_computed_blocks(
        &mut self,
        _pool: &mut BlockPool,
        _coord: &CoordConfig,
        _req_id: ReqId,
        computed: &BlockTable,
        _num_local_computed_tokens: usize,
        _num_external_computed_tokens: usize,
    ) -> Result<()> {
        if !computed.is_empty() {
            bail_invariant!("CrossAttentionManager cannot receive computed blocks");
        }
        Ok(())
    }

    fn allocate_external_computed_blocks(
        &mut self,
        _pool: &mut BlockPool,
        _outputs: &mut StepOutputs,
        _coord: &CoordConfig,
        _req_id: ReqId,
        _num_local_computed_tokens: usize,
        _num_external_computed_tokens: usize,
        _num_tokens_main_model: usize,
        _skip_zeroing: bool,
    ) -> Result<()> {
        Ok(())
    }

    fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        outputs: &mut StepOutputs,
        coord: &CoordConfig,
        req_id: ReqId,
        _request_id: &str,
        _num_tokens: usize,
        _num_tokens_main_model: usize,
        num_encoder_tokens: usize,
        _reachable_boundaries: &[usize],
    ) -> Result<Option<BlockTable>> {
        let table = self.req_to_blocks.entry(req_id).or_default();
        let count = num_encoder_tokens.div_ceil(self.block_size).saturating_sub(table.total_len());
        if count == 0 {
            return Ok(None);
        }
        let allocated = pool.allocate_n(count)?;
        if coord.needs_kv_cache_zeroing {
            outputs.extend_new_block_ids(self.group_id, &allocated);
        }
        table.extend_from_slice(&allocated);
        Ok(Some(BlockTable::from_tail(0, allocated)))
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId) -> BlockTable {
        self.req_to_blocks.remove(&req_id).unwrap_or_default()
    }

    fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        self.req_to_blocks.get(&req_id).map_or(&[], |t| t.blocks.as_slice())
    }

    fn record_blocks_for_zeroing(
        &self,
        req_id: ReqId,
        start_token: usize,
        outputs: &mut StepOutputs,
    ) -> Result<()> {
        if let Some(table) = self.req_to_blocks.get(&req_id) {
            record_table_blocks_for_zeroing(
                table,
                self.group_id,
                self.block_size,
                start_token,
                outputs,
            )?;
        }
        Ok(())
    }
}
