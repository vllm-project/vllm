// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Independent `CrossAttentionManager` implementation: allocates encoder-token
//! blocks with no prefix-caching state.

use pyo3::exceptions::{PyAssertionError, PyValueError};
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

use crate::block_pool::BlockPool;
use crate::block_table::{BlockTable, ReqId};
use crate::managers::{
    AllocCheckContext, CoordConfig, SingleTypeManager, StepOutputs, capped_required_blocks,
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
    ) -> PyResult<Self> {
        if block_size == 0 {
            return Err(PyValueError::new_err(format!(
                "group {group_id} block size must be positive"
            )));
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

    fn get_num_blocks_to_allocate(
        &self,
        _pool: &BlockPool,
        _coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
    ) -> PyResult<usize> {
        let table_len = p
            .req_id
            .and_then(|id| self.req_to_blocks.get(&id))
            .map_or(0, BlockTable::total_len);
        Ok(capped_required_blocks(
            self.block_size,
            self.max_admission_blocks,
            p.num_encoder_tokens,
            p.apply_admission_cap,
        )
        .saturating_sub(table_len))
    }

    fn add_local_computed_blocks(
        &mut self,
        _pool: &mut BlockPool,
        _coord: &CoordConfig,
        _req_id: ReqId,
        computed: &BlockTable,
        _num_local_computed_tokens: usize,
        _num_external_computed_tokens: usize,
    ) -> PyResult<()> {
        if !computed.is_empty() {
            return Err(PyAssertionError::new_err(
                "CrossAttentionManager cannot receive computed blocks",
            ));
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
    ) -> PyResult<()> {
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
    ) -> PyResult<Option<BlockTable>> {
        let table = self.req_to_blocks.entry(req_id).or_default();
        let count = num_encoder_tokens.div_ceil(self.block_size).saturating_sub(table.total_len());
        if count == 0 {
            return Ok(None);
        }
        let allocated = pool.allocate_n(count)?;
        if coord.needs_kv_cache_zeroing {
            outputs.new_attention_block_ids.extend_from_slice(&allocated);
        }
        table.extend_from_slice(&allocated);
        Ok(Some(BlockTable::from_tail(0, allocated)))
    }

    fn free(&mut self, pool: &mut BlockPool, req_id: ReqId) -> PyResult<()> {
        if let Some(table) = self.req_to_blocks.remove(&req_id) {
            pool.release(table.live_slice().iter().copied().rev())?;
        }
        Ok(())
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId, out: &mut Vec<u32>) {
        if let Some(table) = self.req_to_blocks.remove(&req_id) {
            out.extend_from_slice(table.live_slice());
        }
    }

    fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        self.req_to_blocks.get(&req_id).map_or(&[], |t| t.blocks.as_slice())
    }

    fn record_blocks_for_zeroing(
        &self,
        req_id: ReqId,
        start_token: usize,
        outputs: &mut StepOutputs,
    ) -> PyResult<()> {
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
