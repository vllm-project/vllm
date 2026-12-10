// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Independent `CircularBufferManager` implementation: stores at most a single
//! physical block per request (`FxHashMap<ReqId, u32>`), with no block table or
//! prefix-cache metadata.

use std::collections::hash_map::Entry;

use pyo3::exceptions::{PyAssertionError, PyValueError};
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

use crate::block_pool::BlockPool;
use crate::block_table::{BlockTable, ReqId};
use crate::managers::{AllocCheckContext, CoordConfig, SingleTypeManager, StepOutputs};

pub(crate) struct CircularBufferManager {
    block_size: usize,
    req_to_block: FxHashMap<ReqId, u32>,
}

impl CircularBufferManager {
    pub(crate) fn new(group_id: usize, block_size: usize) -> PyResult<Self> {
        if block_size == 0 {
            return Err(PyValueError::new_err(format!(
                "group {group_id} block size must be positive"
            )));
        }
        Ok(Self {
            block_size,
            req_to_block: FxHashMap::default(),
        })
    }
}

impl SingleTypeManager for CircularBufferManager {
    fn block_size(&self) -> usize {
        self.block_size
    }

    fn get_num_blocks_to_allocate(
        &self,
        _pool: &BlockPool,
        _coord: &CoordConfig,
        p: &AllocCheckContext<'_>,
    ) -> PyResult<usize> {
        Ok(usize::from(
            !p.req_id.is_some_and(|id| self.req_to_block.contains_key(&id)),
        ))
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
                "CircularBufferManager cannot receive computed blocks",
            ));
        }
        Ok(())
    }

    fn allocate_external_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        _outputs: &mut StepOutputs,
        _coord: &CoordConfig,
        req_id: ReqId,
        _num_local_computed_tokens: usize,
        _num_external_computed_tokens: usize,
        _num_tokens_main_model: usize,
        _skip_zeroing: bool,
    ) -> PyResult<()> {
        if let Entry::Vacant(e) = self.req_to_block.entry(req_id) {
            e.insert(pool.allocate()?);
        }
        Ok(())
    }

    fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        _outputs: &mut StepOutputs,
        _coord: &CoordConfig,
        req_id: ReqId,
        _request_id: &str,
        _num_tokens: usize,
        _num_tokens_main_model: usize,
        _num_encoder_tokens: usize,
    ) -> PyResult<Option<BlockTable>> {
        if let Entry::Vacant(e) = self.req_to_block.entry(req_id) {
            let block_id = pool.allocate()?;
            e.insert(block_id);
            Ok(Some(BlockTable::from_tail(0, vec![block_id])))
        } else {
            Ok(None)
        }
    }

    fn free(&mut self, pool: &mut BlockPool, req_id: ReqId) -> PyResult<()> {
        if let Some(block_id) = self.req_to_block.remove(&req_id) {
            pool.release_one(block_id)?;
        }
        Ok(())
    }

    fn pop_blocks_for_free(&mut self, req_id: ReqId, out: &mut Vec<u32>) {
        if let Some(block_id) = self.req_to_block.remove(&req_id) {
            out.push(block_id);
        }
    }

    fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        self.req_to_block.get(&req_id).map_or(&[], std::slice::from_ref)
    }

    fn record_blocks_for_zeroing(
        &self,
        _req_id: ReqId,
        _start_token: usize,
        _outputs: &mut StepOutputs,
    ) -> PyResult<()> {
        Ok(())
    }
}
