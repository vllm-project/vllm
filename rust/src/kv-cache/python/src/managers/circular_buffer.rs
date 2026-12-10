// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Independent `CircularBufferManager` implementation: stores at most a single
//! physical block per request (`FxHashMap<ReqId, u32>`), with no block table or
//! prefix-cache metadata.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

use crate::block_pool::BlockPool;
use crate::block_table::{BlockTable, ReqId};

pub(crate) struct CircularBufferManager {
    pub(crate) block_size: usize,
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

    pub(crate) fn get_num_blocks_to_allocate(&self, req_id: Option<ReqId>) -> usize {
        usize::from(!req_id.is_some_and(|id| self.req_to_block.contains_key(&id)))
    }

    pub(crate) fn allocate_external_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        req_id: ReqId,
    ) -> PyResult<()> {
        if let std::collections::hash_map::Entry::Vacant(e) = self.req_to_block.entry(req_id) {
            e.insert(pool.allocate()?);
        }
        Ok(())
    }

    pub(crate) fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        req_id: ReqId,
    ) -> PyResult<Option<BlockTable>> {
        if let std::collections::hash_map::Entry::Vacant(e) = self.req_to_block.entry(req_id) {
            let block_id = pool.allocate()?;
            e.insert(block_id);
            Ok(Some(BlockTable::from_tail(0, vec![block_id])))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn free(&mut self, pool: &mut BlockPool, req_id: ReqId) -> PyResult<()> {
        if let Some(block_id) = self.req_to_block.remove(&req_id) {
            pool.release_one(block_id)?;
        }
        Ok(())
    }

    pub(crate) fn pop_blocks_for_free(&mut self, req_id: ReqId, out: &mut Vec<u32>) {
        if let Some(block_id) = self.req_to_block.remove(&req_id) {
            out.push(block_id);
        }
    }

    pub(crate) fn request_block_slice(&self, req_id: ReqId) -> &[u32] {
        self.req_to_block.get(&req_id).map_or(&[], std::slice::from_ref)
    }
}
