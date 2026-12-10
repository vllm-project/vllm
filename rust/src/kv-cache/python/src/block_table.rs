// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Shared block-table primitives, compact request-ID interning, zero-copy
//! worker export helpers, and Python hash-slice extraction.

use pyo3::exceptions::PyAssertionError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyList};
use rustc_hash::FxHashMap;

/// Compact copyable request identifier interned once at the engine boundary so
/// independent `SingleTypeManager` instances each own their own per-request
/// maps without cloning or re-hashing `request_id: String` across every group.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct ReqId(pub(crate) u32);

#[derive(Default)]
pub(crate) struct ReqIdInterner {
    str_to_id: FxHashMap<String, ReqId>,
    free_ids: Vec<u32>,
    next_id: u32,
}

impl ReqIdInterner {
    pub(crate) fn get(&self, request_id: &str) -> Option<ReqId> {
        self.str_to_id.get(request_id).copied()
    }

    pub(crate) fn intern(&mut self, request_id: &str) -> ReqId {
        if let Some(&id) = self.str_to_id.get(request_id) {
            return id;
        }
        let raw = self.free_ids.pop().unwrap_or_else(|| {
            let id = self.next_id;
            self.next_id = self.next_id.checked_add(1).expect("ReqId overflow");
            id
        });
        let id = ReqId(raw);
        self.str_to_id.insert(request_id.to_owned(), id);
        id
    }

    pub(crate) fn remove(&mut self, request_id: &str) -> Option<ReqId> {
        let id = self.str_to_id.remove(request_id)?;
        self.free_ids.push(id.0);
        Some(id)
    }

    pub(crate) fn contains(&self, request_id: &str) -> bool {
        self.str_to_id.contains_key(request_id)
    }

    pub(crate) fn len(&self) -> usize {
        self.str_to_id.len()
    }
}

pub(crate) fn reusable_prefix_length(
    num_tokens: usize,
    num_hash_lookahead_tokens: usize,
    alignment_tokens: usize,
) -> usize {
    let token_limit = num_tokens.saturating_sub(num_hash_lookahead_tokens.max(1));
    token_limit / alignment_tokens * alignment_tokens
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
}

pub(crate) fn pack_slices_to_pybytes<'py>(
    py: Python<'py>,
    slices: &[&[u32]],
) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>)> {
    let lens: Vec<usize> = slices.iter().map(|s| s.len()).collect();
    let total_elems: usize = lens.iter().sum();
    let total_bytes = total_elems * std::mem::size_of::<u32>();
    let raw = PyBytes::new_with(py, total_bytes, |buf| {
        let mut byte_offset = 0;
        for slice in slices {
            let group_bytes = std::mem::size_of_val(*slice);
            for (dst, &block_id) in
                buf[byte_offset..byte_offset + group_bytes].chunks_exact_mut(4).zip(*slice)
            {
                dst.copy_from_slice(&block_id.to_ne_bytes());
            }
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
        let slices: Vec<&[u32]> = self.groups.iter().map(|g| g.blocks.as_slice()).collect();
        pack_slices_to_pybytes(py, &slices)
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
