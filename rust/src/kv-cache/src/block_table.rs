// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Shared pure-Rust block-table primitives, compact request-ID interning, and
//! the `BlockHashSource` trait decoupling prefix lookup/caching from Python.

use rustc_hash::FxHashMap;

use crate::block_pool::BlockPool;
use crate::error::{Result, bail_invariant};

/// Compact copyable request identifier interned once at the engine boundary so
/// independent `SingleTypeManager` instances each own their own per-request
/// maps without cloning or re-hashing `request_id: String` across every group.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ReqId(pub(crate) u32);

#[derive(Default)]
pub struct ReqIdInterner {
    str_to_id: FxHashMap<String, ReqId>,
    free_ids: Vec<u32>,
    next_id: u32,
}

impl ReqIdInterner {
    pub fn get(&self, request_id: &str) -> Option<ReqId> {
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

    pub fn contains(&self, request_id: &str) -> bool {
        self.str_to_id.contains_key(request_id)
    }

    pub fn len(&self) -> usize {
        self.str_to_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.str_to_id.is_empty()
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
pub struct BlockTable {
    pub(crate) blocks: Vec<u32>,
    pub(crate) first_live: usize,
}

impl BlockTable {
    pub fn from_dense(blocks: Vec<u32>) -> Self {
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

    pub fn as_slice(&self) -> &[u32] {
        &self.blocks
    }

    pub fn total_len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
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

    pub(crate) fn set(&mut self, idx: usize, block_id: u32) -> Result<u32> {
        let total = self.blocks.len();
        let Some(slot) = self.blocks.get_mut(idx) else {
            bail_invariant!("block index {idx} out of bounds for table length {total}");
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

    pub fn live_slice(&self) -> &[u32] {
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

/// Policy-agnostic, object-safe view over a request's block-hash sequence.
/// Read-only prefix probes borrow hash bytes inside `lookup_groups` without
/// heap allocation, while cache insertion copies an owned key via `extract_boxed`.
// `len` is fallible for Python-backed sources, so a derived `is_empty` would be too.
#[allow(clippy::len_without_is_empty)]
pub trait BlockHashSource {
    fn len(&self) -> Result<usize>;

    /// Look up `self[hash_idx]` across every group in `group_ids` inside `pool`,
    /// writing matched block IDs into `out` and returning `true` iff all groups hit.
    fn lookup_groups(
        &self,
        pool: &BlockPool,
        hash_idx: usize,
        group_ids: &[usize],
        out: &mut Vec<u32>,
    ) -> Result<bool>;

    /// Copy `self[hash_idx]` into an owned key when inserting into the cache.
    fn extract_boxed(&self, hash_idx: usize) -> Result<Box<[u8]>>;
}
