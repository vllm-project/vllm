// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Deterministic parent-first chain decomposition over `(key, parent)` graphs.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};

/// Not a slot: the end of a list of children.
const NONE: u32 = u32::MAX;

/// Block hashes in sequence order: `parent` precedes the first, and each block precedes the next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Chain {
    pub parent: Option<u64>,
    pub keys: Vec<u64>,
}

/// Returns the keys in `nodes` (`(key, parent)`) reachable from a root (`parent == None`),
/// ordered into maximal unbranched chains so that every chain comes after the chain holding
/// its parent. Deterministic: ordered by key, independent of input order.
pub(super) fn chains(nodes: &[(u64, Option<u64>)]) -> Vec<Chain> {
    let mut slot_of: FxHashMap<u64, u32> =
        FxHashMap::with_capacity_and_hasher(nodes.len(), Default::default());
    for (at, &(key, _)) in nodes.iter().enumerate() {
        let slot = u32::try_from(at)
            .ok()
            .filter(|&slot| slot != NONE)
            .expect("snapshot graph holds fewer than 2^32 - 1 blocks");
        slot_of.insert(key, slot);
    }

    let mut first_child = vec![NONE; nodes.len()];
    let mut next_sibling = vec![NONE; nodes.len()];
    let mut roots = Vec::new();
    for (at, &(_, parent)) in nodes.iter().enumerate() {
        let Some(parent) = parent else {
            roots.push(at as u32);
            continue;
        };
        if let Some(&parent_at) = slot_of.get(&parent) {
            next_sibling[at] = first_child[parent_at as usize];
            first_child[parent_at as usize] = at as u32;
        }
    }

    let key_at = |slot: u32| nodes[slot as usize].0;
    roots.sort_unstable_by_key(|&slot| key_at(slot));

    let mut result = Vec::new();
    let mut queue = VecDeque::from(roots);
    while let Some(start) = queue.pop_front() {
        let (first, parent) = nodes[start as usize];
        let mut keys = vec![first];
        let mut tail = start;
        let branches = loop {
            let child = first_child[tail as usize];
            if child != NONE && next_sibling[child as usize] == NONE {
                keys.push(nodes[child as usize].0);
                tail = child;
                continue;
            }
            let mut children = Vec::new();
            let mut next = child;
            while next != NONE {
                children.push(next);
                next = next_sibling[next as usize];
            }
            children.sort_unstable_by_key(|&slot| key_at(slot));
            break children;
        };
        result.push(Chain { parent, keys });
        queue.extend(branches);
    }
    result
}

/// Returns the subset of `keys` whose ancestor chain stays within `keys` all the way to a root.
pub(super) fn rooted_subset(
    keys: &FxHashSet<u64>,
    parent_of: impl Fn(u64) -> Option<Option<u64>>,
) -> FxHashSet<u64> {
    let mut state: FxHashMap<u64, bool> =
        FxHashMap::with_capacity_and_hasher(keys.len(), Default::default());
    let mut path = Vec::new();
    for &key in keys {
        if state.contains_key(&key) {
            continue;
        }
        path.clear();
        let mut cur = key;
        let reachable = loop {
            if let Some(&known) = state.get(&cur) {
                break known;
            }
            if !keys.contains(&cur) || path.contains(&cur) {
                break false;
            }
            path.push(cur);
            match parent_of(cur) {
                Some(None) => break true,
                Some(Some(parent)) => cur = parent,
                None => break false,
            }
        };
        for node in &path {
            state.insert(*node, reachable);
        }
    }
    state.into_iter().filter_map(|(key, ok)| ok.then_some(key)).collect()
}
