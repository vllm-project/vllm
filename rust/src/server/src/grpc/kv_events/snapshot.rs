// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The blocks one rank holds across GPU and offloaded tiers, folded from its KV event
//! batches, and the snapshots of them.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use prost::Message as _;
use prost::encoding::{decode_varint, encode_varint};
use rustc_hash::{FxHashMap, FxHashSet};
use vllm_engine_core_client::kv_events::SequencedKvEventBatch;
use vllm_engine_core_client::protocol::kv_events::{
    BlockRemoved, BlockStored, ExternalBlockHash, ExtraKeyValue, KvCacheEvent,
};

use super::ledger::{chains, rooted_subset};
use super::{extra_key_to_proto, hash_to_proto, pb};

/// The medium of the device cache; mirrors `MEDIUM_GPU` in `vllm/distributed/kv_events.py`.
const DEVICE_MEDIUM: &str = "GPU";
/// Encoded size at which a snapshot response is sent. Arbitrary; gRPC's default limit is 4 MiB.
const RESPONSE_BYTES: usize = 1 << 20;
/// Maximum blocks and token ids in one snapshot `BlockStored` or `BlockRemoved`.
const STORE_BLOCKS: usize = 1024;
const STORE_TOKEN_IDS: usize = 1 << 16;
/// Event-carrying batches a recently evicted record is kept so late offload stores resolve it.
const RING_BATCHES: u64 = 64;
const MAX_RING_BLOCKS: usize = 65_536;
/// Default cap on tracked live block-scope entries and unique block records per rank.
const DEFAULT_MAX_BLOCKS: usize = 1_000_000;

/// Tier priority from highest (keep longest, export first) to lowest (shed first).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Tier {
    Gpu,
    Cpu,
    LocalStorage,
    Remote,
}

/// Where a block copy is held: `(medium, group_idx, locality, ownership)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Scope {
    medium: Option<String>,
    group_idx: Option<u32>,
    locality: Option<String>,
    ownership: Option<String>,
}

impl Scope {
    fn from_store(stored: &BlockStored) -> Self {
        Self {
            medium: stored.medium.clone(),
            group_idx: stored.group_idx,
            locality: stored.locality.clone(),
            ownership: stored.ownership.clone(),
        }
    }

    fn from_remove(removed: &BlockRemoved) -> Self {
        Self {
            medium: removed.medium.clone(),
            group_idx: removed.group_idx,
            locality: removed.locality.clone(),
            ownership: removed.ownership.clone(),
        }
    }

    fn teaching(group_idx: Option<u32>) -> Self {
        Self {
            medium: Some(DEVICE_MEDIUM.to_string()),
            group_idx,
            locality: None,
            ownership: None,
        }
    }

    fn medium_key(&self) -> &str {
        self.medium.as_deref().unwrap_or(DEVICE_MEDIUM)
    }

    fn tier(&self) -> Tier {
        if self.locality.as_deref().is_some_and(|l| l.eq_ignore_ascii_case("REMOTE")) {
            return Tier::Remote;
        }
        match self.medium.as_deref() {
            None | Some("GPU" | "gpu" | "DEVICE") => Tier::Gpu,
            Some("CPU" | "cpu" | "CPU_PINNED" | "CPU_TIER1") => Tier::Cpu,
            _ => Tier::LocalStorage,
        }
    }
}

/// Content metadata shared across all tiers holding the same block hash.
#[derive(Clone, PartialEq, Eq, Hash)]
struct BlockMeta {
    block_size: u32,
    lora_id: Option<i64>,
    lora_name: Option<String>,
    /// `None` when omitted by the store (e.g. offload events); `Some(keys)` when stated.
    extra_keys: Option<Vec<ExtraKeyValue>>,
    kv_cache_spec_kind: Option<String>,
    kv_cache_spec_sliding_window: Option<u32>,
}

impl BlockMeta {
    fn from_store(stored: &BlockStored, at: usize) -> Self {
        let extra_keys = stored
            .extra_keys
            .as_deref()
            .and_then(|entries| entries.get(at))
            .map(|entry| entry.clone().unwrap_or_default());
        Self {
            block_size: stored.block_size,
            lora_id: stored.lora_id,
            lora_name: stored.lora_name.clone(),
            extra_keys,
            kv_cache_spec_kind: stored.kv_cache_spec_kind.clone(),
            kv_cache_spec_sliding_window: stored.kv_cache_spec_sliding_window,
        }
    }

    fn to_empty_proto(&self, scope: &Scope, parent: Option<pb::BlockHash>) -> pb::BlockStored {
        pb::BlockStored {
            block_hashes: Vec::new(),
            parent_block_hash: parent,
            token_ids: Vec::new(),
            block_size: self.block_size,
            lora_id: self.lora_id,
            medium: scope.medium.clone(),
            lora_name: self.lora_name.clone(),
            extra_keys: Vec::new(),
            group_idx: scope.group_idx,
            kv_cache_spec_kind: self.kv_cache_spec_kind.clone(),
            kv_cache_spec_sliding_window: self.kv_cache_spec_sliding_window,
            locality: scope.locality.clone(),
            ownership: scope.ownership.clone(),
            session_id: None,
            lookahead_token_ids: Vec::new(),
            reuse_report: false,
        }
    }
}

/// Token ids as varints: most take two or three bytes.
#[derive(Clone, PartialEq, Eq)]
struct TokenIds(Box<[u8]>);

impl TokenIds {
    fn new(ids: &[u32]) -> Self {
        let mut bytes = Vec::new();
        ids.iter().for_each(|&id| encode_varint(id.into(), &mut bytes));
        Self(bytes.into())
    }

    fn to_vec(&self) -> Vec<u32> {
        let mut bytes = &*self.0;
        std::iter::from_fn(|| decode_varint(&mut bytes).ok())
            .map(|id| id as u32)
            .collect()
    }
}

/// Immutable payload of one block, shared across every tier that holds it.
struct BlockData {
    hash: ExternalBlockHash,
    token_ids: TokenIds,
    lookahead_token_ids: Option<TokenIds>,
    meta: Arc<BlockMeta>,
}

/// Per-hash state shared across all scopes.
struct Record {
    /// Full hash first observed for this 64-bit key (checked against digest collisions).
    hash: ExternalBlockHash,
    parent: Option<u64>,
    /// Present once a self-describing store taught this block's tokens.
    data: Option<Arc<BlockData>>,
    /// Live copies across all scopes.
    live: u32,
    /// Retained records whose `parent == Some(this_key)`.
    children: u32,
    /// Non-zero generation while sitting in the dead-record retention ring.
    death: u64,
    /// True if a digest suffix collision or conflicting inputs were seen for this key.
    conflict: bool,
}

/// Live copy counts held in one [`Scope`], with O(1) FIFO ordering for non-GPU shedding.
#[derive(Default)]
struct ScopeState {
    /// `key -> (copies, insert_generation)`.
    blocks: FxHashMap<u64, (u32, u64)>,
    /// Insertion log `(key, insert_generation)` for non-GPU FIFO shedding.
    order: VecDeque<(u64, u64)>,
}

impl ScopeState {
    fn insert(&mut self, key: u64, tier: Tier, generation: &mut u64) -> bool {
        if let Some((copies, _)) = self.blocks.get_mut(&key) {
            *copies = copies.saturating_add(1);
            return false;
        }
        *generation += 1;
        let g = *generation;
        self.blocks.insert(key, (1, g));
        if tier != Tier::Gpu {
            self.order.push_back((key, g));
        }
        true
    }

    /// Decrements copy count, returning `(decremented, entry_removed)`.
    fn remove_one(&mut self, key: u64) -> (bool, bool) {
        let Some((copies, _)) = self.blocks.get_mut(&key) else {
            return (false, false);
        };
        if *copies > 1 {
            *copies -= 1;
            return (true, false);
        }
        self.blocks.remove(&key);
        self.maybe_compact_order();
        (true, true)
    }

    /// Removes and returns the oldest entry `(key, copies)` for FIFO shedding.
    fn shed_oldest(&mut self) -> Option<(u64, u32)> {
        while let Some((key, g)) = self.order.pop_front() {
            if self.blocks.get(&key).is_some_and(|&(_, cur_g)| cur_g == g) {
                let (copies, _) = self.blocks.remove(&key).expect("checked present");
                return Some((key, copies));
            }
        }
        None
    }

    fn maybe_compact_order(&mut self) {
        if self.order.len() > 2 * self.blocks.len() + 64 {
            self.order
                .retain(|&(key, g)| self.blocks.get(&key).is_some_and(|&(_, cur_g)| cur_g == g));
        }
    }
}

/// Snapshot-time clone of one record (shares `BlockData` via `Arc`).
struct SnapshotRecord {
    hash: ExternalBlockHash,
    parent: Option<u64>,
    data: Option<Arc<BlockData>>,
    conflict: bool,
}

impl SnapshotRecord {
    fn is_buildable(&self) -> bool {
        self.data.is_some() && !self.conflict
    }
}

/// The blocks one rank holds across GPU and offloaded tiers, as of the batch before `next`.
pub(super) struct Blocks {
    records: FxHashMap<u64, Record>,
    scopes: BTreeMap<Scope, ScopeState>,
    group_kinds: BTreeMap<Option<u32>, String>,
    metas: Metas,
    /// Recently-evicted records `(key, death_generation, death_batch)`.
    ring: VecDeque<(u64, u64, u64)>,
    ring_len: usize,
    generation: u64,
    event_batches: u64,
    live_entries: usize,
    max_blocks: usize,
    next: u64,
    /// Every medium ever observed (always includes `"GPU"`).
    seen_media: BTreeSet<String>,
    /// Media whose state may be incomplete due to gaps, collisions, or cap shedding.
    dirty_media: BTreeSet<String>,
}

impl Default for Blocks {
    fn default() -> Self {
        Self::with_max_blocks(DEFAULT_MAX_BLOCKS)
    }
}

impl Blocks {
    pub(super) fn with_max_blocks(max_blocks: usize) -> Self {
        let mut seen_media = BTreeSet::new();
        seen_media.insert(DEVICE_MEDIUM.to_string());
        Self {
            records: FxHashMap::default(),
            scopes: BTreeMap::new(),
            group_kinds: BTreeMap::new(),
            metas: Metas::default(),
            ring: VecDeque::new(),
            ring_len: 0,
            generation: 0,
            event_batches: 0,
            live_entries: 0,
            max_blocks,
            next: 0,
            seen_media,
            dirty_media: BTreeSet::new(),
        }
    }

    /// Applies the next batch of the stream. One not numbered `next` follows lost batches;
    /// the first follows any the engine published before the server connected.
    pub fn apply(&mut self, sequenced: &SequencedKvEventBatch) {
        if sequenced.sequence_number != self.next {
            self.clear_all();
            self.dirty_media.extend(self.seen_media.iter().cloned());
        }
        if !sequenced.batch.events.is_empty() {
            self.event_batches += 1;
            for event in &sequenced.batch.events {
                match event {
                    KvCacheEvent::BlockStored(stored) => self.store(stored),
                    KvCacheEvent::BlockRemoved(removed) => self.remove(removed),
                    KvCacheEvent::AllBlocksCleared(cleared) => {
                        self.clear_medium(cleared.medium.as_deref());
                    }
                }
            }
            self.collect_ring();
        }
        self.next = sequenced.sequence_number + 1;
    }

    /// The stream items of a snapshot of the blocks held now, `snapshot_end` last. Taking it
    /// clones only lightweight indexes and `Arc` references under the lock; event building runs
    /// off the lock.
    pub fn snapshot(
        &self,
    ) -> impl Iterator<Item = pb::subscribe_kv_events_response::Item> + Send + use<> {
        use pb::subscribe_kv_events_response::Item;

        let records: FxHashMap<u64, SnapshotRecord> = self
            .records
            .iter()
            .map(|(&key, rec)| {
                (
                    key,
                    SnapshotRecord {
                        hash: rec.hash.clone(),
                        parent: rec.parent,
                        data: rec.data.clone(),
                        conflict: rec.conflict,
                    },
                )
            })
            .collect();
        let scopes: Vec<(Scope, Vec<(u64, u32)>)> = self
            .scopes
            .iter()
            .filter(|(_, state)| !state.blocks.is_empty())
            .map(|(scope, state)| {
                let entries =
                    state.blocks.iter().map(|(&key, &(copies, _))| (key, copies)).collect();
                (scope.clone(), entries)
            })
            .collect();
        let mut end = Some(pb::KvSnapshotEnd {
            next_sequence_number: self.next,
            complete: self.dirty_media.is_empty(),
        });

        let mut left = export_events(records, scopes).into_iter();
        std::iter::from_fn(move || {
            let mut events = Vec::new();
            let mut bytes = 0;
            while bytes < RESPONSE_BYTES
                && let Some(event) = left.next()
            {
                bytes += event.encoded_len();
                events.push(event);
            }
            Some(if events.is_empty() {
                Item::SnapshotEnd(end.take()?)
            } else {
                Item::SnapshotBlocks(pb::KvSnapshotBlocks { events })
            })
        })
    }

    fn clear_all(&mut self) {
        self.records.clear();
        self.scopes.clear();
        self.metas = Metas::default();
        self.ring.clear();
        self.ring_len = 0;
        self.live_entries = 0;
    }

    fn clear_medium(&mut self, medium: Option<&str>) {
        let target = medium.unwrap_or(DEVICE_MEDIUM);
        self.seen_media.insert(target.to_string());

        let matching: Vec<Scope> = self
            .scopes
            .keys()
            .filter(|scope| scope.medium_key() == target)
            .cloned()
            .collect();
        for scope in matching {
            if let Some(state) = self.scopes.remove(&scope) {
                self.live_entries -= state.blocks.len();
                for (key, (copies, _)) in state.blocks {
                    self.release_live(key, copies, true);
                }
            }
        }
        self.dirty_media.remove(target);
        if self.scopes.is_empty() && self.records.is_empty() {
            self.metas = Metas::default();
        }
    }

    fn store(&mut self, stored: &BlockStored) {
        if stored.reuse_report || stored.block_hashes.is_empty() {
            return;
        }
        if let Some(ref kind) = stored.kv_cache_spec_kind {
            self.group_kinds.entry(stored.group_idx).or_insert_with(|| kind.clone());
        }
        let known_kind = self.group_kinds.get(&stored.group_idx).map(String::as_str);
        let effective_kind = stored.kv_cache_spec_kind.as_deref().or(known_kind);
        if !is_tracked_kind(effective_kind) {
            return;
        }

        let scope = Scope::from_store(stored);
        let tier = scope.tier();
        let medium = scope.medium_key().to_string();
        self.seen_media.insert(medium.clone());

        let size = stored.block_size as usize;
        let is_full = size > 0 && stored.token_ids.len() == stored.block_hashes.len() * size;
        let is_placeholder = size == 0 && stored.token_ids.is_empty() && tier != Tier::Gpu;
        if !is_full && !is_placeholder {
            return;
        }

        if is_placeholder {
            for hash in &stored.block_hashes {
                let key = hash_key(hash);
                if self.records.get(&key).is_some_and(|rec| rec.hash != *hash) {
                    self.dirty_media.insert(medium.clone());
                    continue;
                }
                if !self.ensure_capacity(key, &scope, tier) {
                    self.dirty_media.insert(medium.clone());
                    continue;
                }
                self.records.entry(key).or_insert_with(|| Record {
                    hash: hash.clone(),
                    parent: None,
                    data: None,
                    live: 0,
                    children: 0,
                    death: 0,
                    conflict: false,
                });
                self.add_live(&scope, tier, key);
            }
            return;
        }

        // Check parent hash for digest-suffix collision before attaching any children.
        let mut parent_hash = stored.parent_block_hash.clone();
        if let Some(ref p_hash) = parent_hash {
            let p_key = hash_key(p_hash);
            if self.records.get(&p_key).is_some_and(|rec| rec.hash != *p_hash) {
                self.dirty_media.insert(medium);
                return;
            }
        }

        let mut of_store: Option<Arc<BlockMeta>> = None;
        let mut prev_extra: Option<&Option<Vec<ExtraKeyValue>>> = None;
        for (at, hash) in stored.block_hashes.iter().enumerate() {
            let key = hash_key(hash);
            if self.records.get(&key).is_some_and(|rec| rec.hash != *hash) {
                self.dirty_media.insert(medium);
                break;
            }
            let parent_key = parent_hash.as_ref().map(hash_key);
            if parent_key == Some(key) {
                self.dirty_media.insert(medium);
                break;
            }
            if !self.ensure_capacity(key, &scope, tier) {
                self.dirty_media.insert(medium);
                break;
            }

            let cur_extra = stored.extra_keys.as_deref().and_then(|e| e.get(at));
            let meta = match (&of_store, prev_extra) {
                (Some(meta), prev) if prev == cur_extra => meta.clone(),
                _ => self.metas.shared(BlockMeta::from_store(stored, at)),
            };
            of_store = Some(meta.clone());
            prev_extra = cur_extra;

            let token_ids = TokenIds::new(&stored.token_ids[at * size..][..size]);
            let lookahead = stored
                .lookahead_token_ids
                .as_deref()
                .and_then(|ids| ids.get(at))
                .map(|ids| TokenIds::new(ids));

            let needs_parent_link =
                self.upsert_record(key, hash, parent_key, token_ids, lookahead, meta, &medium);
            if needs_parent_link && let Some(ref p_hash) = parent_hash {
                let p_key = hash_key(p_hash);
                let parent_rec = self.records.entry(p_key).or_insert_with(|| Record {
                    hash: p_hash.clone(),
                    parent: None,
                    data: None,
                    live: 0,
                    children: 0,
                    death: 0,
                    conflict: false,
                });
                parent_rec.children = parent_rec.children.saturating_add(1);
            }

            self.add_live(&scope, tier, key);
            parent_hash = Some(hash.clone());
        }
    }

    /// Inserts or reconciles `records[key]`. Returns `true` if `parent_key`'s `children`
    /// counter should be incremented (first time `parent_key` is linked to this record).
    #[allow(clippy::too_many_arguments)]
    fn upsert_record(
        &mut self,
        key: u64,
        hash: &ExternalBlockHash,
        parent_key: Option<u64>,
        token_ids: TokenIds,
        lookahead_token_ids: Option<TokenIds>,
        meta: Arc<BlockMeta>,
        medium: &str,
    ) -> bool {
        if let Some(rec) = self.records.get_mut(&key) {
            match rec.data.clone() {
                None => {
                    rec.parent = parent_key;
                    rec.data = Some(Arc::new(BlockData {
                        hash: hash.clone(),
                        token_ids,
                        lookahead_token_ids,
                        meta,
                    }));
                    return parent_key.is_some();
                }
                Some(existing) => {
                    let core_matches = rec.parent == parent_key
                        && existing.token_ids == token_ids
                        && existing.meta.block_size == meta.block_size
                        && existing.meta.lora_id == meta.lora_id
                        && existing.meta.lora_name == meta.lora_name;
                    let extra_matches = match (&existing.meta.extra_keys, &meta.extra_keys) {
                        (Some(a), Some(b)) => a == b,
                        _ => true,
                    };
                    let lookahead_matches =
                        match (&existing.lookahead_token_ids, &lookahead_token_ids) {
                            (Some(a), Some(b)) => a == b,
                            _ => true,
                        };
                    if !core_matches || !extra_matches || !lookahead_matches {
                        rec.conflict = true;
                        self.dirty_media.insert(medium.to_string());
                        return false;
                    }
                    let upgrade_extra =
                        existing.meta.extra_keys.is_none() && meta.extra_keys.is_some();
                    let upgrade_lookahead =
                        existing.lookahead_token_ids.is_none() && lookahead_token_ids.is_some();
                    if upgrade_extra || upgrade_lookahead {
                        let new_meta = if upgrade_extra {
                            meta
                        } else {
                            existing.meta.clone()
                        };
                        let new_lookahead = if upgrade_lookahead {
                            lookahead_token_ids
                        } else {
                            existing.lookahead_token_ids.clone()
                        };
                        rec.data = Some(Arc::new(BlockData {
                            hash: existing.hash.clone(),
                            token_ids: existing.token_ids.clone(),
                            lookahead_token_ids: new_lookahead,
                            meta: new_meta,
                        }));
                    }
                    return false;
                }
            }
        }

        self.records.insert(
            key,
            Record {
                hash: hash.clone(),
                parent: parent_key,
                data: Some(Arc::new(BlockData {
                    hash: hash.clone(),
                    token_ids,
                    lookahead_token_ids,
                    meta,
                })),
                live: 0,
                children: 0,
                death: 0,
                conflict: false,
            },
        );
        parent_key.is_some()
    }

    fn remove(&mut self, removed: &BlockRemoved) {
        let scope = Scope::from_remove(removed);
        let medium = scope.medium_key().to_string();
        self.seen_media.insert(medium.clone());
        let Some(state) = self.scopes.get_mut(&scope) else {
            return;
        };
        let mut to_release = Vec::new();
        let mut collision = false;
        for hash in &removed.block_hashes {
            let key = hash_key(hash);
            if self.records.get(&key).is_some_and(|rec| rec.hash != *hash) {
                collision = true;
                continue;
            }
            let (decremented, entry_removed) = state.remove_one(key);
            if entry_removed {
                self.live_entries -= 1;
            }
            if decremented {
                to_release.push(key);
            }
        }
        if state.blocks.is_empty() {
            self.scopes.remove(&scope);
        }
        for key in to_release {
            self.release_live(key, 1, true);
        }
        if collision {
            self.dirty_media.insert(medium);
        }
    }

    fn add_live(&mut self, scope: &Scope, tier: Tier, key: u64) {
        let state = self.scopes.entry(scope.clone()).or_default();
        if state.insert(key, tier, &mut self.generation) {
            self.live_entries += 1;
        }
        if let Some(rec) = self.records.get_mut(&key) {
            rec.live = rec.live.saturating_add(1);
            if rec.death != 0 {
                rec.death = 0;
                self.ring_len -= 1;
            }
        }
    }

    fn release_live(&mut self, key: u64, count: u32, retain_in_ring: bool) {
        let Some(rec) = self.records.get_mut(&key) else {
            return;
        };
        rec.live = rec.live.saturating_sub(count);
        if rec.live == 0 {
            if retain_in_ring {
                self.generation += 1;
                rec.death = self.generation;
                self.ring.push_back((key, self.generation, self.event_batches));
                self.ring_len += 1;
            } else {
                self.drop_if_unused(key);
            }
        }
    }

    fn collect_ring(&mut self) {
        let oldest = self.event_batches.saturating_sub(RING_BATCHES);
        while let Some(&(_, _, batch)) = self.ring.front() {
            if batch > oldest && self.ring_len <= MAX_RING_BLOCKS {
                break;
            }
            self.pop_one_ring();
        }
        if self.ring.len() > 2 * self.ring_len + 1024 {
            self.ring.retain(|&(key, death_gen, _)| {
                self.records.get(&key).is_some_and(|rec| rec.death == death_gen)
            });
        }
    }

    fn pop_one_ring(&mut self) -> bool {
        while let Some((key, death_gen, _)) = self.ring.pop_front() {
            let Some(rec) = self.records.get_mut(&key) else {
                continue;
            };
            if rec.death != death_gen {
                continue;
            }
            rec.death = 0;
            self.ring_len -= 1;
            self.drop_if_unused(key);
            return true;
        }
        false
    }

    fn drop_if_unused(&mut self, mut key: u64) {
        loop {
            let should_drop = self
                .records
                .get(&key)
                .is_some_and(|rec| rec.live == 0 && rec.children == 0 && rec.death == 0);
            if !should_drop {
                return;
            }
            let Some(rec) = self.records.remove(&key) else {
                return;
            };
            let Some(parent) = rec.parent else {
                return;
            };
            let Some(parent_rec) = self.records.get_mut(&parent) else {
                return;
            };
            parent_rec.children = parent_rec.children.saturating_sub(1);
            key = parent;
        }
    }

    /// Ensures room for `(scope, key)` within `max_blocks`, shedding dead ring entries first
    /// and then oldest entries from lowest tiers (`Remote -> LocalStorage -> Cpu`), never
    /// shedding `Gpu`.
    fn ensure_capacity(&mut self, key: u64, scope: &Scope, incoming_tier: Tier) -> bool {
        let already_in_scope =
            self.scopes.get(scope).is_some_and(|state| state.blocks.contains_key(&key));
        let already_recorded = self.records.contains_key(&key);

        let needs_entry = !already_in_scope;
        let needs_record = !already_recorded;
        if (!needs_entry || self.live_entries < self.max_blocks)
            && (!needs_record || self.records.len() < self.max_blocks)
        {
            return true;
        }

        // First reclaim dead ring entries (no live loss, does not mark anything dirty).
        while needs_record && self.records.len() >= self.max_blocks && self.ring_len > 0 {
            if !self.pop_one_ring() {
                break;
            }
        }

        // Next shed oldest entries from lowest eligible tiers until within cap.
        while (needs_entry && self.live_entries >= self.max_blocks)
            || (needs_record && self.records.len() >= self.max_blocks)
        {
            if !self.shed_lowest_tier(incoming_tier) {
                return false;
            }
        }
        true
    }

    /// Sheds one oldest entry from the lowest tier strictly below `incoming_tier` (or equal
    /// when `incoming_tier != Tier::Gpu`). Never sheds `Tier::Gpu`.
    fn shed_lowest_tier(&mut self, incoming_tier: Tier) -> bool {
        let min_shed_tier = match incoming_tier {
            Tier::Gpu => Tier::Cpu,
            other => other,
        };
        let target_scope = self
            .scopes
            .iter()
            .filter(|(scope, state)| !state.blocks.is_empty() && scope.tier() >= min_shed_tier)
            .max_by_key(|(scope, _)| scope.tier())
            .map(|(scope, _)| scope.clone());
        let Some(scope) = target_scope else {
            return false;
        };
        let shed = self.scopes.get_mut(&scope).and_then(ScopeState::shed_oldest);
        let Some((key, copies)) = shed else {
            return false;
        };
        self.live_entries -= 1;
        if self.scopes.get(&scope).is_some_and(|state| state.blocks.is_empty()) {
            self.scopes.remove(&scope);
        }
        self.dirty_media.insert(scope.medium_key().to_string());
        self.release_live(key, copies, false);
        true
    }
}

/// Full-attention cache groups form contiguous prefix chains; non-full-attention groups
/// (such as `mamba` and `sliding_window`) mask or recycle blocks so their blocks cannot be
/// chained back to a root. Mirrors `KVCacheSpecKind` in `vllm/v1/kv_cache_interface.py`.
fn is_tracked_kind(kind: Option<&str>) -> bool {
    matches!(
        kind,
        None | Some("full_attention" | "mla_attention" | "sink_full_attention")
    )
}

/// A hash as a ledger key. A digest is keyed by its low 64 bits, the integer the engine
/// publishes for it by default.
fn hash_key(hash: &ExternalBlockHash) -> u64 {
    match hash {
        ExternalBlockHash::Unsigned(value) => *value,
        ExternalBlockHash::Signed(value) => value.cast_unsigned(),
        ExternalBlockHash::Digest(digest) => {
            let low = &digest[digest.len().saturating_sub(8)..];
            low.iter().fold(0, |key, &byte| key << 8 | u64::from(byte))
        }
    }
}

/// Deduplicates [`BlockMeta`] across held blocks.
#[derive(Default)]
struct Metas {
    by_meta: FxHashSet<Arc<BlockMeta>>,
    sweep_at: usize,
}

impl Metas {
    fn shared(&mut self, meta: BlockMeta) -> Arc<BlockMeta> {
        if let Some(existing) = self.by_meta.get(&meta) {
            return existing.clone();
        }
        if self.by_meta.len() >= self.sweep_at {
            self.by_meta.retain(|meta| Arc::strong_count(meta) > 1);
            self.sweep_at = (2 * self.by_meta.len()).max(64);
        }
        let meta = Arc::new(meta);
        self.by_meta.insert(meta.clone());
        meta
    }
}

type ScopeEntries = (Scope, Vec<(u64, u32)>);

/// Two-pass export of all live scopes, grouped by `group_idx`:
/// - Pass 1 (parents first, always with `token_ids`): teaches any evicted ancestor needed by
///   offloaded descendants in `GPU` scope, then emits every live G1/G2/G3/G4 block.
/// - Pass 2: emits `BlockRemoved` in `GPU` scope for the taught evicted ancestors.
fn export_events(
    records: FxHashMap<u64, SnapshotRecord>,
    mut scopes: Vec<ScopeEntries>,
) -> Vec<pb::KvCacheEvent> {
    scopes.sort_by(|(a, _), (b, _)| (a.group_idx, a.tier(), a).cmp(&(b.group_idx, b.tier(), b)));

    let mut by_group: BTreeMap<Option<u32>, Vec<ScopeEntries>> = BTreeMap::new();
    for entry in scopes {
        by_group.entry(entry.0.group_idx).or_default().push(entry);
    }

    let mut out = Vec::new();
    for (group_idx, group_scopes) in by_group {
        export_group(&records, group_idx, group_scopes, &mut out);
    }
    out
}

fn export_group(
    records: &FxHashMap<u64, SnapshotRecord>,
    group_idx: Option<u32>,
    group_scopes: Vec<ScopeEntries>,
    out: &mut Vec<pb::KvCacheEvent>,
) {
    // Map each buildable live block in this group to its `(scope_idx, copies)` list.
    // G1 (GPU) scopes keep only blocks rooted within that same G1 scope.
    let mut live_by_key: FxHashMap<u64, Vec<(usize, u32)>> = FxHashMap::default();
    for (scope_idx, (scope, entries)) in group_scopes.iter().enumerate() {
        let buildable: Vec<(u64, u32)> = entries
            .iter()
            .copied()
            .filter(|&(key, _)| records.get(&key).is_some_and(SnapshotRecord::is_buildable))
            .collect();
        if scope.tier() == Tier::Gpu {
            let key_set: FxHashSet<u64> = buildable.iter().map(|&(k, _)| k).collect();
            let rooted = rooted_subset(&key_set, |k| records.get(&k).map(|r| r.parent));
            for (key, copies) in buildable {
                if rooted.contains(&key) {
                    live_by_key.entry(key).or_default().push((scope_idx, copies));
                }
            }
        } else {
            for (key, copies) in buildable {
                live_by_key.entry(key).or_default().push((scope_idx, copies));
            }
        }
    }
    if live_by_key.is_empty() {
        return;
    }

    // Walk up from every live key to find rooted keys and any dead ancestors needed to
    // chain offloaded blocks back to a root.
    let mut rooted_nodes: FxHashSet<u64> = FxHashSet::default();
    let mut dead_ancestors: FxHashSet<u64> = FxHashSet::default();
    let mut unrooted_live: Vec<u64> = Vec::new();
    let mut path = Vec::new();

    for &key in live_by_key.keys() {
        if rooted_nodes.contains(&key) {
            continue;
        }
        path.clear();
        let mut cur = key;
        let reaches_root = loop {
            if rooted_nodes.contains(&cur) {
                break true;
            }
            if path.contains(&cur) {
                break false;
            }
            let Some(rec) = records.get(&cur) else {
                break false;
            };
            if !rec.is_buildable() {
                break false;
            }
            path.push(cur);
            match rec.parent {
                None => break true,
                Some(parent) => cur = parent,
            }
        };
        if reaches_root {
            for &node in &path {
                rooted_nodes.insert(node);
                if !live_by_key.contains_key(&node) {
                    dead_ancestors.insert(node);
                }
            }
        } else {
            unrooted_live.push(key);
        }
    }

    let teaching_scope = Scope::teaching(group_idx);
    let mut taught_dead: Vec<u64> = Vec::new();

    // Pass 1a: rooted graph in deterministic parents-first chains.
    if !rooted_nodes.is_empty() {
        let graph: Vec<(u64, Option<u64>)> =
            rooted_nodes.iter().map(|&key| (key, records[&key].parent)).collect();
        for chain in chains(&graph) {
            let mut parent = chain
                .parent
                .and_then(|p| records.get(&p))
                .map(|r| hash_to_proto(r.hash.clone()));

            let mut idx = 0;
            while idx < chain.keys.len() {
                let first_key = chain.keys[idx];
                if dead_ancestors.contains(&first_key) {
                    let start = idx;
                    while idx < chain.keys.len() && dead_ancestors.contains(&chain.keys[idx]) {
                        taught_dead.push(chain.keys[idx]);
                        idx += 1;
                    }
                    emit_segment(
                        records,
                        &teaching_scope,
                        parent.clone(),
                        &chain.keys[start..idx],
                        |_| 1,
                        out,
                    );
                } else {
                    let scope_set: Vec<usize> =
                        live_by_key[&first_key].iter().map(|&(s, _)| s).collect();
                    let start = idx;
                    idx += 1;
                    while idx < chain.keys.len()
                        && !dead_ancestors.contains(&chain.keys[idx])
                        && live_by_key[&chain.keys[idx]].len() == scope_set.len()
                        && live_by_key[&chain.keys[idx]]
                            .iter()
                            .map(|&(s, _)| s)
                            .eq(scope_set.iter().copied())
                    {
                        idx += 1;
                    }
                    let segment = &chain.keys[start..idx];
                    for &scope_idx in &scope_set {
                        let scope = &group_scopes[scope_idx].0;
                        emit_segment(
                            records,
                            scope,
                            parent.clone(),
                            segment,
                            |k| {
                                live_by_key[&k]
                                    .iter()
                                    .find_map(|&(s, c)| (s == scope_idx).then_some(c))
                                    .unwrap_or(1)
                            },
                            out,
                        );
                    }
                }
                let last_key = chain.keys[idx - 1];
                parent = Some(hash_to_proto(records[&last_key].hash.clone()));
            }
        }
    }

    // Pass 1b: any buildable unrooted offloaded blocks (whose ancestor was never seen or
    // fell out of the retention ring) still carry their `parent_block_hash` and `token_ids`
    // so edge-indexed consumers like `LowerTierIndexer` can restore them.
    if !unrooted_live.is_empty() {
        unrooted_live.sort_unstable();
        for key in unrooted_live {
            let parent = records[&key]
                .parent
                .and_then(|p| records.get(&p))
                .map(|r| hash_to_proto(r.hash.clone()));
            for &(scope_idx, copies) in &live_by_key[&key] {
                let scope = &group_scopes[scope_idx].0;
                emit_segment(records, scope, parent.clone(), &[key], |_| copies, out);
            }
        }
    }

    // Pass 2: remove dead ancestors taught in Pass 1a.
    if !taught_dead.is_empty() {
        for chunk in taught_dead.chunks(STORE_BLOCKS) {
            let removed = pb::BlockRemoved {
                block_hashes: chunk
                    .iter()
                    .map(|k| hash_to_proto(records[k].hash.clone()))
                    .collect(),
                medium: teaching_scope.medium.clone(),
                group_idx: teaching_scope.group_idx,
                locality: teaching_scope.locality.clone(),
                ownership: teaching_scope.ownership.clone(),
            };
            out.push(pb::KvCacheEvent {
                event: Some(pb::kv_cache_event::Event::BlockRemoved(removed)),
            });
        }
    }
}

/// Emits coalesced `BlockStored` events for `keys` in `scope`, followed by extra copies.
fn emit_segment(
    records: &FxHashMap<u64, SnapshotRecord>,
    scope: &Scope,
    mut parent: Option<pb::BlockHash>,
    keys: &[u64],
    copies_of: impl Fn(u64) -> u32,
    out: &mut Vec<pb::KvCacheEvent>,
) {
    let mut stores: Vec<pb::BlockStored> = Vec::new();
    let mut copies = Vec::new();
    let mut last: Option<&BlockData> = None;

    for &key in keys {
        let block = records[&key].data.as_deref().expect("only buildable records are emitted");
        let joins = last.is_some_and(|last| {
            Arc::ptr_eq(&last.meta, &block.meta)
                && last.lookahead_token_ids.is_some() == block.lookahead_token_ids.is_some()
        });
        let fits = |store: &pb::BlockStored| {
            let count = store.block_hashes.len();
            count < STORE_BLOCKS && (count + 1) * store.block_size as usize <= STORE_TOKEN_IDS
        };
        match stores.last_mut() {
            Some(store) if joins && fits(store) => append(store, block),
            _ => stores.push(store_of(scope, parent.clone(), block)),
        }
        let extra = copies_of(key).saturating_sub(1);
        copies.extend((0..extra).map(|_| store_of(scope, parent.clone(), block)));
        parent = Some(hash_to_proto(block.hash.clone()));
        last = Some(block);
    }

    for store in stores.into_iter().chain(copies) {
        out.push(pb::KvCacheEvent {
            event: Some(pb::kv_cache_event::Event::BlockStored(store)),
        });
    }
}

fn store_of(scope: &Scope, parent: Option<pb::BlockHash>, block: &BlockData) -> pb::BlockStored {
    let mut store = block.meta.to_empty_proto(scope, parent);
    append(&mut store, block);
    store
}

fn append(store: &mut pb::BlockStored, block: &BlockData) {
    store.block_hashes.push(hash_to_proto(block.hash.clone()));
    store.token_ids.extend(block.token_ids.to_vec());
    if let Some(keys) = &block.meta.extra_keys {
        store.extra_keys.push(pb::BlockExtraKeys {
            keys: keys.iter().cloned().map(extra_key_to_proto).collect(),
        });
    }
    if let Some(ids) = &block.lookahead_token_ids {
        store.lookahead_token_ids.push(pb::TokenIds { ids: ids.to_vec() });
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use vllm_engine_core_client::protocol::kv_events::{AllBlocksCleared, KvEventBatch};

    use super::super::stored_to_proto;
    use super::*;

    struct Seeded(u64);

    impl Seeded {
        fn below(&mut self, bound: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % bound
        }

        fn one_of(&mut self, of: &[u64]) -> Option<u64> {
            (!of.is_empty()).then(|| of[self.below(of.len() as u64) as usize])
        }
    }

    fn hash(value: u64) -> ExternalBlockHash {
        ExternalBlockHash::Unsigned(value)
    }

    fn proto_hash_key(hash: &pb::BlockHash) -> u64 {
        match &hash.value {
            Some(pb::block_hash::Value::UnsignedValue(value)) => *value,
            Some(pb::block_hash::Value::SignedValue(value)) => value.cast_unsigned(),
            Some(pb::block_hash::Value::Digest(digest)) => {
                let low = &digest[digest.len().saturating_sub(8)..];
                low.iter().fold(0, |key, &byte| key << 8 | u64::from(byte))
            }
            None => 0,
        }
    }

    fn proto_to_native_hash(hash: pb::BlockHash) -> ExternalBlockHash {
        match hash.value.expect("block hash value") {
            pb::block_hash::Value::UnsignedValue(v) => ExternalBlockHash::Unsigned(v),
            pb::block_hash::Value::SignedValue(v) => ExternalBlockHash::Signed(v),
            pb::block_hash::Value::Digest(v) => ExternalBlockHash::Digest(v),
        }
    }

    fn proto_to_native_extra_key(key: pb::ExtraKeyValue) -> ExtraKeyValue {
        match key.value.expect("extra key value") {
            pb::extra_key_value::Value::Text(v) => ExtraKeyValue::Text(v),
            pb::extra_key_value::Value::Data(v) => ExtraKeyValue::Data(v),
            pb::extra_key_value::Value::Integer(v) => ExtraKeyValue::Integer(v),
            pb::extra_key_value::Value::Tuple(v) => {
                ExtraKeyValue::Tuple(v.items.into_iter().map(proto_to_native_extra_key).collect())
            }
        }
    }

    fn proto_to_native_event(event: pb::KvCacheEvent) -> KvCacheEvent {
        match event.event.expect("event variant") {
            pb::kv_cache_event::Event::BlockStored(stored) => {
                let extra_keys = (!stored.extra_keys.is_empty()).then(|| {
                    stored
                        .extra_keys
                        .into_iter()
                        .map(|entry| {
                            Some(entry.keys.into_iter().map(proto_to_native_extra_key).collect())
                        })
                        .collect()
                });
                let lookahead_token_ids = (!stored.lookahead_token_ids.is_empty())
                    .then(|| stored.lookahead_token_ids.into_iter().map(|t| t.ids).collect());
                KvCacheEvent::BlockStored(BlockStored {
                    block_hashes: stored
                        .block_hashes
                        .into_iter()
                        .map(proto_to_native_hash)
                        .collect(),
                    parent_block_hash: stored.parent_block_hash.map(proto_to_native_hash),
                    token_ids: stored.token_ids,
                    block_size: stored.block_size,
                    lora_id: stored.lora_id,
                    medium: stored.medium,
                    lora_name: stored.lora_name,
                    extra_keys,
                    group_idx: stored.group_idx,
                    kv_cache_spec_kind: stored.kv_cache_spec_kind,
                    kv_cache_spec_sliding_window: stored.kv_cache_spec_sliding_window,
                    locality: stored.locality,
                    ownership: stored.ownership,
                    session_id: stored.session_id,
                    lookahead_token_ids,
                    reuse_report: stored.reuse_report,
                })
            }
            pb::kv_cache_event::Event::BlockRemoved(removed) => {
                KvCacheEvent::BlockRemoved(BlockRemoved {
                    block_hashes: removed
                        .block_hashes
                        .into_iter()
                        .map(proto_to_native_hash)
                        .collect(),
                    medium: removed.medium,
                    group_idx: removed.group_idx,
                    locality: removed.locality,
                    ownership: removed.ownership,
                })
            }
            pb::kv_cache_event::Event::AllBlocksCleared(cleared) => {
                KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                    medium: cleared.medium,
                })
            }
        }
    }

    fn new_store(
        rng: &mut Seeded,
        last_hash: &mut u64,
        group_idx: Option<u32>,
        parent: Option<u64>,
    ) -> BlockStored {
        let blocks = 1 + rng.below(3) as usize;
        let size = 1 + rng.below(2) as usize;
        let id = |rng: &mut Seeded| (rng.below(3) << (30 * rng.below(2))) as u32;
        let (keys, lookahead) = (rng.below(3) == 0, rng.below(4) == 0);
        let block_hashes = (0..blocks).map(|_| {
            *last_hash += 1;
            hash(*last_hash)
        });
        let extra_keys = if keys {
            Some(
                (0..blocks)
                    .map(|_| Some(vec![ExtraKeyValue::Integer(rng.below(2) as i64)]))
                    .collect(),
            )
        } else {
            Some(vec![None; blocks])
        };
        BlockStored {
            block_hashes: block_hashes.collect(),
            parent_block_hash: parent.map(hash),
            token_ids: (0..blocks * size).map(|_| id(rng)).collect(),
            block_size: size as u32,
            medium: Some(DEVICE_MEDIUM.to_string()),
            lora_name: (rng.below(3) == 0).then(|| "adapter".to_string()),
            extra_keys,
            group_idx,
            kv_cache_spec_kind: (rng.below(2) == 0).then(|| "full_attention".to_string()),
            lookahead_token_ids: lookahead
                .then(|| (0..blocks).map(|_| vec![rng.below(9) as u32]).collect()),
            ..Default::default()
        }
    }

    fn per_block(store: &pb::BlockStored) -> Vec<pb::BlockStored> {
        let size = store.block_size as usize;
        let mut parent = store.parent_block_hash.clone();
        let rest = pb::BlockStored {
            block_hashes: Vec::new(),
            token_ids: Vec::new(),
            session_id: None,
            ..store.clone()
        };
        store
            .block_hashes
            .iter()
            .enumerate()
            .map(|(at, hash)| pb::BlockStored {
                block_hashes: vec![hash.clone()],
                parent_block_hash: parent.replace(hash.clone()),
                token_ids: store.token_ids[at * size..][..size].to_vec(),
                extra_keys: store.extra_keys.get(at).cloned().into_iter().collect(),
                lookahead_token_ids: store
                    .lookahead_token_ids
                    .get(at)
                    .cloned()
                    .into_iter()
                    .collect(),
                ..rest.clone()
            })
            .collect()
    }

    fn snapshot_events(blocks: &Blocks) -> (Vec<pb::KvCacheEvent>, pb::KvSnapshotEnd) {
        use pb::subscribe_kv_events_response::Item;

        let mut events = Vec::new();
        let mut end = None;
        for item in blocks.snapshot() {
            let response = pb::SubscribeKvEventsResponse { item: Some(item) };
            assert!(response.encoded_len() < 2 * RESPONSE_BYTES);
            match response.item {
                Some(Item::SnapshotBlocks(chunk)) => {
                    for event in chunk.events {
                        if let Some(pb::kv_cache_event::Event::BlockStored(ref store)) = event.event
                        {
                            assert!(
                                store.block_size > 0,
                                "snapshot must never emit block_size=0"
                            );
                            let most =
                                STORE_BLOCKS.min(STORE_TOKEN_IDS / store.block_size as usize);
                            assert!(store.block_hashes.len() <= most);
                            assert_eq!(
                                store.token_ids.len(),
                                store.block_hashes.len() * store.block_size as usize
                            );
                        }
                        events.push(event);
                    }
                }
                Some(Item::SnapshotEnd(e)) => end = Some(e),
                other => panic!("unexpected snapshot item: {other:?}"),
            }
        }
        (events, end.expect("snapshot must end with SnapshotEnd"))
    }

    fn snapshot_stores(blocks: &Blocks) -> Vec<pb::BlockStored> {
        let (events, _) = snapshot_events(blocks);
        events
            .into_iter()
            .filter_map(|e| match e.event {
                Some(pb::kv_cache_event::Event::BlockStored(s)) => Some(s),
                _ => None,
            })
            .collect()
    }

    fn snapshot_gpu_blocks(blocks: &Blocks) -> Vec<pb::BlockStored> {
        let mut said: Vec<_> = snapshot_stores(blocks).iter().flat_map(per_block).collect();
        for (at, block) in said.iter().enumerate() {
            let parent = block.parent_block_hash.as_ref();
            assert!(parent.is_none_or(|parent| {
                said[..at]
                    .iter()
                    .any(|b| b.group_idx == block.group_idx && &b.block_hashes[0] == parent)
            }));
        }
        said.sort_by_key(|block| (block.group_idx, proto_hash_key(&block.block_hashes[0])));
        said
    }

    fn batch(
        sequence_number: u64,
        events: impl IntoIterator<Item = KvCacheEvent>,
    ) -> SequencedKvEventBatch {
        SequencedKvEventBatch {
            sequence_number,
            batch: KvEventBatch {
                ts: 0.0,
                events: events.into_iter().collect(),
                data_parallel_rank: None,
            },
        }
    }

    type TierMap = BTreeMap<(Option<u32>, u64), (Option<u64>, Vec<u32>)>;

    /// Minimal model of Dynamo's `LocalKvIndexer`:
    /// - Rejects `block_size == 0` or mismatched `token_ids`.
    /// - Drops `locality == "REMOTE"`.
    /// - G1 (`GPU`) requires parent present in G1; removing a G1 parent prunes its G1 subtree.
    /// - G2 (`CPU`) and G3 (`STORAGE` + local) store flat `(parent, tokens) -> hash` edges.
    #[derive(Default, Debug, PartialEq, Eq)]
    struct LocalKvIndexerSim {
        g1: TierMap,
        g2: TierMap,
        g3: TierMap,
    }

    impl LocalKvIndexerSim {
        fn apply(&mut self, event: &pb::KvCacheEvent) {
            match event.event.as_ref().expect("event") {
                pb::kv_cache_event::Event::BlockStored(stored) => {
                    if stored.locality.as_deref() == Some("REMOTE") {
                        return;
                    }
                    let size = stored.block_size as usize;
                    assert!(
                        size > 0 && stored.token_ids.len() == stored.block_hashes.len() * size,
                        "LocalKvIndexer drops token-less or uneven stores"
                    );
                    let mut parent = stored.parent_block_hash.as_ref().map(proto_hash_key);
                    for (at, h) in stored.block_hashes.iter().enumerate() {
                        let key = proto_hash_key(h);
                        let toks = stored.token_ids[at * size..][..size].to_vec();
                        match stored.medium.as_deref() {
                            None | Some("GPU") => {
                                if parent
                                    .is_none_or(|p| self.g1.contains_key(&(stored.group_idx, p)))
                                {
                                    self.g1
                                        .entry((stored.group_idx, key))
                                        .or_insert((parent, toks));
                                } else {
                                    break;
                                }
                            }
                            Some("CPU") => {
                                self.g2.entry((stored.group_idx, key)).or_insert((parent, toks));
                            }
                            Some("STORAGE") => {
                                self.g3.entry((stored.group_idx, key)).or_insert((parent, toks));
                            }
                            _ => {}
                        }
                        parent = Some(key);
                    }
                }
                pb::kv_cache_event::Event::BlockRemoved(removed) => {
                    if removed.locality.as_deref() == Some("REMOTE") {
                        return;
                    }
                    for h in &removed.block_hashes {
                        let key = proto_hash_key(h);
                        match removed.medium.as_deref() {
                            None | Some("GPU") => {
                                self.g1.remove(&(removed.group_idx, key));
                                // Prune G1 descendants whose parent left G1.
                                loop {
                                    let orphans: Vec<_> = self
                                        .g1
                                        .iter()
                                        .filter_map(|(&(g, k), &(p, _))| {
                                            p.is_some_and(|p| !self.g1.contains_key(&(g, p)))
                                                .then_some((g, k))
                                        })
                                        .collect();
                                    if orphans.is_empty() {
                                        break;
                                    }
                                    for o in orphans {
                                        self.g1.remove(&o);
                                    }
                                }
                            }
                            Some("CPU") => {
                                self.g2.remove(&(removed.group_idx, key));
                            }
                            Some("STORAGE") => {
                                self.g3.remove(&(removed.group_idx, key));
                            }
                            _ => {}
                        }
                    }
                }
                pb::kv_cache_event::Event::AllBlocksCleared(_) => {}
            }
        }
    }

    /// Minimal model of `llm-d-router` (`llm-d-kv-cache-manager`):
    /// - Computes chained `request_key = (parent_request_key, tokens)` by looking up
    ///   `parent_engine_key -> request_key` in its live map.
    /// - Drops any block whose parent has no live `engine_key -> request_key` entry.
    /// - Tracks per-scope reference counts.
    #[derive(Default, Debug, PartialEq, Eq)]
    struct LlmdRouterSim {
        /// `(group_idx, engine_key) -> chained_request_key` (only while held in >=1 scope).
        engine_to_req: BTreeMap<(Option<u32>, u64), u64>,
        /// `(scope, engine_key) -> (request_key, copies)`.
        live: BTreeMap<(Scope, u64), (u64, u32)>,
    }

    impl LlmdRouterSim {
        fn mix(parent_req: u64, tokens: &[u32]) -> u64 {
            let mut h = parent_req.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
            for &t in tokens {
                h = h.wrapping_mul(0x1000_0000_01B3) ^ u64::from(t);
            }
            h
        }

        fn apply(&mut self, event: &pb::KvCacheEvent) {
            match event.event.as_ref().expect("event") {
                pb::kv_cache_event::Event::BlockStored(stored) => {
                    let scope = Scope {
                        medium: stored.medium.clone(),
                        group_idx: stored.group_idx,
                        locality: stored.locality.clone(),
                        ownership: stored.ownership.clone(),
                    };
                    let size = stored.block_size as usize;
                    let mut parent_req = match &stored.parent_block_hash {
                        None => 0,
                        Some(p) => {
                            let Some(&req_key) =
                                self.engine_to_req.get(&(stored.group_idx, proto_hash_key(p)))
                            else {
                                // Parent not known -> llm-d drops this chain.
                                return;
                            };
                            req_key
                        }
                    };
                    for (at, h) in stored.block_hashes.iter().enumerate() {
                        let key = proto_hash_key(h);
                        let toks = &stored.token_ids[at * size..][..size];
                        let req_key = Self::mix(parent_req, toks);
                        self.engine_to_req.insert((stored.group_idx, key), req_key);
                        self.live.entry((scope.clone(), key)).or_insert((req_key, 0)).1 += 1;
                        parent_req = req_key;
                    }
                }
                pb::kv_cache_event::Event::BlockRemoved(removed) => {
                    let scope = Scope {
                        medium: removed.medium.clone(),
                        group_idx: removed.group_idx,
                        locality: removed.locality.clone(),
                        ownership: removed.ownership.clone(),
                    };
                    for h in &removed.block_hashes {
                        let key = proto_hash_key(h);
                        if let Some(entry) = self.live.get_mut(&(scope.clone(), key)) {
                            entry.1 -= 1;
                            if entry.1 == 0 {
                                self.live.remove(&(scope.clone(), key));
                            }
                        }
                        let still_held = self
                            .live
                            .keys()
                            .any(|(s, k)| s.group_idx == removed.group_idx && *k == key);
                        if !still_held {
                            self.engine_to_req.remove(&(removed.group_idx, key));
                        }
                    }
                }
                pb::kv_cache_event::Event::AllBlocksCleared(_) => {}
            }
        }
    }

    #[test]
    fn a_snapshot_then_the_later_batches_equals_every_batch() {
        let mut rng = Seeded(0x9E37_79B9_7F4A_7C15);
        let mut held: BTreeMap<(Option<u32>, u64), (pb::BlockStored, u32)> = BTreeMap::new();
        let mut blocks = Blocks::default();
        let mut from_snapshot: Option<Blocks> = None;
        let mut last_hash = 0;

        for sequence_number in 0..2000 {
            let group = Some(rng.below(2) as u32);
            let group_hashes: Vec<u64> =
                held.keys().filter_map(|&(g, h)| (g == group).then_some(h)).collect();
            let group_parents: BTreeSet<u64> = held
                .iter()
                .filter(|&(&(g, _), _)| g == group)
                .filter_map(|(_, (block, _))| block.parent_block_hash.as_ref().map(proto_hash_key))
                .collect();
            let leaves: Vec<u64> = group_hashes
                .iter()
                .copied()
                .filter(|hash| !group_parents.contains(hash))
                .collect();
            let roll = rng.below(24);
            let leaf = rng.one_of(&leaves).filter(|_| roll < 7);
            let event = if rng.below(400) == 0 {
                held.clear();
                KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                    medium: Some(DEVICE_MEDIUM.to_string()),
                })
            } else if roll == 13 {
                KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                    medium: Some("CPU".to_string()),
                })
            } else if let Some(leaf) = leaf {
                let copies = &mut held.get_mut(&(group, leaf)).expect("a held block").1;
                *copies -= 1;
                if *copies == 0 {
                    held.remove(&(group, leaf));
                }
                KvCacheEvent::BlockRemoved(BlockRemoved {
                    block_hashes: vec![hash(leaf)],
                    medium: Some(DEVICE_MEDIUM.to_string()),
                    group_idx: group,
                    ..Default::default()
                })
            } else {
                let again = rng.one_of(&group_hashes).filter(|_| roll == 7);
                let mut store = match again {
                    Some(again) => match proto_to_native_event(pb::KvCacheEvent {
                        event: Some(pb::kv_cache_event::Event::BlockStored(
                            held[&(group, again)].0.clone(),
                        )),
                    }) {
                        KvCacheEvent::BlockStored(s) => s,
                        _ => unreachable!(),
                    },
                    None => {
                        let parent = rng.one_of(&group_hashes).filter(|_| rng.below(4) != 0);
                        new_store(&mut rng, &mut last_hash, group, parent)
                    }
                };
                store.session_id = Some("session".to_string());
                match roll {
                    9 => store.reuse_report = true,
                    10 => store.block_size += 1,
                    11 => store.kv_cache_spec_kind = Some("mamba".to_string()),
                    12 => store.kv_cache_spec_kind = Some("sliding_window".to_string()),
                    _ => {
                        let proto = stored_to_proto(store.clone());
                        for block in per_block(&proto) {
                            held.entry((
                                block.group_idx,
                                proto_hash_key(&block.block_hashes[0]),
                            ))
                            .or_insert((block, 0))
                            .1 += 1;
                        }
                    }
                }
                KvCacheEvent::BlockStored(store)
            };

            let batch = batch(sequence_number, [event]);
            blocks.apply(&batch);
            from_snapshot.iter_mut().for_each(|b| b.apply(&batch));

            if sequence_number % 100 == 99 {
                let expected = held.values().flat_map(|(block, copies)| {
                    std::iter::repeat_n(block.clone(), *copies as usize)
                });
                assert_eq!(snapshot_gpu_blocks(&blocks), expected.collect::<Vec<_>>());
                if let Some(from_snapshot) = &from_snapshot {
                    assert_eq!(
                        snapshot_gpu_blocks(from_snapshot),
                        snapshot_gpu_blocks(&blocks)
                    );
                }

                let (events, _) = snapshot_events(&blocks);
                let loaded = from_snapshot.insert(Blocks::default());
                loaded.apply(&self::batch(
                    sequence_number,
                    events.into_iter().map(proto_to_native_event),
                ));
            }
        }
    }

    #[test]
    fn a_long_chain_is_cut_into_stores_and_responses() {
        for size in [1, 128] {
            let chain = 4 * STORE_BLOCKS + 1;
            let store = BlockStored {
                block_hashes: (1..=chain as u64).map(hash).collect(),
                token_ids: vec![u32::MAX; chain * size],
                block_size: size as u32,
                medium: Some(DEVICE_MEDIUM.to_string()),
                ..Default::default()
            };
            let mut blocks = Blocks::default();
            blocks.apply(&batch(0, [KvCacheEvent::BlockStored(store.clone())]));
            assert_eq!(
                snapshot_gpu_blocks(&blocks),
                per_block(&stored_to_proto(store))
            );
        }
    }

    #[test]
    fn digest_suffix_collision_on_block_or_parent_marks_incomplete() {
        let digest = |hi: u8| ExternalBlockHash::Digest(vec![hi, 0, 0, 0, 0, 0, 0, 0, 42]);
        let store = |hi: u8, token: u32| {
            KvCacheEvent::BlockStored(BlockStored {
                block_hashes: vec![digest(hi)],
                token_ids: vec![token],
                block_size: 1,
                medium: Some(DEVICE_MEDIUM.to_string()),
                ..Default::default()
            })
        };

        let mut blocks = Blocks::default();
        blocks.apply(&batch(0, [store(1, 100)]));
        blocks.apply(&batch(1, [store(2, 200)]));
        // Child referencing colliding parent `digest(2)` must not attach to `digest(1)`.
        blocks.apply(&batch(
            2,
            [KvCacheEvent::BlockStored(BlockStored {
                block_hashes: vec![hash(99)],
                parent_block_hash: Some(digest(2)),
                token_ids: vec![300],
                block_size: 1,
                medium: Some(DEVICE_MEDIUM.to_string()),
                ..Default::default()
            })],
        ));
        let stored = snapshot_gpu_blocks(&blocks);
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].token_ids, vec![100]);
        let (_, end) = snapshot_events(&blocks);
        assert!(!end.complete);
    }

    /// Evicted ancestors needed by G2 (CPU) and G3 (local disk) blocks are taught in Pass 1
    /// with full tokens and removed in Pass 2, rebuilding exact state on both `LocalKvIndexer`
    /// and `llm-d-router`.
    #[test]
    fn tiered_offload_with_evicted_ancestors_matches_both_routers() {
        let mut blocks = Blocks::default();
        // Batch 0: G1 computes [1 -> 2 -> 3 -> 4].
        blocks.apply(&batch(
            0,
            [KvCacheEvent::BlockStored(BlockStored {
                block_hashes: vec![hash(1), hash(2), hash(3), hash(4)],
                parent_block_hash: None,
                token_ids: vec![10, 20, 30, 40],
                block_size: 1,
                medium: Some("GPU".to_string()),
                group_idx: Some(0),
                kv_cache_spec_kind: Some("full_attention".to_string()),
                ..Default::default()
            })],
        ));
        // Batch 1: G1 evicts 1, 2, 3, 4; G2 (CPU) gets 2 & 3 via placeholder (`block_size=0`),
        // G3 (local disk) gets 4 via self-describing event, and G4 (REMOTE) gets 3 & 4.
        blocks.apply(&batch(
            1,
            [
                KvCacheEvent::BlockRemoved(BlockRemoved {
                    block_hashes: vec![hash(4), hash(3), hash(2), hash(1)],
                    medium: Some("GPU".to_string()),
                    group_idx: Some(0),
                    ..Default::default()
                }),
                KvCacheEvent::BlockStored(BlockStored {
                    block_hashes: vec![hash(2), hash(3)],
                    parent_block_hash: None,
                    token_ids: vec![],
                    block_size: 0,
                    medium: Some("CPU".to_string()),
                    group_idx: Some(0),
                    locality: Some("LOCAL".to_string()),
                    ..Default::default()
                }),
                KvCacheEvent::BlockStored(BlockStored {
                    block_hashes: vec![hash(4)],
                    parent_block_hash: Some(hash(3)),
                    token_ids: vec![40],
                    block_size: 1,
                    medium: Some("STORAGE".to_string()),
                    group_idx: Some(0),
                    locality: Some("LOCAL".to_string()),
                    ..Default::default()
                }),
                KvCacheEvent::BlockStored(BlockStored {
                    block_hashes: vec![hash(3), hash(4)],
                    parent_block_hash: Some(hash(2)),
                    token_ids: vec![30, 40],
                    block_size: 1,
                    medium: Some("STORAGE".to_string()),
                    group_idx: Some(0),
                    locality: Some("REMOTE".to_string()),
                    ..Default::default()
                }),
            ],
        ));

        let (events, end) = snapshot_events(&blocks);
        assert!(end.complete);
        assert_eq!(end.next_sequence_number, 2);

        // Apply snapshot to simulated Dynamo LocalKvIndexer.
        let mut local_idx = LocalKvIndexerSim::default();
        for event in &events {
            local_idx.apply(event);
        }
        assert!(
            local_idx.g1.is_empty(),
            "taught dead ancestor must be removed from G1"
        );
        assert_eq!(
            local_idx.g2,
            BTreeMap::from([
                ((Some(0), 2), (Some(1), vec![20])),
                ((Some(0), 3), (Some(2), vec![30])),
            ])
        );
        assert_eq!(
            local_idx.g3,
            BTreeMap::from([((Some(0), 4), (Some(3), vec![40]))])
        );

        // Apply the exact same snapshot to simulated llm-d-router.
        let mut llmd = LlmdRouterSim::default();
        for event in &events {
            llmd.apply(event);
        }
        let r1 = LlmdRouterSim::mix(0, &[10]);
        let r2 = LlmdRouterSim::mix(r1, &[20]);
        let r3 = LlmdRouterSim::mix(r2, &[30]);
        let r4 = LlmdRouterSim::mix(r3, &[40]);
        let cpu_scope = Scope {
            medium: Some("CPU".to_string()),
            group_idx: Some(0),
            locality: Some("LOCAL".to_string()),
            ownership: None,
        };
        let disk_scope = Scope {
            medium: Some("STORAGE".to_string()),
            group_idx: Some(0),
            locality: Some("LOCAL".to_string()),
            ownership: None,
        };
        let remote_scope = Scope {
            medium: Some("STORAGE".to_string()),
            group_idx: Some(0),
            locality: Some("REMOTE".to_string()),
            ownership: None,
        };
        assert_eq!(
            llmd.live,
            BTreeMap::from([
                ((cpu_scope.clone(), 2), (r2, 1)),
                ((cpu_scope, 3), (r3, 1)),
                ((disk_scope, 4), (r4, 1)),
                ((remote_scope.clone(), 3), (r3, 1)),
                ((remote_scope, 4), (r4, 1)),
            ])
        );
        assert!(!llmd.engine_to_req.contains_key(&(Some(0), 1)));

        // Round-trip into a fresh `Blocks` produces the exact same snapshot.
        let mut reloaded = Blocks::default();
        reloaded.apply(&batch(0, events.iter().cloned().map(proto_to_native_event)));
        let (reloaded_events, _) = snapshot_events(&reloaded);
        assert_eq!(reloaded_events, events);
    }

    /// A late placeholder offload arriving within `RING_BATCHES` after G1 eviction still
    /// resolves its tokens; one arriving after the ring ages out is omitted cleanly.
    #[test]
    fn dead_record_ring_resolves_late_placeholder_stores() {
        let mut blocks = Blocks::default();
        blocks.apply(&batch(
            0,
            [KvCacheEvent::BlockStored(BlockStored {
                block_hashes: vec![hash(1), hash(2)],
                token_ids: vec![11, 22],
                block_size: 1,
                medium: Some("GPU".to_string()),
                ..Default::default()
            })],
        ));
        blocks.apply(&batch(
            1,
            [KvCacheEvent::BlockRemoved(BlockRemoved {
                block_hashes: vec![hash(1), hash(2)],
                medium: Some("GPU".to_string()),
                ..Default::default()
            })],
        ));
        // Empty heartbeats do not age the ring.
        for seq in 2..=100 {
            blocks.apply(&batch(seq, []));
        }
        // Late placeholder store for block 1 succeeds while still in the ring.
        blocks.apply(&batch(
            101,
            [KvCacheEvent::BlockStored(BlockStored {
                block_hashes: vec![hash(1)],
                token_ids: vec![],
                block_size: 0,
                medium: Some("CPU".to_string()),
                ..Default::default()
            })],
        ));
        // Age block 2 past `RING_BATCHES` with non-empty event batches.
        for i in 0..=RING_BATCHES {
            let seq = 102 + i;
            let k = 1000 + i;
            blocks.apply(&batch(
                seq,
                [
                    KvCacheEvent::BlockStored(BlockStored {
                        block_hashes: vec![hash(k)],
                        token_ids: vec![k as u32],
                        block_size: 1,
                        medium: Some("GPU".to_string()),
                        ..Default::default()
                    }),
                    KvCacheEvent::BlockRemoved(BlockRemoved {
                        block_hashes: vec![hash(k)],
                        medium: Some("GPU".to_string()),
                        ..Default::default()
                    }),
                ],
            ));
        }
        // Too-late placeholder for block 2 has no tokens and is omitted from export.
        let last_seq = 102 + RING_BATCHES + 1;
        blocks.apply(&batch(
            last_seq,
            [KvCacheEvent::BlockStored(BlockStored {
                block_hashes: vec![hash(2)],
                token_ids: vec![],
                block_size: 0,
                medium: Some("CPU".to_string()),
                ..Default::default()
            })],
        ));

        let (events, end) = snapshot_events(&blocks);
        assert!(end.complete);
        let mut local = LocalKvIndexerSim::default();
        for e in &events {
            local.apply(e);
        }
        assert_eq!(local.g2, BTreeMap::from([((None, 1), (None, vec![11]))]));
    }

    /// Under `max_blocks`, lower tiers shed oldest entries first (`REMOTE -> STORAGE -> CPU`),
    /// never shedding `GPU`, and mark `complete = false` until the shed medium clears.
    #[test]
    fn cap_sheds_lowest_tiers_first_and_protects_gpu() {
        let mut blocks = Blocks::with_max_blocks(4);
        let single = |h: u64, medium: &str, locality: Option<&str>| {
            KvCacheEvent::BlockStored(BlockStored {
                block_hashes: vec![hash(h)],
                token_ids: vec![h as u32],
                block_size: 1,
                medium: Some(medium.to_string()),
                locality: locality.map(str::to_string),
                ..Default::default()
            })
        };

        // Fill cap (4): 1 GPU, 1 CPU, 1 local STORAGE, 1 REMOTE STORAGE.
        blocks.apply(&batch(
            0,
            [
                single(1, "GPU", None),
                single(2, "CPU", Some("LOCAL")),
                single(3, "STORAGE", Some("LOCAL")),
                single(4, "STORAGE", Some("REMOTE")),
            ],
        ));
        assert!(snapshot_events(&blocks).1.complete);

        // Two more GPU blocks shed REMOTE (4), then local STORAGE (3), keeping GPU (1) and CPU (2).
        blocks.apply(&batch(1, [single(5, "GPU", None), single(6, "GPU", None)]));
        let (events, end) = snapshot_events(&blocks);
        assert!(!end.complete);
        let mut llmd = LlmdRouterSim::default();
        for e in &events {
            llmd.apply(e);
        }
        let held_hashes: BTreeSet<(Option<String>, u64)> =
            llmd.live.keys().map(|(s, k)| (s.medium.clone(), *k)).collect();
        assert_eq!(
            held_hashes,
            BTreeSet::from([
                (Some("GPU".to_string()), 1),
                (Some("GPU".to_string()), 5),
                (Some("GPU".to_string()), 6),
                (Some("CPU".to_string()), 2),
            ])
        );

        // Clearing STORAGE restores `complete = true` because only STORAGE was shed.
        blocks.apply(&batch(
            2,
            [KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                medium: Some("STORAGE".to_string()),
            })],
        ));
        assert!(snapshot_events(&blocks).1.complete);
    }

    /// Per-medium `AllBlocksCleared` clears only that medium and requires every seen medium to
    /// clear after a sequence gap before `complete` returns to `true`.
    #[test]
    fn per_medium_clear_and_gap_completeness() {
        let mut blocks = Blocks::default();
        blocks.apply(&batch(
            0,
            [
                KvCacheEvent::BlockStored(BlockStored {
                    block_hashes: vec![hash(1)],
                    token_ids: vec![10],
                    block_size: 1,
                    medium: Some("GPU".to_string()),
                    ..Default::default()
                }),
                KvCacheEvent::BlockStored(BlockStored {
                    block_hashes: vec![hash(2)],
                    token_ids: vec![20],
                    block_size: 1,
                    medium: Some("CPU".to_string()),
                    ..Default::default()
                }),
            ],
        ));
        // Clearing GPU leaves CPU intact.
        blocks.apply(&batch(
            1,
            [KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                medium: Some("GPU".to_string()),
            })],
        ));
        let (events, end) = snapshot_events(&blocks);
        assert!(end.complete);
        let mut local = LocalKvIndexerSim::default();
        for e in &events {
            local.apply(e);
        }
        assert!(local.g1.is_empty());
        assert_eq!(local.g2, BTreeMap::from([((None, 2), (None, vec![20]))]));

        // Gap dirties both GPU and CPU; GPU clear alone is not enough.
        blocks.apply(&batch(3, []));
        assert!(!snapshot_events(&blocks).1.complete);
        blocks.apply(&batch(
            4,
            [KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                medium: Some("GPU".to_string()),
            })],
        ));
        assert!(!snapshot_events(&blocks).1.complete);
        blocks.apply(&batch(
            5,
            [KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                medium: Some("CPU".to_string()),
            })],
        ));
        assert!(snapshot_events(&blocks).1.complete);
    }

    /// Seeded property test over G1 (`GPU`), G2 (`CPU`, including `block_size=0` placeholders),
    /// G3 (`STORAGE`/`LOCAL`), and G4 (`STORAGE`/`REMOTE`):
    /// - Replaying the snapshot into a fresh `Blocks` followed by the next 100 live batches
    ///   converges to the same snapshot as applying every batch from the start.
    /// - Replaying the snapshot into `LocalKvIndexerSim` and `LlmdRouterSim` gives exact parity.
    #[test]
    fn seeded_multi_tier_snapshot_matches_live_stream_for_both_routers() {
        let mut rng = Seeded(0xD1B5_4A32_D192_ED03);
        let mut blocks = Blocks::default();
        let mut from_snapshot: Option<Blocks> = None;
        // Track known block metadata `(parent, token)` so the generator can emit valid
        // self-describing and placeholder offload events.
        let mut known: BTreeMap<u64, (Option<u64>, u32)> = BTreeMap::new();
        let mut gpu_held: BTreeSet<u64> = BTreeSet::new();
        let mut cpu_held: BTreeMap<u64, u32> = BTreeMap::new();
        let mut disk_held: BTreeMap<u64, u32> = BTreeMap::new();
        let mut last_hash = 0u64;
        let mut next_seq = 0u64;

        for _ in 0..1200 {
            let gpu_list: Vec<u64> = gpu_held.iter().copied().collect();
            let cpu_list: Vec<u64> = cpu_held.keys().copied().collect();
            let disk_list: Vec<u64> = disk_held.keys().copied().collect();
            let gpu_parents: BTreeSet<u64> =
                gpu_held.iter().filter_map(|h| known.get(h).and_then(|(p, _)| *p)).collect();
            let gpu_leaves: Vec<u64> =
                gpu_held.iter().copied().filter(|h| !gpu_parents.contains(h)).collect();

            let roll = rng.below(20);
            let event = if rng.below(250) == 0 {
                gpu_held.clear();
                KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                    medium: Some("GPU".to_string()),
                })
            } else if rng.below(300) == 0 {
                cpu_held.clear();
                KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                    medium: Some("CPU".to_string()),
                })
            } else if roll < 5 {
                // Store a new G1 block under a currently-held G1 parent (or root).
                last_hash += 1;
                let parent = rng.one_of(&gpu_list).filter(|_| rng.below(4) != 0);
                let tok = (last_hash * 7) as u32;
                known.insert(last_hash, (parent, tok));
                gpu_held.insert(last_hash);
                KvCacheEvent::BlockStored(BlockStored {
                    block_hashes: vec![hash(last_hash)],
                    parent_block_hash: parent.map(hash),
                    token_ids: vec![tok],
                    block_size: 1,
                    medium: Some("GPU".to_string()),
                    group_idx: Some(0),
                    kv_cache_spec_kind: Some("full_attention".to_string()),
                    ..Default::default()
                })
            } else if roll < 9 && !gpu_list.is_empty() {
                // Offload a live G1 block to G2 (CPU) via placeholder (`block_size=0`) or
                // self-describing store.
                let h = rng.one_of(&gpu_list).unwrap();
                *cpu_held.entry(h).or_insert(0) += 1;
                if roll.is_multiple_of(2) {
                    KvCacheEvent::BlockStored(BlockStored {
                        block_hashes: vec![hash(h)],
                        parent_block_hash: None,
                        token_ids: vec![],
                        block_size: 0,
                        medium: Some("CPU".to_string()),
                        group_idx: Some(0),
                        locality: Some("LOCAL".to_string()),
                        ..Default::default()
                    })
                } else {
                    let (parent, tok) = known[&h];
                    KvCacheEvent::BlockStored(BlockStored {
                        block_hashes: vec![hash(h)],
                        parent_block_hash: parent.map(hash),
                        token_ids: vec![tok],
                        block_size: 1,
                        medium: Some("CPU".to_string()),
                        group_idx: Some(0),
                        locality: Some("LOCAL".to_string()),
                        ..Default::default()
                    })
                }
            } else if roll < 12 && !cpu_list.is_empty() {
                // Cascade a G2 block to G3 (local disk) or G4 (REMOTE).
                let h = rng.one_of(&cpu_list).unwrap();
                let (parent, tok) = known[&h];
                let locality = if roll == 11 {
                    "REMOTE"
                } else {
                    *disk_held.entry(h).or_insert(0) += 1;
                    "LOCAL"
                };
                KvCacheEvent::BlockStored(BlockStored {
                    block_hashes: vec![hash(h)],
                    parent_block_hash: parent.map(hash),
                    token_ids: vec![tok],
                    block_size: 1,
                    medium: Some("STORAGE".to_string()),
                    group_idx: Some(0),
                    locality: Some(locality.to_string()),
                    ..Default::default()
                })
            } else if roll < 16 && !gpu_leaves.is_empty() {
                // Evict a leaf from G1 (possibly leaving G2/G3 copies behind).
                let h = rng.one_of(&gpu_leaves).unwrap();
                gpu_held.remove(&h);
                KvCacheEvent::BlockRemoved(BlockRemoved {
                    block_hashes: vec![hash(h)],
                    medium: Some("GPU".to_string()),
                    group_idx: Some(0),
                    ..Default::default()
                })
            } else if roll < 18 && !cpu_list.is_empty() {
                // Evict any block (even an ancestor!) from G2.
                let h = rng.one_of(&cpu_list).unwrap();
                let c = cpu_held.get_mut(&h).unwrap();
                *c -= 1;
                if *c == 0 {
                    cpu_held.remove(&h);
                }
                KvCacheEvent::BlockRemoved(BlockRemoved {
                    block_hashes: vec![hash(h)],
                    medium: Some("CPU".to_string()),
                    group_idx: Some(0),
                    locality: Some("LOCAL".to_string()),
                    ..Default::default()
                })
            } else if !disk_list.is_empty() {
                // Evict any block from G3 local disk.
                let h = rng.one_of(&disk_list).unwrap();
                let c = disk_held.get_mut(&h).unwrap();
                *c -= 1;
                if *c == 0 {
                    disk_held.remove(&h);
                }
                KvCacheEvent::BlockRemoved(BlockRemoved {
                    block_hashes: vec![hash(h)],
                    medium: Some("STORAGE".to_string()),
                    group_idx: Some(0),
                    locality: Some("LOCAL".to_string()),
                    ..Default::default()
                })
            } else {
                continue;
            };

            let seq = next_seq;
            next_seq += 1;
            let b = batch(seq, [event]);
            blocks.apply(&b);
            if let Some(reloaded) = from_snapshot.as_mut() {
                reloaded.apply(&b);
            }

            if seq % 100 == 99 {
                let (events, end) = snapshot_events(&blocks);
                assert!(end.complete);

                let expected_cpu: BTreeSet<u64> = cpu_held.keys().copied().collect();
                let expected_disk: BTreeSet<u64> = disk_held.keys().copied().collect();

                // Verify LocalKvIndexerSim matches exact G1/G2/G3 sets.
                let mut local = LocalKvIndexerSim::default();
                for e in &events {
                    local.apply(e);
                }
                let local_g1: BTreeSet<u64> = local.g1.keys().map(|&(_, k)| k).collect();
                let local_g2: BTreeSet<u64> = local.g2.keys().map(|&(_, k)| k).collect();
                let local_g3: BTreeSet<u64> = local.g3.keys().map(|&(_, k)| k).collect();
                assert_eq!(local_g1, gpu_held);
                assert_eq!(local_g2, expected_cpu);
                assert_eq!(local_g3, expected_disk);

                // Verify LlmdRouterSim resolved every single G1/G2/G3 block and copy count.
                let mut llmd = LlmdRouterSim::default();
                for e in &events {
                    llmd.apply(e);
                }
                let llmd_g1: BTreeSet<u64> = llmd
                    .live
                    .keys()
                    .filter(|(s, _)| s.tier() == Tier::Gpu)
                    .map(|(_, k)| *k)
                    .collect();
                let llmd_g2: BTreeMap<u64, u32> = llmd
                    .live
                    .iter()
                    .filter(|((s, _), _)| s.tier() == Tier::Cpu)
                    .map(|((_, k), &(_, c))| (*k, c))
                    .collect();
                let llmd_g3: BTreeMap<u64, u32> = llmd
                    .live
                    .iter()
                    .filter(|((s, _), _)| s.tier() == Tier::LocalStorage)
                    .map(|((_, k), &(_, c))| (*k, c))
                    .collect();
                assert_eq!(llmd_g1, gpu_held);
                assert_eq!(llmd_g2, cpu_held);
                assert_eq!(llmd_g3, disk_held);

                // Verify snapshot + subsequent live stream parity.
                if let Some(reloaded) = &from_snapshot {
                    assert_eq!(snapshot_events(reloaded).0, events);
                }
                let reloaded = from_snapshot.insert(Blocks::default());
                reloaded.apply(&batch(seq, events.into_iter().map(proto_to_native_event)));
            }
        }
    }
}
