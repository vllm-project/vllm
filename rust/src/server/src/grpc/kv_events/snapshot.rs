// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The blocks one rank's device cache holds, folded from its KV event batches, and the
//! snapshots of them.

use std::collections::BTreeMap;
use std::sync::Arc;

use prost::Message as _;
use prost::encoding::{decode_varint, encode_varint};
use rustc_hash::FxHashSet;
use vllm_engine_core_client::kv_events::SequencedKvEventBatch;
use vllm_engine_core_client::protocol::kv_events::{
    BlockRemoved, BlockStored, ExternalBlockHash, ExtraKeyValue, KvCacheEvent,
};

use super::ledger::Ledger;
use super::{extra_key_to_proto, hash_to_proto, pb};

/// The medium of the device cache, the only tier tracked; mirrors `MEDIUM_GPU` in
/// `vllm/distributed/kv_events.py`.
const DEVICE_MEDIUM: &str = "GPU";
/// Encoded size at which a snapshot response is sent. Arbitrary; gRPC's default limit is 4 MiB.
const RESPONSE_BYTES: usize = 1 << 20;
/// The most blocks and token ids in one store of a snapshot, which keep a store well under
/// `RESPONSE_BYTES`. Arbitrary.
const STORE_BLOCKS: usize = 1024;
const STORE_TOKEN_IDS: usize = 1 << 16;
/// Default cap on tracked unique blocks per rank so frontend memory stays bounded.
const DEFAULT_MAX_BLOCKS: usize = 1_000_000;

/// Where blocks are held, as a remove names it besides its medium:
/// `(group_idx, locality, ownership)`.
type Place = (Option<u32>, Option<String>, Option<String>);

fn place(group_idx: Option<u32>, locality: &Option<String>, ownership: &Option<String>) -> Place {
    (group_idx, locality.clone(), ownership.clone())
}

/// Attributes shared by most blocks of a cache, without `session_id` (which describes an event).
#[derive(Clone, PartialEq, Eq, Hash)]
struct BlockMeta {
    block_size: u32,
    lora_id: Option<i64>,
    medium: Option<String>,
    lora_name: Option<String>,
    /// `None` when the store omitted `extra_keys`, `Some(keys)` when it carried an entry.
    extra_keys: Option<Vec<ExtraKeyValue>>,
    group_idx: Option<u32>,
    kv_cache_spec_kind: Option<String>,
    kv_cache_spec_sliding_window: Option<u32>,
    locality: Option<String>,
    ownership: Option<String>,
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
            medium: stored.medium.clone(),
            lora_name: stored.lora_name.clone(),
            extra_keys,
            group_idx: stored.group_idx,
            kv_cache_spec_kind: stored.kv_cache_spec_kind.clone(),
            kv_cache_spec_sliding_window: stored.kv_cache_spec_sliding_window,
            locality: stored.locality.clone(),
            ownership: stored.ownership.clone(),
        }
    }

    fn to_empty_proto(&self, parent: Option<pb::BlockHash>) -> pb::BlockStored {
        pb::BlockStored {
            block_hashes: Vec::new(),
            parent_block_hash: parent,
            token_ids: Vec::new(),
            block_size: self.block_size,
            lora_id: self.lora_id,
            medium: self.medium.clone(),
            lora_name: self.lora_name.clone(),
            extra_keys: Vec::new(),
            group_idx: self.group_idx,
            kv_cache_spec_kind: self.kv_cache_spec_kind.clone(),
            kv_cache_spec_sliding_window: self.kv_cache_spec_sliding_window,
            locality: self.locality.clone(),
            ownership: self.ownership.clone(),
            session_id: None,
            lookahead_token_ids: Vec::new(),
            reuse_report: false,
        }
    }
}

/// What a store said about one of its blocks.
struct StoredBlock {
    hash: ExternalBlockHash,
    token_ids: TokenIds,
    /// `None` when the store has no lookahead tokens.
    lookahead_token_ids: Option<TokenIds>,
    meta: Arc<BlockMeta>,
}

/// Token ids as varints: most take two or three bytes.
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

#[derive(Clone)]
struct Held {
    block: Arc<StoredBlock>,
    /// How many blocks of the cache hold it.
    copies: u32,
}

/// The blocks one rank's device cache holds, as of the batch before `next`.
pub(super) struct Blocks {
    places: BTreeMap<Place, Ledger<Held>>,
    metas: Metas,
    held_blocks: usize,
    max_blocks: usize,
    next: u64,
    /// Batches were lost, a digest key collided, or the block cap was exceeded since the
    /// cache was last cleared: the ledger may lack blocks that the cache holds.
    incomplete: bool,
}

impl Default for Blocks {
    fn default() -> Self {
        Self::with_max_blocks(DEFAULT_MAX_BLOCKS)
    }
}

impl Blocks {
    fn with_max_blocks(max_blocks: usize) -> Self {
        Self {
            places: BTreeMap::new(),
            metas: Metas::default(),
            held_blocks: 0,
            max_blocks,
            next: 0,
            incomplete: false,
        }
    }

    /// Applies the next batch of the stream. One not numbered `next` follows lost batches;
    /// the first follows any the engine published before the server connected.
    pub fn apply(&mut self, sequenced: &SequencedKvEventBatch) {
        if sequenced.sequence_number != self.next {
            self.places.clear();
            self.metas = Metas::default();
            self.held_blocks = 0;
            self.incomplete = true;
        }
        for event in &sequenced.batch.events {
            match event {
                KvCacheEvent::BlockStored(stored) => self.store(stored),
                KvCacheEvent::BlockRemoved(removed) => self.remove(removed),
                KvCacheEvent::AllBlocksCleared(cleared)
                    if cleared.medium.is_none()
                        || cleared.medium.as_deref() == Some(DEVICE_MEDIUM) =>
                {
                    self.places.clear();
                    self.metas = Metas::default();
                    self.held_blocks = 0;
                    self.incomplete = false;
                }
                KvCacheEvent::AllBlocksCleared(_) => {}
            }
        }
        self.next = sequenced.sequence_number + 1;
    }

    /// The stream items of a snapshot of the blocks held now, `snapshot_end` last. Taking it
    /// copies the ledgers and shares the blocks, so it can be done under the lock that `apply`
    /// takes; the items walk every block, so read them off the threads that serve requests.
    pub fn snapshot(
        &self,
    ) -> impl Iterator<Item = pb::subscribe_kv_events_response::Item> + Send + use<> {
        use pb::subscribe_kv_events_response::Item;

        let ledgers: Vec<_> = self.places.values().cloned().collect();
        let mut left = ledgers.into_iter().flat_map(stores).map(|store| pb::KvCacheEvent {
            event: Some(pb::kv_cache_event::Event::BlockStored(store)),
        });
        let mut end = Some(pb::KvSnapshotEnd {
            next_sequence_number: self.next,
            complete: !self.incomplete,
        });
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

    fn store(&mut self, stored: &BlockStored) {
        if stored.reuse_report
            || stored.medium.as_deref() != Some(DEVICE_MEDIUM)
            || !is_tracked_kind(stored.kv_cache_spec_kind.as_deref())
        {
            return;
        }
        let size = stored.block_size as usize;
        // The engine leaves null and masked blocks out of the hashes but not out of the
        // tokens: such a store's tokens cannot be told apart per block.
        if size == 0 || stored.token_ids.len() != stored.block_hashes.len() * size {
            return;
        }

        let place = place(stored.group_idx, &stored.locality, &stored.ownership);
        let ledger = self.places.entry(place).or_default();
        if let Some(parent_hash) = &stored.parent_block_hash {
            let parent_key = hash_key(parent_hash);
            if ledger.get(parent_key).is_some_and(|held| held.block.hash != *parent_hash) {
                self.incomplete = true;
                return;
            }
        }
        let mut of_store: Option<Arc<BlockMeta>> = None;
        let mut prev_extra: Option<&Option<Vec<ExtraKeyValue>>> = None;
        let mut parent = stored.parent_block_hash.as_ref().map(hash_key);
        let mut incomplete = false;
        for (at, hash) in stored.block_hashes.iter().enumerate() {
            let key = hash_key(hash);
            match ledger.get_mut(key) {
                Some(held) if held.block.hash == *hash => held.copies += 1,
                Some(_) => {
                    incomplete = true;
                    break;
                }
                None => {
                    if self.held_blocks >= self.max_blocks {
                        incomplete = true;
                        break;
                    }
                    let cur_extra = stored.extra_keys.as_deref().and_then(|e| e.get(at));
                    let meta = match (&of_store, prev_extra) {
                        (Some(meta), prev) if prev == cur_extra => meta.clone(),
                        _ => self.metas.shared(BlockMeta::from_store(stored, at)),
                    };
                    of_store = Some(meta.clone());
                    prev_extra = cur_extra;
                    let lookahead =
                        stored.lookahead_token_ids.as_deref().and_then(|ids| ids.get(at));
                    let block = StoredBlock {
                        hash: hash.clone(),
                        token_ids: TokenIds::new(&stored.token_ids[at * size..][..size]),
                        lookahead_token_ids: lookahead.map(|ids| TokenIds::new(ids)),
                        meta,
                    };
                    let held = Held {
                        block: Arc::new(block),
                        copies: 1,
                    };
                    ledger.store(key, held, parent);
                    self.held_blocks += 1;
                }
            }
            parent = Some(key);
        }
        self.incomplete |= incomplete;
    }

    fn remove(&mut self, removed: &BlockRemoved) {
        if removed.medium.as_deref() != Some(DEVICE_MEDIUM) {
            return;
        }
        let place = place(removed.group_idx, &removed.locality, &removed.ownership);
        let Some(ledger) = self.places.get_mut(&place) else {
            return;
        };
        let mut collision = false;
        for hash in &removed.block_hashes {
            let key = hash_key(hash);
            match ledger.get_mut(key) {
                Some(held) if held.block.hash != *hash => collision = true,
                Some(held) if held.copies > 1 => held.copies -= 1,
                _ => {
                    if ledger.remove(key) {
                        self.held_blocks -= 1;
                    }
                }
            }
        }
        self.incomplete |= collision;
    }
}

/// Full-attention GPU cache groups form contiguous prefix chains; non-full-attention
/// groups (such as `mamba` and `sliding_window`) mask or recycle blocks so their
/// blocks cannot be chained back to a root. Mirrors `KVCacheSpecKind` in
/// `vllm/v1/kv_cache_interface.py`.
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

/// Deduplicates [`BlockMeta`] across held blocks: most blocks share identical metadata
/// unless their `extra_keys` differ (such as multimodal blocks).
#[derive(Default)]
struct Metas {
    by_meta: FxHashSet<Arc<BlockMeta>>,
    /// The size at which entries no block uses are next dropped.
    sweep_at: usize,
}

impl Metas {
    fn shared(&mut self, meta: BlockMeta) -> Arc<BlockMeta> {
        if let Some(existing) = self.by_meta.get(&meta) {
            return existing.clone();
        }
        if self.by_meta.len() >= self.sweep_at {
            self.by_meta.retain(|meta| Arc::strong_count(meta) > 1);
            // Arbitrary floor; doubling keeps the sweeps amortized.
            self.sweep_at = (2 * self.by_meta.len()).max(64);
        }
        let meta = Arc::new(meta);
        self.by_meta.insert(meta.clone());
        meta
    }
}

/// The ledger's blocks as stores, each after the store that holds its parent.
fn stores(ledger: Ledger<Held>) -> impl Iterator<Item = pb::BlockStored> + Send {
    ledger.chains().into_iter().flat_map(move |chain| {
        let parent = chain.parent.and_then(|parent| ledger.get(parent));
        chain_stores(
            parent.map(|held| hash_to_proto(held.block.hash.clone())),
            &chain.blocks,
        )
    })
}

/// One chain as stores: consecutive blocks with the same [`BlockMeta`] share a store, and each
/// further copy of a block is a store of its own, after the chain's.
fn chain_stores(mut parent: Option<pb::BlockHash>, blocks: &[(u64, Held)]) -> Vec<pb::BlockStored> {
    let mut stores: Vec<pb::BlockStored> = Vec::new();
    let mut copies = Vec::new();
    let mut last: Option<&StoredBlock> = None;
    for (_, held) in blocks {
        let block = &*held.block;
        // A store has lookahead tokens for all of its blocks or for none.
        let joins = last.is_some_and(|last| {
            Arc::ptr_eq(&last.meta, &block.meta)
                && last.lookahead_token_ids.is_some() == block.lookahead_token_ids.is_some()
        });
        let fits = |store: &pb::BlockStored| {
            let blocks = store.block_hashes.len();
            blocks < STORE_BLOCKS && (blocks + 1) * store.block_size as usize <= STORE_TOKEN_IDS
        };
        match stores.last_mut() {
            Some(store) if joins && fits(store) => append(store, block),
            _ => stores.push(store_of(parent.clone(), block)),
        }
        copies.extend((1..held.copies).map(|_| store_of(parent.clone(), block)));
        parent = Some(hash_to_proto(block.hash.clone()));
        last = Some(block);
    }
    stores.extend(copies);
    stores
}

/// A store of `block` alone.
fn store_of(parent: Option<pb::BlockHash>, block: &StoredBlock) -> pb::BlockStored {
    let mut store = block.meta.to_empty_proto(parent);
    append(&mut store, block);
    store
}

/// Adds `block` to the end of a store whose blocks have its `meta`.
fn append(store: &mut pb::BlockStored, block: &StoredBlock) {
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

    fn proto_to_native_store(stored: pb::BlockStored) -> BlockStored {
        let extra_keys = (!stored.extra_keys.is_empty()).then(|| {
            stored
                .extra_keys
                .into_iter()
                .map(|entry| Some(entry.keys.into_iter().map(proto_to_native_extra_key).collect()))
                .collect()
        });
        let lookahead_token_ids = (!stored.lookahead_token_ids.is_empty())
            .then(|| stored.lookahead_token_ids.into_iter().map(|t| t.ids).collect());
        BlockStored {
            block_hashes: stored.block_hashes.into_iter().map(proto_to_native_hash).collect(),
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
        }
    }

    /// A store of one to three new blocks after `parent`, with or without each optional part.
    fn new_store(
        rng: &mut Seeded,
        last_hash: &mut u64,
        group_idx: Option<u32>,
        parent: Option<u64>,
    ) -> BlockStored {
        let blocks = 1 + rng.below(3) as usize;
        let size = 1 + rng.below(2) as usize;
        // Some take one byte as a varint, some five.
        let id = |rng: &mut Seeded| (rng.below(3) << (30 * rng.below(2))) as u32;
        let (keys, lookahead) = (rng.below(3) == 0, rng.below(4) == 0);
        let block_hashes = (0..blocks).map(|_| {
            *last_hash += 1;
            hash(*last_hash)
        });
        // Match the engine's shape: one empty entry per block when there are no extra keys.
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

    /// One proto store per block of `store`, saying of that block what `store` says, without the
    /// session.
    fn per_block(store: &pb::BlockStored) -> Vec<pb::BlockStored> {
        let size = store.block_size as usize;
        let mut parent = store.parent_block_hash.clone();
        let rest = pb::BlockStored {
            block_hashes: Vec::new(),
            token_ids: Vec::new(),
            session_id: None,
            ..store.clone()
        };
        let blocks = store.block_hashes.iter().enumerate().map(|(at, hash)| pb::BlockStored {
            block_hashes: vec![hash.clone()],
            parent_block_hash: parent.replace(hash.clone()),
            token_ids: store.token_ids[at * size..][..size].to_vec(),
            extra_keys: store.extra_keys.get(at).cloned().into_iter().collect(),
            lookahead_token_ids: (store.lookahead_token_ids.get(at).cloned().into_iter()).collect(),
            ..rest.clone()
        });
        blocks.collect()
    }

    /// The stores of a snapshot of `blocks`, in order. Checks that the stores and the
    /// responses keep to their limits.
    fn snapshot_stores(blocks: &Blocks) -> Vec<pb::BlockStored> {
        use pb::subscribe_kv_events_response::Item;

        let stores = blocks.snapshot().filter_map(|item| {
            let response = pb::SubscribeKvEventsResponse { item: Some(item) };
            assert!(response.encoded_len() < 2 * RESPONSE_BYTES);
            match response.item {
                Some(Item::SnapshotBlocks(blocks)) => {
                    Some(blocks.events.into_iter().map(|e| match e.event {
                        Some(pb::kv_cache_event::Event::BlockStored(store)) => store,
                        other => panic!("expected BlockStored in GPU-only snapshot, got {other:?}"),
                    }))
                }
                _ => None,
            }
        });
        let stores: Vec<_> = stores.flatten().collect();
        for store in &stores {
            let most = STORE_BLOCKS.min(STORE_TOKEN_IDS / store.block_size as usize);
            assert!(store.block_hashes.len() <= most);
        }
        stores
    }

    /// What a snapshot of `blocks` says, as one store per block and copy, by `(group_idx, hash)`.
    /// Checks that each block follows its parent in the same group.
    fn snapshot(blocks: &Blocks) -> Vec<pb::BlockStored> {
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

    /// Over seeded stores, removes and clears, a snapshot says what a plain map of the held
    /// blocks says, and a snapshot followed by the next hundred batches gives the state that
    /// every batch gives. Removes take leaves only: a block whose parent was removed is left
    /// out of a snapshot, so a state loaded from one cannot get it back when the parent
    /// returns.
    #[test]
    fn a_snapshot_then_the_later_batches_equals_every_batch() {
        let mut rng = Seeded(0x9E37_79B9_7F4A_7C15);
        // Each held block as one proto store, keyed by `(group_idx, hash)`, with its copy count.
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
            // Rarely: a clear makes every state equal; a non-GPU clear leaves GPU blocks alone.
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
                // A held block again, or new blocks after a held block or none.
                let again = rng.one_of(&group_hashes).filter(|_| roll == 7);
                let mut store = match again {
                    Some(again) => proto_to_native_store(held[&(group, again)].0.clone()),
                    None => {
                        let parent = rng.one_of(&group_hashes).filter(|_| rng.below(4) != 0);
                        new_store(&mut rng, &mut last_hash, group, parent)
                    }
                };
                store.session_id = Some("session".to_string());
                match roll {
                    8 => store.medium = Some("CPU".to_string()),
                    9 => store.reuse_report = true,
                    // Its tokens no longer divide among its blocks.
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
            from_snapshot.iter_mut().for_each(|blocks| blocks.apply(&batch));

            if sequence_number % 100 == 99 {
                let expected = held.values().flat_map(|(block, copies)| {
                    std::iter::repeat_n(block.clone(), *copies as usize)
                });
                assert_eq!(snapshot(&blocks), expected.collect::<Vec<_>>());
                if let Some(from_snapshot) = &from_snapshot {
                    assert_eq!(snapshot(from_snapshot), snapshot(&blocks));
                }

                let stores = snapshot_stores(&blocks)
                    .into_iter()
                    .map(|s| KvCacheEvent::BlockStored(proto_to_native_store(s)));
                let loaded = from_snapshot.insert(Blocks::default());
                loaded.apply(&self::batch(sequence_number, stores));
            }
        }
    }

    /// A chain too long for one store is cut into stores, and stores too large for one
    /// response into responses, that still say what was stored.
    #[test]
    fn a_long_chain_is_cut_into_stores_and_responses() {
        for size in [1, 128] {
            let chain = 4 * STORE_BLOCKS + 1;
            let store = BlockStored {
                block_hashes: (1..=chain as u64).map(hash).collect(),
                // Five bytes each.
                token_ids: vec![u32::MAX; chain * size],
                block_size: size as u32,
                medium: Some(DEVICE_MEDIUM.to_string()),
                ..Default::default()
            };
            let mut blocks = Blocks::default();
            blocks.apply(&batch(0, [KvCacheEvent::BlockStored(store.clone())]));
            assert_eq!(snapshot(&blocks), per_block(&stored_to_proto(store)));
        }
    }

    #[test]
    fn a_digest_suffix_collision_marks_snapshot_incomplete() {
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
        let stored = snapshot(&blocks);
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].token_ids, vec![100]);
        let end = match blocks.snapshot().last() {
            Some(pb::subscribe_kv_events_response::Item::SnapshotEnd(end)) => end,
            other => panic!("expected snapshot end, got {other:?}"),
        };
        assert!(!end.complete);
    }

    #[test]
    fn ledger_cap_bounds_blocks_and_marks_incomplete_until_clear() {
        let mut blocks = Blocks::with_max_blocks(2);
        blocks.apply(&batch(
            0,
            [KvCacheEvent::BlockStored(BlockStored {
                block_hashes: vec![hash(1), hash(2), hash(3)],
                token_ids: vec![10, 20, 30],
                block_size: 1,
                medium: Some(DEVICE_MEDIUM.to_string()),
                ..Default::default()
            })],
        ));
        assert_eq!(snapshot(&blocks).len(), 2);
        let end = match blocks.snapshot().last() {
            Some(pb::subscribe_kv_events_response::Item::SnapshotEnd(end)) => end,
            other => panic!("expected snapshot end, got {other:?}"),
        };
        assert!(!end.complete);

        blocks.apply(&batch(
            1,
            [KvCacheEvent::AllBlocksCleared(AllBlocksCleared {
                medium: Some(DEVICE_MEDIUM.to_string()),
            })],
        ));
        let end = match blocks.snapshot().last() {
            Some(pb::subscribe_kv_events_response::Item::SnapshotEnd(end)) => end,
            other => panic!("expected snapshot end, got {other:?}"),
        };
        assert!(end.complete);
    }
}
