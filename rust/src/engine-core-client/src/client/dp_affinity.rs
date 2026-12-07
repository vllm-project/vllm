// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prefix affinity for the frontend's data-parallel load balancer
//! (`--data-parallel-lb-policy prefix-affinity`).
//!
//! Every DP engine has its own prefix cache, so a request that continues a
//! prompt prefix this frontend already routed, such as the next turn of a
//! session, goes to the engine that was sent that prefix, unless the KV guard
//! or the imbalance guard finds that engine overloaded. Other requests go to
//! the engine with the fewest requests in flight among those the guards accept.
//! Prompts are keyed by chained hashes of their full blocks, so a table of the
//! routed keys gives each engine's longest routed prefix of a prompt. An
//! explicit `X-data-parallel-rank` wins; the router only records it.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Engines are tracked in a `u64` bit mask.
pub const MAX_ENGINES: usize = 64;

/// Tokens per key block.
pub const BLOCK_TOKENS: usize = 256;

/// Table entries unused for this many seconds are ignored and dropped.
const TTL_S: u32 = 3600;

/// Table entries kept at most; the least recently used go first.
const MAX_ENTRIES: usize = 2_000_000;

/// How often expired table entries are swept, in seconds.
const SWEEP_INTERVAL_S: u32 = 30;

/// A match that ends at a junction still continues a session from this many
/// tokens on: a long shared history is worth following.
const FORK_MIN_TOKENS: u64 = 32_768;

/// KV guard: an engine whose KV share would pass `KV_HIGH` with the prompt is
/// overloaded if another engine would stay at or below `KV_HIGH - KV_MARGIN`.
const KV_HIGH: f64 = 0.95;
const KV_MARGIN: f64 = 0.10;

/// Imbalance guard: an engine whose load is above `IMBALANCE * mean + SLACK`
/// is overloaded. The slack keeps this guard to gross imbalance; the KV guard
/// handles memory pressure.
const IMBALANCE: f64 = 1.5;
const SLACK: f64 = 1.0;

/// Loads closer than this are treated as equal.
const LOAD_EPS: f64 = 1e-9;

/// The routing keys of one request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AffinityKeys {
    /// One chained key per full block of the prompt.
    pub keys: Vec<u64>,
    /// Prompt length in tokens: the request's contribution to its engine's
    /// in-flight prompt tokens.
    pub prompt_tokens: u64,
    /// Leading prompt tokens the engine may read from its prefix cache for
    /// the request (`None` = no limit); it computes the rest of the prompt in
    /// blocks of the request's own.
    pub prefix_cache_hit_limit: Option<u64>,
}

impl AffinityKeys {
    /// The keys of the leading blocks the engine may read from its prefix
    /// cache for the request: the only blocks it shares with other requests.
    pub fn readable_keys(&self, block_tokens: usize) -> &[u64] {
        let len = self.keys.len() as u64;
        let readable = (self.prefix_cache_hit_limit)
            .map_or(len, |limit| (limit / block_tokens as u64).min(len));
        &self.keys[..readable as usize]
    }
}

/// A multimodal item of a prompt: its hash (the request's `identifier`, the
/// hash the engine's prefix-cache block hashes use) and the prompt positions
/// of its placeholder tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmItem<'a> {
    pub hash: &'a [u8],
    pub offset: usize,
    pub length: usize,
}

/// A key for `value`. Keys only need to be equal for equal prompts within
/// this process, so std's hasher does; 0 stays free to mean "no successor".
fn key_of(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish().max(1)
}

/// The keys of a prompt: one per full block of `block_tokens` tokens, chained
/// on the blocks before it and seeded with `salt` (the request's cache salt
/// and LoRA name, which also separate its prefix-cache blocks). As in the
/// engine's block hashes, the key of a block that overlaps the placeholder of
/// an item of `mm` also covers the item's hash and its offset from the block's
/// start: the placeholder tokens are the same for every image of one size.
pub fn prompt_keys(
    tokens: &[u32],
    salt: &[&[u8]],
    mm: &[MmItem<'_>],
    block_tokens: usize,
) -> AffinityKeys {
    let mut keys = Vec::with_capacity(tokens.len() / block_tokens);
    let mut prev = key_of(salt);
    for (index, block) in tokens.chunks_exact(block_tokens).enumerate() {
        prev = key_of((prev, block));
        let start = index * block_tokens;
        for item in mm {
            let overlaps = item.offset < start + block_tokens
                && item.offset.saturating_add(item.length) > start;
            if overlaps {
                let offset_in_block = (item.offset as u64).wrapping_sub(start as u64);
                prev = key_of((prev, item.hash, offset_in_block));
            }
        }
        keys.push(prev);
    }
    AffinityKeys {
        keys,
        prompt_tokens: tokens.len() as u64,
        prefix_cache_hit_limit: None,
    }
}

#[derive(Debug, Clone, Copy)]
struct Entry {
    /// Engines this prefix was routed to.
    mask: u64,
    /// The block key that followed this one (0 = none seen yet).
    next: u64,
    /// Seconds since the router started.
    last_used: u32,
    /// The engine this prefix was routed to last.
    owner: u8,
    /// Followed by two different blocks: a shared prefix or a fork point.
    junction: bool,
}

impl Entry {
    fn live(&self, now_s: u32) -> bool {
        now_s.saturating_sub(self.last_used) <= TTL_S
    }
}

/// The prompts of this frontend's in-flight requests on one engine, in
/// tokens. Requests that share a prefix share its KV-cache blocks in the
/// engine, so a block that several of them hold is counted once. A request
/// shares only the blocks the engine may read from its prefix cache for it
/// ([`AffinityKeys::readable_keys`]); the rest of its prompt counts in full.
#[derive(Debug, Default)]
pub struct InflightPrompts {
    /// In-flight requests holding each block key.
    holders: HashMap<u64, u32>,
    /// Tokens of the distinct shared blocks plus each request's prompt
    /// tokens past its shared blocks.
    tokens: u64,
}

impl InflightPrompts {
    /// Prompt tokens in flight, each shared block counted once.
    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    /// Count the prompt of a request admitted to the engine.
    pub fn add(&mut self, keys: &AffinityKeys, block_tokens: usize) {
        let shared = keys.readable_keys(block_tokens);
        for &key in shared {
            let holders = self.holders.entry(key).or_insert(0);
            if *holders == 0 {
                self.tokens += block_tokens as u64;
            }
            *holders += 1;
        }
        self.tokens += unshared_tokens(keys, shared.len(), block_tokens);
    }

    /// Release a prompt counted by [`Self::add`].
    pub fn remove(&mut self, keys: &AffinityKeys, block_tokens: usize) {
        let shared = keys.readable_keys(block_tokens);
        for key in shared {
            let Some(holders) = self.holders.get_mut(key) else {
                continue;
            };
            *holders -= 1;
            if *holders == 0 {
                self.holders.remove(key);
                self.tokens -= block_tokens as u64;
            }
        }
        self.tokens = self.tokens.saturating_sub(unshared_tokens(keys, shared.len(), block_tokens));
    }

    /// Tokens of a prompt's leading blocks that in-flight requests on the
    /// engine already hold and that the engine may read from its prefix
    /// cache for this prompt: the tokens [`Self::add`] would not count again.
    /// Keys are chained, so the held blocks of a prompt are always a prefix
    /// of it.
    pub fn held_tokens(&self, keys: &AffinityKeys, block_tokens: usize) -> u64 {
        let readable = keys.readable_keys(block_tokens);
        let held = readable.iter().take_while(|key| self.holders.contains_key(key)).count();
        held as u64 * block_tokens as u64
    }
}

/// Prompt tokens past the first `shared` blocks: the request's own.
fn unshared_tokens(keys: &AffinityKeys, shared: usize, block_tokens: usize) -> u64 {
    (keys.prompt_tokens).saturating_sub(shared as u64 * block_tokens as u64)
}

/// What the router knows about one engine when it routes a request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineLoad {
    /// Prompt tokens of this frontend's in-flight requests on the engine,
    /// each block they share counted once ([`InflightPrompts`]).
    pub tokens: u64,
    /// Tokens of the routed request's leading prompt blocks that in-flight
    /// requests on the engine already hold and that it may read from the
    /// prefix cache ([`InflightPrompts::held_tokens`]): the request adds only
    /// the rest of its prompt to that engine's KV cache.
    pub held_tokens: u64,
    /// Requests on the engine (the registry's request routing score): its
    /// running and waiting requests plus admissions not yet in its report.
    pub requests: u64,
    /// Latest engine-reported KV-cache usage (0..1), if fresh.
    pub kv_usage: Option<f64>,
    /// KV capacity in tokens, if the engine reported it.
    pub capacity_tokens: Option<u64>,
    /// The engine's `max_num_seqs` (0 = unknown).
    pub max_num_seqs: u64,
}

impl EngineLoad {
    fn capacity(&self) -> Option<f64> {
        self.capacity_tokens.filter(|&c| c > 0).map(|c| c as f64)
    }

    /// KV share in use: the engine's report or the in-flight prompt tokens,
    /// whichever is larger (reports lag admissions; tokens miss outputs and
    /// recurrent-state pages).
    fn kv_share(&self) -> f64 {
        let from_tokens = self.capacity().map_or(0.0, |c| self.tokens as f64 / c);
        self.kv_usage.unwrap_or(0.0).max(from_tokens)
    }

    /// KV share in use after admitting a prompt of `prompt_tokens` tokens,
    /// less the blocks of it the engine already holds and may read for it
    /// (`None` if the capacity is unknown).
    fn kv_share_after(&self, prompt_tokens: u64) -> Option<f64> {
        let added = prompt_tokens.saturating_sub(self.held_tokens);
        self.capacity().map(|c| self.kv_share() + added as f64 / c)
    }

    /// Load used for ties and the imbalance guard: KV share plus slot share.
    fn load(&self) -> f64 {
        let slots = if self.max_num_seqs > 0 {
            self.requests as f64 / self.max_num_seqs as f64
        } else {
            0.0
        };
        self.kv_share() + slots
    }
}

/// Which branch of the policy placed a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Continuation kept on the engine holding its longest prefix.
    Sticky,
    /// New session (or a short match at a junction).
    New,
    /// No full block to key on, placed as a new session.
    NoKey,
    /// Continuation moved: its engine was over the KV guard.
    SpillKv,
    /// Continuation moved: its engine was over the imbalance guard.
    SpillLoad,
    /// Continuation kept although overloaded: no engine had room.
    StayOverloaded,
    /// Explicit `X-data-parallel-rank`; only recorded.
    Pinned,
}

/// One routing decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Choice {
    /// Position of the chosen engine in the `loads` slice.
    pub engine: usize,
    pub decision: Decision,
    /// Prompt tokens the chosen engine was already sent (router's view).
    pub matched_tokens: u64,
    /// Longest such match over all engines.
    pub best_matched_tokens: u64,
}

/// Longest routed prefix of a request per engine.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Match {
    /// Matched leading blocks per engine.
    blocks: Vec<u32>,
    /// Max of `blocks`.
    best: u32,
    /// Owner of the deepest matched key, if it holds the longest match.
    owner: Option<usize>,
    /// The deepest matched key is a junction.
    junction: bool,
}

/// The prefix-affinity router (one per frontend process).
pub struct AffinityRouter {
    table: HashMap<u64, Entry>,
    last_sweep_s: u32,
    /// Where the scan that breaks load ties starts; every new session moves
    /// it, so ties do not pile onto engine 0.
    rotate: usize,
    /// [`BLOCK_TOKENS`]; tests use smaller blocks.
    block_tokens: usize,
    /// [`MAX_ENTRIES`]; tests use a smaller table.
    max_entries: usize,
}

impl Default for AffinityRouter {
    fn default() -> Self {
        Self {
            table: HashMap::new(),
            last_sweep_s: 0,
            rotate: 0,
            block_tokens: BLOCK_TOKENS,
            max_entries: MAX_ENTRIES,
        }
    }
}

impl std::fmt::Debug for AffinityRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AffinityRouter")
            .field("table_len", &self.table.len())
            .finish_non_exhaustive()
    }
}

impl AffinityRouter {
    /// Route one request over `loads` (one per engine, in a fixed engine
    /// order) at `now_s` seconds since the router started, and record the
    /// choice.
    pub fn route(&mut self, keys: &AffinityKeys, loads: &[EngineLoad], now_s: u32) -> Choice {
        let m = self.lookup(&keys.keys, loads.len(), now_s);
        let choice = self.decide(&m, keys, loads);
        self.record(&keys.keys, choice, now_s)
    }

    /// Record a request routed by an explicit rank, so that later turns of
    /// its session follow it.
    pub fn record_pinned(
        &mut self,
        keys: &AffinityKeys,
        engine: usize,
        num_engines: usize,
        now_s: u32,
    ) -> Choice {
        let m = self.lookup(&keys.keys, num_engines, now_s);
        let choice = self.choice(&m, engine, Decision::Pinned);
        self.record(&keys.keys, choice, now_s)
    }

    fn lookup(&self, keys: &[u64], num_engines: usize, now_s: u32) -> Match {
        let all = if num_engines == MAX_ENGINES {
            u64::MAX
        } else {
            (1u64 << num_engines) - 1
        };
        let mut blocks = vec![0u32; num_engines];
        let mut alive = all;
        let mut depth = 0u32;
        let mut owner = None;
        let mut junction = false;
        for &key in keys {
            let Some(entry) = self.table.get(&key).filter(|e| e.live(now_s)) else {
                break;
            };
            let m = entry.mask & alive;
            if m == 0 {
                break;
            }
            if m != alive {
                for_each_bit(alive & !m, |e| blocks[e] = depth);
                alive = m;
            }
            depth += 1;
            let o = entry.owner as usize;
            owner = (m >> o & 1 == 1).then_some(o);
            junction = entry.junction;
        }
        for_each_bit(alive, |e| blocks[e] = depth);
        Match {
            blocks,
            best: depth,
            owner,
            junction,
        }
    }

    fn choice(&self, m: &Match, engine: usize, decision: Decision) -> Choice {
        let block = self.block_tokens as u64;
        Choice {
            engine,
            decision,
            matched_tokens: m.blocks[engine] as u64 * block,
            best_matched_tokens: m.best as u64 * block,
        }
    }

    fn decide(&mut self, m: &Match, keys: &AffinityKeys, loads: &[EngineLoad]) -> Choice {
        // A match that ends at a junction (a shared system prompt, a fork
        // point) is followed only when it is long: following a short one
        // would pile unrelated sessions onto one engine.
        let best_tokens = m.best as u64 * self.block_tokens as u64;
        let continuation = m.best > 0 && (!m.junction || best_tokens >= FORK_MIN_TOKENS);
        let prompt = keys.prompt_tokens;
        let (engine, decision) = if continuation {
            let target = (m.owner)
                .unwrap_or_else(|| self.least_loaded(loads, |e| m.blocks[e] == m.best, &m.blocks));
            match overload(target, prompt, loads) {
                None => (target, Decision::Sticky),
                Some(reason) => {
                    // Spill to the accepted engine with the longest match,
                    // then the lowest load; later turns follow it there.
                    let spill = (0..loads.len())
                        .filter(|&e| e != target && overload(e, prompt, loads).is_none())
                        .min_by(|&a, &b| {
                            m.blocks[b]
                                .cmp(&m.blocks[a])
                                .then(loads[a].load().total_cmp(&loads[b].load()))
                        });
                    match spill {
                        Some(e) => (e, reason),
                        None => (target, Decision::StayOverloaded),
                    }
                }
            }
        } else {
            let e = self.fewest_requests(loads, prompt, &m.blocks);
            self.rotate = self.rotate.wrapping_add(1);
            let d = if keys.keys.is_empty() {
                Decision::NoKey
            } else {
                Decision::New
            };
            (e, d)
        };
        self.choice(m, engine, decision)
    }

    /// The engine for a new session with a prompt of `prompt` tokens: the
    /// fewest requests in flight among the engines the overload guards
    /// accept, ties in the load order of [`Self::least_loaded`]. Every request
    /// is a decode row that takes part of its engine's per-step token budget,
    /// so the engine with the fewest has the most room left for prompts;
    /// placing by KV share alone lets engines that hold short sessions collect
    /// more of them. With no engine accepted, the lowest load decides.
    fn fewest_requests(&self, loads: &[EngineLoad], prompt: u64, blocks: &[u32]) -> usize {
        let accepted = (0..loads.len())
            .filter(|&e| overload(e, prompt, loads).is_none())
            .fold(0u64, |mask, e| mask | 1u64 << e);
        if accepted == 0 {
            return self.least_loaded(loads, |_| true, blocks);
        }
        let accepted = |e: usize| accepted >> e & 1 == 1;
        let fewest = (0..loads.len())
            .filter(|&e| accepted(e))
            .map(|e| loads[e].requests)
            .min()
            .expect("at least one accepted engine");
        self.least_loaded(
            loads,
            |e| accepted(e) && loads[e].requests == fewest,
            blocks,
        )
    }

    /// Lowest load among the engines `eligible` accepts; ties go to the
    /// longer partial match, then fewer requests, then a rotating start.
    fn least_loaded(
        &self,
        loads: &[EngineLoad],
        eligible: impl Fn(usize) -> bool,
        blocks: &[u32],
    ) -> usize {
        let n = loads.len();
        let mut best: Option<usize> = None;
        for i in 0..n {
            let e = (self.rotate + i) % n;
            if !eligible(e) {
                continue;
            }
            let better = match best {
                None => true,
                Some(b) => {
                    let (le, lb) = (loads[e].load(), loads[b].load());
                    if (le - lb).abs() > LOAD_EPS {
                        le < lb
                    } else if blocks[e] != blocks[b] {
                        blocks[e] > blocks[b]
                    } else {
                        loads[e].requests < loads[b].requests
                    }
                }
            };
            if better {
                best = Some(e);
            }
        }
        best.expect("at least one eligible engine")
    }

    /// Record that `choice.engine` was sent the prefixes `keys`, then sweep
    /// the table when due.
    fn record(&mut self, keys: &[u64], choice: Choice, now_s: u32) -> Choice {
        let engine = choice.engine;
        for (i, &key) in keys.iter().enumerate() {
            let next = keys.get(i + 1).copied().unwrap_or(0);
            let fresh = Entry {
                mask: 0,
                next: 0,
                last_used: now_s,
                owner: engine as u8,
                junction: false,
            };
            let entry = self.table.entry(key).or_insert(fresh);
            if !entry.live(now_s) {
                *entry = fresh;
            }
            entry.mask |= 1u64 << engine;
            entry.owner = engine as u8;
            entry.last_used = now_s;
            if next != 0 {
                if entry.next == 0 {
                    entry.next = next;
                } else if entry.next != next {
                    entry.junction = true;
                }
            }
        }
        self.maybe_sweep(now_s);
        choice
    }

    fn maybe_sweep(&mut self, now_s: u32) {
        let over = self.table.len() > self.max_entries;
        if !over && now_s < self.last_sweep_s.saturating_add(SWEEP_INTERVAL_S) {
            return;
        }
        self.last_sweep_s = now_s;
        self.table.retain(|_, e| e.live(now_s));
        let cap = self.max_entries;
        if self.table.len() > cap {
            // Drop the least recently used entries down to 90% of the cap.
            let mut times: Vec<u32> = self.table.values().map(|e| e.last_used).collect();
            let drop = times.len() - cap * 9 / 10;
            let (_, &mut cutoff, _) = times.select_nth_unstable(drop - 1);
            // All entries older than the cutoff go, then entries at the cutoff
            // until `drop` are gone.
            let mut excess = drop - times.iter().filter(|&&t| t < cutoff).count();
            self.table.retain(|_, e| {
                if e.last_used < cutoff {
                    false
                } else if e.last_used == cutoff && excess > 0 {
                    excess -= 1;
                    false
                } else {
                    true
                }
            });
        }
    }
}

/// Why engine `t` cannot take a prompt of `prompt` tokens, if it cannot.
fn overload(t: usize, prompt: u64, loads: &[EngineLoad]) -> Option<Decision> {
    let room_elsewhere = |share: &dyn Fn(&EngineLoad) -> Option<f64>| {
        (0..loads.len())
            .any(|e| e != t && share(&loads[e]).is_some_and(|s| s <= KV_HIGH - KV_MARGIN))
    };
    match loads[t].kv_share_after(prompt) {
        Some(after) if after > KV_HIGH => {
            if room_elsewhere(&|l: &EngineLoad| l.kv_share_after(prompt)) {
                return Some(Decision::SpillKv);
            }
        }
        Some(_) => {}
        // Capacity unknown: the engines' reported usage only.
        None => {
            if loads[t].kv_usage.is_some_and(|u| u > KV_HIGH)
                && room_elsewhere(&|l: &EngineLoad| l.kv_usage)
            {
                return Some(Decision::SpillKv);
            }
        }
    }
    if loads.len() > 1 {
        let mean = loads.iter().map(EngineLoad::load).sum::<f64>() / loads.len() as f64;
        if loads[t].load() > IMBALANCE * mean + SLACK {
            return Some(Decision::SpillLoad);
        }
    }
    None
}

fn for_each_bit(mut mask: u64, mut f: impl FnMut(usize)) {
    while mask != 0 {
        let b = mask.trailing_zeros() as usize;
        f(b);
        mask &= mask - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A router with 16-token blocks, so that short prompts span blocks.
    fn router() -> AffinityRouter {
        AffinityRouter {
            block_tokens: 16,
            ..AffinityRouter::default()
        }
    }

    /// The keys of a prompt in 16-token blocks.
    fn keys(tokens: &[u32]) -> AffinityKeys {
        prompt_keys(tokens, &[], &[], 16)
    }

    /// Engines with known capacity and slots, `tokens` in flight each.
    fn loads(tokens: &[u64]) -> Vec<EngineLoad> {
        tokens
            .iter()
            .map(|&t| EngineLoad {
                tokens: t,
                held_tokens: 0,
                requests: 0,
                kv_usage: None,
                capacity_tokens: Some(1_000_000),
                max_num_seqs: 128,
            })
            .collect()
    }

    /// As [`loads`], with `requests` in flight on each engine.
    fn loads_rq(tokens: &[u64], requests: &[u64]) -> Vec<EngineLoad> {
        let mut l = loads(tokens);
        for (x, &r) in l.iter_mut().zip(requests) {
            x.requests = r;
        }
        l
    }

    /// A session's prompt: a unique marker, then `len - 1` tokens of content
    /// derived from the session id (turns extend the same sequence).
    fn session(id: u32, len: usize) -> Vec<u32> {
        let mut v = vec![1_000_000 + id];
        v.extend(
            (1..len as u32)
                .map(|i| (i.wrapping_mul(2_654_435_761) ^ id.wrapping_mul(40503)) % 150_000),
        );
        v
    }

    #[test]
    fn keys_are_chained_prefix_hashes() {
        let a = keys(&session(1, 100));
        let b = keys(&session(1, 130));
        assert_eq!(a.keys.len(), 6);
        assert_eq!(b.keys.len(), 8);
        assert_eq!(a.keys[..], b.keys[..6]);
        assert_eq!((a.prompt_tokens, b.prompt_tokens), (100, 130));
        // One different token changes that block's key and every later one.
        let mut t = session(1, 100);
        t[40] ^= 1;
        let c = keys(&t);
        assert_eq!(c.keys[..2], a.keys[..2]);
        assert!(c.keys[2..].iter().zip(&a.keys[2..]).all(|(x, y)| x != y));
        // Different sessions share no key; keys are never 0.
        let d = keys(&session(2, 100));
        assert!(d.keys.iter().all(|k| !a.keys.contains(k) && *k != 0));
    }

    #[test]
    fn keys_respect_the_salt() {
        let t = session(3, 200);
        let plain = keys(&t);
        let salted = prompt_keys(&t, &[b"salt-a"], &[], 16);
        let other = prompt_keys(&t, &[b"salt-b"], &[], 16);
        assert!(salted.keys.iter().all(|k| !plain.keys.contains(k) && !other.keys.contains(k)));
        assert_eq!(prompt_keys(&t, &[b"salt-a"], &[], 16), salted);
        assert_eq!(salted.prompt_tokens, 200);
        assert!(keys(&t[..15]).keys.is_empty());
    }

    #[test]
    fn images_change_the_keys_from_the_block_of_their_placeholder() {
        // The same tokens (placeholder tokens at 40..60) with two images.
        let t = session(5, 100);
        let image = |hash: &'static [u8]| MmItem {
            hash,
            offset: 40,
            length: 20,
        };
        let text = keys(&t);
        let a = prompt_keys(&t, &[], &[image(b"image-a")], 16);
        let b = prompt_keys(&t, &[], &[image(b"image-b")], 16);
        assert_eq!(a.keys.len(), 6);
        // Blocks 0..32 come before the placeholder; from block 32..48 on,
        // every key depends on the image.
        assert_eq!(a.keys[..2], text.keys[..2]);
        assert_eq!(b.keys[..2], text.keys[..2]);
        assert!(a.keys[2..].iter().zip(&b.keys[2..]).all(|(x, y)| x != y));
        assert!(a.keys[2..].iter().zip(&text.keys[2..]).all(|(x, y)| x != y));
        assert!(a.keys.iter().all(|&k| k != 0));
        // The same image gives the same keys: a later turn still continues.
        assert_eq!(prompt_keys(&t, &[], &[image(b"image-a")], 16), a);
        let longer = prompt_keys(&session(5, 130), &[], &[image(b"image-a")], 16);
        assert_eq!(longer.keys[..6], a.keys[..]);
        // An image in the first block changes every key.
        let first_block = |hash: &'static [u8]| MmItem {
            hash,
            offset: 0,
            length: 8,
        };
        let c = prompt_keys(&t, &[], &[first_block(b"image-c")], 16);
        assert!(c.keys.iter().zip(&text.keys).all(|(x, y)| x != y));
        // So the same text with another image there is a new session, not a
        // continuation on the first image's (busier) engine; a later turn
        // about the first image continues on its engine.
        let mut r = router();
        let first = r.route(&c, &loads(&[0, 0]), 0).engine;
        let mut l = loads(&[0, 0]);
        l[first].requests = 1;
        let other = prompt_keys(&t, &[], &[first_block(b"image-d")], 16);
        let c2 = r.route(&other, &l, 1);
        assert_eq!((c2.engine, c2.decision), (1 - first, Decision::New));
        let next = prompt_keys(&session(5, 130), &[], &[first_block(b"image-c")], 16);
        let c3 = r.route(&next, &l, 2);
        assert_eq!((c3.engine, c3.decision), (first, Decision::Sticky));
    }

    #[test]
    fn turns_of_a_session_stick_and_new_sessions_spread() {
        let mut r = router();
        let mut l = loads(&[0, 0, 0, 0]);
        let mut home = Vec::new();
        for s in 0..8u32 {
            let c = r.route(&keys(&session(s, 100)), &l, 0);
            assert_eq!(c.decision, Decision::New);
            l[c.engine].tokens += 100;
            l[c.engine].requests += 1;
            home.push(c.engine);
        }
        // Two sessions per engine.
        let mut per = [0; 4];
        home.iter().for_each(|&e| per[e] += 1);
        assert_eq!(per, [2, 2, 2, 2]);
        // Later turns (longer prompts) come back to the same engine whatever
        // the (moderate) load difference.
        for turn in 1..5usize {
            for s in 0..8u32 {
                let len = 100 + 37 * turn;
                let c = r.route(&keys(&session(s, len)), &l, turn as u32);
                assert_eq!((c.engine, c.decision), (home[s as usize], Decision::Sticky));
                assert!(c.matched_tokens >= 96 && c.matched_tokens <= len as u64);
            }
        }
    }

    #[test]
    fn new_sessions_go_to_the_fewest_requests() {
        // Engine 1 has the lowest load (fewest tokens) but the most requests;
        // engine 3 has the fewest. No guard fires.
        let l = loads_rq(&[300_000, 100_000, 200_000, 400_000], &[120, 130, 125, 110]);
        let mut r = router();
        let c = r.route(&keys(&session(1, 64)), &l, 0);
        assert_eq!((c.engine, c.decision), (3, Decision::New));
        // Prompts without a full block follow the same rule.
        let c = r.route(&keys(&session(2, 10)), &l, 0);
        assert_eq!((c.engine, c.decision), (3, Decision::NoKey));
    }

    #[test]
    fn new_sessions_with_equal_requests_go_to_the_lowest_load() {
        let mut r = router();
        let mut l = loads(&[500_000, 100_000, 300_000]);
        let c = r.route(&keys(&session(1, 64)), &l, 0);
        assert_eq!((c.engine, c.decision), (1, Decision::New));
        // Engine 1 full of requests: the other two have fewer.
        l[1].requests = 128;
        let c = r.route(&keys(&session(2, 64)), &l, 0);
        assert_eq!(c.engine, 2);
        // The engine's own KV report is used when above the token estimate.
        l[2].kv_usage = Some(0.9);
        let c = r.route(&keys(&session(3, 64)), &l, 0);
        assert_eq!(c.engine, 0);
        // Short prompts (no full block) are placed the same way.
        let c = r.route(&keys(&session(4, 10)), &l, 0);
        assert_eq!((c.engine, c.decision), (0, Decision::NoKey));
    }

    #[test]
    fn ties_rotate_instead_of_piling_on_engine_zero() {
        let mut r = router();
        let l = loads(&[0, 0, 0]);
        let picks: Vec<usize> =
            (0..6).map(|s| r.route(&keys(&session(s, 64)), &l, 0).engine).collect();
        assert_eq!(picks, vec![0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn requests_ties_follow_the_load_order() {
        // Engines 0 and 2 tie on the fewest requests: the lower load (engine
        // 2) wins, although engine 3 has the lowest load overall.
        let l = loads_rq(&[300_000, 100_000, 200_000, 0], &[110, 130, 110, 120]);
        let mut r = router();
        let c = r.route(&keys(&session(1, 64)), &l, 0);
        assert_eq!(c.engine, 2);
        // Equal requests and equal loads: the rotating start spreads them.
        let mut r = router();
        let l = loads_rq(&[0, 0, 0], &[5, 5, 5]);
        let picks: Vec<usize> =
            (0..6).map(|s| r.route(&keys(&session(10 + s, 64)), &l, 0).engine).collect();
        assert_eq!(picks, vec![0, 1, 2, 0, 1, 2]);
        // Equal requests: a partial match (a shared prefix the engine was
        // sent) breaks a load tie.
        let mut r = router();
        let l = loads_rq(&[0, 0], &[5, 5]);
        let system: Vec<u32> = (0..48).map(|i| 7 + i).collect();
        let with = |s: u32| {
            let mut v = system.clone();
            v.extend(session(s, 40));
            v
        };
        let first = r.route(&keys(&with(1)), &l, 0).engine;
        let second = r.route(&keys(&with(2)), &l, 0);
        let third = r.route(&keys(&with(3)), &l, 0);
        assert_eq!((second.engine, second.decision), (first, Decision::Sticky));
        assert_eq!((third.engine, third.decision), (first, Decision::New));
        assert_eq!(third.matched_tokens, 48);
    }

    #[test]
    fn requests_skip_engines_the_guards_refuse() {
        // The engine with the fewest requests is over the KV guard (96%,
        // room elsewhere): the fewest among the others takes the session.
        let mut l = loads_rq(&[0, 0, 0], &[100, 120, 110]);
        l[0].kv_usage = Some(0.96);
        l[1].kv_usage = Some(0.50);
        l[2].kv_usage = Some(0.50);
        let mut r = router();
        let c = r.route(&keys(&session(1, 64)), &l, 0);
        assert_eq!((c.engine, c.decision), (2, Decision::New));
        // Every engine refused (engine 0 over the KV guard, engine 1 over
        // the imbalance guard): the lowest load over all engines decides.
        let mut l = loads_rq(&[0, 0], &[1, 1000]);
        l[0].kv_usage = Some(0.97);
        l[1].kv_usage = Some(0.10);
        let c = r.route(&keys(&session(2, 64)), &l, 1);
        assert_eq!((c.engine, c.decision), (0, Decision::New));
    }

    #[test]
    fn requests_never_move_a_continuation() {
        let mut r = router();
        let l = loads_rq(&[0, 0, 0, 0], &[10, 10, 10, 10]);
        let homes: Vec<usize> =
            (0..4u32).map(|s| r.route(&keys(&session(s, 64)), &l, 0).engine).collect();
        // Requests now favour engine 3 by far (no guard fires); every later
        // turn stays on its home engine.
        let l = loads_rq(&[0, 0, 0, 0], &[60, 50, 40, 1]);
        for turn in 1..4u32 {
            for s in 0..4u32 {
                let c = r.route(&keys(&session(s, 64 + 40 * turn as usize)), &l, turn);
                assert_eq!(
                    (c.engine, c.decision),
                    (homes[s as usize], Decision::Sticky)
                );
            }
        }
    }

    #[test]
    fn kv_guard_spills_only_when_another_engine_has_room() {
        let mut r = router();
        let first = r.route(&keys(&session(7, 200)), &loads(&[0, 0]), 0).engine;
        let other = 1 - first;
        // Home engine at 94%: +300 tokens of 1M keeps it under 95%: stays.
        let mut l = loads(&[0, 0]);
        l[first].kv_usage = Some(0.94);
        l[other].kv_usage = Some(0.80);
        let c = r.route(&keys(&session(7, 300)), &l, 1);
        assert_eq!((c.engine, c.decision), (first, Decision::Sticky));
        // Home at 96%, other at 80%: spill, and the session follows the spill.
        l[first].kv_usage = Some(0.96);
        let c = r.route(&keys(&session(7, 400)), &l, 2);
        assert_eq!((c.engine, c.decision), (other, Decision::SpillKv));
        assert_eq!(c.matched_tokens, 0);
        let c = r.route(&keys(&session(7, 500)), &loads(&[0, 0]), 3);
        assert_eq!((c.engine, c.decision), (other, Decision::Sticky));
        assert_eq!(c.matched_tokens, 400);
        // Both engines full: no room elsewhere, so the guard does not fire and
        // the session stays (moving would only add a re-prefill).
        let mut l = loads(&[0, 0]);
        l[0].kv_usage = Some(0.97);
        l[1].kv_usage = Some(0.97);
        let c = r.route(&keys(&session(7, 600)), &l, 4);
        assert_eq!((c.engine, c.decision), (other, Decision::Sticky));
        // Over the KV guard with room only on an engine that is itself over
        // the imbalance guard: stay, flagged.
        let mut l = loads(&[0, 0, 0]);
        l[other].kv_usage = Some(0.97);
        let third = 2;
        l[1 - other].kv_usage = Some(0.97);
        l[third].kv_usage = Some(0.10);
        l[third].requests = 1000; // slot share 7.8: far above 1.5 * mean + 1
        let c = r.route(&keys(&session(7, 700)), &l, 5);
        assert_eq!((c.engine, c.decision), (other, Decision::StayOverloaded));
    }

    #[test]
    fn kv_guard_counts_the_prompt_itself() {
        let mut r = router();
        let home = r.route(&keys(&session(9, 64)), &loads(&[0, 0]), 0).engine;
        // 900K in flight + a 100K-token turn = 100% > 95%; other engine empty.
        let mut l = loads(&[0, 0]);
        l[home].tokens = 900_000;
        let mut t = session(9, 64);
        t.extend(session(99, 100_000 - 64));
        let c = r.route(&keys(&t), &l, 1);
        assert_eq!((c.engine, c.decision), (1 - home, Decision::SpillKv));
    }

    #[test]
    fn kv_guard_counts_only_the_prompt_blocks_an_engine_lacks() {
        let mut r = router();
        let mut t = session(12, 64);
        let home = r.route(&keys(&t), &loads(&[0, 0]), 0).engine;
        // 800K in flight on the home engine, and a 200K-token turn whose
        // blocks but the last are held there by requests in flight: it adds
        // 16 tokens and stays.
        t.extend(session(13, 200_000 - 64));
        let mut l = loads(&[0, 0]);
        l[home].tokens = 800_000;
        l[home].held_tokens = 200_000 - 16;
        let c = r.route(&keys(&t), &l, 1);
        assert_eq!((c.engine, c.decision), (home, Decision::Sticky));
        // The next turn, with nothing held: 80% + 20% > 95%, it spills.
        t.extend(session(14, 16));
        l[home].held_tokens = 0;
        let c = r.route(&keys(&t), &l, 2);
        assert_eq!((c.engine, c.decision), (1 - home, Decision::SpillKv));
    }

    #[test]
    fn inflight_prompts_count_shared_blocks_once() {
        // Forks of a 64-token parent (4 blocks of 16), each 84 tokens: a
        // fifth block and 4 tokens of its own.
        let parent = session(40, 64);
        let fork = |tail: u32| {
            let mut t = parent.clone();
            t.extend(session(600 + tail, 20));
            keys(&t)
        };
        let (a, b) = (fork(0), fork(1));
        let mut inflight = InflightPrompts::default();
        inflight.add(&a, 16);
        assert_eq!(inflight.tokens(), 84);
        inflight.add(&b, 16);
        assert_eq!(inflight.tokens(), 64 + 2 * 20);
        assert_eq!(inflight.held_tokens(&fork(2), 16), 64);
        assert_eq!(inflight.held_tokens(&a, 16), 80);
        assert_eq!(inflight.held_tokens(&keys(&session(41, 64)), 16), 0);
        // The parent's blocks stay until the last fork that holds them ends.
        inflight.remove(&a, 16);
        assert_eq!(inflight.tokens(), 84);
        assert_eq!(inflight.held_tokens(&a, 16), 64);
        inflight.remove(&b, 16);
        assert_eq!(inflight.tokens(), 0);
        assert_eq!(inflight.held_tokens(&a, 16), 0);
    }

    #[test]
    fn inflight_prompts_count_blocks_past_the_cache_hit_limit_in_full() {
        // Forks of a 64-token parent (4 blocks of 16), each 84 tokens, as
        // above, with a prefix-cache hit limit of `limit` tokens.
        let parent = session(40, 64);
        let fork = |tail: u32, limit: Option<u64>| {
            let mut t = parent.clone();
            t.extend(session(600 + tail, 20));
            AffinityKeys {
                prefix_cache_hit_limit: limit,
                ..keys(&t)
            }
        };
        let mut inflight = InflightPrompts::default();
        let a = fork(0, None);
        inflight.add(&a, 16);
        // Prompt logprobs without a start: the engine reads none of the
        // parent's cached blocks for the request and computes its own copy.
        let b = fork(1, Some(0));
        assert_eq!(inflight.held_tokens(&b, 16), 0);
        inflight.add(&b, 16);
        assert_eq!(inflight.tokens(), 2 * 84);
        // That copy is the request's own: a later request shares a's blocks.
        assert_eq!(inflight.held_tokens(&fork(1, None), 16), 64);
        // A start at token 40 lets the engine read the first 2 blocks.
        let c = fork(3, Some(40));
        assert_eq!(c.readable_keys(16), &c.keys[..2]);
        assert_eq!(fork(4, Some(1_000)).readable_keys(16).len(), 5);
        assert_eq!(inflight.held_tokens(&c, 16), 32);
        inflight.add(&c, 16);
        assert_eq!(inflight.tokens(), 2 * 84 + (84 - 32));
        // Each request leaves with what it counted.
        inflight.remove(&b, 16);
        assert_eq!(inflight.tokens(), 84 + (84 - 32));
        inflight.remove(&a, 16);
        assert_eq!(inflight.tokens(), 84);
        inflight.remove(&c, 16);
        assert_eq!(inflight.tokens(), 0);
    }

    /// Two engines of 1M KV tokens and 256 slots that count the prompts
    /// routed to them in flight, as the request registry does.
    struct Engines {
        router: AffinityRouter,
        prompts: [InflightPrompts; 2],
        requests: [u64; 2],
    }

    impl Engines {
        fn new() -> Self {
            Self {
                router: AffinityRouter::default(),
                prompts: Default::default(),
                requests: [0; 2],
            }
        }

        fn route(&mut self, keys: &AffinityKeys) -> (usize, Decision) {
            let loads: Vec<EngineLoad> = (0..2)
                .map(|e| EngineLoad {
                    tokens: self.prompts[e].tokens(),
                    held_tokens: self.prompts[e].held_tokens(keys, BLOCK_TOKENS),
                    requests: self.requests[e],
                    kv_usage: None,
                    capacity_tokens: Some(1_000_000),
                    max_num_seqs: 256,
                })
                .collect();
            let c = self.router.route(keys, &loads, 0);
            self.prompts[c.engine].add(keys, BLOCK_TOKENS);
            self.requests[c.engine] += 1;
            (c.engine, c.decision)
        }
    }

    #[test]
    fn forks_share_a_prefix_only_where_they_may_read_it() {
        // Forks of one 200K-token prefix, each with a 1,000-token tail of its
        // own (785 full blocks of 256), in flight at once on 1M-token engines.
        let fork = |tail: u32, prefix_cache_hit_limit: Option<u64>| {
            let tokens: Vec<u32> = (0..200_000u32)
                .map(|i| i.wrapping_mul(2_654_435_761) % 150_000)
                .chain((0..1_000).map(|i| 150_000 + tail * 1_000 + i))
                .collect();
            AffinityKeys {
                prefix_cache_hit_limit,
                ..prompt_keys(&tokens, &[], &[], BLOCK_TOKENS)
            }
        };
        // Text only: the prefix counts once. Five whole prompts would fill
        // 100.5% of the engine, so a fifth fork would spill and prefill the
        // prefix again elsewhere; it stays.
        let mut e = Engines::new();
        let (home, first) = e.route(&fork(0, None));
        assert_eq!(first, Decision::New);
        for tail in 1..5 {
            assert_eq!(
                e.route(&fork(tail, None)),
                (home, Decision::Sticky),
                "f{tail}"
            );
        }
        // The prefix's 781 full blocks count once; each fork adds the block
        // that straddles the end of the prefix and its tail: 1,064 tokens.
        assert_eq!(e.prompts[home].tokens(), 781 * 256 + 5 * 1_064);
        // The prefix leaves with the last fork that holds it.
        for tail in 0..4 {
            e.prompts[home].remove(&fork(tail, None), BLOCK_TOKENS);
        }
        assert_eq!(e.prompts[home].tokens(), 201_000);
        e.prompts[home].remove(&fork(4, None), BLOCK_TOKENS);
        assert_eq!(e.prompts[home].tokens(), 0);
        // Prompt logprobs with no start: the engine reads none of the cached
        // prefix for these requests, so each holds its whole prompt. Four
        // whole prompts fill 80.4% of the engine; the next would pass the KV
        // guard's 95%. Scored from token 100,000 with cache reads on, the
        // engine reads the first 390 blocks (99,840 tokens) and each fork
        // holds the other 101,160 tokens: 201,000 + 7 x 101,160 fill 90.9%.
        for (limit, fit) in [(Some(0), 4), (Some(100_000), 8)] {
            let mut e = Engines::new();
            let (home, _) = e.route(&fork(0, None));
            for tail in 1..fit {
                let got = e.route(&fork(tail, limit));
                assert_eq!(got, (home, Decision::Sticky), "{limit:?} {tail}");
            }
            let got = e.route(&fork(fit, limit));
            assert_eq!(got, (1 - home, Decision::SpillKv), "{limit:?} {fit}");
        }
    }

    #[test]
    fn imbalance_guard_moves_sessions_off_a_hot_engine() {
        let mut r = router();
        let home = r.route(&keys(&session(5, 64)), &loads(&[0, 0, 0, 0]), 0).engine;
        // Home engine at 90% KV and all its 128 slots, the others idle:
        // 1.9 > 1.5 * 0.475 + 1.
        let mut l = loads(&[0, 0, 0, 0]);
        l[home].kv_usage = Some(0.9);
        l[home].requests = 128;
        let c = r.route(&keys(&session(5, 128)), &l, 1);
        assert_eq!(c.decision, Decision::SpillLoad);
        assert_ne!(c.engine, home);
        // A moderate imbalance keeps it: 0.2 against 0.1 on the others.
        let spilled = c.engine;
        let mut l = loads(&[100_000, 100_000, 100_000, 100_000]);
        l[spilled].kv_usage = Some(0.2);
        let c = r.route(&keys(&session(5, 192)), &l, 2);
        assert_eq!((c.engine, c.decision), (spilled, Decision::Sticky));
    }

    #[test]
    fn shared_system_prompt_does_not_pin_new_sessions() {
        let mut r = router();
        let system: Vec<u32> = (0..48).map(|i| 7 + i).collect(); // 3 blocks shared
        let prompt = |s: u32, len: usize| {
            let mut v = system.clone();
            v.extend(session(s, len));
            v
        };
        let mut l = loads(&[0, 0]);
        let mut home = Vec::new();
        for s in 0..6u32 {
            let c = r.route(&keys(&prompt(s, 40)), &l, 0);
            l[c.engine].tokens += 88;
            l[c.engine].requests += 1;
            home.push((c.engine, c.decision));
        }
        // The first session is new; the second matches the shared prefix
        // before any junction is known and joins it; from then on the
        // junction is known and new sessions are placed as new.
        assert_eq!(home[0].1, Decision::New);
        assert_eq!(home[1], (home[0].0, Decision::Sticky));
        let on_first = home.iter().filter(|(e, _)| *e == home[0].0).count();
        assert_eq!(on_first, 3);
        assert!(home[2..].iter().all(|(_, d)| *d == Decision::New));
        // Continuations still stick past the junction.
        for (s, &(e, _)) in home.iter().enumerate() {
            let c = r.route(&keys(&prompt(s as u32, 90)), &l, 1);
            assert_eq!((c.engine, c.decision), (e, Decision::Sticky));
        }
    }

    #[test]
    fn long_shared_history_is_followed_by_forks() {
        let mut r = router();
        let parent = session(11, FORK_MIN_TOKENS as usize);
        let home = r.route(&keys(&parent), &loads(&[0, 0, 0]), 0).engine;
        let fork = |tail: u32| {
            let mut v = parent.clone();
            v.extend(session(500 + tail, 48));
            v
        };
        // Forks of a history of the fork threshold's length (a junction after
        // the second), with the home engine a bit busier: all follow it.
        let mut l = loads(&[0, 0, 0]);
        l[home].tokens = 50_000;
        for tail in 0..3 {
            let c = r.route(&keys(&fork(tail)), &l, 1);
            assert_eq!((c.engine, c.decision), (home, Decision::Sticky));
            assert_eq!(c.matched_tokens, FORK_MIN_TOKENS);
        }
    }

    #[test]
    fn explicit_rank_is_recorded_and_followed() {
        let mut r = router();
        let c = r.record_pinned(&keys(&session(21, 64)), 2, 3, 0);
        assert_eq!((c.engine, c.decision), (2, Decision::Pinned));
        let l = loads(&[0, 0, 10_000]);
        let c = r.route(&keys(&session(21, 100)), &l, 1);
        assert_eq!((c.engine, c.decision), (2, Decision::Sticky));
    }

    #[test]
    fn entries_expire_after_the_ttl() {
        let mut r = router();
        let home = r.route(&keys(&session(31, 64)), &loads(&[0, 0]), 0).engine;
        let mut l = loads(&[0, 0]);
        l[home].tokens = 1000; // the other engine is less loaded
        let c = r.route(&keys(&session(31, 80)), &l, TTL_S);
        assert_eq!((c.engine, c.decision), (home, Decision::Sticky));
        // Idle longer than the TTL: a new session again.
        let c = r.route(&keys(&session(31, 96)), &l, 2 * TTL_S + 1);
        assert_eq!((c.engine, c.decision), (1 - home, Decision::New));
        // The sweep drops expired entries.
        r.route(&keys(&session(32, 64)), &l, 4 * TTL_S);
        assert_eq!(r.table.len(), 4);
    }

    #[test]
    fn table_is_capped() {
        let mut r = AffinityRouter {
            max_entries: 1024,
            ..router()
        };
        let l = loads(&[0, 0]);
        for s in 0..400u32 {
            r.route(&keys(&session(s, 64)), &l, s); // 4 keys each
        }
        assert!(r.table.len() <= 1024);
        // The most recent sessions are still known.
        let c = r.route(&keys(&session(399, 80)), &l, 400);
        assert_eq!(c.decision, Decision::Sticky);
    }
}
