// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prefix affinity for the frontend's data-parallel load balancer
//! (`--data-parallel-lb-policy prefix-affinity`; the default policy, `load`,
//! is the least-loaded routing of
//! [`RequestRegistry`](super::state::RequestRegistry)).
//!
//! With data-parallel attention every DP engine has its own prefix cache, so
//! the turns of a multi-turn session should keep landing on the engine that
//! holds the session's context. Least-loaded routing spreads them over all
//! engines, and each engine ends up caching every session.
//!
//! This router keys a request on its prompt content only (never on the
//! output length) and keeps a table of the prefixes it routed:
//!
//! * keys: chained 64-bit hashes of the prompt token ids, one per full block
//!   of `block_tokens` tokens, seeded with the request's cache salt and LoRA;
//! * table: key -> engines that were sent this prefix (bit mask), the last
//!   one (owner), the block that followed it (a key followed by two different
//!   blocks is a *junction*: a shared system prompt or a fork point), and when
//!   it was last used; entries expire after `ttl`;
//! * match: per engine, the number of leading prompt blocks it was sent
//!   (longest cached prefix as far as the router knows);
//! * a request continues a session when its deepest matched key is not a
//!   junction, or when the match is at least `fork_min_tokens` long; it then
//!   stays on the owner of that key unless the KV guard or the imbalance
//!   guard says that engine is overloaded, in which case it spills to the
//!   non-overloaded engine with the longest match, then the lowest load, and
//!   that engine becomes the owner (later turns follow it);
//! * other requests (new sessions) go to the engine with the fewest requests
//!   in flight (decode rows) among the engines the overload guards accept,
//!   ties to the lowest load: KV share (`max(kv usage, in-flight prompt
//!   tokens / KV capacity)`) plus slot share (`requests / max_num_seqs`).
//!   Every decode row takes part of its engine's per-step token budget, so
//!   the engine with the fewest rows has the most room left for prompts;
//!   placing by KV share alone lets engines that hold short sessions collect
//!   more of them. With `new_by_requests` off, new sessions go to the engine
//!   with the lowest load. Continuations are never moved by this rule.
//!
//! An explicit `X-data-parallel-rank` still wins; the router only records
//! it. The settings are built-in defaults ([`AffinityConfig::default`]).
//!
//! The policy is std-only so it can be unit tested without the crate's
//! dependencies (`rustc --edition 2024 --test dp_affinity.rs`). The glue that
//! measures engine load lives in `state.rs`.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Duration;

/// Engines are tracked in a `u64` bit mask.
pub const MAX_ENGINES: usize = 64;

/// How often expired table entries are swept, in seconds.
const SWEEP_INTERVAL_S: u32 = 30;

/// Loads closer than this are treated as equal when placing new sessions.
const LOAD_EPS: f64 = 1e-9;

/// Router settings. [`Default`] holds the values the policy runs with.
#[derive(Debug, Clone, PartialEq)]
pub struct AffinityConfig {
    /// Tokens per key block (a multiple of 8).
    pub block_tokens: usize,
    /// Only the first `max_tokens` prompt tokens are keyed (0 = all).
    pub max_tokens: usize,
    /// Table entries unused for this long are ignored and dropped.
    pub ttl: Duration,
    /// Hard cap on table entries (oldest dropped first).
    pub max_entries: usize,
    /// A match ending at a junction still counts as a continuation from
    /// this many tokens on (a long shared history is worth following).
    pub fork_min_tokens: usize,
    /// KV guard: projected KV share above which an engine is overloaded...
    pub kv_high: f64,
    /// ... if another engine would stay below `kv_high - kv_margin`.
    pub kv_margin: f64,
    /// Imbalance guard: overloaded if `load > imbalance * mean + slack`.
    pub imbalance: f64,
    pub slack: f64,
    /// Interval of the periodic debug-level summary (zero = never).
    pub stats_interval: Duration,
    /// New sessions go to the engine with the fewest requests in flight
    /// among the engines the overload guards accept, instead of the lowest
    /// load.
    pub new_by_requests: bool,
}

impl Default for AffinityConfig {
    fn default() -> Self {
        Self {
            block_tokens: 256,
            max_tokens: 0,
            ttl: Duration::from_secs(3600),
            max_entries: 2_000_000,
            fork_min_tokens: 32768,
            kv_high: 0.95,
            kv_margin: 0.10,
            imbalance: 1.5,
            // The imbalance guard moves a session only under gross
            // imbalance; the KV guard handles memory pressure.
            slack: 1.0,
            stats_interval: Duration::from_secs(60),
            new_by_requests: true,
        }
    }
}

/// The routing keys of one request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AffinityKeys {
    /// One chained key per full block of the (capped) prompt.
    pub keys: Vec<u64>,
    /// Prompt length in tokens (whole prompt, not capped): the request's
    /// contribution to its engine's in-flight token load.
    pub prompt_tokens: u64,
}

const K_FX: u64 = 0x517c_c1b7_2722_0a95;
const K_GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// splitmix64 finalizer.
#[inline]
pub fn mix64(x: u64) -> u64 {
    let mut x = x.wrapping_add(K_GOLDEN);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn fx(h: u64, w: u64) -> u64 {
    (h.rotate_left(5) ^ w).wrapping_mul(K_FX)
}

/// Seed of the key chain: a request's cache salt and LoRA name separate its
/// keys from every other salt's, as they separate its prefix-cache blocks.
pub fn salt_seed(parts: &[&[u8]]) -> u64 {
    let mut h = mix64(0x6470_5f73_6573_7331 ^ parts.len() as u64);
    for (i, part) in parts.iter().enumerate() {
        h = mix64(h ^ ((i as u64) << 56) ^ part.len() as u64);
        for chunk in part.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            h = mix64(h ^ u64::from_le_bytes(word));
        }
    }
    h
}

/// Key of one block, chained on the previous block's key. Four independent
/// lanes over pairs of tokens keep the pass over a long prompt fast.
fn block_key(prev: u64, block: &[u32]) -> u64 {
    let mut lanes = [
        K_GOLDEN,
        K_GOLDEN.rotate_left(16),
        K_GOLDEN.rotate_left(32),
        K_GOLDEN.rotate_left(48),
    ];
    let mut chunks = block.chunks_exact(8);
    for c in &mut chunks {
        lanes[0] = fx(lanes[0], c[0] as u64 | (c[1] as u64) << 32);
        lanes[1] = fx(lanes[1], c[2] as u64 | (c[3] as u64) << 32);
        lanes[2] = fx(lanes[2], c[4] as u64 | (c[5] as u64) << 32);
        lanes[3] = fx(lanes[3], c[6] as u64 | (c[7] as u64) << 32);
    }
    for (i, &t) in chunks.remainder().iter().enumerate() {
        lanes[i % 4] = fx(lanes[i % 4], t as u64 | 1 << 40);
    }
    let mut key = mix64(prev ^ block.len() as u64);
    for lane in lanes {
        key = mix64(key ^ lane);
    }
    // 0 means "no successor" in the table.
    key.max(1)
}

/// The keys of a prompt: one per full block of `block_tokens` tokens among
/// the first `max_tokens` (0 = all).
pub fn prompt_keys(
    tokens: &[u32],
    salt: &[&[u8]],
    block_tokens: usize,
    max_tokens: usize,
) -> AffinityKeys {
    let block_tokens = block_tokens.max(1);
    let limit = if max_tokens == 0 {
        tokens.len()
    } else {
        tokens.len().min(max_tokens)
    };
    let mut keys = Vec::with_capacity(limit / block_tokens);
    let mut prev = salt_seed(salt);
    for block in tokens[..limit].chunks_exact(block_tokens) {
        prev = block_key(prev, block);
        keys.push(prev);
    }
    AffinityKeys {
        keys,
        prompt_tokens: tokens.len() as u64,
    }
}

/// Identity hasher: table keys are already well mixed 64-bit hashes.
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = fx(self.0, b as u64);
        }
    }

    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}

type KeyMap = HashMap<u64, Entry, BuildHasherDefault<IdentityHasher>>;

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

/// What the router knows about one engine when it routes a request.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineLoad {
    /// Prompt tokens of this frontend's in-flight requests on the engine.
    pub tokens: u64,
    /// Requests on the engine (the registry's request routing score).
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
    pub fn kv_share(&self) -> f64 {
        let from_tokens = self.capacity().map_or(0.0, |c| self.tokens as f64 / c);
        self.kv_usage.unwrap_or(0.0).max(from_tokens)
    }

    /// KV share in use after admitting a prompt of `prompt_tokens` tokens
    /// (`None` if the capacity is unknown).
    fn kv_share_after(&self, prompt_tokens: u64) -> Option<f64> {
        self.capacity().map(|c| self.kv_share() + prompt_tokens as f64 / c)
    }

    /// Load used for placement and the imbalance guard: KV share plus slot
    /// share.
    pub fn load(&self) -> f64 {
        let slots = if self.max_num_seqs > 0 {
            self.requests as f64 / self.max_num_seqs as f64
        } else {
            0.0
        };
        self.kv_share() + slots
    }

    /// Decode rows the engine holds or is about to hold: its requests in
    /// flight (the engine's running and waiting requests plus admissions not
    /// yet in its report, at least this frontend's own count). Waiting and
    /// prefilling turns count because they are the next steps' decode rows;
    /// the engines do not report decode-only rows.
    pub fn rows(&self) -> u64 {
        self.requests
    }
}

/// Which branch of the policy placed a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Continuation kept on the engine holding its longest prefix.
    Sticky,
    /// New session (or a short match at a junction), placed by load.
    New,
    /// No full block to key on, placed by load.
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

impl Decision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sticky => "sticky",
            Self::New => "new",
            Self::NoKey => "nokey",
            Self::SpillKv => "spill_kv",
            Self::SpillLoad => "spill_load",
            Self::StayOverloaded => "stay_overloaded",
            Self::Pinned => "pinned",
        }
    }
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
    /// A new session under the row rule (`new_by_requests` on): the engines the
    /// overload guards accepted, as a bit mask over positions (0 = none, so
    /// the load rule placed it). `None` for every other decision.
    pub rows_eligible: Option<u64>,
}

/// Decision counts and token sums since start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counters {
    pub sticky: u64,
    pub new: u64,
    pub nokey: u64,
    pub spill_kv: u64,
    pub spill_load: u64,
    pub stay_overloaded: u64,
    pub pinned: u64,
    /// Sum of prompt tokens of routed requests.
    pub prompt_tokens: u64,
    /// Sum of matched tokens on the chosen engine (expected prefix hits).
    pub matched_tokens: u64,
    /// New sessions placed on the fewest decode rows (`new_by_requests` on).
    pub new_by_rows: u64,
    /// New sessions the row rule left to the load rule: no engine passed the
    /// overload guards (`new_by_requests` on).
    pub rows_fallback: u64,
}

impl Counters {
    fn count(&mut self, choice: &Choice, prompt_tokens: u64) {
        match choice.rows_eligible {
            Some(0) => self.rows_fallback += 1,
            Some(_) => self.new_by_rows += 1,
            None => {}
        }
        let c = match choice.decision {
            Decision::Sticky => &mut self.sticky,
            Decision::New => &mut self.new,
            Decision::NoKey => &mut self.nokey,
            Decision::SpillKv => &mut self.spill_kv,
            Decision::SpillLoad => &mut self.spill_load,
            Decision::StayOverloaded => &mut self.stay_overloaded,
            Decision::Pinned => &mut self.pinned,
        };
        *c += 1;
        self.prompt_tokens += prompt_tokens;
        self.matched_tokens += choice.matched_tokens;
    }

    pub fn total(&self) -> u64 {
        self.sticky
            + self.new
            + self.nokey
            + self.spill_kv
            + self.spill_load
            + self.stay_overloaded
            + self.pinned
    }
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

/// The session-affinity router (one per frontend process).
pub struct AffinityRouter {
    pub config: AffinityConfig,
    table: KeyMap,
    last_sweep_s: u32,
    rotate: usize,
    pub counters: Counters,
}

impl std::fmt::Debug for AffinityRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AffinityRouter")
            .field("config", &self.config)
            .field("table_len", &self.table.len())
            .field("counters", &self.counters)
            .finish_non_exhaustive()
    }
}

impl AffinityRouter {
    pub fn new(config: AffinityConfig) -> Self {
        Self {
            config,
            table: KeyMap::default(),
            last_sweep_s: 0,
            rotate: 0,
            counters: Counters::default(),
        }
    }

    /// The routing keys of a prompt under this router's settings.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn keys(&self, tokens: &[u32], salt: &[&[u8]]) -> AffinityKeys {
        prompt_keys(
            tokens,
            salt,
            self.config.block_tokens,
            self.config.max_tokens,
        )
    }

    pub fn table_len(&self) -> usize {
        self.table.len()
    }

    fn ttl_s(&self) -> u32 {
        self.config.ttl.as_secs().min(u32::MAX as u64) as u32
    }

    fn live(&self, entry: &Entry, now_s: u32) -> bool {
        now_s.saturating_sub(entry.last_used) <= self.ttl_s()
    }

    /// Route one request over `loads` (one per engine, in a fixed engine
    /// order) at `now_s` seconds since the router started, and record the
    /// choice.
    pub fn route(&mut self, keys: &AffinityKeys, loads: &[EngineLoad], now_s: u32) -> Choice {
        assert!(!loads.is_empty() && loads.len() <= MAX_ENGINES);
        let m = self.lookup(&keys.keys, loads.len(), now_s);
        let choice = self.decide(&m, keys, loads);
        self.record(&keys.keys, choice.engine, now_s);
        self.counters.count(&choice, keys.prompt_tokens);
        self.maybe_sweep(now_s);
        choice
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
        assert!(engine < num_engines && num_engines <= MAX_ENGINES);
        let m = self.lookup(&keys.keys, num_engines, now_s);
        let choice = Choice {
            engine,
            decision: Decision::Pinned,
            matched_tokens: m.blocks[engine] as u64 * self.config.block_tokens as u64,
            best_matched_tokens: m.best as u64 * self.config.block_tokens as u64,
            rows_eligible: None,
        };
        self.record(&keys.keys, engine, now_s);
        self.counters.count(&choice, keys.prompt_tokens);
        self.maybe_sweep(now_s);
        choice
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
            let Some(entry) = self.table.get(&key).filter(|e| self.live(e, now_s)) else {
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
        let best = depth;
        if best == 0 {
            owner = None;
            junction = false;
        }
        Match {
            blocks,
            best,
            owner,
            junction,
        }
    }

    fn decide(&mut self, m: &Match, keys: &AffinityKeys, loads: &[EngineLoad]) -> Choice {
        let block = self.config.block_tokens as u64;
        let best_tokens = m.best as u64 * block;
        let continuation =
            m.best > 0 && (!m.junction || best_tokens >= self.config.fork_min_tokens as u64);
        let prompt = keys.prompt_tokens;
        let mut rows_eligible = None;
        let (engine, decision) = if continuation {
            let target = match m.owner {
                Some(o) if m.blocks[o] == m.best => o,
                _ => self.least_loaded(loads, |e| m.blocks[e] == m.best, &m.blocks),
            };
            match self.overload(target, prompt, loads) {
                None => (target, Decision::Sticky),
                Some(reason) => {
                    let spill = (0..loads.len())
                        .filter(|&e| e != target && self.overload(e, prompt, loads).is_none())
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
            let e = if self.config.new_by_requests {
                let (e, eligible) = self.fewest_rows(loads, prompt, &m.blocks);
                rows_eligible = Some(eligible);
                e
            } else {
                self.least_loaded(loads, |_| true, &m.blocks)
            };
            self.rotate = self.rotate.wrapping_add(1);
            let d = if keys.keys.is_empty() {
                Decision::NoKey
            } else {
                Decision::New
            };
            (e, d)
        };
        Choice {
            engine,
            decision,
            matched_tokens: m.blocks[engine] as u64 * block,
            best_matched_tokens: best_tokens,
            rows_eligible,
        }
    }

    /// The row rule for a new session with a prompt of `prompt` tokens: the
    /// engine with the fewest decode rows among those the overload guards
    /// accept (KV guard, imbalance guard; the same test a continuation's
    /// engine must pass), ties in the load order of [`Self::least_loaded`].
    /// Returns the engine and the accepted engines as a bit mask; with none
    /// accepted (mask 0) the load rule over all engines decides.
    fn fewest_rows(&self, loads: &[EngineLoad], prompt: u64, blocks: &[u32]) -> (usize, u64) {
        let eligible = (0..loads.len())
            .filter(|&e| self.overload(e, prompt, loads).is_none())
            .fold(0u64, |mask, e| mask | 1u64 << e);
        if eligible == 0 {
            return (self.least_loaded(loads, |_| true, blocks), 0);
        }
        let accepted = |e: usize| eligible >> e & 1 == 1;
        let fewest = (0..loads.len())
            .filter(|&e| accepted(e))
            .map(|e| loads[e].rows())
            .min()
            .expect("at least one accepted engine");
        let e = self.least_loaded(loads, |e| accepted(e) && loads[e].rows() == fewest, blocks);
        (e, eligible)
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

    /// Why engine `t` cannot take a prompt of `prompt` tokens, if it cannot.
    fn overload(&self, t: usize, prompt: u64, loads: &[EngineLoad]) -> Option<Decision> {
        let cfg = &self.config;
        let room_elsewhere = |share: &dyn Fn(&EngineLoad) -> Option<f64>| {
            (0..loads.len()).any(|e| {
                e != t && share(&loads[e]).is_some_and(|s| s <= cfg.kv_high - cfg.kv_margin)
            })
        };
        match loads[t].kv_share_after(prompt) {
            Some(after) if after > cfg.kv_high => {
                if room_elsewhere(&|l: &EngineLoad| l.kv_share_after(prompt)) {
                    return Some(Decision::SpillKv);
                }
            }
            Some(_) => {}
            // Capacity unknown: the engines' reported usage only.
            None => {
                if loads[t].kv_usage.is_some_and(|u| u > cfg.kv_high)
                    && room_elsewhere(&|l: &EngineLoad| l.kv_usage)
                {
                    return Some(Decision::SpillKv);
                }
            }
        }
        if loads.len() > 1 {
            let mean = loads.iter().map(EngineLoad::load).sum::<f64>() / loads.len() as f64;
            if loads[t].load() > cfg.imbalance * mean + cfg.slack {
                return Some(Decision::SpillLoad);
            }
        }
        None
    }

    fn record(&mut self, keys: &[u64], engine: usize, now_s: u32) {
        let bit = 1u64 << engine;
        let ttl_s = self.ttl_s();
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
            if now_s.saturating_sub(entry.last_used) > ttl_s {
                *entry = fresh;
            }
            entry.mask |= bit;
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
    }

    fn maybe_sweep(&mut self, now_s: u32) {
        let over = self.table.len() > self.config.max_entries;
        if !over && now_s < self.last_sweep_s.saturating_add(SWEEP_INTERVAL_S) {
            return;
        }
        self.last_sweep_s = now_s;
        let ttl_s = self.ttl_s();
        self.table.retain(|_, e| now_s.saturating_sub(e.last_used) <= ttl_s);
        let cap = self.config.max_entries;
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

    /// The settings most tests below exercise: the load rule for new
    /// sessions and a tight imbalance guard.
    fn cfg() -> AffinityConfig {
        AffinityConfig {
            block_tokens: 16,
            fork_min_tokens: 64,
            slack: 0.05,
            new_by_requests: false,
            ..AffinityConfig::default()
        }
    }

    /// Engines with known capacity and slots, `tokens` in flight each.
    fn loads(tokens: &[u64]) -> Vec<EngineLoad> {
        tokens
            .iter()
            .map(|&t| EngineLoad {
                tokens: t,
                requests: 0,
                kv_usage: None,
                capacity_tokens: Some(1_000_000),
                max_num_seqs: 128,
            })
            .collect()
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
    fn mix64_reference_values() {
        // splitmix64 finalizer reference values.
        assert_eq!(mix64(0), 16294208416658607535);
        assert_eq!(mix64(1), 10451216379200822465);
        assert_eq!(mix64(12345), 2454886589211414944);
    }

    #[test]
    fn keys_are_chained_prefix_hashes() {
        let a = prompt_keys(&session(1, 100), &[], 16, 0);
        let b = prompt_keys(&session(1, 130), &[], 16, 0);
        assert_eq!(a.keys.len(), 6);
        assert_eq!(b.keys.len(), 8);
        assert_eq!(a.keys[..], b.keys[..6]);
        assert_eq!((a.prompt_tokens, b.prompt_tokens), (100, 130));
        // One different token changes that block's key and every later one.
        let mut t = session(1, 100);
        t[40] ^= 1;
        let c = prompt_keys(&t, &[], 16, 0);
        assert_eq!(c.keys[..2], a.keys[..2]);
        assert!(c.keys[2..].iter().zip(&a.keys[2..]).all(|(x, y)| x != y));
        // Different sessions share no key; keys are never 0.
        let d = prompt_keys(&session(2, 100), &[], 16, 0);
        assert!(d.keys.iter().all(|k| !a.keys.contains(k) && *k != 0));
    }

    #[test]
    fn keys_respect_salt_and_cap() {
        let t = session(3, 200);
        let plain = prompt_keys(&t, &[], 16, 0);
        let salted = prompt_keys(&t, &[b"salt-a"], 16, 0);
        let other = prompt_keys(&t, &[b"salt-b"], 16, 0);
        assert!(salted.keys.iter().all(|k| !plain.keys.contains(k) && !other.keys.contains(k)));
        assert_eq!(prompt_keys(&t, &[b"salt-a"], 16, 0), salted);
        let capped = prompt_keys(&t, &[], 16, 50);
        assert_eq!(capped.keys[..], plain.keys[..3]);
        assert_eq!(capped.prompt_tokens, 200);
        assert!(prompt_keys(&t[..15], &[], 16, 0).keys.is_empty());
    }

    #[test]
    fn block_key_handles_any_block_length() {
        // Lane remainder: a block that is not a multiple of 8 tokens.
        let t = session(4, 60);
        let k = prompt_keys(&t, &[], 12, 0);
        assert_eq!(k.keys.len(), 5);
        assert_eq!(k.keys, prompt_keys(&t, &[], 12, 0).keys);
    }

    #[test]
    fn turns_of_a_session_stick_and_new_sessions_spread() {
        let mut r = AffinityRouter::new(cfg());
        let mut l = loads(&[0, 0, 0, 0]);
        let mut home = Vec::new();
        for s in 0..8u32 {
            let c = r.route(&r.keys(&session(s, 100), &[]), &l, 0);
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
                let c = r.route(&r.keys(&session(s, len), &[]), &l, turn as u32);
                assert_eq!((c.engine, c.decision), (home[s as usize], Decision::Sticky));
                assert!(c.matched_tokens >= 96 && c.matched_tokens <= len as u64);
            }
        }
        assert_eq!(r.counters.sticky, 32);
        assert_eq!(r.counters.new, 8);
    }

    #[test]
    fn new_sessions_go_to_the_least_loaded_engine() {
        let mut r = AffinityRouter::new(cfg());
        let mut l = loads(&[500_000, 100_000, 300_000]);
        let c = r.route(&r.keys(&session(1, 64), &[]), &l, 0);
        assert_eq!((c.engine, c.decision), (1, Decision::New));
        // Slot share counts too: engine 1 full of requests.
        l[1].requests = 128;
        let c = r.route(&r.keys(&session(2, 64), &[]), &l, 0);
        assert_eq!(c.engine, 2);
        // The engine's own KV report is used when above the token estimate.
        l[2].kv_usage = Some(0.9);
        let c = r.route(&r.keys(&session(3, 64), &[]), &l, 0);
        assert_eq!(c.engine, 0);
        // Short prompts (no full block) are placed by load too.
        let c = r.route(&r.keys(&session(4, 10), &[]), &l, 0);
        assert_eq!((c.engine, c.decision), (0, Decision::NoKey));
    }

    #[test]
    fn ties_rotate_instead_of_piling_on_engine_zero() {
        let mut r = AffinityRouter::new(cfg());
        let l = loads(&[0, 0, 0]);
        let picks: Vec<usize> =
            (0..6).map(|s| r.route(&r.keys(&session(s, 64), &[]), &l, 0).engine).collect();
        assert_eq!(picks, vec![0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn kv_guard_spills_only_when_another_engine_has_room() {
        let mut r = AffinityRouter::new(cfg());
        let l = loads(&[0, 0]);
        let first = r.route(&r.keys(&session(7, 200), &[]), &l, 0).engine;
        let other = 1 - first;
        // Home engine at 94%: +300 tokens of 1M keeps it under 95%: stays.
        let mut l = loads(&[0, 0]);
        l[first].kv_usage = Some(0.94);
        l[other].kv_usage = Some(0.80);
        let c = r.route(&r.keys(&session(7, 300), &[]), &l, 1);
        assert_eq!((c.engine, c.decision), (first, Decision::Sticky));
        // Home at 96%, other at 80%: spill, and the session follows the spill.
        l[first].kv_usage = Some(0.96);
        let c = r.route(&r.keys(&session(7, 400), &[]), &l, 2);
        assert_eq!((c.engine, c.decision), (other, Decision::SpillKv));
        assert_eq!(c.matched_tokens, 0);
        let l = loads(&[0, 0]);
        let c = r.route(&r.keys(&session(7, 500), &[]), &l, 3);
        assert_eq!((c.engine, c.decision), (other, Decision::Sticky));
        assert_eq!(c.matched_tokens, 400);
        // Both engines full: no room elsewhere, so the guard does not fire and
        // the session stays (moving would only add a re-prefill).
        let mut l = loads(&[0, 0]);
        l[0].kv_usage = Some(0.97);
        l[1].kv_usage = Some(0.97);
        let c = r.route(&r.keys(&session(7, 600), &[]), &l, 4);
        assert_eq!((c.engine, c.decision), (other, Decision::Sticky));
        // Over the KV guard with room only on an engine that is itself over
        // the imbalance guard: stay, flagged.
        let mut l = loads(&[0, 0, 0]);
        l[other].kv_usage = Some(0.97);
        let third = 2;
        l[1 - other].kv_usage = Some(0.97);
        l[third].kv_usage = Some(0.10);
        l[third].requests = 1000; // slot share 7.8: far above 1.5 * mean
        let c = r.route(&r.keys(&session(7, 700), &[]), &l, 5);
        assert_eq!((c.engine, c.decision), (other, Decision::StayOverloaded));
    }

    #[test]
    fn kv_guard_counts_the_prompt_itself() {
        let mut r = AffinityRouter::new(cfg());
        let l = loads(&[0, 0]);
        let home = r.route(&r.keys(&session(9, 64), &[]), &l, 0).engine;
        // 900K in flight + a 100K-token turn = 100% > 95%; other engine empty.
        let mut l = loads(&[0, 0]);
        l[home].tokens = 900_000;
        let mut t = session(9, 64);
        t.extend(session(99, 100_000 - 64));
        let c = r.route(&r.keys(&t, &[]), &l, 1);
        assert_eq!((c.engine, c.decision), (1 - home, Decision::SpillKv));
    }

    #[test]
    fn imbalance_guard_moves_sessions_off_a_hot_engine() {
        let mut r = AffinityRouter::new(cfg());
        let l = loads(&[0, 0, 0, 0]);
        let home = r.route(&r.keys(&session(5, 64), &[]), &l, 0).engine;
        // Home engine at 60% KV + 60% slots, others idle: 1.2 > 1.5 * 0.3 + 0.05.
        let mut l = loads(&[0, 0, 0, 0]);
        l[home].kv_usage = Some(0.6);
        l[home].requests = 77;
        let c = r.route(&r.keys(&session(5, 128), &[]), &l, 1);
        assert_eq!(c.decision, Decision::SpillLoad);
        assert_ne!(c.engine, home);
        // A moderate imbalance keeps it: 0.3 vs others 0.1 -> bound 0.25.
        let spilled = c.engine;
        let mut l = loads(&[100_000, 100_000, 100_000, 100_000]);
        l[spilled].kv_usage = Some(0.2);
        let c = r.route(&r.keys(&session(5, 192), &[]), &l, 2);
        assert_eq!((c.engine, c.decision), (spilled, Decision::Sticky));
    }

    #[test]
    fn shared_system_prompt_does_not_pin_new_sessions() {
        let mut r = AffinityRouter::new(cfg());
        let system: Vec<u32> = (0..48).map(|i| 7 + i).collect(); // 3 blocks shared
        let prompt = |s: u32, len: usize| {
            let mut v = system.clone();
            v.extend(session(s, len));
            v
        };
        let mut l = loads(&[0, 0]);
        let mut home = Vec::new();
        for s in 0..6u32 {
            let c = r.route(&r.keys(&prompt(s, 40), &[]), &l, 0);
            l[c.engine].tokens += 88;
            l[c.engine].requests += 1;
            home.push((c.engine, c.decision));
        }
        // The first session is new; the second matches the shared prefix
        // before any junction is known and joins it; from then on the
        // junction is known and new sessions are placed by load.
        assert_eq!(home[0].1, Decision::New);
        assert_eq!(home[1], (home[0].0, Decision::Sticky));
        let on_first = home.iter().filter(|(e, _)| *e == home[0].0).count();
        assert_eq!(on_first, 3);
        assert!(home[2..].iter().all(|(_, d)| *d == Decision::New));
        // Continuations still stick past the junction.
        for (s, &(e, _)) in home.iter().enumerate() {
            let c = r.route(&r.keys(&prompt(s as u32, 90), &[]), &l, 1);
            assert_eq!((c.engine, c.decision), (e, Decision::Sticky));
        }
    }

    #[test]
    fn long_shared_history_is_followed_by_forks() {
        let mut r = AffinityRouter::new(cfg()); // fork_min_tokens = 64
        let l = loads(&[0, 0, 0]);
        let parent = session(11, 160);
        let home = r.route(&r.keys(&parent, &[]), &l, 0).engine;
        let fork = |tail: u32| {
            let mut v = parent.clone();
            v.extend(session(500 + tail, 48));
            v
        };
        // Two forks of the 160-token history (a junction after the second),
        // with the home engine a bit busier: both follow the history.
        let mut l = loads(&[0, 0, 0]);
        l[home].tokens = 50_000;
        for tail in 0..3 {
            let c = r.route(&r.keys(&fork(tail), &[]), &l, 1);
            assert_eq!((c.engine, c.decision), (home, Decision::Sticky));
            assert_eq!(c.matched_tokens, 160);
        }
    }

    #[test]
    fn explicit_rank_is_recorded_and_followed() {
        let mut r = AffinityRouter::new(cfg());
        let k = r.keys(&session(21, 64), &[]);
        let c = r.record_pinned(&k, 2, 3, 0);
        assert_eq!((c.engine, c.decision), (2, Decision::Pinned));
        let l = loads(&[0, 0, 10_000]);
        let c = r.route(&r.keys(&session(21, 100), &[]), &l, 1);
        assert_eq!((c.engine, c.decision), (2, Decision::Sticky));
        assert_eq!(r.counters.pinned, 1);
    }

    #[test]
    fn entries_expire_after_the_ttl() {
        let mut r = AffinityRouter::new(AffinityConfig {
            ttl: Duration::from_secs(100),
            ..cfg()
        });
        let l = loads(&[0, 0]);
        let home = r.route(&r.keys(&session(31, 64), &[]), &l, 0).engine;
        let mut l = loads(&[0, 0]);
        l[home].tokens = 1000; // the other engine is less loaded
        let c = r.route(&r.keys(&session(31, 80), &[]), &l, 100);
        assert_eq!((c.engine, c.decision), (home, Decision::Sticky));
        // Idle longer than the TTL: a new session again, placed by load.
        let c = r.route(&r.keys(&session(31, 96), &[]), &l, 250);
        assert_eq!((c.engine, c.decision), (1 - home, Decision::New));
        // The sweep drops expired entries.
        r.route(&r.keys(&session(32, 64), &[]), &l, 1000);
        assert_eq!(r.table_len(), 4);
    }

    #[test]
    fn table_is_capped() {
        let mut r = AffinityRouter::new(AffinityConfig {
            max_entries: 1024,
            ..cfg()
        });
        let l = loads(&[0, 0]);
        for s in 0..400u32 {
            r.route(&r.keys(&session(s, 64), &[]), &l, s); // 4 keys each
        }
        assert!(r.table_len() <= 1024);
        // The most recent sessions are still known.
        let c = r.route(&r.keys(&session(399, 80), &[]), &l, 400);
        assert_eq!(c.decision, Decision::Sticky);
    }

    #[test]
    fn keys_of_a_long_prompt_are_cheap() {
        // A 690K-token prompt: one pass, a few ms at most even unoptimized.
        let t: Vec<u32> =
            (0..690_000u32).map(|i| i.wrapping_mul(2_654_435_761) % 200_000).collect();
        let start = std::time::Instant::now();
        let k = prompt_keys(&t, &[b"salt"], 256, 0);
        let took = start.elapsed();
        assert_eq!(k.keys.len(), 690_000 / 256);
        assert!(took < Duration::from_millis(500), "{took:?}");
    }

    fn rows_cfg() -> AffinityConfig {
        AffinityConfig {
            new_by_requests: true,
            ..cfg()
        }
    }

    /// As [`loads`], with `requests` in flight on each engine.
    fn loads_rq(tokens: &[u64], requests: &[u64]) -> Vec<EngineLoad> {
        let mut l = loads(tokens);
        for (x, &r) in l.iter_mut().zip(requests) {
            x.requests = r;
        }
        l
    }

    /// The load rule for a session with no partial match, written out
    /// independently of the router: the lowest load among the engines
    /// `eligible` accepts, ties to fewer requests, then the first engine from
    /// a start that moves by one per new session.
    fn reference_load_rule(
        l: &[EngineLoad],
        rotate: usize,
        eligible: impl Fn(usize) -> bool,
    ) -> usize {
        let n = l.len();
        let mut best: Option<usize> = None;
        for i in 0..n {
            let e = (rotate + i) % n;
            if !eligible(e) {
                continue;
            }
            best = Some(match best {
                None => e,
                Some(b) => {
                    let (le, lb) = (l[e].load(), l[b].load());
                    let better = if (le - lb).abs() > 1e-9 {
                        le < lb
                    } else {
                        l[e].requests < l[b].requests
                    };
                    if better { e } else { b }
                }
            });
        }
        best.expect("an eligible engine")
    }

    #[test]
    fn new_by_requests_places_new_sessions_on_the_fewest_rows() {
        // Engine 1 has the lowest load (fewest tokens) but the most rows;
        // engine 3 has the fewest rows. No guard fires.
        let l = loads_rq(&[300_000, 100_000, 200_000, 400_000], &[120, 130, 125, 110]);
        let mut off = AffinityRouter::new(cfg());
        let c = off.route(&off.keys(&session(1, 64), &[]), &l, 0);
        assert_eq!(
            (c.engine, c.decision, c.rows_eligible),
            (1, Decision::New, None)
        );
        assert_eq!(
            (off.counters.new_by_rows, off.counters.rows_fallback),
            (0, 0)
        );
        let mut on = AffinityRouter::new(rows_cfg());
        let c = on.route(&on.keys(&session(1, 64), &[]), &l, 0);
        assert_eq!(
            (c.engine, c.decision, c.rows_eligible),
            (3, Decision::New, Some(0b1111))
        );
        assert_eq!(
            (
                on.counters.new,
                on.counters.new_by_rows,
                on.counters.rows_fallback
            ),
            (1, 1, 0)
        );
        // Prompts without a full block follow the same rule.
        let c = on.route(&on.keys(&session(2, 10), &[]), &l, 0);
        assert_eq!((c.engine, c.decision), (3, Decision::NoKey));
        assert_eq!(on.counters.new_by_rows, 2);
    }

    #[test]
    fn rows_ties_follow_the_load_order() {
        // Engines 0 and 2 tie on the fewest rows: the lower load (engine 2)
        // wins, although engine 3 has the lowest load overall.
        let l = loads_rq(&[300_000, 100_000, 200_000, 0], &[110, 130, 110, 120]);
        let mut r = AffinityRouter::new(rows_cfg());
        let c = r.route(&r.keys(&session(1, 64), &[]), &l, 0);
        assert_eq!(c.engine, 2);
        // Equal rows and equal loads: the rotating start spreads them.
        let mut r = AffinityRouter::new(rows_cfg());
        let l = loads_rq(&[0, 0, 0], &[5, 5, 5]);
        let picks: Vec<usize> = (0..6)
            .map(|s| r.route(&r.keys(&session(10 + s, 64), &[]), &l, 0).engine)
            .collect();
        assert_eq!(picks, vec![0, 1, 2, 0, 1, 2]);
        // Equal rows: a partial match (a shared prefix the engine was sent)
        // breaks a load tie as in the load rule.
        let mut r = AffinityRouter::new(rows_cfg());
        let l = loads_rq(&[0, 0], &[5, 5]);
        let system: Vec<u32> = (0..48).map(|i| 7 + i).collect();
        let with = |s: u32| {
            let mut v = system.clone();
            v.extend(session(s, 40));
            v
        };
        let first = r.route(&r.keys(&with(1), &[]), &l, 0).engine;
        let second = r.route(&r.keys(&with(2), &[]), &l, 0);
        let third = r.route(&r.keys(&with(3), &[]), &l, 0);
        assert_eq!((second.engine, second.decision), (first, Decision::Sticky));
        assert_eq!((third.engine, third.decision), (first, Decision::New));
        assert_eq!(third.matched_tokens, 48);
    }

    #[test]
    fn rows_skip_engines_the_guards_refuse() {
        // The fewest-rows engine is over the KV guard (96%, room elsewhere):
        // the fewest rows among the others takes the session.
        let mut l = loads_rq(&[0, 0, 0], &[100, 120, 110]);
        l[0].kv_usage = Some(0.96);
        l[1].kv_usage = Some(0.50);
        l[2].kv_usage = Some(0.50);
        let mut r = AffinityRouter::new(rows_cfg());
        let c = r.route(&r.keys(&session(1, 64), &[]), &l, 0);
        assert_eq!((c.engine, c.rows_eligible), (2, Some(0b110)));
        // Every engine refused (engine 0 over the KV guard, engine 1 over
        // the imbalance guard): the load rule over all engines decides.
        let mut l = loads_rq(&[0, 0], &[1, 1000]);
        l[0].kv_usage = Some(0.97);
        l[1].kv_usage = Some(0.10);
        let c = r.route(&r.keys(&session(2, 64), &[]), &l, 1);
        assert_eq!(
            (c.engine, c.decision, c.rows_eligible),
            (0, Decision::New, Some(0))
        );
        let mut off = AffinityRouter::new(cfg());
        assert_eq!(off.route(&off.keys(&session(2, 64), &[]), &l, 1).engine, 0);
        assert_eq!((r.counters.new_by_rows, r.counters.rows_fallback), (1, 1));
    }

    #[test]
    fn rows_never_move_a_continuation() {
        let mut off = AffinityRouter::new(cfg());
        let mut on = AffinityRouter::new(rows_cfg());
        let l = loads_rq(&[0, 0, 0, 0], &[10, 10, 10, 10]);
        let mut homes = Vec::new();
        for s in 0..4u32 {
            let a = off.route(&off.keys(&session(s, 64), &[]), &l, 0);
            let b = on.route(&on.keys(&session(s, 64), &[]), &l, 0);
            assert_eq!(a.engine, b.engine);
            homes.push(a.engine);
        }
        // Rows now favour engine 3 by far (no guard fires); every later turn
        // gets the same choice with the flag on and off: its home engine.
        let l = loads_rq(&[0, 0, 0, 0], &[60, 50, 40, 1]);
        for turn in 1..4u32 {
            for s in 0..4u32 {
                let k = session(s, 64 + 40 * turn as usize);
                let a = off.route(&off.keys(&k, &[]), &l, turn);
                let b = on.route(&on.keys(&k, &[]), &l, turn);
                assert_eq!(a, b);
                assert_eq!(
                    (b.engine, b.decision),
                    (homes[s as usize], Decision::Sticky)
                );
            }
        }
        assert_eq!(on.counters.new_by_rows, 4);
        assert_eq!(on.counters.sticky, off.counters.sticky);
    }

    #[test]
    fn random_streams_follow_each_rule_exactly() {
        // The same random stream of new sessions and later turns through a
        // router with the flag off and one with it on (loads where no guard
        // fires): every new session lands where its rule, written out above,
        // puts it; every later turn stays on its session's engine.
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |n: u64| -> u64 {
            seed = mix64(seed);
            seed % n
        };
        let mut off = AffinityRouter::new(cfg());
        let mut on = AffinityRouter::new(rows_cfg());
        let mut home_off = std::collections::HashMap::new();
        let mut home_on = std::collections::HashMap::new();
        let (mut new_sessions, mut differ, mut sessions) = (0usize, 0u32, 0u32);
        for step in 0..3000u32 {
            // Loads 1.10-1.54 (KV 0.40-0.60, slots 90-120 of 128): neither
            // guard can fire, so every engine is eligible.
            let l: Vec<EngineLoad> = (0..4)
                .map(|_| EngineLoad {
                    tokens: next(200_000),
                    requests: 90 + next(31),
                    kv_usage: Some(0.4 + next(200) as f64 / 1000.0),
                    capacity_tokens: Some(1_000_000),
                    max_num_seqs: 128,
                })
                .collect();
            let now = step / 10;
            if sessions == 0 || next(2) == 0 {
                let s = sessions;
                sessions += 1;
                let k = session(s, 64 + next(200) as usize);
                let a = off.route(&off.keys(&k, &[]), &l, now);
                let b = on.route(&on.keys(&k, &[]), &l, now);
                let fewest = l.iter().map(EngineLoad::rows).min().unwrap();
                let want_off = reference_load_rule(&l, new_sessions, |_| true);
                let want_on = reference_load_rule(&l, new_sessions, |e| l[e].rows() == fewest);
                new_sessions += 1;
                assert_eq!(
                    (a.engine, a.decision, a.rows_eligible),
                    (want_off, Decision::New, None)
                );
                assert_eq!(
                    (b.engine, b.decision, b.rows_eligible),
                    (want_on, Decision::New, Some(0b1111))
                );
                differ += u32::from(a.engine != b.engine);
                home_off.insert(s, a.engine);
                home_on.insert(s, b.engine);
            } else {
                let s = next(u64::from(sessions)) as u32;
                let k = session(s, 300 + next(200) as usize);
                let a = off.route(&off.keys(&k, &[]), &l, now);
                let b = on.route(&on.keys(&k, &[]), &l, now);
                assert_eq!(
                    (a.engine, a.decision, a.rows_eligible),
                    (home_off[&s], Decision::Sticky, None)
                );
                assert_eq!(
                    (b.engine, b.decision, b.rows_eligible),
                    (home_on[&s], Decision::Sticky, None)
                );
            }
        }
        assert_eq!(on.counters.new_by_rows as usize, new_sessions);
        assert!(
            differ as usize > new_sessions / 4,
            "{differ} of {new_sessions}"
        );
    }
}
