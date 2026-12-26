// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! K31 D-ROUTE: opt-in, length-blind DP admission cost for the engine-core
//! client's load balancer.
//!
//! Today's balancer sends each request to the engine with the lowest routing
//! score (a request count). With `VLLM_K31_DLB_COST=<wb>:<wc>` it instead picks
//! the lowest `wb * routing_score + wc * resident_context_M`, where the
//! resident context of an engine is the prompt tokens plus the tokens streamed
//! so far of every request this client admitted to it and that has not
//! finished. Ties keep the lowest engine index. Nothing here reads
//! `max_tokens` or any other output-length knowledge.
//!
//! K31 DPLB (f1) adds the `mix` policy: pick the engine
//! with the lowest `kv_used + pending + wr * routing_score`, where `kv_used`
//! is the engine's own used KV blocks from its latest scheduler snapshot
//! (`kv_cache_usage` x (`num_gpu_blocks` - 1) from the handshake: exact, and
//! already published every step), `pending` is `ceil(prompt_len / block_size)
//! + land` for each admission this client made to it within the last hold
//! window (so admissions the snapshot cannot reflect yet still count), and
//! ties are broken at random. Inputs: queue state, KV state and the prompt's
//! token count only; never `max_tokens` or any output-length field.
//!
//! K31 DPLB3 adds two optional mix fields, both off
//! by default so plain `mix` is f1 unchanged:
//! - `size_ref` > 0 scales the request term by the admission's own size: the
//!   engine minimises `b * (kv_used + pending) + wr * size_ref * routing_score`
//!   with `b = ceil(prompt_len / bs) + land`, i.e. `kv + pending + wr *
//!   (size_ref / b) * routing_score`. Large prompts follow KV headroom, small
//!   prompts follow the request count (rows), so the KV tail falls without
//!   un-balancing the lockstep batch.
//! - `cap` = c: only engines with `routing_score <= ceil(mean routing_score) +
//!   c` are eligible (never empty: the minimum is always eligible).
//! Both read the prompt's token count and queue / KV state only.
//!
//! K31 D-GATE: an opt-in,
//! length-blind KV admission reserve. With `VLLM_K31_DP_LB_GATE=<G>` a
//! request is admitted to engine k only if `kv_used + promised + b + G <=
//! kv_total`, where `b` is the admission's blocks (as f1's pending: prompt
//! blocks + land) and `promised` is the blocks of this client's admissions to
//! k that the engine has not reported allocated yet. If no engine has room the
//! request waits at the frontend (FIFO, retried on every snapshot / finish),
//! and the routing policy picks among the engines with room. A promise is
//! released when the engine's scheduler stats list the request in
//! `k31_alloc_ids` (engine `VLLM_K31_DGATE_ACK=1`; that snapshot's usage
//! already holds the blocks), else at the request's first output (always after
//! the allocation: conservative, never leaks), else at finish / abort. It never
//! uses f1's time hold: 0.74% of D allocations land > 0.52 s after the
//! decision (D-PACK). Inputs: prompt token count, KV state, queue state, the
//! constant G; never `max_tokens` or any output-length field.
//! - `VLLM_K31_DP_LB_GATE=<G>`: reserve blocks (unset / 0 = off).
//! - `VLLM_K31_DP_LB_GATE_MAX_WAIT_MS=<ms>` (default 30000): a request gated
//!   this long is admitted ungated (logged; the engine's own headroom still
//!   protects running rows), so the gate can never starve a lane.
//! - `VLLM_K31_DP_LB_GATE_LOG_S=<s>` (default 30): summary log interval.
//!
//! Env (all unset = today's count LB, and no context tracking):
//! - `VLLM_K31_DP_LB=mix[:<wr>:<land>[:<block_tokens>[:<size_ref>[:<cap>]]]]`
//!   (DPLB f1; defaults 8 / 8 / the engine's block size / 0 = off / none), or
//!   `lr` / `count` / `0` = count LB. DPLB3's pick: `mix:96:8:0:17:0`.
//!   Takes precedence over `VLLM_K31_DLB_COST`. Every `VLLM_K31_DLB_*` knob
//!   below is also read as `VLLM_K31_DP_LB_*` (the `DP_LB` name wins).
//! - `VLLM_K31_DP_LB_HOLD_MS=<ms>` (default 500): how long a mix admission
//!   stays in `pending` (it is dropped at the first snapshot that arrives
//!   at least this long after the admission).
//! - `VLLM_K31_DLB_COST=<wb>:<wc>`: the policy at startup (`0`, `off`, `count`
//!   or empty = count LB).
//! - `VLLM_K31_DLB_TOGGLE=<path>`: re-read at most once per second at a routing
//!   decision; its content (same syntax) replaces the policy. A missing file
//!   means the startup policy. For same-server A/Bs.
//! - `VLLM_K31_DLB_AB_PERIOD_S=<s>`: same-server ABAB without a driver: the
//!   startup policy while floor(unix_time / s) is even, count LB while it is
//!   odd (wins over the toggle file).
//! - `VLLM_K31_DLB_LOG=<path>`: JSONL (appended), one line per routing decision with the
//!   per-engine routing score and resident context (`VLLM_K31_DLB_LOG_EVERY=<n>`
//!   logs every n-th decision).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tracing::{info, warn};

const TOGGLE_CHECK_INTERVAL: Duration = Duration::from_secs(1);

/// The DP admission policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Policy {
    /// Today's count LB: minimum routing score, ties -> lowest engine index.
    Count,
    /// Minimum `wb * routing_score + wc * resident_context / 1e6`, ties ->
    /// lowest engine index.
    Cost { wb: f64, wc: f64 },
    /// DPLB f1: minimum `kv_used + pending_blocks + wr * routing_score`, ties
    /// -> uniformly random. Each admission adds `ceil(prompt_len / bs) + land`
    /// pending blocks (`bs` = 0: the engine's own block size).
    /// DPLB3: `size_ref` > 0 minimises `b * (kv_used + pending_blocks) + wr *
    /// size_ref * routing_score` (`b` = this admission's blocks); `cap` =
    /// Some(c) restricts the pick to engines with `routing_score <=
    /// ceil(mean) + c`. 0 / None = f1.
    Mix {
        wr: u64,
        land: u64,
        bs: u64,
        size_ref: u64,
        cap: Option<u64>,
    },
}

/// The default `mix` parameters (d_kv_cap.md s3b): 8 blocks per request in the
/// request term, 8 landing blocks per admission, the engine's block size.
pub(crate) const MIX_DEFAULT: Policy = Policy::Mix {
    wr: 8,
    land: 8,
    bs: 0,
    size_ref: 0,
    cap: None,
};

/// The `VLLM_K31_DP_LB` mix syntax (f1 + DPLB3's optional fields).
const MIX_SYNTAX: &str = "mix[:<wr>:<land>[:<bs>[:<size_ref>[:<cap>]]]]";

/// The default hold of a mix admission in `pending`.
pub(crate) const MIX_DEFAULT_HOLD: Duration = Duration::from_millis(500);
/// D-GATE defaults.
pub(crate) const GATE_DEFAULT_MAX_WAIT: Duration = Duration::from_secs(30);
pub(crate) const GATE_DEFAULT_LOG: Duration = Duration::from_secs(30);

impl Policy {
    pub(crate) fn parse(raw: &str) -> Result<Self, String> {
        let raw = raw.trim();
        if raw.is_empty()
            || raw == "0"
            || raw.eq_ignore_ascii_case("off")
            || raw == "count"
            || raw.eq_ignore_ascii_case("lr")
        {
            return Ok(Self::Count);
        }
        if let Some(rest) = raw.strip_prefix("mix") {
            let Self::Mix {
                mut wr,
                mut land,
                mut bs,
                mut size_ref,
                mut cap,
            } = MIX_DEFAULT
            else {
                unreachable!()
            };
            let rest = rest.trim();
            if !rest.is_empty() {
                let fields: Vec<_> = rest
                    .strip_prefix(':')
                    .ok_or_else(|| format!("expected '{MIX_SYNTAX}', got {raw:?}"))?
                    .split(':')
                    .map(|f| {
                        f.trim().parse::<u64>().map_err(|_| format!("bad integer {f:?} in {raw:?}"))
                    })
                    .collect::<Result<_, _>>()?;
                match fields[..] {
                    [w, l] => (wr, land) = (w, l),
                    [w, l, b] => (wr, land, bs) = (w, l, b),
                    [w, l, b, s] => (wr, land, bs, size_ref) = (w, l, b, s),
                    [w, l, b, s, c] => (wr, land, bs, size_ref, cap) = (w, l, b, s, Some(c)),
                    _ => return Err(format!("expected '{MIX_SYNTAX}', got {raw:?}")),
                }
            }
            return Ok(Self::Mix {
                wr,
                land,
                bs,
                size_ref,
                cap,
            });
        }
        let (wb, wc) = raw
            .split_once(':')
            .ok_or_else(|| format!("expected '<wb>:<wc>', got {raw:?}"))?;
        let parse = |s: &str| {
            s.trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| format!("bad weight {s:?} in {raw:?}"))
        };
        Ok(Self::Cost {
            wb: parse(wb)?,
            wc: parse(wc)?,
        })
    }

    /// The routing score of one engine under this policy. `Count` returns the
    /// raw count so it orders exactly like today's `min_by_key`.
    pub(crate) fn score(self, routing_score: usize, ctx_tokens: u64) -> f64 {
        match self {
            Self::Count => routing_score as f64,
            Self::Cost { wb, wc } => wb * routing_score as f64 + wc * (ctx_tokens as f64 / 1e6),
            // Not used for mix (integer score in `mix_score`); kept total.
            Self::Mix { .. } => routing_score as f64,
        }
    }

    /// The DPLB f1 integer score of one engine: its used KV blocks (as seen
    /// by its last snapshot, plus any pool-size deficit against the largest
    /// pool) plus the blocks of this client's admissions that the snapshot
    /// cannot reflect yet, plus `wr` blocks per request.
    pub(crate) fn mix_score(
        wr: u64,
        kv_used: u64,
        pending_blocks: u64,
        routing_score: usize,
    ) -> u64 {
        kv_used + pending_blocks + wr * routing_score as u64
    }

    /// The pending blocks one admission adds under mix parameters `land` /
    /// `bs` on an engine whose block size is `engine_bs`. Length-blind: the
    /// prompt's token count is the only request input.
    pub(crate) fn mix_admission_blocks(land: u64, bs: u64, engine_bs: u64, prompt_len: u64) -> u64 {
        let bs = if bs > 0 { bs } else { engine_bs.max(1) };
        prompt_len.div_ceil(bs) + land
    }

    /// The DPLB3 integer score of one engine: f1's `mix_score` when
    /// `size_ref` is 0; else `req_blocks * kv_committed + wr * size_ref *
    /// routing_score`, i.e. f1's score with the request weight scaled by
    /// `size_ref / req_blocks` (this admission's own blocks; length-blind: from
    /// the prompt's token count). `kv_committed` = used + deficit + pending.
    pub(crate) fn mix_score_sized(
        wr: u64,
        size_ref: u64,
        req_blocks: u64,
        kv_committed: u64,
        routing_score: usize,
    ) -> u64 {
        if size_ref == 0 {
            return Self::mix_score(wr, kv_committed, 0, routing_score);
        }
        req_blocks
            .max(1)
            .saturating_mul(kv_committed)
            .saturating_add(wr.saturating_mul(size_ref).saturating_mul(routing_score as u64))
    }

    /// The DPLB3 row cap: the largest routing score an engine may have and
    /// still be picked, `ceil(mean routing score) + cap` (None = no cap). The
    /// engine with the minimum score always qualifies.
    pub(crate) fn mix_row_limit(
        cap: Option<u64>,
        scores: impl Iterator<Item = usize>,
    ) -> Option<u64> {
        let cap = cap?;
        let (mut sum, mut n) = (0u64, 0u64);
        for s in scores {
            sum += s as u64;
            n += 1;
        }
        Some(sum.div_ceil(n.max(1)) + cap)
    }

    fn describe(self) -> String {
        match self {
            Self::Count => "\"pol\":\"count\"".to_string(),
            Self::Cost { wb, wc } => format!("\"pol\":\"cost\",\"wb\":{wb},\"wc\":{wc}"),
            Self::Mix {
                wr,
                land,
                bs,
                size_ref,
                cap,
            } => {
                let mut s = format!("\"pol\":\"mix\",\"wr\":{wr},\"land\":{land},\"bs\":{bs}");
                // f1's log line is unchanged unless a DPLB3 field is set.
                if size_ref > 0 || cap.is_some() {
                    let cap = cap.map_or(-1, |c| c as i64);
                    s.push_str(&format!(",\"sz\":{size_ref},\"cap\":{cap}"));
                }
                s
            }
        }
    }
}

#[derive(Debug)]
struct DecisionLog {
    /// Lines go to a writer thread, so file I/O (e.g. a Lustre stall) never
    /// runs under the request registry lock.
    tx: Option<mpsc::Sender<String>>,
    writer: Option<std::thread::JoinHandle<()>>,
    every: u64,
    decisions: u64,
}

impl Drop for DecisionLog {
    /// Close the channel and let the writer drain and flush.
    fn drop(&mut self) {
        self.tx.take();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

impl DecisionLog {
    fn spawn(file: File, every: u64) -> Self {
        let (tx, rx) = mpsc::channel::<String>();
        let writer = std::thread::Builder::new().name("k31-dlb-log".into()).spawn(move || {
            let mut out = BufWriter::with_capacity(1 << 16, file);
            while let Ok(line) = rx.recv() {
                let _ = out.write_all(line.as_bytes());
                // Flush whenever caught up: at most one write per burst of lines.
                while let Ok(line) = rx.try_recv() {
                    let _ = out.write_all(line.as_bytes());
                }
                let _ = out.flush();
            }
        });
        Self {
            tx: Some(tx),
            writer: writer.ok(),
            every: every.max(1),
            decisions: 0,
        }
    }

    fn send(&self, line: String) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(line);
        }
    }
}

/// One engine's logged state at a decision: (engine index, routing score,
/// resident context tokens, snapshot KV used blocks or -1, pending blocks).
pub(crate) type EngineLogRow = (u32, usize, u64, i64, u64);

/// D-ROUTE configuration and runtime state, owned by the request registry.
#[derive(Debug)]
pub(crate) struct Dlb {
    /// Track per-engine resident context (any D-ROUTE env set).
    pub(crate) track: bool,
    base: Policy,
    policy: Policy,
    toggle: Option<PathBuf>,
    last_toggle_check: Option<Instant>,
    ab_period_s: Option<f64>,
    log: Option<DecisionLog>,
    /// DPLB f1: the mix parameters used for pending-block accounting (the
    /// latest mix policy seen, else the defaults), so a toggle never leaves
    /// admissions uncounted.
    mix: Policy,
    /// DPLB f1: how long an admission stays in an engine's pending blocks.
    hold: Duration,
    /// DPLB f1: xorshift64* state for random tie breaks.
    rng: u64,
    /// D-GATE: the admission reserve in blocks (`None` = gate off).
    gate: Option<u64>,
    /// D-GATE: the longest a request waits at the gate before it is admitted
    /// ungated.
    gate_max_wait: Duration,
    /// D-GATE: summary log interval.
    gate_log: Duration,
}

/// D-GATE: `kv_used + promised + blocks + reserve <= kv_total`. An engine of
/// unknown size (0) always has room, and an admission that cannot fit even an
/// empty engine with the reserve (`blocks + reserve > kv_total`) is checked
/// without the reserve, so the FIFO head can never block forever.
pub(crate) fn gate_room(
    kv_total: u64,
    kv_used: Option<u64>,
    promised: u64,
    blocks: u64,
    reserve: u64,
) -> bool {
    if kv_total == 0 {
        return true;
    }
    let reserve = if blocks + reserve > kv_total { 0 } else { reserve };
    kv_used.unwrap_or(0) + promised + blocks + reserve <= kv_total
}

impl Default for Dlb {
    fn default() -> Self {
        Self::new(Policy::Count, false, None, None)
    }
}

impl Dlb {
    pub(crate) fn new(
        base: Policy,
        track: bool,
        toggle: Option<PathBuf>,
        log: Option<(File, u64)>,
    ) -> Self {
        Self {
            track: track || base != Policy::Count || toggle.is_some() || log.is_some(),
            base,
            policy: base,
            toggle,
            last_toggle_check: None,
            ab_period_s: None,
            log: log.map(|(file, every)| DecisionLog::spawn(file, every)),
            mix: if matches!(base, Policy::Mix { .. }) {
                base
            } else {
                MIX_DEFAULT
            },
            hold: MIX_DEFAULT_HOLD,
            rng: 0x9E37_79B9_7F4A_7C15,
            gate: None,
            gate_max_wait: GATE_DEFAULT_MAX_WAIT,
            gate_log: GATE_DEFAULT_LOG,
        }
    }

    /// D-GATE: enable the admission reserve (`G` blocks); implies tracking.
    pub(crate) fn with_gate(mut self, reserve: Option<u64>) -> Self {
        self.gate = reserve.filter(|g| *g > 0);
        self.track |= self.gate.is_some();
        self
    }

    pub(crate) fn with_gate_timing(mut self, max_wait: Duration, log: Duration) -> Self {
        self.gate_max_wait = max_wait;
        self.gate_log = log;
        self
    }

    /// D-GATE: the reserve in blocks, if the gate is on.
    pub(crate) fn gate(&self) -> Option<u64> {
        self.gate
    }

    pub(crate) fn gate_max_wait(&self) -> Duration {
        self.gate_max_wait
    }

    pub(crate) fn gate_log_interval(&self) -> Duration {
        self.gate_log
    }

    pub(crate) fn with_hold(mut self, hold: Duration) -> Self {
        self.hold = hold;
        self
    }

    pub(crate) fn with_seed(mut self, seed: u64) -> Self {
        self.rng = seed | 1;
        self
    }

    /// The pending-block hold of a mix admission.
    pub(crate) fn hold(&self) -> Duration {
        self.hold
    }

    /// `(land, bs)` of the mix parameters used for pending-block accounting.
    pub(crate) fn mix_accounting(&self) -> (u64, u64) {
        match self.mix {
            Policy::Mix { land, bs, .. } => (land, bs),
            _ => unreachable!("Dlb::mix always holds a mix policy"),
        }
    }

    /// One uniform draw (xorshift64*), for random tie breaks.
    pub(crate) fn next_rand(&mut self) -> u64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(crate) fn from_env() -> Self {
        let var1 = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        // Every `VLLM_K31_DLB_<X>` knob is also read as `VLLM_K31_DP_LB_<X>` (DPLB), which wins.
        let var = |name: &str| {
            name.strip_prefix("VLLM_K31_DLB_")
                .and_then(|rest| var1(&format!("VLLM_K31_DP_LB_{rest}")))
                .or_else(|| var1(name))
        };
        let (base_var, base_raw) = match var1("VLLM_K31_DP_LB") {
            Some(raw) => ("VLLM_K31_DP_LB", Some(raw)),
            None => ("VLLM_K31_DLB_COST", var1("VLLM_K31_DLB_COST")),
        };
        let base = match base_raw.map(|v| Policy::parse(&v)) {
            None => Policy::Count,
            Some(Ok(policy)) => policy,
            Some(Err(error)) => {
                warn!(%error, var = base_var, "k31 DP LB policy ignored; using count LB");
                Policy::Count
            }
        };
        let toggle = var("VLLM_K31_DLB_TOGGLE").map(PathBuf::from);
        let every = var("VLLM_K31_DLB_LOG_EVERY").and_then(|v| v.parse::<u64>().ok()).unwrap_or(1);
        // Append, never truncate: a stale path (12-11 oursA3 spec carried oursA2's VLLM_K31_DP_LB_LOG) must not wipe
        // another run's decision log. Rows carry `t`, so readers split runs/attempts by time.
        let log = var("VLLM_K31_DLB_LOG").and_then(|path| match File::options().create(true).append(true).open(&path) {
            Ok(file) => Some((file, every)),
            Err(error) => {
                warn!(%path, %error, "VLLM_K31_DLB_LOG cannot be created; decision log off");
                None
            }
        });
        let hold = var1("VLLM_K31_DP_LB_HOLD_MS")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(MIX_DEFAULT_HOLD, Duration::from_millis);
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1)
            ^ u64::from(std::process::id()).rotate_left(32);
        let ms = |name: &str, default: Duration| {
            var1(name).and_then(|v| v.trim().parse::<u64>().ok()).map_or(default, Duration::from_millis)
        };
        let gate = var1("VLLM_K31_DP_LB_GATE").and_then(|v| match v.trim().parse::<u64>() {
            Ok(g) => Some(g),
            Err(error) => {
                warn!(%error, value = %v, "VLLM_K31_DP_LB_GATE ignored (needs a block count); gate off");
                None
            }
        });
        let gate_log = var1("VLLM_K31_DP_LB_GATE_LOG_S")
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s > 0.0)
            .map_or(GATE_DEFAULT_LOG, Duration::from_secs_f64);
        let mut dlb = Self::new(base, false, toggle, log)
            .with_hold(hold)
            .with_seed(seed)
            .with_gate(gate)
            .with_gate_timing(ms("VLLM_K31_DP_LB_GATE_MAX_WAIT_MS", GATE_DEFAULT_MAX_WAIT), gate_log);
        let ab_period_s =
            var("VLLM_K31_DLB_AB_PERIOD_S").and_then(|v| v.trim().parse::<f64>().ok());
        dlb = dlb.with_ab_period(ab_period_s.filter(|p| p.is_finite() && *p > 0.0));
        if dlb.track {
            info!(base = ?dlb.base, toggle = ?dlb.toggle, ab_period_s = ?dlb.ab_period_s, hold_ms = dlb.hold.as_millis() as u64, log = dlb.log.is_some(), "k31 D-ROUTE / DPLB admission policy");
        }
        if let Some(reserve) = dlb.gate {
            let (land, bs) = dlb.mix_accounting();
            info!(
                reserve_blocks = reserve,
                land,
                bs,
                max_wait_ms = dlb.gate_max_wait.as_millis() as u64,
                log_s = dlb.gate_log.as_secs_f64(),
                "k31 D-GATE admission reserve ON: admit iff kv_used + promised + b + G <= kv_total; promise released at engine alloc ack (k31_alloc_ids), else first output, else finish"
            );
        }
        dlb
    }

    pub(crate) fn with_ab_period(mut self, ab_period_s: Option<f64>) -> Self {
        self.track |= ab_period_s.is_some();
        self.ab_period_s = ab_period_s;
        self
    }

    /// The policy for this decision, after refreshing the toggle file if due.
    pub(crate) fn current(&mut self) -> Policy {
        self.current_at(unix_now())
    }

    pub(crate) fn current_at(&mut self, unix_time: f64) -> Policy {
        let next = if let Some(period) = self.ab_period_s {
            if ((unix_time / period).floor() as u64).is_multiple_of(2) {
                self.base
            } else {
                Policy::Count
            }
        } else {
            let Some(path) = self.toggle.as_ref() else {
                return self.policy;
            };
            let now = Instant::now();
            if self
                .last_toggle_check
                .is_some_and(|t| now.duration_since(t) < TOGGLE_CHECK_INTERVAL)
            {
                return self.policy;
            }
            self.last_toggle_check = Some(now);
            match std::fs::read_to_string(path) {
                Err(_) => self.base,
                Ok(raw) => match Policy::parse(&raw) {
                    Ok(policy) => policy,
                    Err(error) => {
                        warn!(%error, "VLLM_K31_DLB_TOGGLE content ignored");
                        self.policy
                    }
                },
            }
        };
        if matches!(next, Policy::Mix { .. }) {
            self.mix = next;
        }
        if next != self.policy {
            info!(from = ?self.policy, to = ?next, "k31 D-ROUTE policy toggled");
            if let Some(log) = self.log.as_mut() {
                log.send(format!(
                    "{{\"t\":{:.6},\"toggle\":{{{}}}}}\n",
                    unix_time,
                    next.describe()
                ));
            }
            self.policy = next;
        }
        self.policy
    }

    pub(crate) fn logging(&self) -> bool {
        self.log.is_some()
    }

    /// Append one decision line: the policy, the chosen engine index, the new
    /// request's prompt length and, per engine (in engine order), the routing
    /// score, resident context tokens, snapshot KV used blocks (-1 = none
    /// yet) and pending admission blocks seen at the decision.
    pub(crate) fn log_decision(
        &mut self,
        policy: Option<Policy>,
        pick: u32,
        prompt_len: u64,
        per_engine: impl Iterator<Item = EngineLogRow> + Clone,
        gate: Option<(f64, usize, String)>,
    ) {
        let Some(log) = self.log.as_mut() else {
            return;
        };
        log.decisions += 1;
        if log.decisions % log.every != 0 {
            return;
        }
        let pol = policy.map_or_else(|| "\"pol\":\"rank\"".to_string(), Policy::describe);
        let join = |f: &dyn Fn(&EngineLogRow) -> String| {
            per_engine.clone().map(|e| f(&e)).collect::<Vec<_>>().join(",")
        };
        // D-GATE: this admission's gate wait (s), the FIFO length behind it and
        // the per-engine promised blocks at the decision.
        let gate = gate.map_or_else(String::new, |(wait, queue, promised)| {
            format!(",\"gw\":{wait:.4},\"gq\":{queue},\"gp\":[{promised}]")
        });
        log.send(format!(
            "{{\"t\":{:.6},{pol},\"pick\":{pick},\"np\":{prompt_len},\"r\":[{}],\"n\":[{}],\"ctx\":[{}],\"kv\":[{}],\"pb\":[{}]{gate}}}\n",
            unix_now(),
            join(&|e| e.0.to_string()),
            join(&|e| e.1.to_string()),
            join(&|e| e.2.to_string()),
            join(&|e| e.3.to_string()),
            join(&|e| e.4.to_string()),
        ));
    }
}

/// The only request input the K31 D-ROUTE / DPLB admission policies read: the
/// prompt's token count (the prefill size). Length-blind by construction: no
/// sampling parameter (`max_tokens`, `min_tokens`, `ignore_eos`, ...) and no
/// other output-length knowledge reaches the routing decision.
pub(crate) fn routing_prompt_len(req: &crate::protocol::request::EngineCoreRequest) -> u64 {
    (req.prompt_token_ids.as_ref())
        .and_then(|ids| ids.shape.first().copied())
        .unwrap_or(0) as u64
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::Policy;

    #[test]
    fn mix_policy_parses_env_syntax() {
        use super::MIX_DEFAULT;
        assert_eq!(Policy::parse("mix"), Ok(MIX_DEFAULT));
        assert_eq!(
            MIX_DEFAULT,
            Policy::Mix {
                wr: 8,
                land: 8,
                bs: 0,
                size_ref: 0,
                cap: None
            }
        );
        assert_eq!(Policy::parse(" mix \n"), Ok(MIX_DEFAULT));
        assert_eq!(
            Policy::parse("mix:4:3"),
            Ok(Policy::Mix {
                wr: 4,
                land: 3,
                bs: 0,
                size_ref: 0,
                cap: None
            })
        );
        assert_eq!(
            Policy::parse("mix:8:8:11264"),
            Ok(Policy::Mix {
                wr: 8,
                land: 8,
                bs: 11264,
                size_ref: 0,
                cap: None
            })
        );
        // DPLB3: size-scaled request weight and the mean row cap.
        assert_eq!(
            Policy::parse("mix:96:8:0:17:0"),
            Ok(Policy::Mix {
                wr: 96,
                land: 8,
                bs: 0,
                size_ref: 17,
                cap: Some(0)
            })
        );
        assert_eq!(
            Policy::parse("mix:96:8:0:17"),
            Ok(Policy::Mix {
                wr: 96,
                land: 8,
                bs: 0,
                size_ref: 17,
                cap: None
            })
        );
        assert_eq!(
            Policy::parse("mix:8:8:0:0:1"),
            Ok(Policy::Mix {
                wr: 8,
                land: 8,
                bs: 0,
                size_ref: 0,
                cap: Some(1)
            })
        );
        // The log tag of plain f1 is unchanged; DPLB3 fields are appended only when set.
        assert_eq!(MIX_DEFAULT.describe(), "\"pol\":\"mix\",\"wr\":8,\"land\":8,\"bs\":0");
        assert_eq!(
            Policy::parse("mix:96:8:0:17:0").unwrap().describe(),
            "\"pol\":\"mix\",\"wr\":96,\"land\":8,\"bs\":0,\"sz\":17,\"cap\":0"
        );
        assert_eq!(Policy::parse("lr"), Ok(Policy::Count));
        assert_eq!(Policy::parse("LR"), Ok(Policy::Count));
        for bad in ["mix:4", "mix:a:b", "mixx", "mix:1:2:3:4:5:6", "mix:-1:2", "mix:1:2:3:4:-1"] {
            assert!(Policy::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn mix_admission_blocks_are_prompt_blocks_plus_landing() {
        // uyg's mean ISL 136k at block size 11264: 13 MLA blocks + 8 landing.
        assert_eq!(Policy::mix_admission_blocks(8, 0, 11264, 136_000), 21);
        assert_eq!(Policy::mix_admission_blocks(8, 0, 11264, 11264), 9);
        assert_eq!(Policy::mix_admission_blocks(8, 0, 11264, 11265), 10);
        assert_eq!(Policy::mix_admission_blocks(8, 0, 11264, 0), 8);
        // An explicit block size wins over the engine's; a zero engine size cannot divide by zero.
        assert_eq!(Policy::mix_admission_blocks(3, 1000, 11264, 2500), 6);
        assert_eq!(Policy::mix_admission_blocks(0, 0, 0, 7), 7);
        assert_eq!(Policy::mix_score(8, 400, 21, 10), 400 + 21 + 80);
    }

    #[test]
    fn dplb3_sized_score_and_row_limit() {
        // size_ref 0 = f1's score exactly.
        for (kv, n) in [(0u64, 0usize), (421, 10), (682, 32)] {
            assert_eq!(Policy::mix_score_sized(8, 0, 97, kv, n), Policy::mix_score(8, kv, 0, n));
        }
        // b * kv + wr * size_ref * n: a 97-block admission weighs KV 97x, an 8-block one 8x.
        assert_eq!(Policy::mix_score_sized(96, 17, 97, 300, 10), 97 * 300 + 96 * 17 * 10);
        assert_eq!(Policy::mix_score_sized(96, 17, 8, 300, 10), 8 * 300 + 96 * 17 * 10);
        // Same ordering as kv + wr * (size_ref / b) * n (b = size_ref: f1 at wr).
        let a = Policy::mix_score_sized(96, 17, 17, 300, 10);
        let b = Policy::mix_score_sized(96, 17, 17, 200, 11);
        assert_eq!(a < b, 300 + 96 * 10 < 200 + 96 * 11);
        // Zero blocks cannot zero the KV term.
        assert_eq!(Policy::mix_score_sized(1, 1, 0, 5, 0), 5);
        // ceil(mean) + cap.
        assert_eq!(Policy::mix_row_limit(None, [10usize, 11, 13].into_iter()), None);
        assert_eq!(Policy::mix_row_limit(Some(0), [10usize, 11, 13].into_iter()), Some(12));
        assert_eq!(Policy::mix_row_limit(Some(0), [12usize, 12, 12].into_iter()), Some(12));
        assert_eq!(Policy::mix_row_limit(Some(1), [0usize, 0, 1].into_iter()), Some(2));
        assert_eq!(Policy::mix_row_limit(Some(0), std::iter::empty()), Some(0));
    }

    /// Length-blind by construction (agentx rules): the routing input taken
    /// from a request is its prompt length only, so requests that differ in
    /// every output-length knob route identically.
    #[test]
    fn routing_input_is_length_blind() {
        use crate::protocol::request::EngineCoreRequest;
        use crate::protocol::sampling::EngineCoreSamplingParams;
        use crate::protocol::tensor::WireNdArray;
        let request = |max_tokens: u32, min_tokens: u32| EngineCoreRequest {
            request_id: "r".into(),
            prompt_token_ids: Some(WireNdArray::from_u32(vec![5], vec![1, 2, 3, 4, 5]).unwrap()),
            sampling_params: Some(EngineCoreSamplingParams {
                max_tokens,
                min_tokens,
                ..Default::default()
            }),
            ..Default::default()
        };
        let lens: Vec<_> = [(1, 0), (65536, 0), (1002, 1002), (3, 3)]
            .map(|(m, n)| super::routing_prompt_len(&request(m, n)))
            .into();
        assert_eq!(lens, vec![5, 5, 5, 5]);
        assert_eq!(super::routing_prompt_len(&EngineCoreRequest::default()), 0);
    }

    /// Length-blind by construction, at the source level: no routing source
    /// file names an output-length field.
    #[test]
    fn routing_sources_never_name_output_length_fields() {
        let sources = [
            ("k31_dlb.rs", include_str!("k31_dlb.rs")),
            ("state.rs", include_str!("state.rs")),
        ];
        for (name, source) in sources {
            // Production code only (the test modules build requests with these fields), minus
            // the doc / comment lines that name what is excluded.
            let production = source.split("\n#[cfg(test)]\nmod tests").next().unwrap();
            assert!(
                production.len() < source.len(),
                "{name}: test module marker not found"
            );
            let code: String = production
                .lines()
                .filter(|line| {
                    let line = line.trim_start();
                    !line.starts_with("//") && !line.contains("NEEDLE-OK")
                })
                .collect::<Vec<_>>()
                .join("\n");
            for needle in [
                "max_tokens",
                "min_tokens",
                "ignore_eos",
                "output_len",
                "max_new_tokens",
            ] {
                // NEEDLE-OK
                assert!(!code.contains(needle), "{name} names {needle}"); // NEEDLE-OK
            }
        }
    }

    #[test]
    fn ab_period_alternates_mix_and_count() {
        let mut dlb =
            super::Dlb::new(super::MIX_DEFAULT, false, None, None).with_ab_period(Some(600.0));
        assert!(dlb.track);
        let phases: Vec<_> = [0.0, 599.0, 600.0, 1199.0, 1200.0].map(|t| dlb.current_at(t)).into();
        assert_eq!(
            phases,
            vec![
                super::MIX_DEFAULT,
                super::MIX_DEFAULT,
                Policy::Count,
                Policy::Count,
                super::MIX_DEFAULT
            ]
        );
    }

    #[test]
    fn policy_parses_env_syntax() {
        assert_eq!(Policy::parse(""), Ok(Policy::Count));
        assert_eq!(Policy::parse(" 0 \n"), Ok(Policy::Count));
        assert_eq!(Policy::parse("off"), Ok(Policy::Count));
        assert_eq!(Policy::parse("count"), Ok(Policy::Count));
        assert_eq!(
            Policy::parse("0.255:0.51\n"),
            Ok(Policy::Cost {
                wb: 0.255,
                wc: 0.51
            })
        );
        assert!(Policy::parse("0.255").is_err());
        assert!(Policy::parse("a:1").is_err());
        assert!(Policy::parse("-1:1").is_err());
    }

    #[test]
    fn ab_period_alternates_startup_policy_and_count() {
        let cost = Policy::Cost {
            wb: 0.255,
            wc: 0.51,
        };
        let mut dlb = super::Dlb::new(cost, false, None, None).with_ab_period(Some(150.0));
        assert!(dlb.track);
        let phases: Vec<_> = [0.0, 149.9, 150.0, 299.0, 300.0, 1_796_040_000.0]
            .map(|t| dlb.current_at(t) == cost)
            .into();
        assert_eq!(phases, vec![true, true, false, false, true, true]);
    }

    #[test]
    fn cost_score_matches_the_replay_formula() {
        let policy = Policy::Cost {
            wb: 0.255,
            wc: 0.51,
        };
        // wb * n + wc * (ctx / 1e6), evaluated in that order.
        assert_eq!(
            policy.score(14, 2_530_000),
            0.255 * 14.0 + 0.51 * (2_530_000.0 / 1e6)
        );
        assert_eq!(Policy::Count.score(14, 2_530_000), 14.0);
    }
}
