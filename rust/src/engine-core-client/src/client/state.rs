// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::oneshot;
use tracing::{info, trace, warn};

use crate::EngineId;
use crate::client::k31_dlb::{Dlb, Policy, gate_room};
use crate::client::output_channel::output_channel;
pub(crate) use crate::client::output_channel::{OutputReceiver, OutputSender};
use crate::client::stream::EngineCoreStreamOutput;
use crate::error::{Error, Result};
use crate::protocol::output::{EngineCoreEventType, EngineCoreFinishReason, EngineCoreOutput};
use crate::protocol::stats::SchedulerStats;
use crate::protocol::utility::UtilityOutput;
use crate::transport::ConnectedEngine;

pub type UtilitySender = oneshot::Sender<Result<UtilityOutput>>;
pub type UtilityReceiver = oneshot::Receiver<Result<UtilityOutput>>;

/// Request-scoped state that follows one request through the client.
///
/// The output dispatcher shows it each output as it arrives from the engine,
/// before the output reaches the request's stream, so it does not depend on
/// how fast the stream is read. It runs under the request registry's lock and
/// must not block. It is dropped when the request leaves the client: on
/// finish, on abort (including a dropped stream), when sending the request
/// fails, or when the client closes.
pub trait RequestObserver: Send + std::fmt::Debug {
    /// Observe one output of the request.
    fn observe_output(&mut self, output: &EngineCoreOutput);
}

#[derive(Debug)]
struct TrackedRequest {
    sender: OutputSender,
    engine_id: EngineId,
    lora: Option<LoraRequestState>,
    admission_stats_generation: Option<u64>,
    observer: Option<Box<dyn RequestObserver>>,
    /// K31 D-ROUTE: resident context this request adds to its engine (prompt
    /// tokens + tokens streamed so far); 0 unless D-ROUTE tracking is on.
    resident_tokens: u64,
    /// K31 DPLB: this request's entry in its engine's pending admissions, if
    /// tracking is on and the entry has not expired yet.
    pending_seq: Option<u64>,
    /// K31 D-GATE: this request's promised blocks on its engine, until the
    /// engine reports the allocation (0 = gate off or released).
    gate_blocks: u64,
    /// K31 D-GATE: the first output was seen; the promise is released at the
    /// engine's next snapshot (whose usage reflects that step).
    gate_out_seen: bool,
}

/// K31 D-GATE: why a promise was released.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateRelease {
    /// The engine listed the request in `k31_alloc_ids`.
    Ack,
    /// The snapshot after the request's first output (fallback).
    Output,
}

/// K31 D-GATE: counters and wait samples since the last summary line.
#[derive(Debug)]
struct GateStats {
    since: Instant,
    admitted: u64,
    gated: u64,
    forced: u64,
    waits: Vec<f64>,
    ack: u64,
    output: u64,
    end: u64,
}

impl Default for GateStats {
    fn default() -> Self {
        Self {
            since: Instant::now(),
            admitted: 0,
            gated: 0,
            forced: 0,
            waits: Vec::new(),
            ack: 0,
            output: 0,
            end: 0,
        }
    }
}

/// K31 DPLB: one admission whose KV blocks the engine's snapshots may not
/// reflect yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingAdmission {
    at: Instant,
    seq: u64,
    blocks: u64,
}

/// Frontend-side view of one LoRA request's scheduling phase.
///
/// The engine's `SchedulerStats` does not carry adapter names, so
/// `vllm:lora_requests_info` must be derived from per-request lifecycle events
/// observed by this client, mirroring `LoRARequestStates` in the Python
/// frontend (`vllm/v1/engine/output_processor.py`).
#[derive(Debug)]
struct LoraRequestState {
    adapter_name: String,
    phase: LoraPhase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoraPhase {
    Waiting,
    Running,
}

/// The latest real scheduler-side load snapshot observed from one engine.
///
/// These counters come from `scheduler_stats` on the normal engine output path
/// and are the preferred routing signal once available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EngineLoadSnapshot {
    /// Requests still counted on the scheduler's waiting side.
    waiting: usize,
    /// Requests currently counted on the scheduler's running side.
    running: usize,
}

#[derive(Debug, Default)]
struct EngineRoutingState {
    /// Requests admitted by this frontend that have not finished yet.
    ///
    /// This is used both as the bootstrap fallback before real scheduler stats
    /// exist and as a lower bound afterwards so asynchronous scheduler
    /// snapshots cannot erase frontend admission history.
    inflight: usize,
    /// The latest real scheduler snapshot received from this engine, if any.
    last_scheduler_stats: Option<EngineLoadSnapshot>,
    /// Requests admitted since the last scheduler snapshot was received.
    ///
    /// Added to the snapshot so each admission raises the routing score before
    /// the next snapshot arrives. Only tracked once a snapshot exists.
    admitted_since_stats: usize,
    /// Identifies admissions made after the latest scheduler snapshot.
    stats_generation: u64,
    /// K31 D-ROUTE: summed `resident_tokens` of the requests in `inflight`.
    ctx_tokens: u64,
    /// K31 DPLB: the engine's KV pool in blocks: the handshake's
    /// `num_gpu_blocks` minus the null block, as in the engine's own
    /// `kv_cache_usage` (0 = unknown).
    kv_total: u64,
    /// K31 DPLB: the engine's block size in tokens (handshake).
    block_size: u64,
    /// K31 DPLB: used KV blocks in the latest snapshot, if any.
    kv_used: Option<u64>,
    /// K31 DPLB: this client's admissions not yet past the hold, oldest first.
    pending: VecDeque<PendingAdmission>,
    /// K31 DPLB: summed `blocks` of `pending`.
    pending_blocks: u64,
    /// K31 D-GATE: summed promised blocks of this client's admissions the
    /// engine has not reported allocated yet.
    gate_promised: u64,
    /// K31 D-GATE: the engine reports allocations (`k31_alloc_ids` seen).
    gate_acks: bool,
    /// K31 D-GATE: requests whose first output arrived; released at the next
    /// snapshot of this engine.
    gate_out_release: Vec<String>,
}

impl EngineRoutingState {
    /// Compute the routing score used to pick the least-loaded engine.
    ///
    /// Scheduler stats, plus admissions not yet reflected in them, can raise
    /// the load estimate above the frontend-local view, but they should not
    /// lower it below requests this frontend has already admitted.
    fn routing_score(&self) -> usize {
        let Some(stats) = self.last_scheduler_stats else {
            return self.inflight;
        };

        self.inflight.max(stats.running + stats.waiting + self.admitted_since_stats)
    }

    /// Record one request admitted to this engine.
    fn record_admission(&mut self) -> Option<u64> {
        self.inflight += 1;
        if self.last_scheduler_stats.is_some() {
            self.admitted_since_stats += 1;
            return Some(self.stats_generation);
        }
        None
    }

    /// Record one request removed from this engine. Its admission is dropped
    /// from `admitted_since_stats` only if no newer snapshot has reset that count.
    fn record_removal(&mut self, admission_stats_generation: Option<u64>) {
        self.inflight -= 1;
        if admission_stats_generation == Some(self.stats_generation) {
            self.admitted_since_stats -= 1;
        }
    }

    /// K31 DPLB: the used KV blocks implied by a snapshot's `kv_cache_usage`
    /// (the engine computes `1 - free / kv_total`, so this is exact).
    fn apply_kv_usage(&mut self, usage: f64) {
        if self.kv_total == 0 || !usage.is_finite() {
            return;
        }
        let used = (usage * self.kv_total as f64).round();
        self.kv_used = Some(used.clamp(0.0, self.kv_total as f64) as u64);
    }

    /// K31 DPLB: count one admission's blocks as pending.
    fn add_pending(&mut self, at: Instant, seq: u64, blocks: u64) {
        self.pending.push_back(PendingAdmission { at, seq, blocks });
        self.pending_blocks += blocks;
    }

    /// K31 DPLB: drop the pending admissions a snapshot received at `now`
    /// reflects, i.e. those admitted at least `hold` before it.
    fn expire_pending(&mut self, now: Instant, hold: Duration) {
        while let Some(front) = self.pending.front() {
            if now.saturating_duration_since(front.at) < hold {
                break;
            }
            self.pending_blocks -= front.blocks;
            self.pending.pop_front();
        }
    }

    /// K31 DPLB: drop one request's pending admission (finish / abort /
    /// rollback before its hold expired).
    fn remove_pending(&mut self, seq: u64) {
        if let Some(index) = self.pending.iter().position(|p| p.seq == seq) {
            let removed = self.pending.remove(index).expect("index from position");
            self.pending_blocks -= removed.blocks;
        }
    }

    /// K31 DPLB: the KV term of the mix score: snapshot used blocks plus
    /// this engine's pool deficit against the largest pool (so the score
    /// orders engines by committed blocks vs capacity) plus pending blocks.
    fn mix_kv(&self, max_total: u64) -> u64 {
        let deficit = if self.kv_total > 0 {
            max_total.saturating_sub(self.kv_total)
        } else {
            0
        };
        self.kv_used.unwrap_or(0) + deficit + self.pending_blocks
    }

    /// Replace the local routing view with a fresh real scheduler snapshot,
    /// resetting the admissions counted on top of the previous one.
    fn apply_scheduler_counts(&mut self, next: EngineLoadSnapshot) {
        self.last_scheduler_stats = Some(next);
        self.admitted_since_stats = 0;
        self.stats_generation = self
            .stats_generation
            .checked_add(1)
            .expect("scheduler stats generation overflow");
    }
}

/// Internal registry for tracking active requests and their output stream
/// senders.
///
/// This is used to route incoming outputs to the correct request stream, and to
/// ensure proper cleanup of senders when requests finish or the client shuts
/// down.
#[derive(Debug)]
pub struct RequestRegistry {
    closed: bool,
    requests: HashMap<String, TrackedRequest>,
    active_lora_requests: usize,
    routing_per_engine: BTreeMap<EngineId, EngineRoutingState>,
    /// K31 D-ROUTE opt-in admission policy (`VLLM_K31_DLB_*`; unset = count LB).
    dlb: Dlb,
    /// K31 DPLB: the largest engine KV pool in blocks.
    kv_max_total: u64,
    /// K31 DPLB: the next pending-admission sequence number.
    next_pending_seq: u64,
    /// K31 D-GATE: FIFO of the tickets of requests waiting at the gate.
    gate_queue: VecDeque<u64>,
    next_gate_ticket: u64,
    gate_stats: GateStats,
    /// K31 D-GATE: (wait s, queue behind) of the admission being routed, for
    /// the decision log.
    gate_decision: Option<(f64, usize)>,
}

impl RequestRegistry {
    pub fn new(engines: &[ConnectedEngine]) -> Self {
        Self::with_dlb(engines, Dlb::from_env())
    }

    pub(crate) fn with_dlb(engines: &[ConnectedEngine], dlb: Dlb) -> Self {
        Self {
            closed: false,
            requests: HashMap::default(),
            active_lora_requests: 0,
            routing_per_engine: engines
                .iter()
                .map(|engine| {
                    let ready = &engine.ready_response;
                    let state = EngineRoutingState {
                        kv_total: ready.num_gpu_blocks.saturating_sub(1),
                        block_size: ready.block_size,
                        ..EngineRoutingState::default()
                    };
                    (engine.engine_id.clone(), state)
                })
                .collect(),
            kv_max_total: engines
                .iter()
                .map(|engine| engine.ready_response.num_gpu_blocks.saturating_sub(1))
                .max()
                .unwrap_or(0),
            next_pending_seq: 0,
            gate_queue: VecDeque::new(),
            next_gate_ticket: 0,
            gate_stats: GateStats::default(),
            gate_decision: None,
            dlb,
        }
    }

    /// Register a newly added request. Create the per-request output channel
    /// bound to its `request_id` and return the selected engine id.
    ///
    /// When `data_parallel_rank` is provided, the request is routed directly to
    /// the engine at that rank index, bypassing load balancing. Otherwise
    /// the engine with the lowest routing score is chosen.
    ///
    /// `stream_interval` sets how many new tokens the channel batches into one
    /// delivery after the first output; see [`OutputSender::send`].
    #[cfg(test)]
    pub fn register(
        &mut self,
        request_id: String,
        lora_name: Option<String>,
        data_parallel_rank: Option<u32>,
        stream_interval: NonZeroU32,
    ) -> Result<(EngineId, OutputReceiver)> {
        self.register_with_prompt_len(
            request_id,
            lora_name,
            data_parallel_rank,
            stream_interval,
            0,
        )
    }

    /// [`Self::register`] with the request's prompt length, which seeds its
    /// resident context for the opt-in K31 D-ROUTE admission policy.
    pub fn register_with_prompt_len(
        &mut self,
        request_id: String,
        lora_name: Option<String>,
        data_parallel_rank: Option<u32>,
        stream_interval: NonZeroU32,
        prompt_len: u64,
    ) -> Result<(EngineId, OutputReceiver)> {
        self.register_with_prompt_len_at(
            request_id,
            lora_name,
            data_parallel_rank,
            stream_interval,
            prompt_len,
            Instant::now(),
        )
    }

    /// [`Self::register_with_prompt_len`] at an explicit admission time (the
    /// K31 DPLB pending-block hold starts there).
    fn register_with_prompt_len_at(
        &mut self,
        request_id: String,
        lora_name: Option<String>,
        data_parallel_rank: Option<u32>,
        stream_interval: NonZeroU32,
        prompt_len: u64,
        now: Instant,
    ) -> Result<(EngineId, OutputReceiver)> {
        self.register_routed(
            request_id,
            lora_name,
            data_parallel_rank,
            stream_interval,
            prompt_len,
            now,
            false,
        )
    }

    /// Register a request; `gate_filter` restricts the pick to engines with
    /// room under the D-GATE reserve (falls back to all engines if none).
    #[allow(clippy::too_many_arguments)]
    fn register_routed(
        &mut self,
        request_id: String,
        lora_name: Option<String>,
        data_parallel_rank: Option<u32>,
        stream_interval: NonZeroU32,
        prompt_len: u64,
        now: Instant,
        gate_filter: bool,
    ) -> Result<(EngineId, OutputReceiver)> {
        if self.requests.contains_key(&request_id) {
            return Err(Error::DuplicateRequestId { request_id });
        }

        let engine_id =
            self.choose_engine_for_request(data_parallel_rank, prompt_len, gate_filter)?;
        let resident_tokens = if self.dlb.track { prompt_len } else { 0 };
        let (tx, rx) = output_channel(stream_interval);
        let lora = lora_name.map(|adapter_name| LoraRequestState {
            adapter_name,
            phase: LoraPhase::Waiting,
        });
        if lora.is_some() {
            self.active_lora_requests += 1;
        }
        let state = self
            .routing_per_engine
            .get_mut(&engine_id)
            .expect("request registry must track all known engines");
        let admission_stats_generation = state.record_admission();
        state.ctx_tokens += resident_tokens;
        // K31 DPLB: the admission's KV blocks count on this engine until a
        // snapshot can reflect them. Length-blind: prompt tokens only.
        let pending_seq = self.dlb.track.then(|| {
            let (land, bs) = self.dlb.mix_accounting();
            let blocks = Policy::mix_admission_blocks(land, bs, state.block_size, prompt_len);
            let seq = self.next_pending_seq;
            self.next_pending_seq += 1;
            state.add_pending(now, seq, blocks);
            seq
        });
        // K31 D-GATE: every admission while the gate is on (however it was
        // routed) is promised on its engine until the engine reports it.
        let gate_blocks = if self.dlb.gate().is_some() {
            let (land, bs) = self.dlb.mix_accounting();
            let blocks = Policy::mix_admission_blocks(land, bs, state.block_size, prompt_len);
            state.gate_promised += blocks;
            blocks
        } else {
            0
        };

        self.requests.insert(
            request_id,
            TrackedRequest {
                sender: tx,
                engine_id: engine_id.clone(),
                lora,
                admission_stats_generation,
                observer: None,
                resident_tokens,
                pending_seq,
                gate_blocks,
                gate_out_seen: false,
            },
        );

        Ok((engine_id, rx))
    }

    /// Attach an observer to a request just registered. It sees the request's
    /// outputs and is dropped when the request leaves the registry.
    pub fn observe(&mut self, request_id: &str, observer: Box<dyn RequestObserver>) {
        let tracked = (self.requests.get_mut(request_id)).expect("the request was just registered");
        tracked.observer = Some(observer);
    }

    fn choose_engine_for_request(
        &mut self,
        data_parallel_rank: Option<u32>,
        prompt_len: u64,
        gate_filter: bool,
    ) -> Result<EngineId> {
        if let Some(rank) = data_parallel_rank {
            let engine_id = u16::try_from(rank).ok().map(EngineId::from_engine_index);
            let engine_id = engine_id
                .filter(|engine_id| self.routing_per_engine.contains_key(engine_id))
                .ok_or_else(|| Error::InvalidDataParallelRank {
                    rank,
                    connected_ranks: self
                        .routing_per_engine
                        .keys()
                        .filter_map(EngineId::engine_index)
                        .collect(),
                })?;
            self.log_dlb_decision(None, &engine_id, prompt_len);
            return Ok(engine_id);
        }

        let policy = self.dlb.current();
        // K31 D-GATE: engines with room (in engine order); `None` = no filter
        // (gate off, or a forced admission that no engine has room for).
        let room = gate_filter
            .then(|| self.gate_room_per_engine(prompt_len))
            .filter(|room| room.iter().any(|ok| *ok));
        let has_room = |index: usize| room.as_ref().is_none_or(|room| room[index]);
        let engine_id = match policy {
            Policy::Count => self
                .routing_per_engine
                .iter()
                .enumerate()
                .filter(|(index, _)| has_room(*index))
                .min_by_key(|(_, (_, state))| state.routing_score())
                .map(|(_, (engine_id, _))| engine_id.clone()),
            // Length-blind: resident context = prompt + tokens already streamed.
            // Strict `<` keeps the lowest engine index on ties, like `min_by_key`.
            Policy::Cost { .. } => {
                let mut best: Option<(&EngineId, f64)> = None;
                for (index, (engine_id, state)) in self.routing_per_engine.iter().enumerate() {
                    if !has_room(index) {
                        continue;
                    }
                    let score = policy.score(state.routing_score(), state.ctx_tokens);
                    if best.is_none_or(|(_, best_score)| score < best_score) {
                        best = Some((engine_id, score));
                    }
                }
                best.map(|(engine_id, _)| engine_id.clone())
            }
            // K31 DPLB f1: least committed KV blocks (snapshot used + pending
            // admissions) + `wr` blocks per request; ties uniformly random
            // (reservoir over the tied engines). Length-blind by construction:
            // the inputs are engine snapshots, this client's admission counts
            // and the prompt lengths of earlier admissions.
            // K31 DPLB3: optional size-scaled request weight (`size_ref`) and
            // mean row cap (`cap`); both off = f1 exactly. Inputs: queue
            // state, KV state and this admission's prompt token count.
            Policy::Mix {
                wr,
                land,
                bs,
                size_ref,
                cap,
            } => {
                let max_total = self.kv_max_total;
                let limit = Policy::mix_row_limit(
                    cap,
                    self.routing_per_engine.values().map(EngineRoutingState::routing_score),
                );
                // D-GATE: the row cap applies among the engines with room; if
                // none of those is within the cap, any engine with room.
                let within = |score: usize| limit.is_none_or(|limit| score as u64 <= limit);
                let cap_applies = room.is_none()
                    || self
                        .routing_per_engine
                        .values()
                        .enumerate()
                        .any(|(index, state)| has_room(index) && within(state.routing_score()));
                let mut best: Option<(&EngineId, u64)> = None;
                let mut ties = 0u64;
                for (index, (engine_id, state)) in self.routing_per_engine.iter().enumerate() {
                    if !has_room(index) {
                        continue;
                    }
                    let routing_score = state.routing_score();
                    if cap_applies && !within(routing_score) {
                        continue;
                    }
                    let req_blocks = if size_ref > 0 {
                        Policy::mix_admission_blocks(land, bs, state.block_size, prompt_len)
                    } else {
                        1
                    };
                    let score = Policy::mix_score_sized(
                        wr,
                        size_ref,
                        req_blocks,
                        state.mix_kv(max_total),
                        routing_score,
                    );
                    match best {
                        Some((_, best_score)) if score > best_score => {}
                        Some((_, best_score)) if score == best_score => {
                            ties += 1;
                            if self.dlb.next_rand().is_multiple_of(ties) {
                                best = Some((engine_id, score));
                            }
                        }
                        _ => {
                            best = Some((engine_id, score));
                            ties = 1;
                        }
                    }
                }
                best.map(|(engine_id, _)| engine_id.clone())
            }
        }
        .expect("request registry must contain at least one engine");
        self.log_dlb_decision(Some(policy), &engine_id, prompt_len);
        Ok(engine_id)
    }

    /// K31 D-ROUTE: log the per-engine routing score and resident context seen
    /// by one routing decision (`VLLM_K31_DLB_LOG`).
    fn log_dlb_decision(&mut self, policy: Option<Policy>, pick: &EngineId, prompt_len: u64) {
        if !self.dlb.logging() {
            return;
        }
        let index = |engine_id: &EngineId| engine_id.engine_index().unwrap_or(u32::MAX);
        let per_engine = self.routing_per_engine.iter().map(|(engine_id, state)| {
            (
                index(engine_id),
                state.routing_score(),
                state.ctx_tokens,
                state.kv_used.map_or(-1, |used| used as i64),
                state.pending_blocks,
            )
        });
        let gate = self.gate_decision.map(|(wait, queue)| {
            let promised = self
                .routing_per_engine
                .values()
                .map(|state| state.gate_promised.to_string())
                .collect::<Vec<_>>()
                .join(",");
            (wait, queue, promised)
        });
        self.dlb.log_decision(policy, index(pick), prompt_len, per_engine, gate);
    }

    /// K31 D-GATE: whether the gate is on.
    pub(crate) fn gate_enabled(&self) -> bool {
        self.dlb.gate().is_some()
    }

    /// K31 D-GATE: requests waiting at the gate.
    #[cfg(test)]
    pub(crate) fn gate_waiting(&self) -> usize {
        self.gate_queue.len()
    }

    /// K31 D-GATE: join the FIFO; returns this request's ticket.
    pub(crate) fn gate_enqueue(&mut self) -> u64 {
        let ticket = self.next_gate_ticket;
        self.next_gate_ticket += 1;
        self.gate_queue.push_back(ticket);
        ticket
    }

    /// K31 D-GATE: leave the FIFO (cancelled or failed while waiting).
    pub(crate) fn gate_cancel(&mut self, ticket: u64) {
        if let Some(index) = self.gate_queue.iter().position(|t| *t == ticket) {
            self.gate_queue.remove(index);
        }
    }

    /// K31 D-GATE: per engine (engine order), whether this admission fits
    /// under the reserve. Length-blind: prompt token count and KV state only.
    fn gate_room_per_engine(&self, prompt_len: u64) -> Vec<bool> {
        let reserve = self.dlb.gate().unwrap_or(0);
        let (land, bs) = self.dlb.mix_accounting();
        self.routing_per_engine
            .values()
            .map(|state| {
                let blocks = Policy::mix_admission_blocks(land, bs, state.block_size, prompt_len);
                gate_room(state.kv_total, state.kv_used, state.gate_promised, blocks, reserve)
            })
            .collect()
    }

    /// K31 D-GATE: admit the FIFO head if some engine has room (or it has
    /// waited `gate_max_wait`). `Ok(None)` = not this ticket's turn, or no
    /// room yet: wait for the next snapshot / finish and retry. `waited` is 0
    /// on the first attempt.
    pub(crate) fn try_register_gated(
        &mut self,
        ticket: u64,
        request_id: String,
        lora_name: Option<String>,
        stream_interval: NonZeroU32,
        prompt_len: u64,
        waited: Duration,
    ) -> Result<Option<(EngineId, OutputReceiver)>> {
        self.try_register_gated_at(
            ticket,
            request_id,
            lora_name,
            stream_interval,
            prompt_len,
            waited,
            Instant::now(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_register_gated_at(
        &mut self,
        ticket: u64,
        request_id: String,
        lora_name: Option<String>,
        stream_interval: NonZeroU32,
        prompt_len: u64,
        waited: Duration,
        now: Instant,
    ) -> Result<Option<(EngineId, OutputReceiver)>> {
        if self.gate_queue.front() != Some(&ticket) {
            return Ok(None);
        }
        let force = waited >= self.dlb.gate_max_wait();
        if !force && !self.gate_room_per_engine(prompt_len).iter().any(|ok| *ok) {
            return Ok(None);
        }
        self.gate_queue.pop_front();
        let wait = waited.as_secs_f64();
        let stats = &mut self.gate_stats;
        stats.admitted += 1;
        stats.gated += u64::from(!waited.is_zero());
        stats.waits.push(wait);
        if force {
            stats.forced += 1;
            warn!(request_id, wait_s = wait, prompt_len, "k31 D-GATE: max wait reached; admitted ungated");
        }
        self.gate_decision = Some((wait, self.gate_queue.len()));
        let routed = self.register_routed(
            request_id,
            lora_name,
            None,
            stream_interval,
            prompt_len,
            now,
            true,
        );
        self.gate_decision = None;
        self.gate_maybe_log(now);
        routed.map(Some)
    }

    /// K31 D-GATE: release one request's promise.
    fn release_gate(&mut self, request_id: &str, why: GateRelease) {
        let Some(tracked) = self.requests.get_mut(request_id) else {
            return;
        };
        let blocks = std::mem::take(&mut tracked.gate_blocks);
        if blocks == 0 {
            return;
        }
        if let Some(state) = self.routing_per_engine.get_mut(&tracked.engine_id) {
            state.gate_promised = state.gate_promised.saturating_sub(blocks);
        }
        match why {
            GateRelease::Ack => self.gate_stats.ack += 1,
            GateRelease::Output => self.gate_stats.output += 1,
        }
    }

    /// K31 D-GATE: the summary line, at most once per interval.
    fn gate_maybe_log(&mut self, now: Instant) {
        if self.dlb.gate().is_none()
            || now.saturating_duration_since(self.gate_stats.since) < self.dlb.gate_log_interval()
        {
            return;
        }
        let stats = std::mem::take(&mut self.gate_stats);
        let mut waits = stats.waits;
        waits.sort_by(f64::total_cmp);
        let q = |p: f64| {
            if waits.is_empty() {
                0.0
            } else {
                waits[((waits.len() as f64 * p).ceil() as usize).clamp(1, waits.len()) - 1]
            }
        };
        let mean = waits.iter().sum::<f64>() / waits.len().max(1) as f64;
        let promised: Vec<u64> =
            self.routing_per_engine.values().map(|state| state.gate_promised).collect();
        info!(
            interval_s = now.saturating_duration_since(stats.since).as_secs_f64(),
            admitted = stats.admitted,
            gated = stats.gated,
            forced = stats.forced,
            wait_mean_s = mean,
            wait_p99_s = q(0.99),
            wait_max_s = waits.last().copied().unwrap_or(0.0),
            queue = self.gate_queue.len(),
            promised_sum = promised.iter().sum::<u64>(),
            promised_max = promised.iter().max().copied().unwrap_or(0),
            ack_engines = self.routing_per_engine.values().filter(|state| state.gate_acks).count(),
            rel_ack = stats.ack,
            rel_output = stats.output,
            rel_end = stats.end,
            "k31 D-GATE summary"
        );
    }

    /// Filter the given request IDs to the subset that are still tracked as
    /// active and can be aborted, grouped by engine.
    pub fn abortable_request_ids(&self, request_ids: &[String]) -> BTreeMap<EngineId, Vec<String>> {
        let mut by_engine = BTreeMap::new();
        for request_id in request_ids {
            let Some(tracked) = self.requests.get(request_id.as_str()) else {
                continue;
            };
            by_engine
                .entry(tracked.engine_id.clone())
                .or_insert_with(Vec::new)
                .push(request_id.clone());
        }
        by_engine
    }

    /// Send one output to its request stream. If it indicates the request is
    /// finished, the request will be removed from the registry. Returns the
    /// output back if its request is no longer tracked.
    ///
    /// The send happens under the registry lock: the sender is stateful (see
    /// [`OutputSender::send`]) and owned by the registry entry, and sending on
    /// its unbounded channel never blocks.
    pub fn send_output(
        &mut self,
        output: EngineCoreStreamOutput,
    ) -> Option<EngineCoreStreamOutput> {
        self.apply_lora_events(&output.output);
        if let Some(observer) = (self.requests.get_mut(output.request_id.as_str()))
            .and_then(|tracked| tracked.observer.as_mut())
        {
            observer.observe_output(&output.output);
        }
        if self.dlb.track {
            self.add_streamed_tokens(&output.output);
        }
        if output.finished() {
            match self.remove(output.request_id.as_str()) {
                Some((mut sender, _)) => sender.send(output),
                None => return Some(output),
            }
        } else {
            match self.requests.get_mut(output.request_id.as_str()) {
                Some(tracked) => {
                    // K31 D-GATE fallback: the first output follows the
                    // allocation; release at this engine's next snapshot.
                    if tracked.gate_blocks > 0 && !tracked.gate_out_seen {
                        tracked.gate_out_seen = true;
                        if let Some(state) = self.routing_per_engine.get_mut(&tracked.engine_id) {
                            state.gate_out_release.push(output.request_id.clone());
                        }
                    }
                    tracked.sender.send(output)
                }
                None => return Some(output),
            }
        }
        None
    }

    /// K31 D-ROUTE: count the tokens streamed by one output into its request's
    /// and its engine's resident context.
    fn add_streamed_tokens(&mut self, output: &EngineCoreOutput) {
        let tokens = output.new_token_ids.len() as u64;
        if tokens == 0 {
            return;
        }
        let Some(tracked) = self.requests.get_mut(output.request_id.as_str()) else {
            return;
        };
        tracked.resident_tokens += tokens;
        if let Some(state) = self.routing_per_engine.get_mut(&tracked.engine_id) {
            state.ctx_tokens += tokens;
        }
    }

    /// Advance the request's LoRA scheduling phase from the engine-core events
    /// attached to one output, mirroring the Python frontend's
    /// `LoRARequestStates.update_from_events`.
    fn apply_lora_events(&mut self, output: &EngineCoreOutput) {
        let Some(events) = output.events.as_ref() else {
            return;
        };
        let Some(lora) = self
            .requests
            .get_mut(output.request_id.as_str())
            .and_then(|tracked| tracked.lora.as_mut())
        else {
            return;
        };
        for event in events {
            lora.phase = match event.r#type {
                EngineCoreEventType::Queued | EngineCoreEventType::Preempted => LoraPhase::Waiting,
                EngineCoreEventType::Scheduled => LoraPhase::Running,
            };
        }
    }

    /// Snapshot the adapter names of tracked LoRA requests as
    /// (running, waiting) sets. Feeds the `vllm:lora_requests_info` gauge.
    pub fn lora_adapter_states(&self) -> (BTreeSet<String>, BTreeSet<String>) {
        if self.active_lora_requests == 0 {
            return (BTreeSet::new(), BTreeSet::new());
        }

        let mut running = BTreeSet::new();
        let mut waiting = BTreeSet::new();
        for lora in self.requests.values().filter_map(|tracked| tracked.lora.as_ref()) {
            let set = match lora.phase {
                LoraPhase::Running => &mut running,
                LoraPhase::Waiting => &mut waiting,
            };
            set.insert(lora.adapter_name.clone());
        }
        (running, waiting)
    }

    /// Remove a batch of requests that have finished or aborted, returning
    /// their stream senders after delivering any held-back outputs.
    pub fn finish_many<'a>(
        &mut self,
        request_ids: impl IntoIterator<Item = &'a String>,
    ) -> Vec<OutputSender> {
        request_ids
            .into_iter()
            .filter_map(|request_id| self.remove(request_id.as_str()).map(|tracked| tracked.0))
            .map(|mut sender| {
                sender.flush();
                sender
            })
            .collect()
    }

    /// Apply one scheduler stats update for the given engine to the local
    /// routing state. Returns `false` if the engine is unknown to the
    /// client.
    pub fn apply_scheduler_stats(&mut self, engine_index: u32, stats: &SchedulerStats) -> bool {
        self.apply_scheduler_stats_at(engine_index, stats, Instant::now())
    }

    /// [`Self::apply_scheduler_stats`] for a snapshot received at `now`.
    fn apply_scheduler_stats_at(
        &mut self,
        engine_index: u32,
        stats: &SchedulerStats,
        now: Instant,
    ) -> bool {
        let known = self.apply_scheduler_counts(
            engine_index,
            EngineLoadSnapshot {
                waiting: stats.num_waiting_reqs as usize,
                running: stats.num_running_reqs as usize,
            },
        );
        // K31 DPLB: the snapshot's used KV blocks, and expiry of the pending
        // admissions it reflects. Off (untouched) unless tracking is on.
        if known && self.dlb.track {
            let hold = self.dlb.hold();
            let engine_id = EngineId::from_engine_index(engine_index as u16);
            if let Some(state) = self.routing_per_engine.get_mut(&engine_id) {
                state.apply_kv_usage(stats.kv_cache_usage);
                state.expire_pending(now, hold);
            }
        }
        // K31 D-GATE: this snapshot's usage holds the listed allocations, and
        // every step up to it (so the first outputs seen before it).
        if known && self.dlb.gate().is_some() {
            let engine_id = EngineId::from_engine_index(engine_index as u16);
            let out = match self.routing_per_engine.get_mut(&engine_id) {
                Some(state) => {
                    state.gate_acks |= stats.k31_alloc_ids.is_some();
                    std::mem::take(&mut state.gate_out_release)
                }
                None => Vec::new(),
            };
            for request_id in stats.k31_alloc_ids.iter().flatten() {
                if self.requests.get(request_id).is_some_and(|t| t.engine_id == engine_id) {
                    self.release_gate(request_id, GateRelease::Ack);
                }
            }
            for request_id in &out {
                self.release_gate(request_id, GateRelease::Output);
            }
            self.gate_maybe_log(now);
        }
        known
    }

    /// Mark the registry as closed, detach and return all tracked senders.
    pub fn close(&mut self) -> Vec<OutputSender> {
        if self.closed {
            return Vec::new();
        }

        self.closed = true;
        self.active_lora_requests = 0;
        std::mem::take(&mut self.requests)
            .into_values()
            .map(|tracked| tracked.sender)
            .collect()
    }

    /// Finalize client-initiated aborts: remove each request and push a
    /// terminal output with `finish_reason = Abort` down its stream before the
    /// sender drops. Returns the request ids that were still active.
    pub fn abort_many<'a>(
        &mut self,
        request_ids: impl IntoIterator<Item = &'a String>,
        timestamp: f64,
    ) -> Vec<String> {
        let mut aborted = Vec::new();
        for request_id in request_ids {
            let Some((mut sender, engine_id)) = self.remove(request_id) else {
                continue;
            };
            let output = EngineCoreStreamOutput {
                engine_index: engine_id.engine_index().unwrap_or(0),
                timestamp,
                weight_version: None,
                output: EngineCoreOutput {
                    request_id: request_id.clone(),
                    finish_reason: Some(EngineCoreFinishReason::Abort),
                    ..EngineCoreOutput::default()
                },
            };
            sender.send(output);
            aborted.push(request_id.clone());
        }
        aborted
    }

    /// Remove one request from the local registry. Returns the tracked entry if
    /// it exists.
    #[must_use]
    pub fn remove(&mut self, request_id: &str) -> Option<(OutputSender, EngineId)> {
        let tracked = self.requests.remove(request_id)?;
        if tracked.lora.is_some() {
            self.active_lora_requests -= 1;
        }
        let state = self
            .routing_per_engine
            .get_mut(&tracked.engine_id)
            .expect("request registry must track all known engines");
        state.record_removal(tracked.admission_stats_generation);
        state.ctx_tokens -= tracked.resident_tokens;
        if let Some(seq) = tracked.pending_seq {
            state.remove_pending(seq);
        }
        if tracked.gate_blocks > 0 {
            state.gate_promised = state.gate_promised.saturating_sub(tracked.gate_blocks);
            self.gate_stats.end += 1;
        }
        Some((tracked.sender, tracked.engine_id))
    }

    fn apply_scheduler_counts(&mut self, engine_index: u32, next: EngineLoadSnapshot) -> bool {
        let Ok(engine_index) = u16::try_from(engine_index) else {
            return false;
        };
        let engine_id = EngineId::from_engine_index(engine_index);
        let Some(state) = self.routing_per_engine.get_mut(&engine_id) else {
            return false;
        };

        let previous = state.last_scheduler_stats;
        if previous != Some(next) {
            trace!(
                ?engine_id,
                previous_waiting = previous.map(|stats| stats.waiting),
                previous_running = previous.map(|stats| stats.running),
                waiting = next.waiting,
                running = next.running,
                "updated scheduler routing counts",
            );
        }

        state.apply_scheduler_counts(next);
        true
    }

    #[cfg(test)]
    pub fn contains(&self, request_id: &str) -> bool {
        self.requests.contains_key(request_id)
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    #[cfg(test)]
    fn active_lora_requests(&self) -> usize {
        self.active_lora_requests
    }
}

/// Internal registry for tracking active utility calls and their waiting
/// receivers.
#[derive(Debug)]
pub struct UtilityRegistry {
    closed: bool,
    next_call_id: AtomicU64,
    utility_calls: BTreeMap<u64, UtilitySender>,
}

impl Default for UtilityRegistry {
    fn default() -> Self {
        Self {
            closed: false,
            next_call_id: AtomicU64::new(1),
            utility_calls: BTreeMap::default(),
        }
    }
}

impl UtilityRegistry {
    /// Allocate the next utility `call_id` and register a newly added utility
    /// call.
    pub fn allocate_and_register(&mut self) -> (u64, UtilityReceiver) {
        let call_id = self.next_call_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.utility_calls.insert(call_id, tx);
        (call_id, rx)
    }

    /// Resolve a utility output to its waiting receiver.
    pub fn resolve(&mut self, call_id: &u64) -> Option<UtilitySender> {
        self.utility_calls.remove(call_id)
    }

    /// Drop a batch of registered utility calls without delivering a result.
    /// Used to roll back allocations when the dispatch fan-out fails before
    /// every engine could accept the request.
    pub fn unregister_many(&mut self, call_ids: impl IntoIterator<Item = u64>) {
        for call_id in call_ids {
            self.utility_calls.remove(&call_id);
        }
    }

    /// Mark the registry as closed, detach and return all tracked senders.
    pub fn close(&mut self) -> Vec<UtilitySender> {
        if self.closed {
            return Vec::new();
        }

        self.closed = true;
        std::mem::take(&mut self.utility_calls).into_values().collect()
    }

    #[cfg(test)]
    pub fn contains(&self, call_id: u64) -> bool {
        self.utility_calls.contains_key(&call_id)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.utility_calls.len()
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroU32;

    use crate::EngineId;
    use crate::client::k31_dlb::{Dlb, Policy};
    use crate::client::state::{
        EngineLoadSnapshot, EngineRoutingState, OutputReceiver, RequestObserver, RequestRegistry,
        UtilityRegistry,
    };
    use crate::client::stream::EngineCoreStreamOutput;
    use crate::mock_engine::default_ready_response;
    use crate::protocol::output::{
        EngineCoreEvent, EngineCoreEventType, EngineCoreFinishReason, EngineCoreOutput,
    };
    use crate::transport::ConnectedEngine;

    fn connected_engine(engine_id: EngineId) -> ConnectedEngine {
        ConnectedEngine {
            engine_id,
            ready_response: default_ready_response(),
        }
    }

    fn output_with_events(
        request_id: &str,
        events: &[EngineCoreEventType],
        finish_reason: Option<EngineCoreFinishReason>,
    ) -> EngineCoreOutput {
        EngineCoreOutput {
            request_id: request_id.to_string(),
            events: Some(
                events
                    .iter()
                    .map(|event_type| EngineCoreEvent {
                        r#type: *event_type,
                        timestamp: 0.0,
                    })
                    .collect(),
            ),
            finish_reason,
            ..Default::default()
        }
    }

    fn stream_output(output: EngineCoreOutput) -> EngineCoreStreamOutput {
        EngineCoreStreamOutput {
            engine_index: 0,
            timestamp: 0.0,
            weight_version: None,
            output,
        }
    }

    fn adapter_names(values: &[&str]) -> BTreeSet<String> {
        values.iter().map(|name| (*name).to_string()).collect()
    }

    #[test]
    fn registry_rejects_duplicate_request_ids() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);
        registry.register("req-1".to_string(), None, None, NonZeroU32::MIN).unwrap();
        let error =
            registry.register("req-1".to_string(), None, None, NonZeroU32::MIN).unwrap_err();
        assert!(matches!(
            error,
            crate::error::Error::DuplicateRequestId { request_id } if request_id == "req-1"
        ));
    }

    #[test]
    fn registry_removes_finished_request_on_output() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);
        registry.register("req-1".to_string(), None, None, NonZeroU32::MIN).unwrap();

        let unrouted = registry.send_output(stream_output(EngineCoreOutput {
            request_id: "req-1".to_string(),
            finish_reason: Some(EngineCoreFinishReason::Length),
            ..Default::default()
        }));

        assert!(unrouted.is_none());
        assert!(!registry.contains("req-1"));
    }

    /// Records the outputs it observes and when it is dropped.
    #[derive(Debug)]
    struct RecordingObserver(std::sync::Arc<parking_lot::Mutex<Vec<String>>>);

    impl RequestObserver for RecordingObserver {
        fn observe_output(&mut self, output: &EngineCoreOutput) {
            self.0.lock().push(format!("output {:?}", output.finish_reason));
        }
    }

    impl Drop for RecordingObserver {
        fn drop(&mut self) {
            self.0.lock().push("dropped".to_string());
        }
    }

    /// An observer sees each routed output and is dropped once its request
    /// leaves the registry, whether it finishes, is aborted or the registry
    /// closes.
    #[test]
    fn observer_follows_outputs_until_the_request_leaves() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);
        let events = std::sync::Arc::default();
        for request_id in ["finished", "aborted", "open"] {
            registry.register(request_id.to_string(), None, None, NonZeroU32::MIN).unwrap();
            let observer = RecordingObserver(std::sync::Arc::clone(&events));
            registry.observe(request_id, Box::new(observer));
        }
        let take = || std::mem::take(&mut *events.lock()).join(", ");

        registry.send_output(stream_output(EngineCoreOutput {
            request_id: "finished".to_string(),
            ..Default::default()
        }));
        registry.send_output(stream_output(EngineCoreOutput {
            request_id: "finished".to_string(),
            finish_reason: Some(EngineCoreFinishReason::Length),
            ..Default::default()
        }));
        assert_eq!(take(), "output None, output Some(Length), dropped");

        registry.abort_many([&"aborted".to_string()], 0.0);
        assert_eq!(take(), "dropped");

        drop(registry.close());
        assert_eq!(take(), "dropped");
    }

    /// Drain the outputs that are ready on `receiver` without waiting,
    /// rendering each as its token ids and finish reason.
    fn ready_outputs(
        receiver: &mut OutputReceiver,
    ) -> Vec<(Vec<u32>, Option<EngineCoreFinishReason>)> {
        let mut outputs = Vec::new();
        while let Ok(delivery) = receiver.try_recv() {
            for output in delivery.unwrap() {
                outputs.push((output.output.new_token_ids, output.output.finish_reason));
            }
        }
        outputs
    }

    #[test]
    fn registry_abort_delivers_held_back_outputs_before_terminal_output() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);
        let (_, mut receiver) = registry
            .register("req-1".to_string(), None, None, NonZeroU32::new(4).unwrap())
            .unwrap();

        for token_id in 1..=3 {
            let unrouted = registry.send_output(stream_output(EngineCoreOutput {
                request_id: "req-1".to_string(),
                new_token_ids: vec![token_id],
                ..Default::default()
            }));
            assert!(unrouted.is_none());
        }
        // Only the first output is delivered; the next two are held back
        // below the stream interval.
        expect_test::expect![[r#"
            [
                (
                    [
                        1,
                    ],
                    None,
                ),
            ]
        "#]]
        .assert_debug_eq(&ready_outputs(&mut receiver));

        registry.abort_many(&["req-1".to_string()], 0.0);
        expect_test::expect![[r#"
            [
                (
                    [
                        2,
                    ],
                    None,
                ),
                (
                    [
                        3,
                    ],
                    None,
                ),
                (
                    [],
                    Some(
                        Abort,
                    ),
                ),
            ]
        "#]]
        .assert_debug_eq(&ready_outputs(&mut receiver));
    }

    #[test]
    fn registry_tracks_lora_phases_from_engine_events() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);
        registry
            .register(
                "req-lora".to_string(),
                Some("adapter-a".to_string()),
                None,
                NonZeroU32::MIN,
            )
            .unwrap();
        registry.register("req-plain".to_string(), None, None, NonZeroU32::MIN).unwrap();

        // Registered but not yet scheduled: counted as waiting. The non-LoRA
        // request never shows up.
        assert_eq!(
            registry.lora_adapter_states(),
            (adapter_names(&[]), adapter_names(&["adapter-a"]))
        );

        // Queued then scheduled in one output: running.
        registry.send_output(stream_output(output_with_events(
            "req-lora",
            &[EngineCoreEventType::Queued, EngineCoreEventType::Scheduled],
            None,
        )));
        assert_eq!(
            registry.lora_adapter_states(),
            (adapter_names(&["adapter-a"]), adapter_names(&[]))
        );

        // Preempted: back to waiting.
        registry.send_output(stream_output(output_with_events(
            "req-lora",
            &[EngineCoreEventType::Preempted],
            None,
        )));
        assert_eq!(
            registry.lora_adapter_states(),
            (adapter_names(&[]), adapter_names(&["adapter-a"]))
        );

        // Finished: dropped from tracking entirely.
        registry.send_output(stream_output(output_with_events(
            "req-lora",
            &[EngineCoreEventType::Scheduled],
            Some(EngineCoreFinishReason::Stop),
        )));
        assert_eq!(
            registry.lora_adapter_states(),
            (adapter_names(&[]), adapter_names(&[]))
        );
    }

    #[test]
    fn registry_unions_lora_adapters_across_requests() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);
        registry
            .register(
                "req-a1".to_string(),
                Some("adapter-a".to_string()),
                None,
                NonZeroU32::MIN,
            )
            .unwrap();
        registry
            .register(
                "req-a2".to_string(),
                Some("adapter-a".to_string()),
                None,
                NonZeroU32::MIN,
            )
            .unwrap();
        registry
            .register(
                "req-b".to_string(),
                Some("adapter-b".to_string()),
                None,
                NonZeroU32::MIN,
            )
            .unwrap();

        // One of adapter-a's requests starts running while the other waits:
        // the adapter appears in both sets.
        registry.send_output(stream_output(output_with_events(
            "req-a1",
            &[EngineCoreEventType::Scheduled],
            None,
        )));
        assert_eq!(
            registry.lora_adapter_states(),
            (
                adapter_names(&["adapter-a"]),
                adapter_names(&["adapter-a", "adapter-b"])
            )
        );
    }

    #[test]
    fn registry_counts_only_active_lora_requests() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);

        registry.register("req-plain".to_string(), None, None, NonZeroU32::MIN).unwrap();
        assert_eq!(registry.active_lora_requests(), 0);
        assert_eq!(
            registry.lora_adapter_states(),
            (adapter_names(&[]), adapter_names(&[]))
        );

        registry
            .register(
                "req-lora-a".to_string(),
                Some("adapter-a".to_string()),
                None,
                NonZeroU32::MIN,
            )
            .unwrap();
        registry
            .register(
                "req-lora-b".to_string(),
                Some("adapter-b".to_string()),
                None,
                NonZeroU32::MIN,
            )
            .unwrap();
        assert_eq!(registry.active_lora_requests(), 2);

        drop(registry.remove("req-plain"));
        assert_eq!(registry.active_lora_requests(), 2);

        drop(registry.finish_many(&["req-lora-a".to_string()]));
        assert_eq!(registry.active_lora_requests(), 1);

        drop(registry.abort_many(&["req-lora-b".to_string()], 0.0));
        assert_eq!(registry.active_lora_requests(), 0);
        assert_eq!(
            registry.lora_adapter_states(),
            (adapter_names(&[]), adapter_names(&[]))
        );
    }

    #[test]
    fn registry_clears_lora_count_on_close() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);
        registry
            .register(
                "req-lora".to_string(),
                Some("adapter-a".to_string()),
                None,
                NonZeroU32::MIN,
            )
            .unwrap();

        assert_eq!(registry.active_lora_requests(), 1);
        drop(registry.close());
        assert_eq!(registry.active_lora_requests(), 0);
        assert_eq!(
            registry.lora_adapter_states(),
            (adapter_names(&[]), adapter_names(&[]))
        );
    }

    #[test]
    fn registry_drops_lora_tracking_on_abort() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);
        registry
            .register(
                "req-lora".to_string(),
                Some("adapter-a".to_string()),
                None,
                NonZeroU32::MIN,
            )
            .unwrap();

        drop(registry.finish_many(&["req-lora".to_string()]));

        assert_eq!(
            registry.lora_adapter_states(),
            (adapter_names(&[]), adapter_names(&[]))
        );
    }

    #[test]
    fn registry_closes_all_requests_on_failure() {
        let mut registry = RequestRegistry::new(&[connected_engine(EngineId::from(b"engine-0"))]);
        registry.register("req-1".to_string(), None, None, NonZeroU32::MIN).unwrap();
        registry.register("req-2".to_string(), None, None, NonZeroU32::MIN).unwrap();

        let senders = registry.close();

        assert_eq!(senders.len(), 2);
        assert!(registry.is_closed());
    }

    #[test]
    fn registry_tracks_engine_id_per_request() {
        let engine_0 = EngineId::from_engine_index(0);
        let engine_1 = EngineId::from_engine_index(1);
        let mut registry = RequestRegistry::new(&[
            connected_engine(engine_0.clone()),
            connected_engine(engine_1.clone()),
        ]);
        let (chosen_0, _) =
            registry.register("req-1".to_string(), None, None, NonZeroU32::MIN).unwrap();
        let (chosen_1, _) =
            registry.register("req-2".to_string(), None, None, NonZeroU32::MIN).unwrap();
        let (chosen_0_again, _) =
            registry.register("req-3".to_string(), None, None, NonZeroU32::MIN).unwrap();

        assert_eq!(chosen_0, engine_0);
        assert_eq!(chosen_1, engine_1);
        assert_eq!(chosen_0_again, engine_0);

        let grouped = registry.abortable_request_ids(&[
            "req-1".to_string(),
            "req-2".to_string(),
            "req-3".to_string(),
        ]);
        assert_eq!(
            grouped.get(&engine_0).unwrap(),
            &vec!["req-1".to_string(), "req-3".to_string()]
        );
        assert_eq!(grouped.get(&engine_1).unwrap(), &vec!["req-2".to_string()]);
    }

    #[test]
    fn registry_uses_inflight_as_waiting_fallback_before_stats_arrive() {
        let engine_0 = EngineId::from_engine_index(0);
        let engine_1 = EngineId::from_engine_index(1);
        let mut registry = RequestRegistry::new(&[
            connected_engine(engine_0.clone()),
            connected_engine(engine_1.clone()),
        ]);

        let (chosen_0, _) =
            registry.register("req-1".to_string(), None, None, NonZeroU32::MIN).unwrap();
        let (chosen_1, _) =
            registry.register("req-2".to_string(), None, None, NonZeroU32::MIN).unwrap();
        let (chosen_0_again, _) =
            registry.register("req-3".to_string(), None, None, NonZeroU32::MIN).unwrap();

        assert_eq!(chosen_0, engine_0);
        assert_eq!(chosen_1, engine_1);
        assert_eq!(chosen_0_again, engine_0);
    }

    #[test]
    fn routing_score_uses_inflight_before_stats_arrive() {
        let state = EngineRoutingState {
            inflight: 3,
            last_scheduler_stats: None,
            ..Default::default()
        };

        assert_eq!(state.routing_score(), 3);
    }

    #[test]
    fn routing_score_uses_inflight_as_scheduler_stats_lower_bound() {
        let state = EngineRoutingState {
            inflight: 7,
            last_scheduler_stats: Some(EngineLoadSnapshot {
                waiting: 0,
                running: 2,
            }),
            ..Default::default()
        };

        assert_eq!(state.routing_score(), 7);
    }

    #[test]
    fn routing_score_counts_waiting_without_extra_penalty() {
        let state = EngineRoutingState {
            inflight: 1,
            last_scheduler_stats: Some(EngineLoadSnapshot {
                waiting: 3,
                running: 2,
            }),
            ..Default::default()
        };

        assert_eq!(state.routing_score(), 5);
    }

    #[test]
    fn registry_prefers_real_scheduler_stats_over_inflight() {
        let engine_0 = EngineId::from_engine_index(0);
        let engine_1 = EngineId::from_engine_index(1);
        let mut registry = RequestRegistry::new(&[
            connected_engine(engine_0.clone()),
            connected_engine(engine_1.clone()),
        ]);

        assert!(registry.apply_scheduler_counts(
            0,
            EngineLoadSnapshot {
                waiting: 3,
                running: 2
            }
        ));
        assert!(registry.apply_scheduler_counts(
            1,
            EngineLoadSnapshot {
                waiting: 0,
                running: 1
            }
        ));

        let (chosen, _) =
            registry.register("req-stats".to_string(), None, None, NonZeroU32::MIN).unwrap();
        assert_eq!(chosen, engine_1);
    }

    #[test]
    fn registry_spreads_bursts_after_cancellation_before_stats_refresh() {
        let mut distributions = Vec::new();
        for counts in [[10, 12], [12, 12]] {
            let mut registry = RequestRegistry::new(
                &[0, 1].map(|rank| connected_engine(EngineId::from_engine_index(rank))),
            );
            let mut old_requests = Vec::new();
            for (rank, running) in counts.into_iter().enumerate() {
                for index in 0..running {
                    let request_id = format!("old-{rank}-{index}");
                    registry
                        .register(request_id.clone(), None, Some(rank as u32), NonZeroU32::MIN)
                        .unwrap();
                    old_requests.push(request_id);
                }
                registry.apply_scheduler_counts(
                    rank as u32,
                    EngineLoadSnapshot {
                        waiting: 0,
                        running,
                    },
                );
            }
            drop(registry.abort_many(&old_requests, 0.0));

            let mut distribution = [0; 2];
            for index in 0..14 {
                let (engine, _) =
                    registry.register(format!("new-{index}"), None, None, NonZeroU32::MIN).unwrap();
                distribution[engine.engine_index().unwrap() as usize] += 1;
            }
            distributions.push(distribution);
        }
        expect_test::expect!["[[8, 6], [7, 7]]"].assert_eq(&format!("{distributions:?}"));
    }

    #[test]
    fn registry_preserves_tie_order_across_finished_requests_and_stats_refreshes() {
        let ranks = [2, 5, 9];
        let mut registry = RequestRegistry::new(
            &ranks.map(|rank| connected_engine(EngineId::from_engine_index(rank))),
        );
        let mut chosen = Vec::new();
        for index in 0..6 {
            for rank in ranks {
                registry.apply_scheduler_counts(
                    u32::from(rank),
                    EngineLoadSnapshot {
                        waiting: 0,
                        running: 0,
                    },
                );
            }
            let request_id = format!("req-{index}");
            let (engine, _) =
                registry.register(request_id.clone(), None, None, NonZeroU32::MIN).unwrap();
            chosen.push(engine.engine_index().unwrap());
            drop(registry.finish_many(&[request_id]));
        }
        expect_test::expect!["[2, 2, 2, 2, 2, 2]"].assert_eq(&format!("{chosen:?}"));
    }

    #[test]
    fn registry_refreshes_estimates_without_erasing_inflight() {
        let mut registry = RequestRegistry::new(
            &[0, 1].map(|rank| connected_engine(EngineId::from_engine_index(rank))),
        );
        let snapshot = EngineLoadSnapshot {
            waiting: 0,
            running: 10,
        };
        registry.apply_scheduler_counts(0, snapshot);
        registry.apply_scheduler_counts(
            1,
            EngineLoadSnapshot {
                waiting: 0,
                running: 12,
            },
        );
        for index in 0..4 {
            registry
                .register(format!("pinned-{index}"), None, Some(0), NonZeroU32::MIN)
                .unwrap();
        }

        // Even unchanged counts replace the optimistic estimate for that engine.
        registry.apply_scheduler_counts(0, snapshot);
        let (after_refresh, _) =
            registry.register("after-refresh".into(), None, None, NonZeroU32::MIN).unwrap();
        // An older, empty snapshot must not erase the five admitted requests.
        for rank in [0, 1] {
            registry.apply_scheduler_counts(
                rank,
                EngineLoadSnapshot {
                    waiting: 0,
                    running: 0,
                },
            );
        }
        let (after_empty, _) =
            registry.register("after-empty".into(), None, None, NonZeroU32::MIN).unwrap();
        expect_test::expect!["(Some(0), Some(1))"].assert_eq(&format!(
            "{:?}",
            (after_refresh.engine_index(), after_empty.engine_index())
        ));
    }

    #[test]
    fn registry_explicit_admissions_raise_routing_score() {
        let mut registry = RequestRegistry::new(
            &[2, 5, 9].map(|rank| connected_engine(EngineId::from_engine_index(rank))),
        );
        for rank in [2, 5, 9] {
            registry.apply_scheduler_counts(
                rank,
                EngineLoadSnapshot {
                    waiting: 0,
                    running: 10,
                },
            );
        }
        registry.register("pinned".into(), None, Some(9), NonZeroU32::MIN).unwrap();
        let mut chosen = Vec::new();
        for index in 0..3 {
            let (engine, _) =
                registry.register(format!("auto-{index}"), None, None, NonZeroU32::MIN).unwrap();
            chosen.push(engine.engine_index().unwrap());
        }
        expect_test::expect!["[2, 5, 2]"].assert_eq(&format!("{chosen:?}"));
    }

    #[test]
    fn registry_finished_requests_do_not_route_live_work_to_a_busier_engine() {
        let mut registry = RequestRegistry::new(
            &[0, 1].map(|rank| connected_engine(EngineId::from_engine_index(rank))),
        );
        registry.apply_scheduler_counts(
            0,
            EngineLoadSnapshot {
                waiting: 0,
                running: 0,
            },
        );
        registry.apply_scheduler_counts(
            1,
            EngineLoadSnapshot {
                waiting: 0,
                running: 1,
            },
        );

        let mut finished_routes = Vec::new();
        for request_id in ["finished-1", "finished-2"].map(String::from) {
            let (engine_id, _) =
                registry.register(request_id.clone(), None, None, NonZeroU32::MIN).unwrap();

            finished_routes.push(engine_id.engine_index());
            drop(registry.finish_many([&request_id]));
        }

        let (live_engine, _) =
            registry.register("live-request".into(), None, None, NonZeroU32::MIN).unwrap();
        expect_test::expect!["([Some(0), Some(0)], Some(0))"].assert_eq(&format!(
            "{:?}",
            (finished_routes, live_engine.engine_index())
        ));
    }

    #[test]
    fn registry_removal_keeps_admissions_counted_after_a_newer_snapshot() {
        let engine = EngineId::from_engine_index(0);
        let mut registry = RequestRegistry::new(&[connected_engine(engine.clone())]);
        registry.apply_scheduler_counts(
            0,
            EngineLoadSnapshot {
                waiting: 0,
                running: 0,
            },
        );

        // `old` is admitted before the next snapshot, which already counts it.
        registry.register("old".into(), None, None, NonZeroU32::MIN).unwrap();
        registry.apply_scheduler_counts(
            0,
            EngineLoadSnapshot {
                waiting: 0,
                running: 1,
            },
        );
        // `new` is admitted after that snapshot, so only it is counted on top.
        registry.register("new".into(), None, None, NonZeroU32::MIN).unwrap();

        // Removing `old` must not take back the admission counted for `new`.
        drop(registry.remove("old"));
        let state = &registry.routing_per_engine[&engine];
        expect_test::expect!["(1, 1, 2)"].assert_eq(&format!(
            "{:?}",
            (
                state.inflight,
                state.admitted_since_stats,
                state.routing_score()
            )
        ));
    }

    #[test]
    fn register_with_data_parallel_rank_routes_to_specified_engine() {
        let engine_0 = EngineId::from_engine_index(0);
        let engine_1 = EngineId::from_engine_index(1);
        let engine_2 = EngineId::from_engine_index(2);
        let mut registry = RequestRegistry::new(&[
            connected_engine(engine_0.clone()),
            connected_engine(engine_1.clone()),
            connected_engine(engine_2.clone()),
        ]);

        // Explicitly target rank 2 (third engine).
        let (chosen, _) =
            registry.register("req-1".to_string(), None, Some(2), NonZeroU32::MIN).unwrap();
        assert_eq!(chosen, engine_2);

        // Explicitly target rank 0 (first engine).
        let (chosen, _) =
            registry.register("req-2".to_string(), None, Some(0), NonZeroU32::MIN).unwrap();
        assert_eq!(chosen, engine_0);

        // Explicitly target rank 1.
        let (chosen, _) =
            registry.register("req-3".to_string(), None, Some(1), NonZeroU32::MIN).unwrap();
        assert_eq!(chosen, engine_1);
    }

    #[test]
    fn register_with_data_parallel_rank_bypasses_load_balancing() {
        let engine_0 = EngineId::from_engine_index(0);
        let engine_1 = EngineId::from_engine_index(1);
        let mut registry = RequestRegistry::new(&[
            connected_engine(engine_0.clone()),
            connected_engine(engine_1.clone()),
        ]);

        // Load-balance: first two go to engine_0 and engine_1.
        registry.register("req-lb-0".to_string(), None, None, NonZeroU32::MIN).unwrap();

        // Now engine_0 has 1 in-flight. Without dp_rank, next would go to engine_1.
        // But with dp_rank=0, it should still go to engine_0.
        let (chosen, _) =
            registry.register("req-dp".to_string(), None, Some(0), NonZeroU32::MIN).unwrap();
        assert_eq!(chosen, engine_0);
    }

    #[test]
    fn register_with_out_of_range_rank_returns_error() {
        let mut registry = RequestRegistry::new(&[
            connected_engine(EngineId::from_engine_index(0)),
            connected_engine(EngineId::from_engine_index(1)),
        ]);

        let error = registry
            .register("req-1".to_string(), None, Some(2), NonZeroU32::MIN)
            .unwrap_err();
        assert!(matches!(
            error,
            crate::error::Error::InvalidDataParallelRank {
                rank: 2,
                connected_ranks,
            } if connected_ranks == vec![0, 1]
        ));
    }

    #[test]
    fn register_with_rank_uses_global_engine_identity() {
        let engine_3 = EngineId::from_engine_index(3);
        let mut registry = RequestRegistry::new(&[connected_engine(engine_3.clone())]);

        let (chosen, _) =
            registry.register("req-ok".to_string(), None, Some(3), NonZeroU32::MIN).unwrap();
        assert_eq!(chosen, engine_3);

        let error = registry
            .register("req-bad".to_string(), None, Some(0), NonZeroU32::MIN)
            .unwrap_err();
        assert!(matches!(
            error,
            crate::error::Error::InvalidDataParallelRank {
                rank: 0,
                connected_ranks,
            } if connected_ranks == vec![3]
        ));
    }

    fn dlb_registry(ranks: u16, policy: Policy) -> RequestRegistry {
        let engines: Vec<_> = (0..ranks)
            .map(|rank| connected_engine(EngineId::from_engine_index(rank)))
            .collect();
        RequestRegistry::with_dlb(&engines, Dlb::new(policy, true, None, None))
    }

    fn tokens(request_id: &str, n: usize, finished: bool) -> EngineCoreStreamOutput {
        stream_output(EngineCoreOutput {
            request_id: request_id.to_string(),
            new_token_ids: vec![0; n],
            finish_reason: finished.then_some(EngineCoreFinishReason::Length),
            ..Default::default()
        })
    }

    fn dlb_ctx(registry: &RequestRegistry) -> Vec<u64> {
        registry.routing_per_engine.values().map(|state| state.ctx_tokens).collect()
    }

    fn pick(registry: &mut RequestRegistry, request_id: &str, prompt_len: u64) -> u32 {
        let (engine, _) = registry
            .register_with_prompt_len(request_id.into(), None, None, NonZeroU32::MIN, prompt_len)
            .unwrap();
        engine.engine_index().unwrap()
    }

    #[test]
    fn k31_dlb_tracks_resident_context_through_stream_finish_abort_and_rollback() {
        let mut registry = dlb_registry(2, Policy::Count);
        assert_eq!(pick(&mut registry, "a", 1000), 0);
        assert_eq!(pick(&mut registry, "b", 500), 1);
        assert_eq!(pick(&mut registry, "c", 70), 0);
        registry.send_output(tokens("a", 6, false));
        registry.send_output(tokens("b", 3, false));
        assert_eq!(dlb_ctx(&registry), vec![1076, 503]);
        // Finishing returns the prompt and every streamed token, incl. the last output's.
        registry.send_output(tokens("a", 2, true));
        assert_eq!(dlb_ctx(&registry), vec![70, 503]);
        drop(registry.abort_many(&["b".to_string()], 0.0));
        drop(registry.remove("c"));
        assert_eq!(dlb_ctx(&registry), vec![0, 0]);
        // Explicitly routed requests are tracked too.
        let (engine, _) = registry
            .register_with_prompt_len("d".into(), None, Some(1), NonZeroU32::MIN, 9)
            .unwrap();
        assert_eq!(engine.engine_index(), Some(1));
        assert_eq!(dlb_ctx(&registry), vec![0, 9]);
    }

    #[test]
    fn k31_dlb_untracked_by_default() {
        let mut registry = RequestRegistry::with_dlb(
            &[0, 1].map(|rank| connected_engine(EngineId::from_engine_index(rank))),
            Dlb::default(),
        );
        assert_eq!(pick(&mut registry, "a", 1000), 0);
        registry.send_output(tokens("a", 6, false));
        assert_eq!(dlb_ctx(&registry), vec![0, 0]);
        assert_eq!(pick(&mut registry, "b", 1000), 1);
    }

    #[test]
    fn k31_dlb_cost_prefers_light_context_at_equal_count_and_count_ignores_it() {
        let policy = Policy::Cost {
            wb: 0.255,
            wc: 0.51,
        };
        let mut chosen = Vec::new();
        for policy in [policy, Policy::Count] {
            let mut registry = dlb_registry(3, policy);
            for (index, prompt_len) in [400_000, 100_000, 250_000].into_iter().enumerate() {
                registry
                    .register_with_prompt_len(
                        format!("old-{index}"),
                        None,
                        Some(index as u32),
                        NonZeroU32::MIN,
                        prompt_len,
                    )
                    .unwrap();
            }
            chosen.push(pick(&mut registry, "new", 50_000));
        }
        // Context can outweigh count: 2 rows / 0.2M (0.612) beat 1 row / 0.9M (0.714), but
        // 3 rows / 0.2M (0.867) lose to 1 row / 0.6M (0.561).
        let mut registry = dlb_registry(2, policy);
        registry
            .register_with_prompt_len("x".into(), None, Some(0), NonZeroU32::MIN, 900_000)
            .unwrap();
        registry
            .register_with_prompt_len("y".into(), None, Some(1), NonZeroU32::MIN, 100_000)
            .unwrap();
        registry
            .register_with_prompt_len("z".into(), None, Some(1), NonZeroU32::MIN, 100_000)
            .unwrap();
        chosen.push(pick(&mut registry, "w", 1));
        registry.send_output(tokens("x", 0, true));
        registry
            .register_with_prompt_len("v".into(), None, Some(0), NonZeroU32::MIN, 600_000)
            .unwrap();
        chosen.push(pick(&mut registry, "u", 1));
        expect_test::expect!["[1, 0, 1, 0]"].assert_eq(&format!("{chosen:?}"));
    }

    #[test]
    fn k31_dlb_cost_ties_keep_lowest_index() {
        let mut registry = dlb_registry(
            4,
            Policy::Cost {
                wb: 0.255,
                wc: 0.51,
            },
        );
        let chosen: Vec<_> = (0..6).map(|i| pick(&mut registry, &format!("r{i}"), 0)).collect();
        expect_test::expect!["[0, 1, 2, 3, 0, 1]"].assert_eq(&format!("{chosen:?}"));
    }

    #[test]
    fn k31_dlb_toggle_file_sets_policy_and_decisions_are_logged() {
        let dir = tempfile::tempdir().unwrap();
        let toggle = dir.path().join("toggle");
        let log = dir.path().join("dlb.jsonl");
        std::fs::write(&toggle, "0.255:0.51\n").unwrap();
        let engines = [0, 1].map(|rank| connected_engine(EngineId::from_engine_index(rank)));
        let dlb = Dlb::new(
            Policy::Count,
            false,
            Some(toggle),
            Some((std::fs::File::create(&log).unwrap(), 1)),
        );
        let mut registry = RequestRegistry::with_dlb(&engines, dlb);
        registry
            .register_with_prompt_len("big".into(), None, Some(0), NonZeroU32::MIN, 3_000_000)
            .unwrap();
        // Count LB would take engine 1 anyway; make it busier by one row with little context.
        registry
            .register_with_prompt_len("s".into(), None, Some(1), NonZeroU32::MIN, 10)
            .unwrap();
        registry
            .register_with_prompt_len("t".into(), None, Some(1), NonZeroU32::MIN, 10)
            .unwrap();
        // Cost (from the toggle file): engine 0 = 0.255 + 1.53, engine 1 = 0.51 + ~0.
        assert_eq!(pick(&mut registry, "new", 5), 1);
        drop(registry);
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&log)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        expect_test::expect![[r#"
            [
                "rank 0 [0,0] [0,0]",
                "rank 1 [1,0] [3000000,0]",
                "rank 1 [1,1] [3000000,10]",
                "toggle cost",
                "cost 1 [1,2] [3000000,20]",
            ]
        "#]]
        .assert_debug_eq(
            &lines
                .iter()
                .map(|v| match v.get("toggle") {
                    Some(t) => format!("toggle {}", t["pol"].as_str().unwrap()),
                    None => format!(
                        "{} {} {} {}",
                        v["pol"].as_str().unwrap(),
                        v["pick"],
                        v["n"],
                        v["ctx"]
                    ),
                })
                .collect::<Vec<_>>(),
        );
    }

    /// Drive the registry with a D-BAL replay fixture (`sim/droute/export_fixture.py`) and count the
    /// decisions that differ from the replay's cost and count picks. Returns (rows, cost misses, count misses).
    fn k31_dlb_replay(fixture: &str) -> (usize, usize, usize) {
        let mut lines = fixture.lines();
        let header = lines.next().unwrap();
        assert!(header.starts_with("# k31-dlb-fixture v1"), "{header}");
        let field = |key: &str| {
            header
                .split_whitespace()
                .find_map(|kv| kv.strip_prefix(key))
                .unwrap_or_else(|| panic!("{key} missing from {header}"))
                .to_string()
        };
        let ranks: u16 = field("R=").parse().unwrap();
        let wb: f64 = field("wb=").parse().unwrap();
        let wc: f64 = field("wc=").parse().unwrap();
        // (a, o, f, p, q, pick_cost, pick_count)
        let rows: Vec<(f64, f64, f64, u64, f64, u32, u32)> = lines
            .map(|line| {
                let v: Vec<&str> = line.split_whitespace().collect();
                (
                    v[0].parse().unwrap(),
                    v[1].parse().unwrap(),
                    v[2].parse().unwrap(),
                    v[3].parse().unwrap(),
                    v[4].parse().unwrap(),
                    v[5].parse().unwrap(),
                    v[6].parse().unwrap(),
                )
            })
            .collect();
        let mut misses = [0usize; 2];
        for (arm, policy) in [Policy::Cost { wb, wc }, Policy::Count].into_iter().enumerate() {
            let mut registry = dlb_registry(ranks, policy);
            let mut live: Vec<usize> = Vec::new();
            let mut streamed = vec![0u64; rows.len()];
            for (i, &(t, ..)) in rows.iter().enumerate() {
                live.retain(|&j| {
                    let keep = rows[j].2 > t;
                    if !keep {
                        registry.send_output(tokens(&format!("r{j}"), 0, true));
                    }
                    keep
                });
                for &j in &live {
                    let (_, o, f, _, q, ..) = rows[j];
                    // The replay's discrete progress: floor(q * clip((t - o) / max(f - o, 1e-3), 0, 1)).
                    let target = (q * ((t - o) / (f - o).max(1e-3)).clamp(0.0, 1.0)).floor() as u64;
                    if target > streamed[j] {
                        registry.send_output(tokens(
                            &format!("r{j}"),
                            (target - streamed[j]) as usize,
                            false,
                        ));
                        streamed[j] = target;
                    }
                }
                let got = pick(&mut registry, &format!("r{i}"), rows[i].3);
                let want = if arm == 0 { rows[i].5 } else { rows[i].6 };
                if got != want {
                    if misses[arm] < 5 {
                        eprintln!(
                            "k31_dlb replay {policy:?} row {i} t={t}: FE picked {got}, replay {want}"
                        );
                    }
                    misses[arm] += 1;
                }
                live.push(i);
            }
        }
        (rows.len(), misses[0], misses[1])
    }

    #[test]
    fn k31_dlb_replay_matches_dbal_run3_window() {
        let (rows, cost_misses, count_misses) =
            k31_dlb_replay(include_str!("../../tests/data/k31_dlb_r3_small.txt"));
        assert!(rows > 500, "{rows}");
        assert_eq!((cost_misses, count_misses), (0, 0));
    }

    /// The full run-3 trace (~10^5 admissions): `K31_DLB_REPLAY_FIXTURE=<fixture> cargo test ... -- --ignored`.
    #[test]
    #[ignore]
    fn k31_dlb_replay_matches_dbal_full_fixture() {
        let path = std::env::var("K31_DLB_REPLAY_FIXTURE").expect("K31_DLB_REPLAY_FIXTURE");
        let (rows, cost_misses, count_misses) =
            k31_dlb_replay(&std::fs::read_to_string(path).unwrap());
        eprintln!(
            "k31_dlb full replay: {rows} rows, cost misses {cost_misses}, count misses {count_misses}"
        );
        assert_eq!((cost_misses, count_misses), (0, 0));
    }

    #[test]
    fn utility_registry_tracks_and_removes_call_ids() {
        let mut registry = UtilityRegistry::default();
        let (call_id_1, _) = registry.allocate_and_register();
        let (call_id_2, _) = registry.allocate_and_register();

        assert_eq!(call_id_1, 1);
        assert_eq!(call_id_2, 2);
        assert!(registry.contains(1));
        assert!(registry.contains(2));
        assert!(registry.resolve(&1).is_some());
        assert!(!registry.contains(1));
        assert!(registry.contains(2));
    }

    #[test]
    fn utility_registry_closes_all_waiters_on_failure() {
        let mut registry = UtilityRegistry::default();
        registry.allocate_and_register();
        registry.allocate_and_register();

        let senders = registry.close();

        assert_eq!(senders.len(), 2);
        assert!(!registry.contains(1));
        assert!(!registry.contains(2));
        assert!(registry.is_closed());
    }

    #[test]
    fn utility_registry_unregister_many_drops_pending_calls() {
        use tokio::sync::oneshot::error::TryRecvError;

        let mut registry = UtilityRegistry::default();
        let (call_id_1, mut rx_1) = registry.allocate_and_register();
        let (call_id_2, mut rx_2) = registry.allocate_and_register();
        let (call_id_3, _rx_3) = registry.allocate_and_register();

        // Drop two of the three allocated calls; the third stays pending.
        registry.unregister_many([call_id_1, call_id_2]);

        assert!(!registry.contains(call_id_1));
        assert!(!registry.contains(call_id_2));
        assert!(registry.contains(call_id_3));
        // The receivers must observe the sender being dropped (channel closed).
        assert!(matches!(rx_1.try_recv(), Err(TryRecvError::Closed)));
        assert!(matches!(rx_2.try_recv(), Err(TryRecvError::Closed)));
    }

    // ---- K31 DPLB (f1): KV-aware, length-blind D DP-rank routing ----

    use std::time::{Duration, Instant};

    use crate::protocol::stats::SchedulerStats;

    const DPLB_BS: u64 = 11264;

    fn dplb_engine(rank: u16, num_gpu_blocks: u64) -> ConnectedEngine {
        let mut ready_response = default_ready_response();
        ready_response.num_gpu_blocks = num_gpu_blocks;
        ready_response.block_size = DPLB_BS;
        ConnectedEngine {
            engine_id: EngineId::from_engine_index(rank),
            ready_response,
        }
    }

    fn dplb_registry(pools: &[u64], dlb: Dlb) -> RequestRegistry {
        let engines: Vec<_> = pools
            .iter()
            .enumerate()
            .map(|(rank, &blocks)| dplb_engine(rank as u16, blocks))
            .collect();
        RequestRegistry::with_dlb(&engines, dlb)
    }

    fn mix_dlb() -> Dlb {
        Dlb::new(crate::client::k31_dlb::MIX_DEFAULT, false, None, None)
    }

    /// The engine's own formula (`BlockPool.get_usage`): 1 - free / (num_gpu_blocks - 1).
    fn engine_usage(used: u64, kv_total: u64) -> f64 {
        1.0 - ((kv_total - used) as f64 / kv_total as f64)
    }

    fn kv_stats(running: u64, waiting: u64, used: u64, kv_total: u64) -> SchedulerStats {
        SchedulerStats {
            num_running_reqs: running,
            num_waiting_reqs: waiting,
            kv_cache_usage: engine_usage(used, kv_total),
            ..Default::default()
        }
    }

    fn admit_at(
        registry: &mut RequestRegistry,
        request_id: &str,
        prompt_len: u64,
        now: Instant,
    ) -> u32 {
        let (engine, _) = registry
            .register_with_prompt_len_at(
                request_id.into(),
                None,
                None,
                NonZeroU32::MIN,
                prompt_len,
                now,
            )
            .unwrap();
        engine.engine_index().unwrap()
    }

    fn dplb_state(registry: &RequestRegistry, rank: u16) -> &EngineRoutingState {
        &registry.routing_per_engine[&EngineId::from_engine_index(rank)]
    }

    #[test]
    fn k31_dplb_kv_usage_round_trips_to_exact_used_blocks() {
        for kv_total in [1u64, 491, 576, 682, 684, 4096] {
            let mut state = EngineRoutingState {
                kv_total,
                ..Default::default()
            };
            for used in 0..=kv_total {
                state.apply_kv_usage(engine_usage(used, kv_total));
                assert_eq!(state.kv_used, Some(used), "kv_total {kv_total} used {used}");
            }
        }
        // Unknown pool size (e.g. the mock engine reports 0 blocks): no KV term.
        let mut state = EngineRoutingState::default();
        state.apply_kv_usage(0.5);
        assert_eq!(state.kv_used, None);
    }

    #[test]
    fn k31_dplb_mix_prefers_least_committed_kv_plus_requests() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[683, 683, 683], mix_dlb());
        for (rank, used) in [(0, 400), (1, 300), (2, 350)] {
            assert!(registry.apply_scheduler_stats_at(rank, &kv_stats(10, 0, used, 682), t0));
        }
        // 400+80 / 300+80 / 350+80.
        assert_eq!(admit_at(&mut registry, "a", 136_000, t0), 1);
        assert_eq!(dplb_state(&registry, 1).pending_blocks, 21);
        // Engine 1 now reports 20 running (its 21 pending blocks are still unreflected):
        // 400+80 / 300+21+160 / 350+80.
        assert!(registry.apply_scheduler_stats_at(
            1,
            &kv_stats(20, 0, 300, 682),
            t0 + Duration::from_millis(10)
        ));
        assert_eq!(
            admit_at(&mut registry, "b", 0, t0 + Duration::from_millis(11)),
            2
        );
        // Count LB on the same state picks by requests only (engine 0: 10 + 0 admitted).
        let mut count = dplb_registry(&[683, 683, 683], Dlb::new(Policy::Count, true, None, None));
        for (rank, used, running) in [(0, 600, 9), (1, 100, 10), (2, 100, 10)] {
            assert!(count.apply_scheduler_stats_at(rank, &kv_stats(running, 0, used, 682), t0));
        }
        assert_eq!(admit_at(&mut count, "c", 0, t0), 0);
    }

    /// DPLB3 (`mix:96:8:0:17:0`): large prompts follow KV headroom, small
    /// prompts follow the request count, and no engine above ceil(mean) + cap
    /// requests is picked.
    #[test]
    fn k31_dplb3_size_scaled_mix_with_mean_row_cap() {
        let t0 = Instant::now();
        let ms = |n| t0 + Duration::from_millis(n);
        let sized = Policy::parse("mix:96:8:0:17:0").unwrap();
        let mut registry = dplb_registry(&[683, 683, 683], Dlb::new(sized, false, None, None));
        for (rank, running, used) in [(0, 10, 300), (1, 12, 200), (2, 14, 100)] {
            assert!(registry.apply_scheduler_stats_at(rank, &kv_stats(running, 0, used, 682), t0));
        }
        // ceil(36 / 3) = 12: engine 2 (14 requests) is not eligible despite the least KV.
        // 1M tokens = 89 + 8 = 97 blocks: 97*300 + 1632*10 = 45420 vs 97*200 + 1632*12 = 38984.
        assert_eq!(admit_at(&mut registry, "big", 1_000_000, t0), 1);
        assert_eq!(dplb_state(&registry, 1).pending_blocks, 97);
        // An 8-block prompt: limit ceil(37 / 3) = 13;
        // 8*300 + 1632*10 = 18720 vs 8*297 + 1632*13 = 23592.
        assert_eq!(admit_at(&mut registry, "small", 0, ms(1)), 0);
        // Without the cap the big prompt goes to engine 2: 97*100 + 1632*14 = 32548.
        let uncapped = Policy::parse("mix:96:8:0:17").unwrap();
        let mut registry = dplb_registry(&[683, 683, 683], Dlb::new(uncapped, false, None, None));
        for (rank, running, used) in [(0, 10, 300), (1, 12, 200), (2, 14, 100)] {
            assert!(registry.apply_scheduler_stats_at(rank, &kv_stats(running, 0, used, 682), t0));
        }
        assert_eq!(admit_at(&mut registry, "big", 1_000_000, t0), 2);
        // f1 (mix:8) on the same state: 300+80 / 200+96 / 100+112 -> engine 2 for any prompt.
        let mut f1 = dplb_registry(&[683, 683, 683], mix_dlb());
        for (rank, running, used) in [(0, 10, 300), (1, 12, 200), (2, 14, 100)] {
            assert!(f1.apply_scheduler_stats_at(rank, &kv_stats(running, 0, used, 682), t0));
        }
        assert_eq!(admit_at(&mut f1, "small", 0, t0), 2);
        // The cap alone (size_ref 0): f1's score among engines at <= ceil(mean) requests.
        let capped = Policy::parse("mix:8:8:0:0:0").unwrap();
        let mut c = dplb_registry(&[683, 683, 683], Dlb::new(capped, false, None, None));
        for (rank, running, used) in [(0, 10, 300), (1, 12, 200), (2, 14, 100)] {
            assert!(c.apply_scheduler_stats_at(rank, &kv_stats(running, 0, used, 682), t0));
        }
        assert_eq!(admit_at(&mut c, "small", 0, t0), 1);
    }

    #[test]
    fn k31_dplb_pending_blocks_hold_until_a_snapshot_after_the_hold() {
        let t0 = Instant::now();
        let ms = |n| t0 + Duration::from_millis(n);
        let mut registry = dplb_registry(&[683, 683], mix_dlb());
        assert!(registry.apply_scheduler_stats_at(0, &kv_stats(5, 0, 100, 682), t0));
        assert!(registry.apply_scheduler_stats_at(1, &kv_stats(5, 0, 101, 682), t0));
        // 225,280 tokens = 20 blocks + 8 landing.
        assert_eq!(admit_at(&mut registry, "big", 225_280, t0), 0);
        assert_eq!(dplb_state(&registry, 0).pending_blocks, 28);
        // 100+28+48 vs 101+40.
        assert_eq!(admit_at(&mut registry, "small", 0, ms(1)), 1);
        // A snapshot inside the hold that does not show the allocation yet keeps the pending blocks.
        assert!(registry.apply_scheduler_stats_at(0, &kv_stats(5, 1, 100, 682), ms(100)));
        assert_eq!(dplb_state(&registry, 0).pending_blocks, 28);
        assert_eq!(dplb_state(&registry, 0).kv_used, Some(100));
        // The first snapshot at least the hold (500 ms) after the admission drops them; the engine's
        // used blocks now carry the allocation.
        assert!(registry.apply_scheduler_stats_at(0, &kv_stats(6, 0, 128, 682), ms(500)));
        assert_eq!(dplb_state(&registry, 0).pending_blocks, 0);
        assert!(dplb_state(&registry, 0).pending.is_empty());
        assert_eq!(dplb_state(&registry, 0).kv_used, Some(128));
        // Engine 1 got no snapshot: its admission stays pending however old it is.
        assert_eq!(dplb_state(&registry, 1).pending_blocks, 8);
        // A custom hold.
        let mut short = dplb_registry(&[683], mix_dlb().with_hold(Duration::from_millis(50)));
        admit_at(&mut short, "x", 0, t0);
        assert!(short.apply_scheduler_stats_at(0, &kv_stats(1, 0, 8, 682), ms(49)));
        assert_eq!(dplb_state(&short, 0).pending_blocks, 8);
        assert!(short.apply_scheduler_stats_at(0, &kv_stats(1, 0, 8, 682), ms(50)));
        assert_eq!(dplb_state(&short, 0).pending_blocks, 0);
    }

    #[test]
    fn k31_dplb_pending_blocks_leave_with_finish_abort_and_rollback() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[683], mix_dlb());
        admit_at(&mut registry, "a", 11264, t0);
        admit_at(&mut registry, "b", 11265, t0);
        admit_at(&mut registry, "c", 1, t0);
        admit_at(&mut registry, "d", 0, t0);
        assert_eq!(dplb_state(&registry, 0).pending_blocks, 9 + 10 + 9 + 8);
        registry.send_output(tokens("a", 3, true));
        drop(registry.abort_many(&["b".to_string()], 0.0));
        drop(registry.remove("c"));
        assert_eq!(dplb_state(&registry, 0).pending_blocks, 8);
        // Expired entries are not double-subtracted at removal.
        assert!(registry.apply_scheduler_stats_at(
            0,
            &kv_stats(1, 0, 8, 682),
            t0 + Duration::from_secs(1)
        ));
        assert_eq!(dplb_state(&registry, 0).pending_blocks, 0);
        drop(registry.remove("d"));
        assert_eq!(dplb_state(&registry, 0).pending_blocks, 0);
        assert_eq!(dplb_state(&registry, 0).inflight, 0);
    }

    #[test]
    fn k31_dplb_ties_are_uniformly_random_not_lowest_index() {
        let t0 = Instant::now();
        let mut hist = [0u32; 4];
        for seed in 0..400u64 {
            let mut registry = dplb_registry(
                &[683; 4],
                mix_dlb().with_seed(seed.wrapping_mul(0x9E37_79B9)),
            );
            hist[admit_at(&mut registry, "a", 0, t0) as usize] += 1;
        }
        assert!(hist.iter().all(|&n| n >= 60), "{hist:?}");
        // The same seed is reproducible.
        let picks = |seed| {
            let mut registry = dplb_registry(&[683; 4], mix_dlb().with_seed(seed));
            (0..8)
                .map(|i| admit_at(&mut registry, &format!("r{i}"), 0, t0))
                .collect::<Vec<_>>()
        };
        assert_eq!(picks(7), picks(7));
        // Equal admissions fill every engine once before any engine gets a second one.
        let mut sorted = picks(7);
        sorted[..4].sort_unstable();
        assert_eq!(&sorted[..4], &[0, 1, 2, 3]);
    }

    #[test]
    fn k31_dplb_mix_orders_by_capacity_deficit() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[683, 601], mix_dlb());
        assert!(registry.apply_scheduler_stats_at(0, &kv_stats(5, 0, 300, 682), t0));
        assert!(registry.apply_scheduler_stats_at(1, &kv_stats(5, 0, 300, 600), t0));
        // Same used blocks, but engine 1's pool is 82 blocks smaller.
        assert_eq!(admit_at(&mut registry, "a", 0, t0), 0);
        assert_eq!(dplb_state(&registry, 1).mix_kv(682), 300 + 82);
    }

    /// The dpbal.md lesson (LB_TOKENS herding): the client's per-admission increment and the engine
    /// snapshot must be in the same units, and a stale snapshot must not erase admissions it cannot
    /// reflect. A burst with no fresh snapshots spreads evenly, and stale snapshots that arrive
    /// mid-burst do not pull the rest of the burst onto their engines.
    #[test]
    fn k31_dplb_burst_spreads_and_stale_snapshots_do_not_herd() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[683; 4], mix_dlb().with_seed(3));
        for rank in 0..4 {
            assert!(registry.apply_scheduler_stats_at(rank, &kv_stats(10, 0, 300, 682), t0));
        }
        let mut per_engine = [0u32; 4];
        for i in 0..8 {
            per_engine[admit_at(&mut registry, &format!("b{i}"), 136_000, t0) as usize] += 1;
        }
        assert_eq!(per_engine, [2, 2, 2, 2]);
        // Engines 0 and 1 report snapshots taken before they allocated the burst.
        for rank in [0, 1] {
            assert!(registry.apply_scheduler_stats_at(
                rank,
                &kv_stats(10, 2, 300, 682),
                t0 + Duration::from_millis(40)
            ));
        }
        let mut next = [0u32; 4];
        for i in 0..4 {
            next[admit_at(
                &mut registry,
                &format!("n{i}"),
                136_000,
                t0 + Duration::from_millis(41),
            ) as usize] += 1;
        }
        assert_eq!(next, [1, 1, 1, 1]);
    }

    #[test]
    fn k31_dplb_default_is_untracked_count_lb() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[683, 683], Dlb::default());
        assert!(registry.apply_scheduler_stats_at(0, &kv_stats(1, 0, 600, 682), t0));
        assert!(registry.apply_scheduler_stats_at(1, &kv_stats(2, 0, 10, 682), t0));
        assert_eq!(dplb_state(&registry, 0).kv_used, None);
        assert_eq!(admit_at(&mut registry, "a", 136_000, t0), 0);
        assert!(dplb_state(&registry, 0).pending.is_empty());
        assert_eq!(dplb_state(&registry, 0).pending_blocks, 0);
        assert!(registry.requests["a"].pending_seq.is_none());
    }

    #[test]
    fn k31_dplb_toggle_file_selects_mix_and_logs_kv_and_pending() {
        let t0 = Instant::now();
        let dir = tempfile::tempdir().unwrap();
        let mut chosen = Vec::new();
        for content in ["mix\n", "lr\n", "0\n"] {
            let toggle = dir.path().join("toggle");
            let log = dir.path().join("dplb.jsonl");
            std::fs::write(&toggle, content).unwrap();
            let dlb = Dlb::new(
                Policy::Count,
                false,
                Some(toggle),
                Some((std::fs::File::create(&log).unwrap(), 1)),
            );
            let mut registry = dplb_registry(&[683, 683], dlb);
            assert!(registry.apply_scheduler_stats_at(0, &kv_stats(2, 0, 600, 682), t0));
            assert!(registry.apply_scheduler_stats_at(1, &kv_stats(4, 0, 100, 682), t0));
            // count: 2 vs 4 rows -> 0; mix: 600+16 vs 100+32 -> 1.
            chosen.push(admit_at(&mut registry, "a", 22_528, t0));
            drop(registry);
            let lines: Vec<serde_json::Value> = std::fs::read_to_string(&log)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            let decision = lines.iter().find(|v| v.get("pick").is_some()).unwrap();
            assert_eq!(decision["kv"], serde_json::json!([600, 100]));
            assert_eq!(decision["pb"], serde_json::json!([0, 0]));
            assert_eq!(decision["np"], serde_json::json!(22_528));
        }
        assert_eq!(chosen, vec![1, 0, 0]);
    }

    #[test]
    fn utility_registry_unregister_many_ignores_unknown_call_ids() {
        let mut registry = UtilityRegistry::default();
        let (call_id, _rx) = registry.allocate_and_register();

        // Unknown call ids are silently ignored — caller doesn't care which were live.
        registry.unregister_many([call_id, 42, 9999]);

        assert!(!registry.contains(call_id));
    }

    // ---- K31 D-GATE: admission reserve with an engine-acked promise ledger ----

    fn gate_dlb(reserve: u64) -> Dlb {
        mix_dlb().with_gate(Some(reserve))
    }

    fn gate_stats(used: u64, kv_total: u64, acks: Option<&[&str]>) -> SchedulerStats {
        SchedulerStats {
            k31_alloc_ids: acks.map(|ids| ids.iter().map(|id| (*id).to_string()).collect()),
            ..kv_stats(0, 0, used, kv_total)
        }
    }

    /// Enqueue and try once; `Some(engine)` if admitted now.
    fn gate_try(
        registry: &mut RequestRegistry,
        ticket: u64,
        request_id: &str,
        prompt_len: u64,
        waited: Duration,
        now: Instant,
    ) -> Option<u32> {
        registry
            .try_register_gated_at(
                ticket,
                request_id.into(),
                None,
                NonZeroU32::MIN,
                prompt_len,
                waited,
                now,
            )
            .unwrap()
            .map(|(engine, _)| engine.engine_index().unwrap())
    }

    fn token(request_id: &str) -> EngineCoreStreamOutput {
        stream_output(EngineCoreOutput {
            request_id: request_id.to_string(),
            new_token_ids: vec![7],
            ..Default::default()
        })
    }

    #[test]
    fn k31_dgate_room_rule() {
        use crate::client::k31_dlb::gate_room;
        assert!(gate_room(100, Some(50), 10, 20, 8)); // 88
        assert!(gate_room(100, Some(62), 10, 20, 8)); // 100: exactly full is room
        assert!(!gate_room(100, Some(63), 10, 20, 8)); // 101
        assert!(gate_room(0, Some(1000), 0, 5, 8)); // unknown pool
        assert!(gate_room(100, None, 0, 20, 8)); // no snapshot yet
        // b + G > pool: checked without the reserve, so the FIFO head cannot block forever.
        assert!(gate_room(100, Some(0), 0, 95, 8));
        assert!(!gate_room(100, Some(6), 0, 95, 8));
    }

    #[test]
    fn k31_dgate_env_off_by_default_and_parsed() {
        assert_eq!(mix_dlb().gate(), None);
        assert_eq!(mix_dlb().with_gate(Some(0)).gate(), None);
        let dlb = mix_dlb().with_gate(Some(8));
        assert_eq!(dlb.gate(), Some(8));
        assert!(dlb.track);
        // The gate also works under count LB (it tracks KV either way).
        assert!(Dlb::new(Policy::Count, false, None, None).with_gate(Some(8)).track);
    }

    #[test]
    fn k31_dgate_promise_outlives_the_hold_until_the_engine_acks() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[101], gate_dlb(8));
        assert_eq!(admit_at(&mut registry, "a", 2 * DPLB_BS, t0), 0);
        assert_eq!(dplb_state(&registry, 0).gate_promised, 10); // 2 prompt blocks + 8 landing
        // 3 s later: f1's time hold has expired, the gate's promise has not.
        registry.apply_scheduler_stats_at(0, &gate_stats(0, 100, Some(&[])), t0 + Duration::from_secs(3));
        assert_eq!(dplb_state(&registry, 0).pending_blocks, 0);
        assert_eq!(dplb_state(&registry, 0).gate_promised, 10);
        assert!(dplb_state(&registry, 0).gate_acks);
        // The ack arrives with the snapshot whose usage holds the blocks.
        registry.apply_scheduler_stats_at(0, &gate_stats(10, 100, Some(&["a"])), t0 + Duration::from_secs(4));
        assert_eq!(dplb_state(&registry, 0).gate_promised, 0);
        // A repeated ack, an ack for an unknown id or from another engine is a no-op.
        registry.apply_scheduler_stats_at(0, &gate_stats(10, 100, Some(&["a", "zz"])), t0 + Duration::from_secs(5));
        assert_eq!(dplb_state(&registry, 0).gate_promised, 0);
        let _ = registry.remove("a");
        assert_eq!(dplb_state(&registry, 0).gate_promised, 0);
    }

    #[test]
    fn k31_dgate_ack_from_another_engine_does_not_release() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[101, 101], gate_dlb(8));
        registry.apply_scheduler_stats_at(0, &gate_stats(50, 100, None), t0);
        registry.apply_scheduler_stats_at(1, &gate_stats(0, 100, None), t0);
        let engine = admit_at(&mut registry, "a", 0, t0);
        let other = 1 - engine as u16;
        registry.apply_scheduler_stats_at(u32::from(other), &gate_stats(0, 100, Some(&["a"])), t0);
        assert_eq!(dplb_state(&registry, engine as u16).gate_promised, 8);
    }

    #[test]
    fn k31_dgate_first_output_releases_at_the_next_snapshot() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[101], gate_dlb(8));
        admit_at(&mut registry, "a", DPLB_BS, t0);
        assert_eq!(dplb_state(&registry, 0).gate_promised, 9);
        assert!(registry.send_output(token("a")).is_none());
        // Not before the snapshot that reflects that step.
        assert_eq!(dplb_state(&registry, 0).gate_promised, 9);
        registry.apply_scheduler_stats_at(0, &gate_stats(9, 100, None), t0);
        assert_eq!(dplb_state(&registry, 0).gate_promised, 0);
        // Ack after the output release: no double release.
        admit_at(&mut registry, "b", DPLB_BS, t0);
        assert!(registry.send_output(token("b")).is_none());
        registry.apply_scheduler_stats_at(0, &gate_stats(18, 100, Some(&["b"])), t0);
        assert_eq!(dplb_state(&registry, 0).gate_promised, 0);
        assert_eq!(registry.gate_stats.ack + registry.gate_stats.output, 2);
    }

    #[test]
    fn k31_dgate_finish_abort_and_rollback_release() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[101], gate_dlb(8));
        admit_at(&mut registry, "a", 0, t0);
        admit_at(&mut registry, "b", DPLB_BS, t0);
        assert_eq!(dplb_state(&registry, 0).gate_promised, 8 + 9);
        let _ = registry.remove("a");
        assert_eq!(dplb_state(&registry, 0).gate_promised, 9);
        let _ = registry.remove("b");
        assert_eq!(dplb_state(&registry, 0).gate_promised, 0);
        assert_eq!(registry.gate_stats.end, 2);
    }

    #[test]
    fn k31_dgate_fifo_waits_for_room_and_picks_an_engine_with_room() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[101, 101], gate_dlb(8));
        registry.apply_scheduler_stats_at(0, &gate_stats(80, 100, Some(&[])), t0);
        registry.apply_scheduler_stats_at(1, &gate_stats(50, 100, Some(&[])), t0);
        let big = 30 * DPLB_BS; // 38 blocks
        // Only engine 1 has room (50 + 38 + 8 = 96; engine 0: 126).
        let t1 = registry.gate_enqueue();
        assert_eq!(gate_try(&mut registry, t1, "a", big, Duration::ZERO, t0), Some(1));
        // Now neither has room for another 38 (engine 1: 50 + 38 + 38 + 8).
        let t2 = registry.gate_enqueue();
        assert_eq!(gate_try(&mut registry, t2, "b", big, Duration::ZERO, t0), None);
        // A small request behind it would fit engine 0, but the FIFO holds it.
        let t3 = registry.gate_enqueue();
        assert_eq!(gate_try(&mut registry, t3, "c", 0, Duration::ZERO, t0), None);
        assert_eq!(registry.gate_waiting(), 2);
        // Engine 0 frees blocks: the head goes there, then the small one.
        registry.apply_scheduler_stats_at(0, &gate_stats(40, 100, Some(&[])), t0);
        assert_eq!(gate_try(&mut registry, t3, "c", 0, Duration::from_millis(5), t0), None);
        assert_eq!(gate_try(&mut registry, t2, "b", big, Duration::from_millis(5), t0), Some(0));
        assert_eq!(gate_try(&mut registry, t3, "c", 0, Duration::from_millis(5), t0), Some(0));
        assert_eq!(registry.gate_waiting(), 0);
        assert_eq!(registry.gate_stats.admitted, 3);
        assert_eq!(registry.gate_stats.gated, 2);
        // A cancelled waiter leaves the FIFO and unblocks the next one.
        let t4 = registry.gate_enqueue();
        let t5 = registry.gate_enqueue();
        registry.gate_cancel(t4);
        assert_eq!(gate_try(&mut registry, t5, "e", 0, Duration::ZERO, t0), None);
        registry.apply_scheduler_stats_at(1, &gate_stats(20, 100, Some(&["a"])), t0);
        assert_eq!(gate_try(&mut registry, t5, "e", 0, Duration::ZERO, t0), Some(1));
    }

    #[test]
    fn k31_dgate_forced_after_max_wait() {
        let t0 = Instant::now();
        let mut registry = dplb_registry(&[101], gate_dlb(8));
        registry.apply_scheduler_stats_at(0, &gate_stats(99, 100, Some(&[])), t0);
        let t1 = registry.gate_enqueue();
        assert_eq!(gate_try(&mut registry, t1, "a", 0, Duration::from_secs(1), t0), None);
        let max = registry.dlb.gate_max_wait();
        assert_eq!(gate_try(&mut registry, t1, "a", 0, max, t0), Some(0));
        assert_eq!(registry.gate_stats.forced, 1);
        assert_eq!(dplb_state(&registry, 0).gate_promised, 8);
    }

    /// Replay: 4 engines x 200 blocks, a 20-ms tick, offered load ~0.9-1.0x
    /// the pool (so the gate binds at peaks; no forced admissions), allocations 40 ms after admission except a 6% tail at 2-3 s
    /// (past f1's 0.5-s hold, as D-PACK's 0.74% > 0.52 s on m2f). Each engine
    /// publishes an exact snapshot + acks every tick. Invariants: the truly
    /// committed blocks (allocated + admitted-not-allocated) never exceed the
    /// pool; the FE's promised ledger equals the truly unallocated blocks after
    /// every snapshot; everything drains to 0.
    #[test]
    fn k31_dgate_replay_never_overcommits_with_late_allocations() {
        const ENGINES: usize = 4;
        const TOTAL: u64 = 200;
        const TICK: Duration = Duration::from_millis(20);
        struct Truth {
            engine: usize,
            blocks: u64,
            alloc_at: u32,
            end_at: u32,
            allocated: bool,
        }
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |n: u64| {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D) % n
        };
        let t0 = Instant::now();
        let mut registry = dplb_registry(
            &[TOTAL + 1; ENGINES],
            gate_dlb(8).with_gate_timing(Duration::from_secs(1 << 30), Duration::from_secs(1 << 30)),
        );
        let mut truth: std::collections::HashMap<String, Truth> = std::collections::HashMap::new();
        let mut waiting: std::collections::VecDeque<(u64, String, u64, u32)> =
            std::collections::VecDeque::new();
        let (mut late, mut gated, mut admitted) = (0u32, 0u32, 0u32);
        let mut max_queue = 0usize;
        for tick in 0..40_000u32 {
            if tick >= 5000 && truth.is_empty() && waiting.is_empty() {
                break;
            }
            max_queue = max_queue.max(waiting.len());
            let now = t0 + TICK * tick;
            // Arrivals (stop at 5000 ticks, then drain).
            if tick < 5000 && next(100) < 20 {
                let id = format!("r{tick}");
                let prompt = next(40) * DPLB_BS;
                waiting.push_back((registry.gate_enqueue(), id, prompt, tick));
            }
            // FE: admit from the FIFO head while there is room.
            while let Some((ticket, id, prompt, since)) = waiting.front().cloned() {
                let waited = TICK * (tick - since);
                let Some(engine) = gate_try(&mut registry, ticket, &id, prompt, waited, now) else {
                    break;
                };
                waiting.pop_front();
                admitted += 1;
                gated += u32::from(tick > since);
                let delay = if next(100) < 6 {
                    late += 1;
                    100 + next(50) as u32
                } else {
                    2
                };
                truth.insert(
                    id,
                    Truth {
                        engine: engine as usize,
                        blocks: prompt / DPLB_BS + 8,
                        alloc_at: tick + delay,
                        end_at: tick + delay + 50 + next(150) as u32,
                        allocated: false,
                    },
                );
            }
            // Engines: allocate, finish, then publish exact snapshots + acks.
            let mut acks: Vec<Vec<String>> = vec![Vec::new(); ENGINES];
            let mut done = Vec::new();
            for (id, t) in truth.iter_mut() {
                if !t.allocated && tick >= t.alloc_at {
                    t.allocated = true;
                    acks[t.engine].push(id.clone());
                }
                if tick >= t.end_at {
                    done.push(id.clone());
                }
            }
            for id in done {
                truth.remove(&id);
                let _ = registry.remove(id.as_str());
            }
            for (engine, engine_acks) in acks.iter().enumerate() {
                let used: u64 =
                    truth.values().filter(|t| t.engine == engine && t.allocated).map(|t| t.blocks).sum();
                let committed: u64 = truth.values().filter(|t| t.engine == engine).map(|t| t.blocks).sum();
                assert!(committed <= TOTAL, "tick {tick} engine {engine}: committed {committed} > {TOTAL}");
                let ids: Vec<&str> = engine_acks.iter().map(String::as_str).collect();
                registry.apply_scheduler_stats_at(engine as u32, &gate_stats(used, TOTAL, Some(&ids)), now);
                let unallocated = committed - used;
                assert_eq!(
                    dplb_state(&registry, engine as u16).gate_promised,
                    unallocated,
                    "tick {tick} engine {engine}: ledger != truly unallocated blocks"
                );
            }
        }
        assert!(truth.is_empty() && waiting.is_empty());
        assert_eq!(registry.gate_stats.forced, 0);
        eprintln!("k31 D-GATE replay: admitted {admitted} gated {gated} late allocs {late} max queue {max_queue}");
        assert!(
            late > 30 && gated > 100 && admitted > 900,
            "late {late} gated {gated} admitted {admitted} max_queue {max_queue}"
        );
        for engine in 0..ENGINES {
            assert_eq!(dplb_state(&registry, engine as u16).gate_promised, 0);
        }
        assert_eq!(registry.gate_waiting(), 0);
    }
}
