// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::oneshot;
use tracing::{debug, info, trace, warn};

use crate::EngineId;
use crate::client::dp_affinity::{
    AffinityConfig, AffinityKeys, AffinityRouter, Choice, EngineLoad, MAX_ENGINES,
};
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
    /// Prompt tokens counted in the engine's in-flight token load (DP
    /// prefix affinity only; 0 otherwise).
    prompt_tokens: u64,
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
    /// DP prefix affinity only: prompt tokens of this frontend's in-flight
    /// requests on the engine.
    inflight_tokens: u64,
    /// DP prefix affinity only: the engine's latest KV-cache usage and when
    /// it arrived.
    kv_cache_usage: Option<(f64, Instant)>,
    /// The engine's KV capacity in tokens, if known.
    capacity_tokens: Option<u64>,
    /// The engine's `max_num_seqs`.
    max_num_seqs: u64,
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

    /// What DP prefix affinity sees of this engine at `now`. A KV-usage
    /// report older than [`KV_USAGE_MAX_AGE`] is ignored.
    fn engine_load(&self, now: Instant) -> EngineLoad {
        EngineLoad {
            tokens: self.inflight_tokens,
            requests: self.routing_score() as u64,
            kv_usage: (self.kv_cache_usage)
                .filter(|(_, at)| now.saturating_duration_since(*at) <= KV_USAGE_MAX_AGE)
                .map(|(usage, _)| usage),
            capacity_tokens: self.capacity_tokens,
            max_num_seqs: self.max_num_seqs,
        }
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
    /// Prefix affinity (`--data-parallel-lb-policy prefix-affinity` and more
    /// than one engine); `None` = the least-loaded routing above.
    affinity: Option<PrefixAffinity>,
}

/// A KV-usage report older than this is not used for routing.
const KV_USAGE_MAX_AGE: Duration = Duration::from_secs(5);

/// DP prefix-affinity state of the registry: the router, the engine order
/// its bit masks use, and its logs.
#[derive(Debug)]
struct PrefixAffinity {
    router: AffinityRouter,
    /// Engines in the router's order (the registry's map order).
    engines: Vec<EngineId>,
    start: Instant,
    last_stats_log: Instant,
}

impl PrefixAffinity {
    fn new(config: AffinityConfig, engines: Vec<EngineId>) -> Option<Self> {
        if engines.len() < 2 {
            info!("DP prefix affinity: one engine, nothing to route; off");
            return None;
        }
        if engines.len() > MAX_ENGINES {
            warn!(
                engines = engines.len(),
                "DP prefix affinity supports at most {MAX_ENGINES} engines; off"
            );
            return None;
        }
        info!(
            engines = ?engines.iter().map(EngineId::engine_index).collect::<Vec<_>>(),
            config = ?config,
            "DP prefix affinity on"
        );
        let now = Instant::now();
        Some(Self {
            router: AffinityRouter::new(config),
            engines,
            start: now,
            last_stats_log: now,
        })
    }

    fn now_s(&self, now: Instant) -> u32 {
        now.saturating_duration_since(self.start).as_secs().min(u32::MAX as u64) as u32
    }

    fn position(&self, engine_id: &EngineId) -> Option<usize> {
        self.engines.iter().position(|id| id == engine_id)
    }

    /// Log the decision and, when due, the periodic summary (debug level).
    fn log(
        &mut self,
        request_id: &str,
        keys: &AffinityKeys,
        choice: &Choice,
        loads: &[EngineLoad],
    ) {
        let engine_index = |pos: usize| self.engines[pos].engine_index().unwrap_or(pos as u32);
        debug!(
            request_id,
            engine = engine_index(choice.engine),
            decision = choice.decision.as_str(),
            by_requests = choice.rows_eligible.is_some_and(|m| m != 0),
            prompt_tokens = keys.prompt_tokens,
            matched_tokens = choice.matched_tokens,
            best_matched_tokens = choice.best_matched_tokens,
            "DP prefix affinity decision"
        );
        let interval = self.router.config.stats_interval;
        let now = Instant::now();
        if interval.is_zero() || now.saturating_duration_since(self.last_stats_log) < interval {
            return;
        }
        self.last_stats_log = now;
        let c = self.router.counters;
        let per_engine = (loads.iter().enumerate())
            .map(|(pos, l)| {
                format!(
                    "{}: {} tok {} req kv {:.3} load {:.3}",
                    engine_index(pos),
                    l.tokens,
                    l.requests,
                    l.kv_share(),
                    l.load()
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        debug!(
            requests = c.total(),
            sticky = c.sticky,
            new = c.new,
            new_by_requests = c.new_by_rows,
            nokey = c.nokey,
            spill_kv = c.spill_kv,
            spill_load = c.spill_load,
            stay_overloaded = c.stay_overloaded,
            pinned = c.pinned,
            matched_share = %format!(
                "{:.4}",
                c.matched_tokens as f64 / c.prompt_tokens.max(1) as f64
            ),
            table = self.router.table_len(),
            engines = %per_engine,
            "DP prefix affinity"
        );
    }
}

impl RequestRegistry {
    pub fn new(engines: &[ConnectedEngine]) -> Self {
        Self::with_affinity(engines, None)
    }

    /// As [`Self::new`], routing by prefix affinity with the settings
    /// `affinity` (`None` = least-loaded routing).
    pub(crate) fn with_affinity(
        engines: &[ConnectedEngine],
        affinity: Option<AffinityConfig>,
    ) -> Self {
        let routing_per_engine: BTreeMap<EngineId, EngineRoutingState> = engines
            .iter()
            .map(|engine| {
                let ready = &engine.ready_response;
                let blocks = ready.num_gpu_blocks.checked_mul(ready.block_size).filter(|&t| t > 0);
                let state = EngineRoutingState {
                    capacity_tokens: ready.kv_cache_size_tokens.or(blocks),
                    max_num_seqs: ready.max_num_seqs,
                    ..EngineRoutingState::default()
                };
                (engine.engine_id.clone(), state)
            })
            .collect();
        let affinity = affinity.and_then(|config| {
            PrefixAffinity::new(config, routing_per_engine.keys().cloned().collect())
        });
        Self {
            closed: false,
            requests: HashMap::default(),
            active_lora_requests: 0,
            routing_per_engine,
            affinity,
        }
    }

    /// `(block_tokens, max_tokens)` of the affinity keys, or `None` when DP
    /// prefix affinity is off.
    pub fn affinity_key_settings(&self) -> Option<(usize, usize)> {
        (self.affinity.as_ref()).map(|a| (a.router.config.block_tokens, a.router.config.max_tokens))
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
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn register(
        &mut self,
        request_id: String,
        lora_name: Option<String>,
        data_parallel_rank: Option<u32>,
        stream_interval: NonZeroU32,
    ) -> Result<(EngineId, OutputReceiver)> {
        self.register_routed(
            request_id,
            lora_name,
            data_parallel_rank,
            stream_interval,
            None,
        )
    }

    /// As [`Self::register`], with the request's DP prefix-affinity keys.
    /// With affinity on, a request without an explicit rank is placed by
    /// [`AffinityRouter`] and its prompt tokens count in its engine's load;
    /// with affinity off the keys are ignored.
    pub fn register_routed(
        &mut self,
        request_id: String,
        lora_name: Option<String>,
        data_parallel_rank: Option<u32>,
        stream_interval: NonZeroU32,
        affinity_keys: Option<AffinityKeys>,
    ) -> Result<(EngineId, OutputReceiver)> {
        if self.requests.contains_key(&request_id) {
            return Err(Error::DuplicateRequestId { request_id });
        }

        let (engine_id, prompt_tokens) = match affinity_keys.filter(|_| self.affinity.is_some()) {
            // An explicit rank still wins; the router only records it.
            Some(keys) if data_parallel_rank.is_some() => {
                let engine_id = self.choose_engine_for_request(data_parallel_rank)?;
                self.choose_engine_by_affinity(&request_id, &keys, Some(&engine_id));
                (engine_id, keys.prompt_tokens)
            }
            Some(keys) => {
                let engine_id = self.choose_engine_by_affinity(&request_id, &keys, None);
                (engine_id, keys.prompt_tokens)
            }
            None => (self.choose_engine_for_request(data_parallel_rank)?, 0),
        };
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
        state.inflight_tokens += prompt_tokens;

        self.requests.insert(
            request_id,
            TrackedRequest {
                sender: tx,
                engine_id: engine_id.clone(),
                lora,
                admission_stats_generation,
                observer: None,
                prompt_tokens,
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

    fn choose_engine_for_request(&mut self, data_parallel_rank: Option<u32>) -> Result<EngineId> {
        if let Some(rank) = data_parallel_rank {
            let engine_id = u16::try_from(rank).ok().map(EngineId::from_engine_index);
            return engine_id
                .filter(|engine_id| self.routing_per_engine.contains_key(engine_id))
                .ok_or_else(|| Error::InvalidDataParallelRank {
                    rank,
                    connected_ranks: self
                        .routing_per_engine
                        .keys()
                        .filter_map(EngineId::engine_index)
                        .collect(),
                });
        }

        Ok(self
            .routing_per_engine
            .iter()
            .min_by_key(|(_, state)| state.routing_score())
            .map(|(engine_id, _)| engine_id.clone())
            .expect("request registry must contain at least one engine"))
    }

    /// DP prefix-affinity placement (see `dp_affinity.rs`). With `pinned`
    /// (an explicit `X-data-parallel-rank`), only record that the request's
    /// prefix went to that engine.
    fn choose_engine_by_affinity(
        &mut self,
        request_id: &str,
        keys: &AffinityKeys,
        pinned: Option<&EngineId>,
    ) -> EngineId {
        let Self {
            affinity,
            routing_per_engine,
            ..
        } = self;
        let affinity = affinity.as_mut().expect("DP prefix affinity is on");
        let now = Instant::now();
        let loads: Vec<EngineLoad> = (affinity.engines.iter())
            .map(|id| routing_per_engine[id].engine_load(now))
            .collect();
        let now_s = affinity.now_s(now);
        let choice = match pinned {
            Some(id) => {
                let Some(pos) = affinity.position(id) else {
                    return id.clone();
                };
                affinity.router.record_pinned(keys, pos, loads.len(), now_s)
            }
            None => affinity.router.route(keys, &loads, now_s),
        };
        affinity.log(request_id, keys, &choice, &loads);
        affinity.engines[choice.engine].clone()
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
        if output.finished() {
            match self.remove(output.request_id.as_str()) {
                Some((mut sender, _)) => sender.send(output),
                None => return Some(output),
            }
        } else {
            match self.requests.get_mut(output.request_id.as_str()) {
                Some(tracked) => tracked.sender.send(output),
                None => return Some(output),
            }
        }
        None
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
        if self.affinity.is_some()
            && let Ok(index) = u16::try_from(engine_index)
            && let Some(state) =
                self.routing_per_engine.get_mut(&EngineId::from_engine_index(index))
        {
            state.kv_cache_usage = Some((stats.kv_cache_usage, Instant::now()));
        }
        self.apply_scheduler_counts(
            engine_index,
            EngineLoadSnapshot {
                waiting: stats.num_waiting_reqs as usize,
                running: stats.num_running_reqs as usize,
            },
        )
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
        state.inflight_tokens = state.inflight_tokens.saturating_sub(tracked.prompt_tokens);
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

    #[test]
    fn utility_registry_unregister_many_ignores_unknown_call_ids() {
        let mut registry = UtilityRegistry::default();
        let (call_id, _rx) = registry.allocate_and_register();

        // Unknown call ids are silently ignored — caller doesn't care which were live.
        registry.unregister_many([call_id, 42, 9999]);

        assert!(!registry.contains(call_id));
    }
}

#[cfg(test)]
mod affinity_tests {
    use std::num::NonZeroU32;
    use std::time::Duration;

    use super::RequestRegistry;
    use crate::EngineId;
    use crate::client::dp_affinity::{AffinityConfig, AffinityKeys, prompt_keys};
    use crate::mock_engine::default_ready_response;
    use crate::protocol::stats::SchedulerStats;
    use crate::transport::ConnectedEngine;

    fn engines(ranks: &[u16]) -> Vec<ConnectedEngine> {
        (ranks.iter())
            .map(|&rank| ConnectedEngine {
                engine_id: EngineId::from_engine_index(rank),
                ready_response: default_ready_response(),
            })
            .collect()
    }

    fn affinity_registry(ranks: &[u16]) -> RequestRegistry {
        let config = AffinityConfig {
            block_tokens: 16,
            stats_interval: Duration::ZERO,
            slack: 0.05,
            new_by_requests: false,
            ..AffinityConfig::default()
        };
        RequestRegistry::with_affinity(&engines(ranks), Some(config))
    }

    /// Prompt of `len` tokens of session `session`: a unique first token,
    /// then content that later turns extend.
    fn keys(session: u32, len: usize) -> Option<AffinityKeys> {
        let tokens: Vec<u32> = (0..len as u32)
            .map(|i| match i {
                0 => 1_000_000 + session,
                _ => (i.wrapping_mul(7919) ^ session.wrapping_mul(104_729)) % 150_000,
            })
            .collect();
        Some(prompt_keys(&tokens, &[], 16, 0))
    }

    fn route(
        registry: &mut RequestRegistry,
        id: &str,
        rank: Option<u32>,
        k: Option<AffinityKeys>,
    ) -> EngineId {
        registry
            .register_routed(id.to_string(), None, rank, NonZeroU32::MIN, k)
            .unwrap()
            .0
    }

    #[test]
    fn affinity_keeps_each_sessions_turns_on_one_engine() {
        let mut registry = affinity_registry(&[0, 1]);
        let a1 = route(&mut registry, "a1", None, keys(1, 100));
        let b1 = route(&mut registry, "b1", None, keys(2, 100));
        assert_ne!(a1, b1, "the second session goes to the idle engine");
        drop(registry.finish_many(&["a1".to_string(), "b1".to_string()]));
        // A pinned request makes a1's engine busier; both sessions come back.
        route(&mut registry, "pin", a1.engine_index(), None);
        let a2 = route(&mut registry, "a2", None, keys(1, 150));
        let b2 = route(&mut registry, "b2", None, keys(2, 150));
        assert_eq!((&a2, &b2), (&a1, &b1));
        // In-flight prompt tokens are counted per engine and released.
        assert_eq!(registry.routing_per_engine[&a1].inflight_tokens, 150);
        drop(registry.remove("a2"));
        assert_eq!(registry.routing_per_engine[&a1].inflight_tokens, 0);
        let counters = registry.affinity.as_ref().unwrap().router.counters;
        assert_eq!((counters.new, counters.sticky), (2, 2));
    }

    #[test]
    fn affinity_explicit_rank_wins_and_is_followed() {
        let mut registry = affinity_registry(&[0, 1, 2]);
        let pinned = route(&mut registry, "p1", Some(2), keys(5, 64));
        assert_eq!(pinned.engine_index(), Some(2));
        drop(registry.remove("p1"));
        let next = route(&mut registry, "p2", None, keys(5, 96));
        assert_eq!(next.engine_index(), Some(2));
        let unknown =
            registry.register_routed("p3".into(), None, Some(7), NonZeroU32::MIN, keys(5, 96));
        assert!(unknown.is_err());
    }

    #[test]
    fn affinity_off_ignores_keys() {
        let engines = engines(&[0, 1]);
        let mut with_keys = RequestRegistry::with_affinity(&engines, None);
        let mut without = RequestRegistry::with_affinity(&engines, None);
        assert!(with_keys.affinity_key_settings().is_none());
        for i in 0..6u32 {
            let a = route(&mut with_keys, &format!("r{i}"), None, keys(i, 100));
            let (b, _) = without.register(format!("r{i}"), None, None, NonZeroU32::MIN).unwrap();
            assert_eq!(a, b);
        }
        let tokens: u64 = with_keys.routing_per_engine.values().map(|s| s.inflight_tokens).sum();
        assert_eq!(tokens, 0);
    }

    #[test]
    fn affinity_places_new_sessions_by_reported_kv_usage() {
        let mut registry = affinity_registry(&[0, 1]);
        assert_eq!(registry.affinity_key_settings(), Some((16, 0)));
        let stats = |kv_cache_usage| SchedulerStats {
            kv_cache_usage,
            ..SchedulerStats::default()
        };
        assert!(registry.apply_scheduler_stats(0, &stats(0.7)));
        assert!(registry.apply_scheduler_stats(1, &stats(0.2)));
        let engine = route(&mut registry, "n1", None, keys(9, 64));
        assert_eq!(engine.engine_index(), Some(1));
    }

    #[test]
    fn affinity_rows_places_new_sessions_on_the_fewest_requests() {
        let stats = |kv_cache_usage, num_running_reqs| SchedulerStats {
            kv_cache_usage,
            num_running_reqs,
            ..SchedulerStats::default()
        };
        // Engine 0: low KV, 40 requests running; engine 1: higher KV, 10.
        for (rows, want) in [(false, 0), (true, 1)] {
            let config = AffinityConfig {
                block_tokens: 16,
                stats_interval: Duration::ZERO,
                new_by_requests: rows,
                ..AffinityConfig::default()
            };
            let mut registry = RequestRegistry::with_affinity(&engines(&[0, 1]), Some(config));
            assert!(registry.apply_scheduler_stats(0, &stats(0.2, 40)));
            assert!(registry.apply_scheduler_stats(1, &stats(0.6, 10)));
            let engine = route(&mut registry, "n1", None, keys(9, 64));
            assert_eq!(engine.engine_index(), Some(want), "rows {rows}");
            let counters = registry.affinity.as_ref().unwrap().router.counters;
            assert_eq!(counters.new_by_rows, u64::from(rows));
        }
    }

    #[test]
    fn affinity_needs_two_engines() {
        let config = Some(AffinityConfig::default());
        assert!(
            RequestRegistry::with_affinity(&engines(&[0]), config.clone())
                .affinity
                .is_none()
        );
        assert!(RequestRegistry::with_affinity(&engines(&[0, 1]), config).affinity.is_some());
    }
}
