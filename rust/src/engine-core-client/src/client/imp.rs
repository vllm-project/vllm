// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwapOption;
use bytes::Bytes;
use futures::future::join_all;
use parking_lot::Mutex;
use thiserror_ext::AsReport as _;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, watch};
use tracing::{debug, info, trace, warn};
use vllm_metrics::{LoraInfoExporter, METRICS};
use zeromq::RouterSendHalf;

use crate::client::DataParallelLbPolicy;
use crate::client::dp_affinity::{AffinityKeys, BLOCK_TOKENS, MmItem, prompt_keys};
use crate::client::health::HealthProbes;
use crate::client::readiness::{Readiness, RecheckGuard};
use crate::client::state::{
    OutputReceiver, OutputSender, RequestObserver, RequestRegistry, UtilityReceiver,
    UtilityRegistry,
};
use crate::client::stream::{EngineCoreOutputStream, EngineCoreStreamOutput};
use crate::client::{AbortCause, AbortRequest};
use crate::error::{client_closed, dispatcher_closed, unexpected_dispatcher_output};
use crate::metrics::{EngineSleepState, IterationMetricHandles, SchedulerStatsRecorder};
use crate::protocol::output::{EngineCoreOutput, EngineCoreOutputs};
use crate::protocol::request::{EngineCoreRequest, EngineCoreRequestType};
use crate::protocol::stats::SchedulerStats;
use crate::protocol::utility::{EngineCoreUtilityRequest, UtilityOutput};
use crate::protocol::{encode_msgpack, msgpack_zero_copy_threshold};
use crate::transport::{ConnectedEngine, EngineId};
use crate::{Error, Result, transport};

pub(crate) struct ClientInner {
    input_send: RouterSendHalf,
    /// The runtime handle used for sending messages to the engine.
    handle: Handle,
    model_name: String,
    /// Engines that utility calls go to, and this client's index on them.
    engine_ids: Vec<EngineId>,
    client_index: u32,
    /// Per-tensor byte threshold loaded from env variable
    /// `VLLM_MSGPACK_ZERO_COPY_THRESHOLD` when this inner client is created.
    msgpack_zero_copy_threshold: usize,
    /// Whether the connected engines record stats. See
    /// [`crate::EngineCoreClientConfig::engine_stats_enabled`].
    engine_stats_enabled: bool,
    /// The engines' `max_loras`, reported as the `max_lora` label of
    /// `vllm:lora_requests_info`.
    max_loras: u32,
    /// Scheduler-stats metric handles, present only when engines record stats
    /// so that gauges are not exported with values no engine ever reports.
    scheduler_stats_recorder: Option<SchedulerStatsRecorder>,
    iteration_metrics: BTreeMap<u32, IterationMetricHandles>,
    request_reg: Mutex<RequestRegistry>,
    /// Requests are routed by prefix affinity, so their keys are computed.
    prefix_affinity: bool,
    utility_reg: Mutex<UtilityRegistry>,
    health_error: ArcSwapOption<Error>,
    health_tx: watch::Sender<bool>,
    /// Whether the engines can accept and process new requests, maintained
    /// around the control calls this client sends.
    readiness: Arc<Readiness>,
    // TODO: consider merging into `readiness`: both ask the engines whether
    // they can serve (`is_inference_ready` versus a `check_health_generate`
    // probe) and track the same control-call epochs.
    /// Generation readiness probes, one in flight per engine at most.
    health_probes: HealthProbes,
}

impl ClientInner {
    /// Create a new instance with the given input send half after the startup
    /// handshake completes.
    pub fn new(
        input_send: RouterSendHalf,
        handle: Handle,
        model_name: String,
        client_index: u32,
        engine_stats_enabled: bool,
        data_parallel_lb_policy: DataParallelLbPolicy,
        engines: &[ConnectedEngine],
    ) -> Self {
        let scheduler_stats_recorder = engine_stats_enabled
            .then(|| SchedulerStatsRecorder::new(&METRICS.scheduler, &model_name, engines));
        let iteration_metrics = engines
            .iter()
            .filter_map(|engine| {
                let engine = engine.engine_id.engine_index()?;
                let handles = IterationMetricHandles::new(&METRICS.request, &model_name, engine);
                Some((engine, handles))
            })
            .collect();
        // Every engine reports the same `max_loras`, validated before the
        // client is built.
        let max_loras = engines[0].ready_response.max_loras;
        let request_reg = match data_parallel_lb_policy {
            DataParallelLbPolicy::Load => RequestRegistry::new(engines),
            DataParallelLbPolicy::PrefixAffinity => RequestRegistry::with_affinity(engines, true),
        };
        let prefix_affinity = request_reg.routes_by_prefix_affinity();
        Self {
            input_send,
            handle,
            model_name,
            engine_ids: engines.iter().map(|engine| engine.engine_id.clone()).collect(),
            client_index,
            msgpack_zero_copy_threshold: msgpack_zero_copy_threshold(),
            engine_stats_enabled,
            max_loras,
            scheduler_stats_recorder,
            iteration_metrics,
            request_reg: Mutex::new(request_reg),
            prefix_affinity,
            utility_reg: Mutex::new(UtilityRegistry::default()),
            health_error: ArcSwapOption::empty(),
            health_tx: watch::Sender::new(true),
            readiness: Arc::new(Readiness::new()),
            health_probes: HealthProbes::new(engines),
        }
    }

    /// Get the model name associated with this client used for metrics
    /// labeling.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Record a completed sleep or wake transition in
    /// `vllm:engine_sleep_state`, exported only when engines record stats.
    pub fn record_sleep_state(&self, state: EngineSleepState) {
        if let Some(recorder) = &self.scheduler_stats_recorder {
            recorder.record_sleep_state(state);
        }
    }

    /// The prefix-affinity routing keys of a request (its prompt's block
    /// hashes, salted by its cache salt and LoRA, with the hashes of its
    /// multimodal items in the blocks their placeholders cover, and how much
    /// of the prompt the engine may read from its prefix cache), or `None`
    /// when the frontend balances by load only. Hashes the whole prompt, so
    /// call it before taking a lock.
    pub fn affinity_keys(&self, req: &EngineCoreRequest) -> Option<AffinityKeys> {
        if !self.prefix_affinity {
            return None;
        }
        let tokens = (req.prompt_token_ids.as_ref())
            .and_then(|ids| ids.to_u32_vec())
            .unwrap_or_default();
        let cache_salt = req.cache_salt.as_deref().unwrap_or_default();
        let lora_name = req.lora_request.as_ref().map_or("", |lora| lora.lora_name.as_str());
        let salt: [&[u8]; 2] = [cache_salt.as_bytes(), lora_name.as_bytes()];
        let mm: Vec<MmItem<'_>> = (req.mm_features.iter().flatten())
            .map(|feature| MmItem {
                hash: feature.identifier.as_bytes(),
                offset: feature.mm_position.offset,
                length: feature.mm_position.length,
            })
            .collect();
        let prefix_cache_hit_limit = prefix_cache_hit_limit(req);
        if mm.iter().any(|item| item.hash.is_empty()) {
            // Without an item's hash, prompts with different images would get
            // the same keys: no keys, so the request is placed as new.
            return Some(AffinityKeys {
                keys: Vec::new(),
                prompt_tokens: tokens.len() as u64,
                prefix_cache_hit_limit,
            });
        }
        Some(AffinityKeys {
            prefix_cache_hit_limit,
            ..prompt_keys(&tokens, &salt, &mm, BLOCK_TOKENS)
        })
    }

    /// Register a newly added request. Return the selected engine id and the
    /// per-request output channel bound to its `request_id`.
    ///
    /// When `data_parallel_rank` is provided, the request is routed to that
    /// specific engine rank, bypassing load balancing. `lora_name` is the
    /// request's LoRA adapter, tracked for `vllm:lora_requests_info`.
    /// `affinity_keys` (from [`Self::affinity_keys`]) route it by prefix
    /// affinity when that policy is on.
    pub fn register_request(
        &self,
        request_id: String,
        lora_name: Option<String>,
        data_parallel_rank: Option<u32>,
        stream_interval: NonZeroU32,
        observer: Option<Box<dyn RequestObserver>>,
        affinity_keys: Option<AffinityKeys>,
    ) -> Result<(EngineId, OutputReceiver)> {
        let mut registry = self.request_reg.lock();
        if registry.is_closed() {
            return Err(self.closed_error());
        }
        let registered = registry.register_routed(
            request_id.clone(),
            lora_name,
            data_parallel_rank,
            stream_interval,
            affinity_keys,
        )?;
        if let Some(observer) = observer {
            registry.observe(&request_id, observer);
        }
        Ok(registered)
    }

    /// Allocate the next utility `call_id` and register its waiting receiver.
    pub fn allocate_and_register_utility_call(&self) -> Result<(u64, UtilityReceiver)> {
        let mut registry = self.utility_reg.lock();
        if registry.is_closed() {
            return Err(self.closed_error());
        }
        Ok(registry.allocate_and_register())
    }

    /// Undo a batch of utility call allocations when the fan-out send fails
    /// partway through. Silently ignores unknown call ids so callers can pass
    /// the full set without first filtering successful sends.
    pub fn unregister_utility_calls(&self, call_ids: impl IntoIterator<Item = u64>) {
        self.utility_reg.lock().unregister_many(call_ids);
    }

    #[cfg(test)]
    pub fn pending_utility_call_count(&self) -> usize {
        self.utility_reg.lock().len()
    }

    /// Undo a request registration when `add_request()` fails.
    pub fn rollback_request(&self, request_id: &str) {
        let _ = self.request_reg.lock().remove(request_id);
    }

    /// Filter the given request IDs to the subset that are still tracked as
    /// active and can be aborted, grouped by the engine that originally
    /// accepted them.
    pub fn abortable_request_ids(
        &self,
        request_ids: &[String],
    ) -> Result<BTreeMap<EngineId, Vec<String>>> {
        let registry = self.request_reg.lock();
        if registry.is_closed() {
            return Err(self.closed_error());
        }
        Ok(registry.abortable_request_ids(request_ids))
    }

    /// Send a whole engine output batch to the request streams with one
    /// registry lock acquisition. Returns the outputs whose requests are no
    /// longer tracked.
    pub fn send_outputs(
        &self,
        outputs: impl IntoIterator<Item = EngineCoreStreamOutput>,
    ) -> Vec<EngineCoreStreamOutput> {
        let mut registry = self.request_reg.lock();
        outputs.into_iter().filter_map(|output| registry.send_output(output)).collect()
    }

    /// Remove a batch of requests that have finished or aborted, returning
    /// their stream senders.
    pub fn finish_requests<'a>(
        &self,
        request_ids: impl IntoIterator<Item = &'a String>,
    ) -> Vec<OutputSender> {
        self.request_reg.lock().finish_many(request_ids)
    }

    /// Finalize client-initiated aborts by pushing a terminal `Abort` output
    /// down each request's stream and removing it from the registry. Returns
    /// the request ids that were still active. See [`RequestRegistry::abort_many`].
    pub fn abort_requests_locally<'a>(
        &self,
        request_ids: impl IntoIterator<Item = &'a String>,
    ) -> Vec<String> {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        self.request_reg.lock().abort_many(request_ids, timestamp)
    }

    /// Apply one scheduler stats update for the given engine to the local
    /// routing state. Returns `false` if the engine is unknown to the
    /// client.
    pub fn apply_scheduler_stats(&self, engine_index: u32, stats: &SchedulerStats) -> bool {
        self.request_reg.lock().apply_scheduler_stats(engine_index, stats)
    }

    /// Snapshot the adapter names of tracked LoRA requests as
    /// (running, waiting) sets.
    pub fn lora_adapter_states(&self) -> (BTreeSet<String>, BTreeSet<String>) {
        self.request_reg.lock().lora_adapter_states()
    }

    /// Close all active request streams and utility calls with the first
    /// persistent health error.
    pub fn close_registries(&self, error: Arc<Error>) {
        let persistent_error = self.record_health_error(error);
        self.publish_unhealthy();
        let request_senders = self.request_reg.lock().close();
        let utility_senders = self.utility_reg.lock().close();

        // Notify all ongoing requests that the client is closed.
        for sender in request_senders {
            sender.send_error(Error::Shared(persistent_error.clone()));
        }
        for sender in utility_senders {
            let _ = sender.send(Err(Error::Shared(persistent_error.clone())));
        }
    }

    /// Return the first persistent health error observed by the client, if any.
    pub fn health_error(&self) -> Option<Arc<Error>> {
        self.health_error.load_full()
    }

    /// Return whether the client still considers the engine healthy.
    pub fn is_healthy(&self) -> bool {
        self.health_error.load().is_none()
    }

    /// Subscribe to engine health changes. The current value is `true` while
    /// the client is healthy and changes permanently to `false` on failure.
    pub fn subscribe_health(&self) -> watch::Receiver<bool> {
        self.health_tx.subscribe()
    }

    pub fn readiness(&self) -> &Arc<Readiness> {
        &self.readiness
    }

    pub fn health_probes(&self) -> &HealthProbes {
        &self.health_probes
    }

    /// The runtime this client's tasks run on.
    pub fn runtime_handle(&self) -> &Handle {
        &self.handle
    }

    /// Call a typed utility method on every engine. See
    /// [`crate::EngineCoreClient::call_utility`].
    ///
    /// A control call passes its `recheck` guard, which the call holds until
    /// the engines reply.
    pub async fn call_utility<T, A>(
        self: &Arc<Self>,
        method: &str,
        args: A,
        recheck: Option<RecheckGuard>,
    ) -> Result<Vec<T>>
    where
        T: serde::de::DeserializeOwned,
        A: serde::Serialize + std::fmt::Debug,
    {
        self.call_utility_on(&self.engine_ids, method, args, recheck).await
    }

    /// [`Self::call_utility`] on the given engines only, returning one result
    /// per engine in the given order.
    pub async fn call_utility_on<T, A>(
        self: &Arc<Self>,
        engine_ids: &[EngineId],
        method: &str,
        args: A,
        recheck: Option<RecheckGuard>,
    ) -> Result<Vec<T>>
    where
        T: serde::de::DeserializeOwned,
        A: serde::Serialize + std::fmt::Debug,
    {
        trace!(
            method,
            client_index = self.client_index,
            engine_count = engine_ids.len(),
            "sending utility request"
        );

        let mut call_ids = Vec::with_capacity(engine_ids.len());
        let mut calls = Vec::with_capacity(engine_ids.len());
        let prepared = engine_ids.iter().try_for_each(|engine_id| {
            let (call_id, rx) = self.allocate_and_register_utility_call()?;
            call_ids.push(call_id);
            let request = EngineCoreUtilityRequest::new(self.client_index, call_id, method, &args)?;
            let payload = Bytes::from(encode_msgpack(&request)?);
            calls.push((engine_id.clone(), call_id, rx, payload));
            Ok(())
        });
        if let Err(error) = prepared {
            self.unregister_utility_calls(call_ids);
            return Err(error);
        }

        // The engines execute a sent request whatever happens to the caller,
        // so the call runs to completion in a task of its own on this client's
        // runtime, and dropping this future only stops waiting for it.
        let inner = self.clone();
        let method_name = method.to_string();
        let call = self.handle.spawn(async move {
            let _recheck = recheck;
            let outputs = join_all(calls.into_iter().map(|(engine_id, call_id, rx, payload)| {
                let mut input_send = inner.input_send.clone();
                let method_name = &method_name;
                async move {
                    transport::send_message(
                        &mut input_send,
                        &engine_id,
                        EngineCoreRequestType::Utility.to_frame(),
                        payload,
                        Vec::new(),
                    )
                    .await?;
                    rx.await.map_err(|_| Error::UtilityCallClosed {
                        method: method_name.clone(),
                        call_id,
                    })?
                }
            }))
            .await;
            // A request that failed to send leaves its waiter without a reply.
            inner.unregister_utility_calls(call_ids);
            outputs
        });
        let outputs = match call.await {
            Ok(outputs) => outputs,
            Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
            Err(_) => {
                return Err(client_closed!(
                    "engine-core client shut down during utility call `{method}`"
                ));
            }
        };
        outputs.into_iter().map(|output| output?.into_typed_result(method)).collect()
    }

    /// Ask every engine whether it can accept and process new requests.
    pub async fn is_inference_ready(self: &Arc<Self>) -> Result<bool> {
        let ready: Vec<bool> = self.call_utility("is_inference_ready", (), None).await?;
        Ok(ready.into_iter().all(|ready| ready))
    }

    /// Resolve one utility output to the waiting caller. Returns `true` if a
    /// waiting caller existed.
    pub fn resolve_utility_output(&self, output: UtilityOutput) -> bool {
        let Some(call_id) = output.call_id.as_u64() else {
            // Currently, all utility call issued by the client should have unsigned call IDs.
            return false;
        };

        match self.utility_reg.lock().resolve(&call_id) {
            Some(sender) => {
                sender.send(Ok(output)).unwrap_or_default();
                true
            }
            None => false,
        }
    }

    /// Send the given message to the engine. The request should be first
    /// registered via `register_request()` to ensure the request stream is
    /// tracked.
    pub async fn send_to_engine<T>(
        &self,
        engine_id: &EngineId,
        request_type: EngineCoreRequestType,
        payload: &T,
    ) -> Result<()>
    where
        T: serde::Serialize + std::fmt::Debug,
    {
        let payload = Bytes::from(encode_msgpack(payload)?);
        self.send_encoded_to_engine(engine_id, request_type, payload, Vec::new()).await
    }

    /// Send an add request, moving large tensor buffers into auxiliary frames.
    pub async fn send_request_to_engine(
        &self,
        engine_id: &EngineId,
        mut payload: EngineCoreRequest,
        stream: EngineCoreOutputStream,
    ) -> Result<EngineCoreOutputStream> {
        let aux_frames = payload.extract_aux_frames(self.msgpack_zero_copy_threshold);
        let payload = Bytes::from(encode_msgpack(&payload)?);
        let mut input_send = self.input_send.clone();
        let engine_id = engine_id.clone();

        self.handle
            .spawn(async move {
                // If the caller cancels, dropping the stream must enqueue Abort
                // after Add, not while this detached send is still pending.
                transport::send_message(
                    &mut input_send,
                    &engine_id,
                    EngineCoreRequestType::Add.to_frame(),
                    payload,
                    aux_frames,
                )
                .await?;
                Ok(stream)
            })
            .await?
    }

    async fn send_encoded_to_engine(
        &self,
        engine_id: &EngineId,
        request_type: EngineCoreRequestType,
        payload: Bytes,
        aux_frames: Vec<Bytes>,
    ) -> Result<()> {
        let mut input_send = self.input_send.clone();
        let engine_id = engine_id.clone();

        self.handle
            .spawn(async move {
                transport::send_message(
                    &mut input_send,
                    &engine_id,
                    request_type.to_frame(),
                    payload,
                    aux_frames,
                )
                .await
            })
            .await?
    }

    /// Handle an abort request by sending the abort message to the engine.
    pub async fn do_abort_requests(
        &self,
        engine_id: &EngineId,
        request_ids: &[String],
    ) -> Result<()> {
        self.send_to_engine(engine_id, EngineCoreRequestType::Abort, &request_ids).await
    }

    /// Shut down by closing all active request streams and utility calls with a
    /// sticky client closed error.
    pub fn shutdown(&self) {
        self.close_registries(Arc::new(client_closed!("engine-core client shut down")));
    }

    /// Remove the request from the active registry for auto-abort and return
    /// the engine that the request was originally routed to, if it is still
    /// active.
    pub fn take_auto_abort_target(&self, request_id: &str) -> Option<EngineId> {
        let mut registry = self.request_reg.lock();
        let (_, engine_id) = registry.remove(request_id)?;
        if registry.is_closed() {
            return None;
        }
        Some(engine_id)
    }

    /// Publish the first persistent health error and return the sticky error
    /// recorded for this client. Later failures do not overwrite the first
    /// one so `/health` and post-close callers observe a stable cause.
    fn record_health_error(&self, error: Arc<Error>) -> Arc<Error> {
        if let Some(existing) = self.health_error.load_full() {
            return existing;
        }
        self.health_error
            .rcu(|current| current.clone().unwrap_or_else(|| error.clone()));
        self.health_error
            .load_full()
            .expect("health error must be recorded before registries close")
    }

    /// Publish the sticky healthy-to-unhealthy transition.
    fn publish_unhealthy(&self) {
        self.health_tx.send_if_modified(|healthy| std::mem::replace(healthy, false));
    }

    /// Assert there is a recorded health error and return a `Shared` variant
    /// wrapping it for error returns when the client is already closed.
    fn closed_error(&self) -> Error {
        Error::Shared(self.health_error.load_full().expect(
            "closed registry must have a recorded health error before rejecting new operations",
        ))
    }
}

/// Leading prompt tokens the engine may read from its prefix cache for `req`
/// (`None` = no limit); pooling params are opaque here, so pooling reads none.
/// Mirrors `Request.get_prefix_cache_hit_limit` in `vllm/v1/request.py`.
fn prefix_cache_hit_limit(req: &EngineCoreRequest) -> Option<u64> {
    let Some(params) = &req.sampling_params else {
        return req.pooling_params.as_ref().map(|_| 0);
    };
    let scores_prompt =
        params.prompt_logprobs.is_some() || params.prompt_logprob_token_ids.is_some();
    // Unset, it defaults as the engine's `SamplingParams` does on decode.
    if params.skip_reading_prefix_cache.unwrap_or(scores_prompt) {
        Some(0)
    } else if scores_prompt {
        Some(params.prompt_logprob_start.map_or(0, u64::from))
    } else {
        None
    }
}

/// Background loop that listens for request IDs to abort and sends abort
/// messages to the engine. This is used to implement the auto-abort behavior
/// when a request stream is dropped without being properly terminated.
pub(crate) async fn run_abort_loop(
    inner: Arc<ClientInner>,
    mut abort_rx: mpsc::UnboundedReceiver<AbortRequest>,
) {
    // Coalesce bursts of auto-aborts into a single Abort message per engine.
    // A dropped-stream storm (e.g. many clients disconnecting at once under
    // high concurrency) would otherwise issue one engine round-trip per
    // request. `recv_many` returns as soon as at least one item is ready, so a
    // lone abort is still forwarded promptly.
    const MAX_DRAIN: usize = 1024;
    let mut batch: Vec<AbortRequest> = Vec::new();

    while abort_rx.recv_many(&mut batch, MAX_DRAIN).await > 0 {
        let mut by_engine: BTreeMap<EngineId, Vec<String>> = BTreeMap::new();

        for AbortRequest { request_id, cause } in batch.drain(..) {
            let Some(engine_id) = inner.take_auto_abort_target(&request_id) else {
                debug!(request_id, "skip auto-abort for inactive request");
                continue;
            };

            match cause {
                AbortCause::DroppedStream => {
                    info!(request_id, "auto-aborting request due to dropped stream")
                }
                AbortCause::StopStringMatched => {
                    debug!(
                        request_id,
                        "auto-aborting request due to stop string matched"
                    )
                }
            }

            by_engine.entry(engine_id).or_default().push(request_id);
        }

        for (engine_id, request_ids) in by_engine {
            if let Err(error) = inner.do_abort_requests(&engine_id, &request_ids).await {
                warn!(
                    ?engine_id,
                    ?request_ids,
                    error = %error.as_report(),
                    "failed to auto-abort request streams"
                );
            }
        }
    }
}

/// Number of tokens one output accounts for in `vllm:iteration_tokens_total`.
fn output_iteration_tokens(output: &EngineCoreOutput) -> u64 {
    let mut tokens = output.new_token_ids.len() as u64;
    if let Some(prefill) = &output.prefill_stats {
        // The engine emits prefill_stats once, on the first output.
        tokens += u64::from(prefill.num_computed_tokens);
    }
    tokens
}

/// Background loop that listens for engine-core outputs and dispatches them to
/// the corresponding request streams based on their `request_id`.
pub(crate) async fn run_output_dispatcher_loop(
    inner: Arc<ClientInner>,
    mut output_rx: mpsc::Receiver<Result<EngineCoreOutputs>>,
) {
    // LoRA phases come from request lifecycle events, which engines only emit
    // when they record stats.
    let mut lora_info = inner.engine_stats_enabled.then(|| LoraInfoExporter::new(inner.max_loras));

    let result: Result<()> = async {
        loop {
            let outputs = match output_rx.recv().await {
                Some(outputs) => outputs,
                None => Err(dispatcher_closed!(
                    "engine-core output dispatcher channel closed"
                )),
            }?;

            match outputs {
                EngineCoreOutputs::RequestBatch(batch) => {
                    let has_outputs = !batch.outputs.is_empty();
                    let mut iteration_tokens: u64 =
                        batch.outputs.iter().map(output_iteration_tokens).sum();
                    let (engine_index, timestamp, weight_version) =
                        (batch.engine_index, batch.timestamp, batch.weight_version);
                    let outputs = batch.outputs.into_iter().map(|output| EngineCoreStreamOutput {
                        engine_index,
                        timestamp,
                        weight_version: weight_version.clone(),
                        output,
                    });
                    for output in inner.send_outputs(outputs) {
                        debug!(
                            request_id = output.request_id,
                            "dropping output for inactive request"
                        );
                        iteration_tokens -= output_iteration_tokens(&output);
                    }

                    if has_outputs
                        && let Some(handles) = inner.iteration_metrics.get(&batch.engine_index)
                    {
                        handles.iteration_tokens_total.observe(iteration_tokens as f64);
                    }

                    // The sender for normally-finished requests should have already been removed
                    // from the registry when their final output was dispatched
                    // above. This serves as a safety net to capture any
                    // requests marked as finished by the engine.
                    if let Some(finished_requests) = batch.finished_requests.as_ref() {
                        for request_id in finished_requests {
                            trace!(request_id, "request completed via finished_requests");
                        }
                        drop(inner.finish_requests(finished_requests));
                    }

                    if let Some(scheduler_stats) = batch.scheduler_stats.as_ref() {
                        if !inner.apply_scheduler_stats(batch.engine_index, scheduler_stats) {
                            debug!(
                                engine_index = batch.engine_index,
                                "dropping scheduler stats for unknown engine"
                            );
                        }
                        if let Some(recorder) = &inner.scheduler_stats_recorder {
                            recorder.record(batch.engine_index, scheduler_stats);
                        }
                    }

                    // The engine's scheduler stats never carry adapter names;
                    // the gauge is derived from the registry's frontend-side
                    // request tracking instead.
                    if let Some(lora_info) = &mut lora_info {
                        let (running, waiting) = inner.lora_adapter_states();
                        lora_info.update(&METRICS.scheduler, running, waiting);
                    }
                }
                EngineCoreOutputs::Utility(utility) => {
                    let call_id = utility.output.call_id;
                    if inner.resolve_utility_output(utility.output) {
                        trace!(
                            %call_id,
                            engine_index = utility.engine_index,
                            "resolved utility output"
                        );
                    } else {
                        warn!(
                            %call_id,
                            engine_index = utility.engine_index,
                            "dropping output for unexpected utility call"
                        );
                    }
                }
                other => {
                    Err::<(), _>(unexpected_dispatcher_output!(
                        "received unexpected output on main dispatcher path: {other:?}"
                    ))?;
                }
            }
        }
    }
    .await;
    let Err(error) = result else { return };

    warn!(error = %error.as_report(), "output dispatcher exiting with error");
    inner.close_registries(Arc::new(error));
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::runtime::Builder;
    use tokio::time::timeout;
    use zeromq::{DealerSocket, RouterSocket, Socket, SocketRecv, SocketSend};

    use super::*;
    use crate::client::output_channel::output_channel;
    use crate::mock_engine::default_ready_response;
    use crate::protocol::multimodal::{MmFeatureSpec, MmModality, PlaceholderRange};
    use crate::protocol::sampling::EngineCoreSamplingParams;
    use crate::protocol::tensor::WireNdArray;

    async fn test_inner() -> ClientInner {
        let mut socket = RouterSocket::new();
        socket.bind("tcp://127.0.0.1:0").await.unwrap();
        let (send, _) = socket.split();
        ClientInner::new(
            send,
            Handle::current(),
            "test-model".to_string(),
            0,
            true,
            DataParallelLbPolicy::Load,
            &[ConnectedEngine {
                engine_id: EngineId::from(b"engine-0"),
                ready_response: default_ready_response(),
            }],
        )
    }

    /// A client of two engines balancing with `policy`.
    async fn two_engine_inner(policy: DataParallelLbPolicy) -> ClientInner {
        let mut socket = RouterSocket::new();
        socket.bind("tcp://127.0.0.1:0").await.unwrap();
        let (send, _) = socket.split();
        let engines: Vec<ConnectedEngine> = (0..2u16)
            .map(|rank| ConnectedEngine {
                engine_id: EngineId::from_engine_index(rank),
                ready_response: default_ready_response(),
            })
            .collect();
        ClientInner::new(
            send,
            Handle::current(),
            "test-model".to_string(),
            0,
            true,
            policy,
            &engines,
        )
    }

    /// Prompt of `len` tokens of `session`: a unique first token, then
    /// content that later turns extend.
    fn turn(request_id: &str, session: u32, len: u32) -> EngineCoreRequest {
        let tokens: Vec<u32> = (0..len)
            .map(|i| {
                if i == 0 {
                    1_000_000 + session
                } else {
                    (i * 7919 + session) % 150_000
                }
            })
            .collect();
        EngineCoreRequest {
            request_id: request_id.to_string(),
            prompt_token_ids: Some(tokens.into()),
            sampling_params: Some(EngineCoreSamplingParams::for_test()),
            ..Default::default()
        }
    }

    /// `req` with one image of hash `identifier` whose placeholder tokens
    /// take prompt positions `offset..offset + length`.
    fn with_image(
        mut req: EngineCoreRequest,
        identifier: &str,
        offset: usize,
        length: usize,
    ) -> EngineCoreRequest {
        req.mm_features = Some(vec![MmFeatureSpec {
            data: None,
            modality: MmModality::Image,
            identifier: identifier.to_string(),
            mm_position: PlaceholderRange {
                offset,
                length,
                is_embed: None,
            },
            mm_hash: None,
            is_metadata_only: false,
        }]);
        req
    }

    #[tokio::test]
    async fn prefix_affinity_keys_come_from_the_request() {
        // Load balancing computes no keys.
        let load = two_engine_inner(DataParallelLbPolicy::Load).await;
        assert_eq!(load.affinity_keys(&turn("t", 1, 600)), None);
        let inner = two_engine_inner(DataParallelLbPolicy::PrefixAffinity).await;
        // The prompt's blocks, seeded with the cache salt and LoRA name.
        let text = turn("t", 1, 600);
        let tokens = text.prompt_token_ids.as_ref().unwrap().to_u32_vec().unwrap();
        let text_keys = prompt_keys(&tokens, &[b"", b""], &[], BLOCK_TOKENS);
        assert_eq!(inner.affinity_keys(&text), Some(text_keys.clone()));
        let salted = EngineCoreRequest {
            cache_salt: Some("salt".to_string()),
            ..turn("s", 1, 600)
        };
        let salted_keys = prompt_keys(&tokens, &[b"salt", b""], &[], BLOCK_TOKENS);
        assert_eq!(inner.affinity_keys(&salted), Some(salted_keys));
        // Each image's hash and placeholder position: the same text and
        // layout with two images share no key from the placeholder's block.
        let a1 = with_image(turn("a1", 1, 600), "image-a", 16, 300);
        let b1 = with_image(turn("b1", 1, 600), "image-b", 16, 300);
        let image_a = MmItem {
            hash: b"image-a",
            offset: 16,
            length: 300,
        };
        let keys_a = inner.affinity_keys(&a1).unwrap();
        assert_eq!(
            keys_a,
            prompt_keys(&tokens, &[b"", b""], &[image_a], BLOCK_TOKENS)
        );
        let keys_b = inner.affinity_keys(&b1).unwrap();
        assert_eq!((keys_a.keys.len(), keys_b.keys.len()), (2, 2));
        assert!(keys_a.keys.iter().all(|k| !keys_b.keys.contains(k)));
        assert!(keys_a.keys.iter().all(|k| !text_keys.keys.contains(k)));
        // An item without a hash gives no keys: the request is placed as a
        // new session.
        let keys = inner.affinity_keys(&with_image(turn("c", 1, 600), "", 300, 100)).unwrap();
        assert_eq!((keys.keys.len(), keys.prompt_tokens), (0, 600));
        // The prefix-cache hit limit of the request.
        let mut scored = turn("p", 1, 600);
        let params = scored.sampling_params.as_mut().unwrap();
        params.prompt_logprobs = Some(0);
        params.prompt_logprob_start = Some(300);
        params.skip_reading_prefix_cache = Some(false);
        let limited = AffinityKeys {
            prefix_cache_hit_limit: Some(300),
            ..text_keys
        };
        assert_eq!(inner.affinity_keys(&scored), Some(limited));
    }

    #[test]
    fn prefix_cache_hit_limit_follows_the_engine() {
        // (prompt_logprobs, prompt_logprob_token_ids set, prompt_logprob_start,
        // skip_reading_prefix_cache) -> limit. Prompt logprobs skip cache
        // reads unless the request asks for them, and then read up to the
        // first scored row.
        let cases = [
            (None, false, None, None, None),
            (None, false, None, Some(true), Some(0)),
            (None, false, None, Some(false), None),
            (Some(0), false, None, None, Some(0)),
            (None, true, None, None, Some(0)),
            (Some(5), false, Some(300), None, Some(0)),
            (Some(5), false, Some(300), Some(false), Some(300)),
            (Some(5), false, None, Some(false), Some(0)),
        ];
        for (logprobs, token_ids, start, skip, want) in cases {
            let mut params = EngineCoreSamplingParams::for_test();
            params.prompt_logprobs = logprobs;
            params.prompt_logprob_token_ids =
                token_ids.then(|| WireNdArray::from_i32(vec![1, 1], vec![5]).unwrap());
            params.prompt_logprob_start = start;
            params.skip_reading_prefix_cache = skip;
            let req = EngineCoreRequest {
                sampling_params: Some(params),
                ..Default::default()
            };
            let case = (logprobs, token_ids, start, skip);
            assert_eq!(prefix_cache_hit_limit(&req), want, "{case:?}");
        }
        assert_eq!(prefix_cache_hit_limit(&EngineCoreRequest::default()), None);
        let pooling = EngineCoreRequest {
            pooling_params: Some(rmpv::Value::Map(Vec::new())),
            ..Default::default()
        };
        assert_eq!(prefix_cache_hit_limit(&pooling), Some(0));
    }

    #[test]
    fn cancelling_add_defers_abort_until_send_completes() {
        let runtime = Builder::new_current_thread().enable_all().build().unwrap();
        let send_runtime = Builder::new_current_thread().enable_all().build().unwrap();
        runtime.block_on(async {
            let mut router = RouterSocket::new();
            let endpoint = router.bind("tcp://127.0.0.1:0").await.unwrap();
            let mut dealer = DealerSocket::new();
            dealer.connect(&endpoint.to_string()).await.unwrap();
            dealer.send("ready".into()).await.unwrap();
            let ready = router.recv().await.unwrap().into_vec();
            let engine_id = EngineId::from(ready[0].to_vec());
            let (input_send, _) = router.split();
            let inner = ClientInner::new(
                input_send,
                send_runtime.handle().clone(),
                "test-model".to_string(),
                0,
                false,
                DataParallelLbPolicy::Load,
                &[ConnectedEngine {
                    engine_id: engine_id.clone(),
                    ready_response: default_ready_response(),
                }],
            );
            let (abort_tx, mut abort_rx) = mpsc::unbounded_channel();
            let (_output_tx, output_rx) = output_channel(NonZeroU32::MIN);
            let stream = EngineCoreOutputStream::new("req-1".to_string(), 0, abort_tx, output_rx);
            let request = EngineCoreRequest {
                request_id: "req-1".to_string(),
                prompt_token_ids: Some(vec![1].into()),
                sampling_params: Some(EngineCoreSamplingParams::for_test()),
                ..Default::default()
            };
            let mut send = Box::pin(inner.send_request_to_engine(&engine_id, request, stream));

            // The send runtime is not running yet, so cancellation happens
            // after spawning the send but before Add can enter the socket queue.
            assert!(futures::poll!(send.as_mut()).is_pending());
            drop(send);
            assert!(matches!(
                abort_rx.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));

            let abort = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        send_runtime.block_on(async {
                            timeout(Duration::from_secs(5), abort_rx.recv()).await.unwrap().unwrap()
                        })
                    })
                    .join()
                    .unwrap()
            });
            assert_eq!(abort.request_id, "req-1");
            let add = timeout(Duration::from_secs(5), dealer.recv())
                .await
                .unwrap()
                .unwrap()
                .into_vec();
            assert_eq!(add[0], EngineCoreRequestType::Add.to_frame());
            let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
            assert_eq!(request.request_id, abort.request_id);
        });
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn close_registries_records_first_health_error_only() {
        let inner = test_inner().await;
        let mut health = inner.subscribe_health();
        assert!(*health.borrow());

        inner.close_registries(Arc::new(Error::EngineCoreDead));
        health.changed().await.expect("health sender remains open");
        assert!(!inner.is_healthy());
        assert!(!*health.borrow());
        assert!(matches!(
            inner.health_error().as_deref(),
            Some(Error::EngineCoreDead)
        ));
        assert!(!*inner.subscribe_health().borrow());

        inner.close_registries(Arc::new(client_closed!("shutdown")));
        assert!(matches!(
            inner.health_error().as_deref(),
            Some(Error::EngineCoreDead)
        ));
    }
}
