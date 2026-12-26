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
use serde_json::{Map as JsonMap, Value as JsonValue};
use thiserror_ext::AsReport as _;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, watch};
use tracing::{debug, error, info, trace, warn};
use vllm_metrics::{LoraInfoExporter, METRICS};
use zeromq::RouterSendHalf;

use crate::client::health::HealthProbes;
use crate::client::readiness::{Readiness, RecheckGuard};
use crate::client::state::{
    OutputReceiver, OutputSender, RequestObserver, RequestRegistry, UtilityReceiver,
    UtilityRegistry,
};
use crate::client::stream::{EngineCoreOutputStream, EngineCoreStreamOutput};
use crate::client::{AbortCause, AbortRequest};
use crate::error::{client_closed, dispatcher_closed, unexpected_dispatcher_output};
use crate::metrics::{
    EngineLoadReport, EngineSleepState, IterationMetricHandles, SchedulerStatsRecorder,
};
use crate::protocol::fault_tolerance::{
    FT_STATUS_CALL_ID, FT_UTILITY_METHOD, FaultToleranceRequest, FaultToleranceResult,
    FaultToleranceStatusResponse,
};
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
    utility_reg: Mutex<UtilityRegistry>,
    health_error: ArcSwapOption<Error>,
    health_tx: watch::Sender<bool>,
    /// Whether the engines can accept and process new requests, maintained
    /// around the control calls this client sends.
    readiness: Arc<Readiness>,
    /// Whether fault tolerance is enabled for this client.
    enable_fault_tolerance: bool,
    /// Primary managed engine rank used for fault-tolerance status and recovery.
    ft_primary_rank: u32,
    /// Locally-cached fault-tolerance status per managed engine rank, updated
    /// from unsolicited `FT_STATUS_CALL_ID` pushes and recovery transitions.
    ft_engine_status: Mutex<BTreeMap<u32, JsonMap<String, JsonValue>>>,
    /// Watch channel publishing the latest fault-tolerance status snapshot on
    /// every status push or recovery state transition.
    ft_status_tx: watch::Sender<FaultToleranceStatusResponse>,
    // TODO: consider merging into `readiness`: both ask the engines whether
    // they can serve (`is_inference_ready` versus a `check_health_generate`
    // probe) and track the same control-call epochs.
    /// Generation readiness probes, one in flight per engine at most.
    health_probes: HealthProbes,
}

impl ClientInner {
    /// Create a new instance with the given input send half after the startup
    /// handshake completes.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_send: RouterSendHalf,
        handle: Handle,
        model_name: String,
        client_index: u32,
        engine_stats_enabled: bool,
        enable_fault_tolerance: bool,
        engine_start_index: u32,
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
        let engine_ranks: Vec<u32> = engines
            .iter()
            .enumerate()
            .map(|(offset, engine)| {
                engine.engine_id.engine_index().unwrap_or(engine_start_index + offset as u32)
            })
            .collect();
        let ft_primary_rank = engine_ranks.first().copied().unwrap_or(engine_start_index);
        let mut initial_ft_status = BTreeMap::new();
        if enable_fault_tolerance {
            for &rank in &engine_ranks {
                initial_ft_status.insert(rank, default_healthy_ft_status(rank));
            }
        }
        let initial_ft_snapshot = FaultToleranceStatusResponse {
            schema_version: 1,
            total_engines: engines.len(),
            engines: initial_ft_status.values().cloned().collect(),
        };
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
            request_reg: Mutex::new(RequestRegistry::new(engines)),
            utility_reg: Mutex::new(UtilityRegistry::default()),
            health_error: ArcSwapOption::empty(),
            health_tx: watch::Sender::new(true),
            readiness: Arc::new(Readiness::new()),
            enable_fault_tolerance,
            ft_primary_rank,
            ft_engine_status: Mutex::new(initial_ft_status),
            ft_status_tx: watch::Sender::new(initial_ft_snapshot),
            health_probes: HealthProbes::new(engines),
        }
    }

    /// Get the model name associated with this client used for metrics
    /// labeling.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// The engines' combined latest load report, `None` when engines do not
    /// record stats or none has sent them yet.
    pub fn load_report(&self) -> Option<EngineLoadReport> {
        (self.scheduler_stats_recorder.as_ref()).and_then(SchedulerStatsRecorder::load_report)
    }

    /// Record a completed sleep or wake transition in
    /// `vllm:engine_sleep_state`, exported only when engines record stats.
    pub fn record_sleep_state(&self, state: EngineSleepState) {
        if let Some(recorder) = &self.scheduler_stats_recorder {
            recorder.record_sleep_state(state);
        }
    }

    /// Register a newly added request. Return the selected engine id and the
    /// per-request output channel bound to its `request_id`.
    ///
    /// When `data_parallel_rank` is provided, the request is routed to that
    /// specific engine rank, bypassing load balancing. `lora_name` is the
    /// request's LoRA adapter, tracked for `vllm:lora_requests_info`.
    pub fn register_request(
        &self,
        request_id: String,
        lora_name: Option<String>,
        data_parallel_rank: Option<u32>,
        stream_interval: NonZeroU32,
        observer: Option<Box<dyn RequestObserver>>,
    ) -> Result<(EngineId, OutputReceiver)> {
        let mut registry = self.request_reg.lock();
        if registry.is_closed() {
            return Err(self.closed_error());
        }
        let registered = registry.register(
            request_id.clone(),
            lora_name,
            data_parallel_rank,
            stream_interval,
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

    pub fn fault_tolerance_enabled(&self) -> bool {
        self.enable_fault_tolerance
    }

    fn build_ft_status_snapshot(
        &self,
        status_map: &BTreeMap<u32, JsonMap<String, JsonValue>>,
    ) -> FaultToleranceStatusResponse {
        FaultToleranceStatusResponse {
            schema_version: 1,
            total_engines: self.engine_ids.len(),
            engines: status_map.values().cloned().collect(),
        }
    }

    /// Cached fault-tolerance status entry of the primary managed engine.
    pub fn fault_tolerance_engine_status(&self) -> Option<JsonMap<String, JsonValue>> {
        self.ft_engine_status.lock().get(&self.ft_primary_rank).cloned()
    }

    /// Return whether fault tolerance is enabled and the primary managed engine
    /// is currently not in `"healthy"` status.
    pub fn is_faulted(&self) -> bool {
        if !self.enable_fault_tolerance {
            return false;
        }
        self.ft_engine_status
            .lock()
            .get(&self.ft_primary_rank)
            .and_then(|entry| entry.get("status"))
            .and_then(JsonValue::as_str)
            != Some("healthy")
    }

    /// Return the current `/v1/fault_tolerance/status` payload.
    pub fn fault_tolerance_status(&self) -> FaultToleranceStatusResponse {
        let guard = self.ft_engine_status.lock();
        self.build_ft_status_snapshot(&guard)
    }

    /// Subscribe to fault-tolerance status changes (pushes and recovery state
    /// transitions).
    pub fn subscribe_fault_tolerance_status(
        &self,
    ) -> watch::Receiver<FaultToleranceStatusResponse> {
        self.ft_status_tx.subscribe()
    }

    /// Apply an unsolicited `FT_STATUS_CALL_ID` utility push from an engine.
    pub fn handle_ft_status_push(&self, engine_index: u32, output: UtilityOutput) {
        match output
            .into_typed_result::<Option<JsonMap<String, JsonValue>>>("fault_tolerance_status")
        {
            Ok(Some(status)) => {
                let healthy = status.get("status").and_then(JsonValue::as_str) == Some("healthy");
                let snapshot = {
                    let mut guard = self.ft_engine_status.lock();
                    guard.insert(engine_index, status);
                    self.build_ft_status_snapshot(&guard)
                };
                // Withdraw gRPC readiness while the engine is not healthy, so
                // load balancers stop routing to it; liveness is unaffected.
                if self.enable_fault_tolerance && engine_index == self.ft_primary_rank {
                    self.readiness.set_faulted(!healthy);
                }
                self.ft_status_tx.send_replace(snapshot);
                trace!(engine_index, "updated cached fault-tolerance engine status");
            }
            Ok(None) => {
                trace!(engine_index, "ignoring empty fault-tolerance status push");
            }
            Err(error) => {
                warn!(
                    engine_index,
                    error = %error.as_report(),
                    "failed to decode fault-tolerance status push"
                );
            }
        }
    }

    /// Validate and prepare a fault-tolerance instruction before RPC dispatch.
    ///
    /// For recovery instructions (`retry`, `scale_down`), transitions the
    /// primary engine into `"recovering"` state unless another recovery is
    /// already in progress. For `pause`, requires the engine to be `"healthy"`
    /// and leaves `ft_state` / `ft_error` untouched.
    pub fn try_begin_fault_recovery(
        &self,
        ft_request: &FaultToleranceRequest,
    ) -> std::result::Result<(), FaultToleranceResult> {
        let is_pause = ft_request.instruction == "pause";
        let snapshot = {
            let mut guard = self.ft_engine_status.lock();
            let entry = guard
                .entry(self.ft_primary_rank)
                .or_insert_with(|| default_healthy_ft_status(self.ft_primary_rank));
            if is_pause {
                let current_status =
                    entry.get("status").and_then(JsonValue::as_str).unwrap_or("healthy");
                if current_status != "healthy" {
                    return Err(FaultToleranceResult {
                        request_id: ft_request.request_id.clone(),
                        success: false,
                        reason: Some(format!(
                            "cannot pause: status is {}",
                            current_status.to_ascii_uppercase()
                        )),
                    });
                }
            }
            if entry.get("ft_state").and_then(JsonValue::as_str) == Some("recovering") {
                return Err(FaultToleranceResult {
                    request_id: ft_request.request_id.clone(),
                    success: false,
                    reason: Some("another recovery is in progress".to_string()),
                });
            }
            if is_pause {
                None
            } else {
                entry.insert(
                    "ft_state".to_string(),
                    JsonValue::String("recovering".to_string()),
                );
                entry.insert(
                    "last_ft_request_id".to_string(),
                    JsonValue::String(ft_request.request_id.clone()),
                );
                entry.remove("ft_error");
                Some(self.build_ft_status_snapshot(&guard))
            }
        };
        if let Some(snapshot) = snapshot {
            self.ft_status_tx.send_replace(snapshot);
        }
        Ok(())
    }

    /// Execute the `handle_fault_tolerance` utility RPC after
    /// [`Self::try_begin_fault_recovery`] succeeded, and record failure state
    /// if a recovery instruction did not succeed.
    pub async fn execute_fault_recovery(
        self: &Arc<Self>,
        ft_request: FaultToleranceRequest,
    ) -> FaultToleranceResult {
        let is_pause = ft_request.instruction == "pause";
        let result = match self
            .call_utility::<FaultToleranceResult, _>(FT_UTILITY_METHOD, (&ft_request,), None)
            .await
        {
            Ok(mut results) => results.pop().unwrap_or_else(|| FaultToleranceResult {
                request_id: ft_request.request_id.clone(),
                success: false,
                reason: Some("engine returned no fault-tolerance result".to_string()),
            }),
            Err(error) => FaultToleranceResult {
                request_id: ft_request.request_id.clone(),
                success: false,
                reason: Some(error.to_report_string()),
            },
        };

        if !result.success && !is_pause {
            // Status pushes replace the cached entry; re-read before recording.
            let snapshot = {
                let mut guard = self.ft_engine_status.lock();
                let entry = guard
                    .entry(self.ft_primary_rank)
                    .or_insert_with(|| default_healthy_ft_status(self.ft_primary_rank));
                entry.insert(
                    "ft_state".to_string(),
                    JsonValue::String("failed".to_string()),
                );
                entry.insert(
                    "last_ft_request_id".to_string(),
                    JsonValue::String(result.request_id.clone()),
                );
                entry.insert(
                    "ft_error".to_string(),
                    match &result.reason {
                        Some(reason) => JsonValue::String(reason.clone()),
                        None => JsonValue::Null,
                    },
                );
                self.build_ft_status_snapshot(&guard)
            };
            self.ft_status_tx.send_replace(snapshot);
        }

        result
    }

    /// Run a fault-tolerance recovery instruction to completion, matching
    /// Python's `AsyncMPClient.handle_fault`.
    pub async fn handle_fault(
        self: &Arc<Self>,
        ft_request: FaultToleranceRequest,
    ) -> FaultToleranceResult {
        if let Err(rejected) = self.try_begin_fault_recovery(&ft_request) {
            return rejected;
        }
        self.execute_fault_recovery(ft_request).await
    }

    /// Dispatch a fault-tolerance recovery instruction in the background on the
    /// client's runtime so HTTP callers can return `202 Accepted` immediately.
    ///
    /// Transitions `ft_state` to `"recovering"` synchronously before returning
    /// so immediate status polls observe `"recovering"` without a scheduling
    /// race and concurrent requests are rejected deterministically.
    pub fn spawn_handle_fault(self: &Arc<Self>, ft_request: FaultToleranceRequest) {
        if let Err(rejected) = self.try_begin_fault_recovery(&ft_request) {
            error!(
                request_id = %ft_request.request_id,
                reason = rejected.reason.as_deref().unwrap_or("unknown"),
                "[FT] Recovery failed"
            );
            return;
        }
        let inner = self.clone();
        self.handle.spawn(async move {
            let request_id = ft_request.request_id.clone();
            let result = inner.execute_fault_recovery(ft_request).await;
            if !result.success {
                error!(
                    request_id = %request_id,
                    reason = result.reason.as_deref().unwrap_or("unknown"),
                    "[FT] Recovery failed"
                );
            }
        });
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
                    if call_id.as_i64() == Some(FT_STATUS_CALL_ID) {
                        inner.handle_ft_status_push(utility.engine_index, utility.output);
                    } else if inner.resolve_utility_output(utility.output) {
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

fn default_healthy_ft_status(rank: u32) -> JsonMap<String, JsonValue> {
    let mut entry = JsonMap::new();
    entry.insert("id".to_string(), JsonValue::from(rank));
    entry.insert(
        "status".to_string(),
        JsonValue::String("healthy".to_string()),
    );
    entry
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
    use crate::protocol::sampling::EngineCoreSamplingParams;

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
            false,
            0,
            &[ConnectedEngine {
                engine_id: EngineId::from(b"engine-0"),
                ready_response: default_ready_response(),
            }],
        )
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
                false,
                0,
                &[ConnectedEngine {
                    engine_id: engine_id.clone(),
                    ready_response: default_ready_response(),
                }],
            );
            let (abort_tx, mut abort_rx) = mpsc::unbounded_channel();
            let (_output_tx, output_rx) = output_channel(NonZeroU32::MIN);
            let stream =
                EngineCoreOutputStream::new("req-1".to_string(), 0, None, abort_tx, output_rx);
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
