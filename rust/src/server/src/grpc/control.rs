// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value as JsonValue;
use thiserror_ext::AsReport as _;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;
use tonic::{Code, Request, Response, Status};
use vllm_engine_core_client::EngineLoadSnapshot;
use vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse;
use vllm_engine_core_client::protocol::utility::{PauseMode as EnginePauseMode, SleepLevel};
use vllm_engine_core_client::{EngineCoreClient, Error as EngineCoreClientError};

use super::{ControlServer, pb};
use crate::config::LoraModulePath;
use crate::lora::{
    LoadLoraError, LoadedLora, LoraDisabledError, LoraPathAccessError, UnloadLoraError,
};
use crate::state::AppState;

pub(crate) type ControlGrpcService = ControlServer<ControlServiceImpl>;

/// gRPC control service backed by the shared application state.
pub struct ControlServiceImpl {
    state: Arc<AppState>,
    rl_lock: Mutex<()>,
    engine_shutdown: Option<CancellationToken>,
}

impl ControlServiceImpl {
    pub fn new(state: Arc<AppState>) -> Self {
        Self {
            state,
            rl_lock: Mutex::new(()),
            engine_shutdown: None,
        }
    }

    pub fn with_engine_shutdown(mut self, shutdown: Option<CancellationToken>) -> Self {
        self.engine_shutdown = shutdown;
        self
    }

    fn ready(&self) -> &EngineCoreReadyResponse {
        self.state.engine_core_client().ready_response()
    }

    fn client(&self) -> &EngineCoreClient {
        self.state.engine_core_client()
    }

    fn parallelism_info(&self) -> pb::ParallelismInfo {
        let ready = self.ready();
        pb::ParallelismInfo {
            tensor_parallel_size: ready.tensor_parallel_size,
            pipeline_parallel_size: ready.pipeline_parallel_size,
            data_parallel_size: self.client().data_parallel_size().min(u32::MAX as usize) as u32,
            data_parallel_rank: ready.data_parallel_rank,
            decode_context_parallel_size: ready.decode_context_parallel_size,
            world_size: ready.world_size,
            data_parallel_size_local: self.client().engine_count() as u32,
        }
    }

    fn weight_transfer_backend(&self) -> Option<&str> {
        let responses = self.client().ready_responses();
        let backend = responses.first()?.weight_transfer_backend.as_deref()?;
        responses
            .iter()
            .all(|ready| ready.weight_transfer_backend.as_deref() == Some(backend))
            .then_some(backend)
    }

    fn sleep_mode_enabled(&self) -> bool {
        self.client().ready_responses().iter().all(|ready| ready.enable_sleep_mode)
    }

    fn draft_weight_updates_enabled(&self) -> bool {
        self.client()
            .ready_responses()
            .iter()
            .all(|ready| ready.supports_draft_weight_updates)
    }

    fn rl_capabilities(&self) -> pb::RlCapabilities {
        let backend = self.weight_transfer_backend();
        pb::RlCapabilities {
            weight_transfer_enabled: backend.is_some(),
            weight_transfer_backend: backend.unwrap_or_default().to_string(),
            sleep_mode_enabled: self.sleep_mode_enabled(),
            draft_weight_updates_enabled: self.draft_weight_updates_enabled(),
        }
    }

    fn require_weight_transfer(&self) -> Result<(), Status> {
        self.weight_transfer_backend().map(|_| ()).ok_or_else(|| {
            Status::failed_precondition(
                "weight transfer is not configured; start vLLM with --weight-transfer-config",
            )
        })
    }

    fn require_profiler(&self) -> Result<(), Status> {
        self.state.profiler.is_some().then_some(()).ok_or_else(|| {
            Status::failed_precondition(
                "the profiler is not configured; start vLLM with --profiler-config",
            )
        })
    }

    fn require_sleep_mode(&self) -> Result<(), Status> {
        self.sleep_mode_enabled().then_some(()).ok_or_else(|| {
            Status::failed_precondition(
                "sleep mode is not configured; start vLLM with --enable-sleep-mode",
            )
        })
    }
}

const GRPC_API_VERSION: &str = "vllm";

fn utility_status(method: &'static str, error: vllm_engine_core_client::Error) -> Status {
    Status::internal(format!("{method} failed: {}", error.to_report_string()))
}

fn pause_mode(mode: i32) -> Result<EnginePauseMode, Status> {
    match pb::PauseMode::try_from(mode) {
        Ok(pb::PauseMode::Unspecified | pb::PauseMode::Abort) => Ok(EnginePauseMode::Abort),
        Ok(pb::PauseMode::Wait) => Ok(EnginePauseMode::Wait),
        Ok(pb::PauseMode::Keep) => Ok(EnginePauseMode::Keep),
        Err(_) => Err(Status::invalid_argument("invalid pause mode")),
    }
}

fn json_object(bytes: &[u8], field: &'static str) -> Result<JsonValue, Status> {
    let value = serde_json::from_slice::<JsonValue>(bytes).map_err(|error| {
        Status::invalid_argument(format!(
            "{field} must contain valid JSON: {}",
            error.to_report_string()
        ))
    })?;
    if !value.is_object() {
        return Err(Status::invalid_argument(format!(
            "{field} must contain a JSON object"
        )));
    }
    Ok(value)
}

fn weight_version(value: String) -> Result<String, Status> {
    if value.trim().is_empty() {
        return Err(Status::invalid_argument("weight_version must not be empty"));
    }
    Ok(value)
}

fn lora_to_proto(adapter: &LoadedLora) -> pb::LoraAdapter {
    pb::LoraAdapter {
        lora_id: adapter.lora_int_id.min(i64::MAX as u64) as i64,
        lora_name: adapter.lora_name.clone(),
        source_path: adapter.lora_path.clone(),
    }
}

fn load_lora_status(error: LoadLoraError) -> Status {
    let code = match &error {
        LoadLoraError::Disabled(_) => Code::FailedPrecondition,
        LoadLoraError::InvalidAdapter { .. } => Code::InvalidArgument,
        LoadLoraError::PathAccess(LoraPathAccessError::NotFound { .. }) => Code::NotFound,
        LoadLoraError::PathAccess(LoraPathAccessError::InvalidPath { .. }) => Code::InvalidArgument,
        LoadLoraError::PathAccess(LoraPathAccessError::InvalidConfiguration { .. }) => {
            Code::Internal
        }
        LoadLoraError::AlreadyLoaded { .. } | LoadLoraError::BaseModelName { .. } => {
            Code::AlreadyExists
        }
        LoadLoraError::Engine { .. } | LoadLoraError::NotLoaded { .. } => Code::Internal,
    };
    Status::new(code, error.to_report_string())
}

fn unload_lora_status(error: UnloadLoraError) -> Status {
    let code = match &error {
        UnloadLoraError::Disabled(_) => Code::FailedPrecondition,
        UnloadLoraError::StaticDataParallel => Code::InvalidArgument,
        UnloadLoraError::NotFound { .. } => Code::NotFound,
        UnloadLoraError::IntIdMismatch { .. } | UnloadLoraError::Engine { .. } => Code::Internal,
    };
    Status::new(code, error.to_report_string())
}

fn list_loras_status(error: LoraDisabledError) -> Status {
    Status::failed_precondition(error.to_report_string())
}

#[tonic::async_trait]
impl pb::control_server::Control for ControlServiceImpl {
    async fn shutdown(
        &self,
        _request: Request<pb::ShutdownRequest>,
    ) -> Result<Response<pb::ShutdownResponse>, Status> {
        let shutdown = self.engine_shutdown.as_ref().ok_or_else(|| {
            Status::failed_precondition("this frontend does not manage the engine process")
        })?;
        tracing::info!("engine shutdown requested via gRPC");
        shutdown.cancel();
        Ok(Response::new(pb::ShutdownResponse {}))
    }

    async fn get_server_info(
        &self,
        _request: Request<pb::GetServerInfoRequest>,
    ) -> Result<Response<pb::ServerInfo>, Status> {
        let ready = self.ready();
        Ok(Response::new(pb::ServerInfo {
            engine_version: ready.vllm_version.clone(),
            api_version: GRPC_API_VERSION.to_string(),
            instance_id: ready.instance_id.clone(),
            parallelism: Some(self.parallelism_info()),
            max_model_len: self.state.engine_core_client().max_model_len(),
            kv_block_size: ready.block_size.min(u64::from(u32::MAX)) as u32,
            total_kv_blocks: self.state.engine_core_client().total_num_gpu_blocks(),
            max_running_requests: ready.max_num_seqs,
            max_batched_tokens: ready.max_num_batched_tokens,
            max_loras: ready.max_loras,
            rl_capabilities: Some(self.rl_capabilities()),
            proto_version: pb::VERSION.to_string(),
            effective_attention_block_size: self.client().effective_attention_block_size(),
            num_hash_lookahead_tokens: self.client().num_hash_lookahead_tokens(),
        }))
    }

    async fn get_model_info(
        &self,
        _request: Request<pb::GetModelInfoRequest>,
    ) -> Result<Response<pb::ModelInfo>, Status> {
        let served = self.state.served_model_names();
        Ok(Response::new(pb::ModelInfo {
            model_id: self.state.chat.text().model_id().to_string(),
            served_model_name: self.state.primary_model_name().to_string(),
            served_model_aliases: served.iter().skip(1).cloned().collect(),
            // Without a tokenizer (`--skip-tokenizer-init`), text prompts,
            // text output and stop strings are rejected.
            supports_text_input: self.state.chat.text().has_tokenizer(),
            supports_token_ids_input: true,
            supports_lora: self.ready().supports_lora,
            supports_multimodal: self.state.chat.supports_multimodal(),
            reasoning_parser: self
                .state
                .chat
                .reasoning_parser_name()
                .unwrap_or_default()
                .to_string(),
            tool_call_parser: self
                .state
                .chat
                .tool_call_parser_name()
                .unwrap_or_default()
                .to_string(),
        }))
    }

    async fn get_load(
        &self,
        request: Request<pb::GetLoadRequest>,
    ) -> Result<Response<pb::LoadInfo>, Status> {
        let include_per_rank = request.into_inner().include_per_rank;
        let client = self.client();
        let snapshots = client.load_snapshots();
        let engines = client
            .engine_indices()
            .into_iter()
            .zip(client.ready_responses())
            .map(|(index, ready)| {
                (
                    index,
                    ready.num_gpu_blocks,
                    snapshots.get(&index).copied().flatten(),
                )
            })
            .collect();
        let timestamp_unix_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX))
            .unwrap_or(0);
        Ok(Response::new(load_info(
            &self.ready().instance_id,
            timestamp_unix_nanos,
            engines,
            include_per_rank,
        )))
    }

    async fn abort(
        &self,
        request: Request<pb::AbortRequest>,
    ) -> Result<Response<pb::AbortResponse>, Status> {
        let request_ids = request.into_inner().request_ids;
        if request_ids.is_empty() {
            return Ok(Response::new(pb::AbortResponse {}));
        }
        self.state
            .chat
            .abort(&request_ids)
            .await
            .map_err(|error| Status::internal(error.to_report_string()))?;
        Ok(Response::new(pb::AbortResponse {}))
    }

    async fn load_lora(
        &self,
        request: Request<pb::LoadLoraRequest>,
    ) -> Result<Response<pb::LoadLoraResponse>, Status> {
        let request = request.into_inner();
        let module = LoraModulePath {
            name: request.lora_name,
            path: request.source_path,
            base_model_name: None,
            is_3d_lora_weight: false,
        };
        let adapter = self.state.load_lora(module, false).await.map_err(load_lora_status)?;
        Ok(Response::new(pb::LoadLoraResponse {
            adapter: Some(lora_to_proto(&adapter)),
        }))
    }

    async fn unload_lora(
        &self,
        request: Request<pb::UnloadLoraRequest>,
    ) -> Result<Response<pb::UnloadLoraResponse>, Status> {
        let name = request.into_inner().lora_name;
        if name.trim().is_empty() {
            return Err(Status::invalid_argument("lora_name is required"));
        }

        let adapter = self
            .state
            .list_loras()
            .await
            .map_err(list_loras_status)?
            .into_iter()
            .find(|adapter| adapter.lora_name == name)
            .ok_or_else(|| Status::not_found(format!("LoRA adapter `{name}` is not loaded")))?;
        let adapter = self
            .state
            .unload_lora(&name, Some(adapter.lora_int_id))
            .await
            .map_err(unload_lora_status)?;
        Ok(Response::new(pb::UnloadLoraResponse {
            adapter: Some(lora_to_proto(&adapter)),
        }))
    }

    async fn list_loras(
        &self,
        _request: Request<pb::ListLorasRequest>,
    ) -> Result<Response<pb::ListLorasResponse>, Status> {
        let mut adapters = self.state.list_loras().await.map_err(list_loras_status)?;
        adapters.sort_by(|left, right| left.lora_name.cmp(&right.lora_name));
        Ok(Response::new(pb::ListLorasResponse {
            adapters: adapters.iter().map(lora_to_proto).collect(),
        }))
    }

    async fn get_kv_event_sources(
        &self,
        _request: Request<pb::GetKvEventSourcesRequest>,
    ) -> Result<Response<pb::GetKvEventSourcesResponse>, Status> {
        let client = self.state.engine_core_client();
        let sources = client.ready_responses().into_iter().flat_map(kv_event_sources).collect();
        Ok(Response::new(pb::GetKvEventSourcesResponse { sources }))
    }

    async fn pause_generation(
        &self,
        request: Request<pb::PauseGenerationRequest>,
    ) -> Result<Response<pb::PauseGenerationResponse>, Status> {
        let request = request.into_inner();
        let mode = pause_mode(request.mode)?;
        let clear_cache = request.clear_cache.unwrap_or(true);
        let _guard = self.rl_lock.lock().await;
        self.client()
            .pause_generation(mode, clear_cache)
            .await
            .map_err(|error| utility_status("pause_generation", error))?;
        Ok(Response::new(pb::PauseGenerationResponse {}))
    }

    async fn resume_generation(
        &self,
        _request: Request<pb::ResumeGenerationRequest>,
    ) -> Result<Response<pb::ResumeGenerationResponse>, Status> {
        let _guard = self.rl_lock.lock().await;
        self.client()
            .resume_scheduler()
            .await
            .map_err(|error| utility_status("resume_generation", error))?;
        Ok(Response::new(pb::ResumeGenerationResponse {}))
    }

    async fn is_paused(
        &self,
        _request: Request<pb::IsPausedRequest>,
    ) -> Result<Response<pb::IsPausedResponse>, Status> {
        let paused = self
            .client()
            .is_scheduler_paused()
            .await
            .map_err(|error| utility_status("is_paused", error))?;
        Ok(Response::new(pb::IsPausedResponse { paused }))
    }

    async fn sleep(
        &self,
        request: Request<pb::SleepRequest>,
    ) -> Result<Response<pb::SleepResponse>, Status> {
        self.require_sleep_mode()?;
        let request = request.into_inner();
        let mode = pause_mode(request.mode)?;
        let level = match request.level {
            Some(level) => SleepLevel::try_from(level).map_err(Status::invalid_argument)?,
            None => SleepLevel::OffloadWeights,
        };
        let reset_connector = request.reset_connector.unwrap_or(true);
        let _guard = self.rl_lock.lock().await;
        self.client()
            .sleep(level, mode, reset_connector)
            .await
            .map_err(|error| utility_status("sleep", error))?;
        Ok(Response::new(pb::SleepResponse {}))
    }

    async fn wake_up(
        &self,
        request: Request<pb::WakeUpRequest>,
    ) -> Result<Response<pb::WakeUpResponse>, Status> {
        self.require_sleep_mode()?;
        let tags = request.into_inner().tags;
        let tags = (!tags.is_empty()).then_some(tags);
        let _guard = self.rl_lock.lock().await;
        self.client()
            .wake_up(tags)
            .await
            .map_err(|error| utility_status("wake_up", error))?;
        Ok(Response::new(pb::WakeUpResponse {}))
    }

    async fn is_sleeping(
        &self,
        _request: Request<pb::IsSleepingRequest>,
    ) -> Result<Response<pb::IsSleepingResponse>, Status> {
        let sleeping = self
            .client()
            .is_sleeping()
            .await
            .map_err(|error| utility_status("is_sleeping", error))?;
        Ok(Response::new(pb::IsSleepingResponse { sleeping }))
    }

    async fn init_weight_transfer_engine(
        &self,
        request: Request<pb::InitWeightTransferEngineRequest>,
    ) -> Result<Response<pb::InitWeightTransferEngineResponse>, Status> {
        self.require_weight_transfer()?;
        let init_info = json_object(&request.into_inner().init_info_json, "init_info_json")?;
        let _guard = self.rl_lock.lock().await;
        self.client()
            .init_weight_transfer_engine(init_info)
            .await
            .map_err(|error| utility_status("init_weight_transfer_engine", error))?;
        Ok(Response::new(pb::InitWeightTransferEngineResponse {}))
    }

    async fn start_weight_update(
        &self,
        _request: Request<pb::StartWeightUpdateRequest>,
    ) -> Result<Response<pb::StartWeightUpdateResponse>, Status> {
        self.require_weight_transfer()?;
        let _guard = self.rl_lock.lock().await;
        self.client()
            .start_weight_update()
            .await
            .map_err(|error| utility_status("start_weight_update", error))?;
        Ok(Response::new(pb::StartWeightUpdateResponse {}))
    }

    async fn start_draft_weight_update(
        &self,
        _request: Request<pb::StartDraftWeightUpdateRequest>,
    ) -> Result<Response<pb::StartDraftWeightUpdateResponse>, Status> {
        self.require_weight_transfer()?;
        if !self.draft_weight_updates_enabled() {
            return Err(Status::failed_precondition(
                "draft weight updates require a configured speculative draft model",
            ));
        }
        let _guard = self.rl_lock.lock().await;
        self.client()
            .start_draft_weight_update()
            .await
            .map_err(|error| utility_status("start_draft_weight_update", error))?;
        Ok(Response::new(pb::StartDraftWeightUpdateResponse {}))
    }

    async fn update_weights(
        &self,
        request: Request<pb::UpdateWeightsRequest>,
    ) -> Result<Response<pb::UpdateWeightsResponse>, Status> {
        self.require_weight_transfer()?;
        let update_info = json_object(&request.into_inner().update_info_json, "update_info_json")?;
        let _guard = self.rl_lock.lock().await;
        self.client()
            .update_weights(update_info)
            .await
            .map_err(|error| utility_status("update_weights", error))?;
        Ok(Response::new(pb::UpdateWeightsResponse {}))
    }

    async fn finish_weight_update(
        &self,
        request: Request<pb::FinishWeightUpdateRequest>,
    ) -> Result<Response<pb::FinishWeightUpdateResponse>, Status> {
        self.require_weight_transfer()?;
        let version = request.into_inner().weight_version.map(weight_version).transpose()?;
        let _guard = self.rl_lock.lock().await;
        self.client()
            .finish_weight_update()
            .await
            .map_err(|error| utility_status("finish_weight_update", error))?;
        if let Some(version) = version {
            self.client()
                .set_weight_version(&version)
                .await
                .map_err(|error| utility_status("update_weight_version", error))?;
        }
        Ok(Response::new(pb::FinishWeightUpdateResponse {}))
    }

    async fn update_weight_version(
        &self,
        request: Request<pb::UpdateWeightVersionRequest>,
    ) -> Result<Response<pb::UpdateWeightVersionResponse>, Status> {
        let version = weight_version(request.into_inner().weight_version)?;
        let _guard = self.rl_lock.lock().await;
        self.client()
            .set_weight_version(&version)
            .await
            .map_err(|error| utility_status("update_weight_version", error))?;
        Ok(Response::new(pb::UpdateWeightVersionResponse {}))
    }

    async fn get_weight_version(
        &self,
        _request: Request<pb::GetWeightVersionRequest>,
    ) -> Result<Response<pb::GetWeightVersionResponse>, Status> {
        let weight_version = self
            .client()
            .get_weight_version()
            .await
            .map_err(|error| utility_status("get_weight_version", error))?;
        Ok(Response::new(pb::GetWeightVersionResponse {
            weight_version,
        }))
    }

    async fn reset_prefix_cache(
        &self,
        request: Request<pb::ResetPrefixCacheRequest>,
    ) -> Result<Response<pb::ResetPrefixCacheResponse>, Status> {
        let request = request.into_inner();
        let success = self
            .client()
            .reset_prefix_cache(request.reset_running_requests, request.reset_external)
            .await
            .map_err(|error| utility_status("reset_prefix_cache", error))?;
        Ok(Response::new(pb::ResetPrefixCacheResponse { success }))
    }

    async fn start_profile(
        &self,
        request: Request<pb::StartProfileRequest>,
    ) -> Result<Response<pb::StartProfileResponse>, Status> {
        self.require_profiler()?;
        let request = request.into_inner();
        let profiler_kwargs = (!request.profiler_kwargs_json.is_empty())
            .then(|| json_object(&request.profiler_kwargs_json, "profiler_kwargs_json"))
            .transpose()?;
        self.client()
            .start_profile(
                request.profile_prefix.as_deref(),
                request.delay_iterations,
                request.max_iterations,
                profiler_kwargs.as_ref().and_then(JsonValue::as_object),
            )
            .await
            .map_err(|error| match error {
                EngineCoreClientError::ProfileAlreadyActive => Status::failed_precondition(
                    "a profiling session is already active; call StopProfile before starting \
                     another session",
                ),
                EngineCoreClientError::InvalidProfilePrefix => {
                    Status::invalid_argument(error.to_string())
                }
                error => utility_status("start_profile", error),
            })?;
        Ok(Response::new(pb::StartProfileResponse {}))
    }

    async fn stop_profile(
        &self,
        _request: Request<pb::StopProfileRequest>,
    ) -> Result<Response<pb::StopProfileResponse>, Status> {
        self.require_profiler()?;
        self.client()
            .stop_profile(None)
            .await
            .map_err(|error| utility_status("stop_profile", error))?;
        Ok(Response::new(pb::StopProfileResponse {}))
    }
}

fn load_info(
    instance_id: &str,
    timestamp_unix_nanos: u64,
    engines: Vec<(u32, u64, Option<EngineLoadSnapshot>)>,
    include_per_rank: bool,
) -> pb::LoadInfo {
    let mut running_requests = 0;
    let mut waiting_requests = 0;
    let mut used_kv_blocks = 0;
    let mut total_kv_blocks = 0;
    let mut any_stats = false;
    let mut ranks = Vec::new();

    for (rank, blocks, snapshot) in engines {
        total_kv_blocks += blocks;
        let load = snapshot.map(|snapshot| {
            any_stats = true;
            // The scheduler reports KV usage as a fraction of the engine's
            // blocks; convert back to blocks, rounding to the nearest one.
            let used = (snapshot.kv_cache_usage.clamp(0.0, 1.0) * blocks as f64).round();
            (
                snapshot.running.min(u64::MAX as usize) as u64,
                snapshot.waiting.min(u64::MAX as usize) as u64,
                used as u64,
            )
        });
        if let Some((running, waiting, used)) = load {
            running_requests += running;
            waiting_requests += waiting;
            used_kv_blocks += used;
        }
        if include_per_rank {
            ranks.push(pb::RankLoadInfo {
                data_parallel_rank: rank,
                running_requests: load.map(|(running, _, _)| running),
                waiting_requests: load.map(|(_, waiting, _)| waiting),
                used_kv_blocks: load.map(|(_, _, used)| used),
                total_kv_blocks: blocks,
            });
        }
    }

    let (running_requests, waiting_requests, used_kv_blocks) = if any_stats {
        (
            Some(running_requests),
            Some(waiting_requests),
            Some(used_kv_blocks),
        )
    } else {
        (None, None, None)
    };
    pb::LoadInfo {
        instance_id: instance_id.to_string(),
        timestamp_unix_nanos,
        running_requests,
        waiting_requests,
        used_kv_blocks,
        total_kv_blocks,
        ranks,
    }
}

/// The engine's ZMQ publisher, and the `KvEvents` stream of this server when
/// the engine publishes to it.
pub(super) fn kv_event_sources(response: &EngineCoreReadyResponse) -> Vec<pb::KvEventSource> {
    let Some(config) = response.kv_events_config.as_ref() else {
        return Vec::new();
    };
    if !config.enable_kv_cache_events || config.publisher != "zmq" {
        return Vec::new();
    }

    let mut sources = vec![pb::KvEventSource {
        transport: "zmq".to_string(),
        endpoint: config.endpoint.clone(),
        topic: config.topic.clone(),
        replay_endpoint: config.replay_endpoint.clone().unwrap_or_default(),
        data_parallel_rank: Some(response.data_parallel_rank),
        encoding: "msgpack".to_string(),
        schema_version: 1,
        buffer_steps: config.buffer_steps,
        hwm: config.hwm,
        max_queue_size: config.max_queue_size,
    }];
    if config.frontend_endpoint.is_some() {
        sources.push(pb::KvEventSource {
            transport: "grpc".to_string(),
            data_parallel_rank: Some(response.data_parallel_rank),
            encoding: "protobuf".to_string(),
            schema_version: 1,
            ..Default::default()
        });
    }
    sources
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use tonic::Code;
    use vllm_engine_core_client::EngineLoadSnapshot;

    use super::{load_info, load_lora_status};
    use crate::lora::{LoadLoraError, LoraPathAccessError};

    #[test]
    fn load_lora_reports_missing_adapter_path_as_not_found() {
        let status = load_lora_status(LoadLoraError::PathAccess(LoraPathAccessError::NotFound {
            lora_path: "/not/an/adapter".to_string(),
        }));
        assert_eq!(status.code(), Code::NotFound);
    }

    fn snapshot(running: usize, waiting: usize, kv_cache_usage: f64) -> EngineLoadSnapshot {
        EngineLoadSnapshot {
            running,
            waiting,
            kv_cache_usage,
        }
    }

    #[test]
    fn load_info_aggregates_reported_engines_and_expands_ranks() {
        let info = load_info(
            "instance",
            1_700_000_000_000_000_000,
            vec![
                (0, 100, Some(snapshot(3, 2, 0.25))),
                (1, 200, Some(snapshot(1, 0, 0.5))),
            ],
            true,
        );
        expect![[r#"
            LoadInfo {
                instance_id: "instance",
                timestamp_unix_nanos: 1700000000000000000,
                running_requests: Some(
                    4,
                ),
                waiting_requests: Some(
                    2,
                ),
                used_kv_blocks: Some(
                    125,
                ),
                total_kv_blocks: 300,
                ranks: [
                    RankLoadInfo {
                        data_parallel_rank: 0,
                        running_requests: Some(
                            3,
                        ),
                        waiting_requests: Some(
                            2,
                        ),
                        used_kv_blocks: Some(
                            25,
                        ),
                        total_kv_blocks: 100,
                    },
                    RankLoadInfo {
                        data_parallel_rank: 1,
                        running_requests: Some(
                            1,
                        ),
                        waiting_requests: Some(
                            0,
                        ),
                        used_kv_blocks: Some(
                            100,
                        ),
                        total_kv_blocks: 200,
                    },
                ],
            }
        "#]]
        .assert_debug_eq(&info);
    }

    #[test]
    fn load_info_omits_ranks_unless_requested() {
        let info = load_info(
            "instance",
            42,
            vec![(0, 100, Some(snapshot(3, 2, 0.25)))],
            false,
        );
        expect![[r#"
            LoadInfo {
                instance_id: "instance",
                timestamp_unix_nanos: 42,
                running_requests: Some(
                    3,
                ),
                waiting_requests: Some(
                    2,
                ),
                used_kv_blocks: Some(
                    25,
                ),
                total_kv_blocks: 100,
                ranks: [],
            }
        "#]]
        .assert_debug_eq(&info);
    }

    #[test]
    fn load_info_leaves_dynamic_fields_unset_without_scheduler_stats() {
        let info = load_info("instance", 42, vec![(0, 100, None), (1, 200, None)], true);
        expect![[r#"
            LoadInfo {
                instance_id: "instance",
                timestamp_unix_nanos: 42,
                running_requests: None,
                waiting_requests: None,
                used_kv_blocks: None,
                total_kv_blocks: 300,
                ranks: [
                    RankLoadInfo {
                        data_parallel_rank: 0,
                        running_requests: None,
                        waiting_requests: None,
                        used_kv_blocks: None,
                        total_kv_blocks: 100,
                    },
                    RankLoadInfo {
                        data_parallel_rank: 1,
                        running_requests: None,
                        waiting_requests: None,
                        used_kv_blocks: None,
                        total_kv_blocks: 200,
                    },
                ],
            }
        "#]]
        .assert_debug_eq(&info);
    }

    #[test]
    fn load_info_aggregates_only_engines_that_reported() {
        let info = load_info(
            "instance",
            42,
            vec![(0, 100, Some(snapshot(3, 2, 0.25))), (1, 200, None)],
            true,
        );
        expect![[r#"
            LoadInfo {
                instance_id: "instance",
                timestamp_unix_nanos: 42,
                running_requests: Some(
                    3,
                ),
                waiting_requests: Some(
                    2,
                ),
                used_kv_blocks: Some(
                    25,
                ),
                total_kv_blocks: 300,
                ranks: [
                    RankLoadInfo {
                        data_parallel_rank: 0,
                        running_requests: Some(
                            3,
                        ),
                        waiting_requests: Some(
                            2,
                        ),
                        used_kv_blocks: Some(
                            25,
                        ),
                        total_kv_blocks: 100,
                    },
                    RankLoadInfo {
                        data_parallel_rank: 1,
                        running_requests: None,
                        waiting_requests: None,
                        used_kv_blocks: None,
                        total_kv_blocks: 200,
                    },
                ],
            }
        "#]]
        .assert_debug_eq(&info);
    }
}
