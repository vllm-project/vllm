// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::any::Any;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use openssl::error::ErrorStack;
use openssl::hash::{MessageDigest, hash};
use serde_json::Value;
use thiserror_ext::AsReport as _;
use tokio::runtime::Runtime;
use tokio::time::{Duration, Instant, sleep_until};
use tracing::warn;
use vllm_chat::ChatLlm;
use vllm_engine_core_client::EngineCoreClient;
use vllm_engine_core_client::protocol::multimodal::MmModality;
use vllm_engine_core_client::runtime::BackgroundShutdownRuntime;
use vllm_llm::{EngineCoreLlm, Llm};

use crate::config::{AccessLogConfig, ApiServerOptions, CorsConfig, LoraModulePath};
use crate::error::ApiError;
use crate::lora::{
    ExistingAdapter, LoadLoraError, LoadedLora, LoraDisabledError, LoraManager,
    LoraModelResolution, UnloadLoraError, find_local_adapter,
};
use crate::model_names::ServedModelNames;
use crate::routes::decisions::NextTokenReads;
use crate::runtime::build_request_runtime;
use crate::server_info::{ServerInfoConfigFormat, ServerInfoSnapshot};

const SHUTDOWN_REFCOUNT_POLL_INTERVAL: Duration = Duration::from_millis(100);

pub(crate) type ApiKeyHash = [u8; 32];

pub(crate) fn hash_api_key(api_key: &str) -> Result<ApiKeyHash, ErrorStack> {
    let digest = hash(MessageDigest::sha256(), api_key.as_bytes())?;
    let mut api_key_hash = [0; 32];
    api_key_hash.copy_from_slice(&digest);
    Ok(api_key_hash)
}

/// Shared router state for the minimal single-model OpenAI server.
pub struct AppState {
    /// All public model IDs served by this frontend. The first entry is the
    /// primary ID used in responses; all entries are valid in requests.
    served_model_names: Vec<String>,
    /// Shared chat facade used by all requests.
    pub chat: ChatLlm,
    /// HTTP/API-server behavior switches.
    pub api_server_options: ApiServerOptions,
    /// `system_fingerprint` of chat and completion responses, fixed at
    /// startup.
    pub system_fingerprint: Option<String>,
    /// CORS settings applied to every HTTP response.
    pub cors: CorsConfig,
    /// HTTP access log settings.
    pub access_log: AccessLogConfig,
    /// Runtime server information returned by `/server_info`, when available.
    server_info: Option<ServerInfoSnapshot>,
    /// SHA-256 hashes of API keys accepted as bearer tokens for guarded routes.
    api_key_hashes: Vec<ApiKeyHash>,
    /// Number of in-flight inference requests currently owned by this frontend.
    server_load: AtomicU64,
    /// Dynamic LoRA adapter registry.
    lora_manager: LoraManager,
    lora_resolver_cache_dir: Option<PathBuf>,
    /// Backend model path reported as `root` for base-model cards.
    model_path: Option<String>,
    /// Lazily initialized runtime for heavyweight request paths.
    request_runtime: OnceLock<BackgroundShutdownRuntime>,
    /// Profiler mode that registers `/start_profile` and `/stop_profile`
    /// routes when present.
    pub profiler: Option<String>,
    /// Whether the `Llm` is an [`EngineCoreLlm`] the server connected itself,
    /// so routes and services that drive its engine-core client are served.
    has_engine_core_client: bool,
    /// How `/v1/decisions` reads the model, when it serves the endpoint.
    decisions: Option<NextTokenReads>,
}

impl AppState {
    /// Construct one application state instance.
    ///
    /// `served_model_names` must be non-empty; the first entry is the primary
    /// model ID returned in API responses.
    ///
    /// # Panics
    ///
    /// Panics if `served_model_names` is empty.
    pub fn new(served_model_names: Vec<String>, chat: ChatLlm) -> Self {
        assert!(
            !served_model_names.is_empty(),
            "served_model_names must not be empty"
        );
        Self {
            served_model_names,
            chat,
            api_server_options: ApiServerOptions::default(),
            system_fingerprint: None,
            cors: CorsConfig::default(),
            access_log: AccessLogConfig::default(),
            server_info: None,
            api_key_hashes: Vec::new(),
            server_load: AtomicU64::new(0),
            lora_manager: LoraManager::new(),
            lora_resolver_cache_dir: None,
            model_path: None,
            request_runtime: OnceLock::new(),
            profiler: None,
            has_engine_core_client: false,
            decisions: None,
        }
    }

    pub(crate) fn with_lora_resolver_cache_dir(
        mut self,
        dir: Option<PathBuf>,
    ) -> anyhow::Result<Self> {
        if let Some(dir) = &dir {
            anyhow::ensure!(
                dir.is_dir(),
                "VLLM_LORA_RESOLVER_CACHE_DIR must be a directory: {}",
                dir.display()
            );
        }
        self.lora_resolver_cache_dir = dir;
        Ok(self)
    }

    /// Set HTTP/API-server behavior switches.
    pub fn with_api_server_options(mut self, options: ApiServerOptions) -> Self {
        self.api_server_options = options;
        self
    }

    /// Serve `/v1/decisions` with these reads.
    pub(crate) fn with_decisions(mut self, decisions: Option<NextTokenReads>) -> Self {
        self.decisions = decisions;
        self
    }

    /// How `/v1/decisions` reads the model, when it serves the endpoint.
    pub(crate) fn decisions(&self) -> Option<&NextTokenReads> {
        self.decisions.as_ref()
    }

    /// Set the `system_fingerprint` of chat and completion responses.
    pub fn with_system_fingerprint(mut self, system_fingerprint: Option<String>) -> Self {
        self.system_fingerprint = system_fingerprint;
        self
    }

    /// Set the modalities whose `--default-mm-loras` adapter serves chat
    /// requests that name no adapter. Call before loading any adapter.
    pub fn with_default_mm_lora_modalities(mut self, modalities: Vec<MmModality>) -> Self {
        self.lora_manager = self.lora_manager.with_default_mm_modalities(modalities);
        self
    }

    /// Set the CORS settings applied to every HTTP response.
    pub fn with_cors(mut self, cors: CorsConfig) -> Self {
        self.cors = cors;
        self
    }

    /// Set the HTTP access log settings.
    pub fn with_access_log(mut self, access_log: AccessLogConfig) -> Self {
        self.access_log = access_log;
        self
    }

    /// Set the backend model path reported as `root` for base-model cards.
    pub fn with_model_path(mut self, model_path: String) -> Self {
        self.model_path = Some(model_path);
        self
    }

    /// Mark the `Llm` as an [`EngineCoreLlm`] the server connected itself, so
    /// routes and services that drive its engine-core client are served.
    ///
    /// # Panics
    ///
    /// Panics if the `Llm` is not an [`EngineCoreLlm`].
    pub(crate) fn with_engine_core_client(mut self) -> Self {
        assert!(
            self.engine_core_llm().is_some(),
            "the server's `Llm` is not an `EngineCoreLlm`"
        );
        self.has_engine_core_client = true;
        self
    }

    /// Set the profiler mode that enables `/start_profile` and `/stop_profile`.
    pub fn with_profiler(mut self, profiler: Option<String>) -> Self {
        self.profiler = profiler;
        self
    }

    /// Attach the runtime server information snapshot used by `/server_info`.
    pub(crate) fn with_server_info(mut self, server_info: ServerInfoSnapshot) -> Self {
        self.server_info = Some(server_info);
        self
    }

    /// Build a `/server_info` response payload.
    pub(crate) fn server_info_response(
        &self,
        config_format: ServerInfoConfigFormat,
    ) -> Option<Value> {
        self.server_info.as_ref().map(|server_info| server_info.response(config_format))
    }

    /// Configure API keys accepted by guarded HTTP routes.
    pub fn with_api_keys(mut self, api_keys: Vec<String>) -> Result<Self, ErrorStack> {
        self.api_key_hashes = api_keys
            .into_iter()
            .filter(|key| !key.is_empty())
            .map(|key| hash_api_key(&key))
            .collect::<Result<_, _>>()?;
        Ok(self)
    }

    pub(crate) fn has_api_keys(&self) -> bool {
        !self.api_key_hashes.is_empty()
    }

    pub(crate) fn api_key_hashes(&self) -> &[ApiKeyHash] {
        &self.api_key_hashes
    }

    /// The primary model name echoed back in API responses (the first served
    /// name).
    pub fn primary_model_name(&self) -> &str {
        self.served_model_names.first().map(String::as_str).unwrap_or_default()
    }

    /// All model names served by this frontend.
    pub fn served_model_names(&self) -> &[String] {
        &self.served_model_names
    }

    /// Backend model path reported as `root` for base-model cards, if known.
    pub fn model_path(&self) -> Option<&str> {
        self.model_path.as_deref()
    }

    /// Snapshot the loaded LoRA adapters in load order, for `/v1/models` cards.
    pub async fn served_loras(&self) -> Vec<LoadedLora> {
        self.lora_manager.served_loras().await
    }

    /// Snapshot loaded LoRA adapters for the lifecycle API.
    ///
    /// Returns error if the engine was started without LoRA support.
    pub async fn list_loras(&self) -> Result<Vec<LoadedLora>, LoraDisabledError> {
        self.ensure_lora_enabled()?;
        Ok(self.lora_manager.served_loras().await)
    }

    /// The base model names a request may select, before LoRA adapters.
    pub(crate) fn base_model_names(&self) -> ServedModelNames {
        ServedModelNames::new(self.served_model_names.clone())
            .with_accept_any(self.api_server_options.skip_model_name_validation)
    }

    /// Resolve the requested model against one dynamic LoRA registry snapshot.
    pub async fn resolve_model_with_loras(&self, model_name: Option<&str>) -> LoraModelResolution {
        self.resolve_model_with_default_mm_loras(model_name, []).await
    }

    /// Like [`Self::resolve_model_with_loras`], but a request that names no
    /// adapter takes the `--default-mm-loras` adapter of the media modality
    /// it carries. Python applies these defaults on chat completions only.
    pub async fn resolve_model_with_default_mm_loras(
        &self,
        model_name: Option<&str>,
        media_modalities: impl IntoIterator<Item = MmModality>,
    ) -> LoraModelResolution {
        self.lora_manager
            .resolve_model(self.base_model_names(), model_name, media_modalities)
            .await
    }

    /// Resolve an HTTP request's model, trying the filesystem resolver only
    /// when the name is absent from the current registry.
    pub(crate) async fn resolve_http_model(
        self: &Arc<Self>,
        model_name: Option<&str>,
        media_modalities: impl IntoIterator<Item = MmModality>,
    ) -> Result<LoraModelResolution, ApiError> {
        let mut resolution =
            self.resolve_model_with_default_mm_loras(model_name, media_modalities).await;
        let (Some(name), Some(dir), Some(base)) = (
            model_name,
            self.lora_resolver_cache_dir.as_deref(),
            self.model_path(),
        ) else {
            return Ok(resolution);
        };
        if resolution.model_names.accepts(Some(name))
            || !self.api_server_options.allow_runtime_lora_updating
        {
            return Ok(resolution);
        }

        let Some(module) = find_local_adapter(dir, name, base).await? else {
            return Ok(resolution);
        };
        self.ensure_lora_enabled()
            .map_err(|error| ApiError::invalid_request(error.to_string(), Some("model")))?;
        // Like explicit loads, finish registration even if the request disconnects.
        let state = Arc::clone(self);
        let adapter = tokio::spawn(async move {
            state
                .lora_manager
                .register(
                    state.engine_core_client(),
                    &state.served_model_names,
                    module,
                    ExistingAdapter::Reuse,
                )
                .await
        })
        .await
        .expect("the runtime cancels tasks only at shutdown")
        .map_err(|error| {
            warn!(adapter = name, error = %error.to_report_string(), "Failed to load resolved LoRA adapter");
            ApiError::invalid_request(format!("LoRA adapter '{name}' was found but could not be loaded."), None)
        })?;
        resolution.model_names =
            resolution.model_names.with_adapter_names([adapter.lora_name.clone()]);
        resolution.lora_request = Some(adapter.to_request());
        Ok(resolution)
    }

    /// Load one dynamic LoRA adapter and register it as a public model name.
    ///
    /// Returns error if the engine was started without LoRA support.
    pub async fn load_lora(
        self: &Arc<Self>,
        module: LoraModulePath,
        load_inplace: bool,
    ) -> Result<LoadedLora, LoadLoraError> {
        self.ensure_lora_enabled()?;
        // A load whose caller goes away runs to completion: the engines finish
        // a sent `add_lora` regardless (utility calls are not cancellable), so
        // the registry must record its outcome too.
        let state = Arc::clone(self);
        tokio::spawn(async move {
            (state.lora_manager)
                .load_lora(
                    state.engine_core_client(),
                    &state.served_model_names,
                    module,
                    load_inplace,
                )
                .await
        })
        .await
        .expect("the runtime cancels tasks only at shutdown")
    }

    /// Load one adapter from `--lora-modules` and register it as a public
    /// model name.
    ///
    /// Returns error if the engine was started without LoRA support.
    pub async fn load_static_lora(
        &self,
        module: &LoraModulePath,
    ) -> Result<LoadedLora, LoadLoraError> {
        self.ensure_lora_enabled()?;
        self.lora_manager
            .load_static_lora(self.engine_core_client(), &self.served_model_names, module)
            .await
    }

    /// Remove one dynamic LoRA adapter from the engine and public model
    /// registry.
    ///
    /// Returns error if the engine was started without LoRA support.
    pub async fn unload_lora(
        &self,
        lora_name: &str,
        lora_int_id: Option<u64>,
    ) -> Result<LoadedLora, UnloadLoraError> {
        self.ensure_lora_enabled()?;
        self.lora_manager
            .unload_lora(self.engine_core_client(), lora_name, lora_int_id)
            .await
    }

    fn ensure_lora_enabled(&self) -> Result<(), LoraDisabledError> {
        self.llm().info().supports_lora.then_some(()).ok_or(LoraDisabledError)
    }

    /// The [`Llm`] under the chat facade.
    pub(crate) fn llm(&self) -> &dyn Llm {
        self.chat.text().llm()
    }

    /// The [`EngineCoreLlm`] under the chat facade, if that is what it runs.
    fn engine_core_llm(&self) -> Option<&EngineCoreLlm> {
        (self.llm() as &dyn Any).downcast_ref()
    }

    /// Whether the `Llm` is an [`EngineCoreLlm`] the server connected itself,
    /// so routes and services that need its engine-core client can be served.
    /// A provided `Llm` is opaque even when it is an `EngineCoreLlm`.
    pub(crate) fn has_engine_core_client(&self) -> bool {
        self.has_engine_core_client
    }

    /// Return a reference to the underlying engine core client for utility
    /// calls.
    ///
    /// # Panics
    ///
    /// Panics if the server does not run an [`EngineCoreLlm`]. Routes and
    /// services that call this are only built when
    /// [`Self::has_engine_core_client`] holds.
    pub(crate) fn engine_core_client(&self) -> &EngineCoreClient {
        (self.engine_core_llm().expect("route requires an `EngineCoreLlm`")).engine_core_client()
    }

    /// Runtime used by middleware to isolate heavyweight request handlers from
    /// the HTTP reactor.
    pub(crate) fn request_runtime(&self) -> &Runtime {
        self.request_runtime.get_or_init(build_request_runtime)
    }

    /// Return the current in-flight inference request count for the `/load`
    /// endpoint.
    pub fn server_load(&self) -> u64 {
        self.server_load.load(Ordering::Relaxed)
    }

    /// Increment the in-flight inference request count, called by the load
    /// tracking middleware.
    pub(crate) fn increment_server_load(&self) {
        self.server_load.fetch_add(1, Ordering::Relaxed);
    }

    /// Decrement the in-flight inference request count, called by the load
    /// tracking middleware.
    pub(crate) fn decrement_server_load(&self) {
        self.server_load.fetch_sub(1, Ordering::Relaxed);
    }

    /// Wait until all request-owned references are dropped, then shut down the
    /// engine client.
    ///
    /// If the deadline elapses while request/connection tasks still hold state
    /// references, skip the clean engine-client shutdown and let process
    /// teardown reclaim the remaining resources.
    pub async fn shutdown(mut self: Arc<Self>, deadline: Instant) -> anyhow::Result<()> {
        loop {
            match Arc::try_unwrap(self) {
                Ok(state) => {
                    state.chat.shutdown().await?;
                    drop(state.request_runtime); // shutdown in background
                    return Ok(());
                }
                Err(state) => self = state,
            }
            let ref_count = Arc::strong_count(&self);

            let now = Instant::now();
            if now >= deadline {
                warn!(
                    ref_count,
                    "shutdown deadline elapsed before app state became idle; skipping engine-client shutdown"
                );
                return Ok(());
            }

            sleep_until(std::cmp::min(
                deadline,
                now + SHUTDOWN_REFCOUNT_POLL_INTERVAL,
            ))
            .await;
        }
    }
}
