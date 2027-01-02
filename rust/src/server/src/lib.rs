// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Minimal OpenAI-compatible HTTP server above [`vllm_chat`].

mod config;
mod error;
mod fingerprint;
mod grpc;
mod listener;
mod lora;
mod middleware;
mod mm_wire;
mod model_names;
mod render;
mod routes;
mod runtime;
#[cfg(test)]
mod serve_tests;
mod server_info;
mod state;
mod tls;
mod utils;

use std::future::Future;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::Request;
pub use config::{
    AccessLogConfig, ApiServerOptions, CoordinatorMode, CorsConfig, DEFAULT_KEEP_ALIVE_TIMEOUT,
    DEFAULT_LOG_STATS_INTERVAL, DEFAULT_MAX_COMPLETION_PROMPTS, DEFAULT_MAX_N_SEQUENCES,
    DEFAULT_REQUEST_BODY_LIMIT_BYTES, DecisionsReadStrategy, DefaultMmLoras, EngineCoreConfig,
    HttpListenerMode, LoraModulePath, OutputLogConfig, OutputLogging, ServerConfig, TlsConfig,
};
pub use fingerprint::FingerprintMode;
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
pub use render::{RenderConfig, serve_render};
pub use routes::openai::utils::types::ReasoningEffort;
use thiserror_ext::AsReport as _;
use tokio::sync::watch;
use tokio::time::{Instant, sleep_until};
use tokio_util::sync::CancellationToken;
use tonic::transport::Server as TonicServer;
use tonic_health::server::health_reporter;
use tower::ServiceExt as _;
use tracing::{info, trace, warn};
use vllm_chat::multimodal::MmProcessorCache;
use vllm_chat::{ChatLlm, LoadModelBackendsOptions, LoadedModelBackends, load_model_backends};
pub use vllm_chat::{
    ChatTemplateContentFormatOption, GenerationConfigMode, ModelRegistry, ParserSelection,
    RendererSelection,
};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig};
pub use vllm_llm::AdmissionLimits;
use vllm_llm::{EngineCoreLlm, Llm};
pub use vllm_metrics::CustomHistogramBuckets;
use vllm_metrics::METRICS;
use vllm_mm_cache::MmHandouts;
use vllm_text::TextLlm;

use crate::listener::{Listener, ListenerAddr, MaybeTlsListener};
use crate::routes::build_router;
use crate::routes::decisions::NextTokenReads;
use crate::server_info::ServerInfoSnapshot;
use crate::state::{AppState, EngineCoreState};
use crate::tls::ServerTls;

/// How often the server PINGs an idle gRPC connection to reap a dead peer;
/// tonic enables no keepalive by default. 2h matches the gRPC-core default.
const GRPC_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(7200);
/// How long the server waits for a keepalive PING reply before dropping the gRPC
/// connection. 20s matches the gRPC-core default.
const GRPC_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(20);
/// Minimum time to drain requests when the LLM is unhealthy at shutdown, even
/// under `--shutdown-timeout 0`: they have already failed, and only their error
/// responses are left to send.
const UNHEALTHY_MIN_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
/// Time active connections get after the shutdown deadline to finish sending
/// responses already produced, when the launcher has drained the engines.
/// Matches the Python launcher's API-server flush budget.
const SHUTDOWN_FLUSH_GRACE: Duration = Duration::from_secs(5);

fn shutdown_flush_grace(drain: Option<&CancellationToken>) -> Duration {
    if drain.is_some_and(CancellationToken::is_cancelled) {
        SHUTDOWN_FLUSH_GRACE
    } else {
        Duration::ZERO
    }
}

/// Hidden entry point for `benches/validate_media_uri.rs`.
#[doc(hidden)]
pub fn bench_validate_media_uri(value: &str) -> Result<(), tonic::Status> {
    grpc::validate_media_uri(0, "data_uri", value, &["data"])
}

async fn monitor_llm_health(
    mut health: watch::Receiver<bool>,
    shutdown: CancellationToken,
    keep_alive: bool,
    drain: Option<CancellationToken>,
) -> Result<()> {
    if keep_alive {
        shutdown.cancelled().await;
        return Ok(());
    }

    enum HealthWake {
        Unhealthy,
        ChannelClosed(tokio::sync::watch::error::RecvError),
        Drained,
        Shutdown,
    }

    let wake = tokio::select! {
        biased;

        result = health.wait_for(|healthy| !*healthy) => match result {
            Ok(_) => HealthWake::Unhealthy,
            Err(error) => HealthWake::ChannelClosed(error),
        },
        // The launcher drains the engines before it stops this frontend, so
        // their exit is expected. Keep serving until the shutdown signal.
        _ = async {
            match drain.as_ref() {
                Some(drain) => drain.cancelled().await,
                None => std::future::pending().await,
            }
        } => HealthWake::Drained,
        _ = shutdown.cancelled() => HealthWake::Shutdown,
    };

    match wake {
        HealthWake::Shutdown => Ok(()),
        HealthWake::Drained => {
            shutdown.cancelled().await;
            Ok(())
        }
        HealthWake::Unhealthy => {
            shutdown.cancel();
            bail!("LLM became permanently unhealthy");
        }
        HealthWake::ChannelClosed(error) => {
            shutdown.cancel();
            Err(error).context("LLM health channel closed")
        }
    }
}

/// Resolve the public model names accepted by the frontend.
fn effective_served_model_names(model: &str, served_model_name: &[String]) -> Vec<String> {
    if served_model_name.is_empty() {
        vec![model.to_string()]
    } else {
        served_model_name.to_vec()
    }
}

/// What a server prepares before it builds its [`Llm`].
struct Prepared {
    tls: Option<ServerTls>,
    backends: LoadedModelBackends,
}

/// Run the startup checks that need neither a listener nor the [`Llm`]:
/// validate the configuration, build the TLS config, and load the model's chat
/// and text backends.
async fn prepare(
    config: &ServerConfig,
    registry: &ModelRegistry,
    llm: &LlmSource,
) -> Result<Prepared> {
    config.validate(registry).context("invalid OpenAI frontend configuration")?;
    if let LlmSource::EngineCore(engine_core) = llm {
        (engine_core.validate(config)).context("invalid engine-core configuration")?;
    }

    // Build the TLS server config once, up front, so a bad cert/key fails fast
    // before the (potentially long) engine handshake. gRPC uses the same TLS
    // material but its own context (ALPN h2).
    let tls = config
        .tls
        .as_ref()
        .map(|tls| ServerTls::build(tls, config.grpc_listener_mode.is_some()))
        .transpose()
        .context("invalid TLS configuration")?;

    // Load both backends from the same model metadata so they stay in sync.
    let backends = load_model_backends(
        &config.model,
        LoadModelBackendsOptions {
            revision: config.revision.clone(),
            tokenizer: config.tokenizer.clone(),
            hf_config: config.hf_config.clone(),
            skip_tokenizer_init: config.skip_tokenizer_init,
            hf_token: config.hf_token.clone(),
            hf_overrides: config.hf_overrides.clone(),
            generation_config: config.generation_config,
            override_generation_config: config.override_generation_config.clone(),
            renderer: config.renderer.clone(),
            tool_call_parser: config.tool_call_parser.clone(),
            reasoning_parser: config.reasoning_parser.clone(),
            language_model_only: config.language_model_only,
            chat_template: config.chat_template.clone(),
            trust_request_chat_template: config.trust_request_chat_template,
            chat_template_content_format: config.chat_template_content_format,
            default_chat_template_kwargs: config
                .default_chat_template_kwargs
                .clone()
                .unwrap_or_default(),
            limit_mm_per_prompt: config.limit_mm_per_prompt.clone(),
            mm_processor_kwargs: config.mm_processor_kwargs.clone(),
            media_access: config.media_access.clone(),
        },
        registry,
    )
    .await
    .context("failed to create chat/text backends")?;
    Ok(Prepared { tls, backends })
}

/// Build the shared application state for one configured model, its loaded
/// `backends`, and its [`Llm`]. When the server drives engine-core itself,
/// connect to it here and load any static LoRA adapters from `--lora-modules`.
async fn build_state(
    config: &ServerConfig,
    llm: LlmSource,
    backends: LoadedModelBackends,
    mm_processor_cache: Option<Arc<MmProcessorCache>>,
) -> Result<Arc<AppState>> {
    // If no served names are specified, fall back to the backend model path so
    // that the API always has at least one valid model ID. Use the same primary
    // public name for frontend-side metrics labels.
    let served_model_names = effective_served_model_names(&config.model, &config.served_model_name);
    let metrics_model_name = served_model_names[0].clone();
    let LoadedModelBackends {
        text_backend,
        chat_backend,
    } = backends;

    let (llm, engine_core) = match llm {
        LlmSource::EngineCore(engine_core) => {
            let (llm, server_info) = connect_engine_core(
                config,
                &engine_core,
                mm_processor_cache.as_ref(),
                text_backend.is_moe(),
                metrics_model_name.clone(),
            )
            .await?;
            (
                Box::new(llm) as Box<dyn Llm>,
                Some(EngineCoreState {
                    config: engine_core,
                    server_info,
                }),
            )
        }
        LlmSource::Provided(llm) => {
            // Its reader count comes from the engine-core handshake.
            if mm_processor_cache.is_some() {
                bail!("the shm multimodal processor cache requires an engine-core `Llm`");
            }
            (llm, None)
        }
    };
    let system_fingerprint = config.fingerprint_mode.fingerprint(llm.info().fingerprint.as_ref());
    let text = TextLlm::from_boxed(llm, text_backend)
        .with_served_model_name(metrics_model_name)
        .with_max_logprobs(config.max_logprobs)
        .with_structured_outputs_backend(config.structured_outputs_backend);

    let chat = ChatLlm::new(text, chat_backend)
        .with_tool_strict_level(config.tool_strict_level)
        .with_reasoning_effort_map(
            config
                .reasoning_effort_map
                .iter()
                .map(|(effort, value)| (effort.as_str().to_owned(), value.clone()))
                .collect(),
        )
        .with_exclude_tools_when_tool_choice_none(config.exclude_tools_when_tool_choice_none)
        .with_mm_processor_cache(mm_processor_cache)
        .with_media_concurrency(config.media_concurrency);

    let decisions = match config.decisions_read_strategy {
        Some(DecisionsReadStrategy::NextToken) => (NextTokenReads::probe(&chat))
            .inspect_err(|error| warn!("/v1/systemone and /v1/decisions are off: {error}"))
            .ok(),
        None => None,
    };

    let mut state = AppState::new(served_model_names, chat)
        .with_model_path(config.model.clone())
        .with_api_server_options(config.api_server_options)
        .with_api_keys(config.api_keys.clone())
        .context("failed to hash configured API keys")?
        .with_cors(config.cors.clone())
        .with_access_log(config.access_log.clone())
        .with_system_fingerprint(system_fingerprint)
        .with_decisions(decisions);
    if let Some(engine_core) = engine_core {
        state = state
            .with_default_mm_lora_modalities(
                engine_core.config.default_mm_loras.keys().copied().collect(),
            )
            .with_engine_core(engine_core);
    }
    let state = Arc::new(state);

    if let Some(engine_core) = state.engine_core() {
        // Load operator-configured static LoRA adapters before serving, failing
        // startup on any error like Python's `init_static_loras` does.
        lora::load_static_loras(
            &state,
            &engine_core.config.lora_modules,
            &engine_core.config.default_mm_loras,
        )
        .await?;
    }

    Ok(state)
}

/// Connect to engine-core as `engine_core` describes and drive it through an
/// [`EngineCoreLlm`].
async fn connect_engine_core(
    config: &ServerConfig,
    engine_core: &EngineCoreConfig,
    mm_processor_cache: Option<&Arc<MmProcessorCache>>,
    model_is_moe: bool,
    metrics_model_name: String,
) -> Result<(EngineCoreLlm, ServerInfoSnapshot)> {
    let coordinator_mode = engine_core.effective_coordinator_mode(model_is_moe);
    info!(
        engine_count = engine_core.engine_count(),
        model_is_moe,
        ?coordinator_mode,
        "resolved coordinator mode"
    );

    // Fix the histogram buckets before the engine connection records metrics.
    METRICS.set_custom_histogram_buckets(engine_core.custom_histogram_buckets.clone());
    let client = EngineCoreClient::connect(EngineCoreClientConfig {
        transport_mode: engine_core.transport_mode.clone(),
        coordinator_mode,
        model_name: metrics_model_name,
        client_index: 0,
        engine_stats_enabled: !engine_core.disable_log_stats,
        assign_kv_event_addresses: config.grpc_listener_mode.is_some(),
    })
    .await
    .context("failed to connect to engine core")?;
    let server_info = ServerInfoSnapshot::new(config, engine_core, &client);

    // The handshake is complete, so the engine world size (TP * PP) is known:
    // teach the shm cache its reader count before serving traffic. Until this
    // runs, all cache operations safely fall back to sending items inline.
    let mut mm_handouts = None;
    if let Some(cache) = mm_processor_cache {
        // A dense headless rank reports DP=1. Coordinated ranks keep the
        // deployment DP size and their workers have no shared cache receiver.
        let engine = client.ready_response();
        if engine.effective_data_parallel_size == 1 {
            let n_readers = engine.world_size as u32;
            info!(shm_name = %cache.shm_name(), n_readers, "shm mm processor cache reader count set");
            cache.set_n_readers(n_readers);
            // Only one engine is connected when there is a cache to share.
            let index = client.engine_indices()[0];
            cache.set_metrics(METRICS.mm_cache.resolve(client.model_name(), index));
            mm_handouts = Some(Arc::clone(cache) as Arc<dyn MmHandouts>);
        } else {
            warn!("Sending multimodal inputs inline for coordinated data parallel ranks.");
        }
        // Any workers using the segment have opened it by now.
        cache.unlink_name();
    }

    let llm = EngineCoreLlm::new(client)
        .with_log_stats(engine_core.log_stats_interval.filter(|_| !engine_core.disable_log_stats))
        .with_request_id_randomization(!engine_core.disable_request_id_randomization)
        .with_stream_interval(engine_core.stream_interval)
        .with_admission_limits(engine_core.admission_limits)
        .with_mm_handouts(mm_handouts);
    Ok((llm, server_info))
}

/// Extra routes merged into the finalized vLLM router.
type RouterExtension = Box<dyn FnOnce(Router) -> Router + Send>;

/// Where the server's [`Llm`] comes from.
#[allow(
    clippy::large_enum_variant,
    reason = "built once per server, so boxing the config would only burden callers"
)]
pub enum LlmSource {
    /// The server connects to engine-core and serves it through an
    /// [`EngineCoreLlm`].
    EngineCore(EngineCoreConfig),
    /// A caller-built `Llm`, such as a router over several engines or a client
    /// for a remote one. The server treats it as opaque, even when it is an
    /// [`EngineCoreLlm`]: routes and gRPC services that drive the engine-core
    /// client directly are not served.
    ///
    /// The server shuts it down after serving. If startup fails or is
    /// cancelled, it is dropped without [`Llm::shutdown`], so its `Drop` must
    /// release what it holds.
    Provided(Box<dyn Llm>),
}

/// The OpenAI-compatible HTTP server, with an optional gRPC server.
///
/// The server owns one `vllm-chat` facade, which in turn owns the lower
/// `vllm-text` and `vllm-llm` layers, and shuts them down before returning.
pub struct Server {
    config: ServerConfig,
    llm: LlmSource,
    registry: ModelRegistry,
    extend_router: RouterExtension,
    mm_processor_cache: Option<Arc<MmProcessorCache>>,
    drain: Option<CancellationToken>,
}

impl Server {
    /// Serve the `Llm` that `llm` describes, configured by `config`, with the
    /// model families in `registry`.
    pub fn new(config: ServerConfig, llm: LlmSource, registry: ModelRegistry) -> Self {
        Self {
            config,
            llm,
            registry,
            extend_router: Box::new(|router| router),
            mm_processor_cache: None,
            drain: None,
        }
    }

    /// Add an opt-in router extension.
    ///
    /// The extension receives the finalized vLLM router and can merge additional
    /// routes before the server starts accepting requests.
    pub fn router_extension(
        mut self,
        extend_router: impl FnOnce(Router) -> Router + Send + 'static,
    ) -> Self {
        self.extend_router = Box::new(extend_router);
        self
    }

    /// Share a shm multimodal processor cache with the engine's workers, which
    /// must have opened its segment by the end of the engine-core handshake.
    /// Requires [`LlmSource::EngineCore`].
    pub fn with_mm_processor_cache(
        mut self,
        mm_processor_cache: Option<Arc<MmProcessorCache>>,
    ) -> Self {
        self.mm_processor_cache = mm_processor_cache;
        self
    }

    /// Mark engine exit as expected once `drain` is cancelled (the launcher's
    /// SIGUSR1). The server keeps serving while the engines drain and, after
    /// its shutdown deadline, gives active connections a bounded window to
    /// finish sending responses already produced.
    pub fn with_drain_signal(mut self, drain: CancellationToken) -> Self {
        self.drain = Some(drain);
        self
    }

    /// Run the startup checks of [`Self::serve`] that need neither a listener
    /// nor the [`Llm`], then return without listening or connecting to
    /// engine-core.
    pub async fn dry_run(self) -> Result<()> {
        prepare(&self.config, &self.registry, &self.llm).await.map(drop)
    }

    /// Run the server until the supplied shutdown token is cancelled.
    pub async fn serve(self, shutdown: CancellationToken) -> Result<()> {
        serve(
            self.config,
            self.llm,
            self.registry,
            self.mm_processor_cache,
            shutdown,
            self.extend_router,
            self.drain,
        )
        .await
    }
}

async fn serve(
    config: ServerConfig,
    llm: LlmSource,
    registry: ModelRegistry,
    mm_processor_cache: Option<Arc<MmProcessorCache>>,
    shutdown: CancellationToken,
    extend_router: RouterExtension,
    drain: Option<CancellationToken>,
) -> Result<()> {
    // Also check shutdown during the (potentially long) model loading, startup
    // handshake and static LoRA loading.
    let (server_tls, state) = tokio::select! {
        result = async {
            let Prepared { tls, backends } = prepare(&config, &registry, &llm).await?;
            let state = build_state(&config, llm, backends, mm_processor_cache).await?;
            anyhow::Ok((tls, state))
        } => result?,
        _ = shutdown.cancelled() => return Ok(()),
    };
    let model = state.primary_model_name().to_owned();
    let mut app = extend_router(build_router(state.clone()));
    if let Some(root_path) = config.root_path.clone() {
        app = routes::with_root_path(app, root_path);
    }

    info!(model, "starting vLLM server");

    let listener = Listener::bind("OpenAI server", &config.listener_mode).await?;
    let bind_address = listener.local_addr_display()?;

    // Run HTTP and gRPC concurrently under a child token of the caller's shutdown
    // token. Caller cancellation propagates into both protocols; if either
    // protocol exits first, we cancel this child token so its sibling also
    // begins a graceful drain.
    let server_shutdown = shutdown.child_token();

    // Optionally bind the gRPC Inference server on a separate port. Bind
    // synchronously here so bind errors (port in use, permission denied, ...)
    // surface before serving rather than being deferred until shutdown.
    let grpc_setup = if let Some(grpc_listener_mode) = &config.grpc_listener_mode {
        let grpc_listener = Listener::bind("gRPC", grpc_listener_mode).await?;
        let addr = grpc_listener.local_addr_display()?;
        let grpc_tls = server_tls.as_ref().and_then(|tls| tls.grpc.clone());
        let message_limit = state.api_server_options.request_body_limit_bytes.unwrap_or(usize::MAX);
        let (health_reporter, health_service) = health_reporter();
        // Control and KvEvents drive the engine-core client directly, so they
        // are only served over an `EngineCoreLlm`.
        let engine_core = state.engine_core();
        let control_service = engine_core.map(|engine_core| {
            let manages_engine = engine_core.config.manages_engine;
            grpc::ControlGrpcService::new(
                grpc::ControlServiceImpl::new(state.clone())
                    .with_engine_shutdown(manages_engine.then(|| shutdown.clone())),
            )
            .max_decoding_message_size(message_limit)
        });
        let kv_events_service = engine_core.map(|_| {
            grpc::KvEventsGrpcService::new(grpc::KvEventsServiceImpl::new(
                state.clone(),
                server_shutdown.clone(),
            ))
        });
        let engine_health = grpc::EngineHealth::subscribe(state.llm());
        let health_monitor =
            grpc::HealthMonitor::register(health_reporter, engine_health, engine_core.is_some())
                .await;
        let inference_service =
            grpc::InferenceGrpcService::new(grpc::InferenceServiceImpl::new(state.clone()))
                .max_decoding_message_size(message_limit);
        let svc = TonicServer::builder()
            .http2_keepalive_interval(Some(GRPC_KEEPALIVE_INTERVAL))
            .http2_keepalive_timeout(Some(GRPC_KEEPALIVE_TIMEOUT))
            .layer(middleware::request_runtime_layer(state.clone()))
            .add_service(health_service)
            .add_optional_service(control_service)
            .add_service(inference_service)
            .add_optional_service(kv_events_service);
        Some((addr, grpc_listener, svc, grpc_tls, health_monitor))
    } else {
        None
    };

    let http_tls = server_tls.as_ref().map(|tls| tls.http.clone());
    let scheme = if http_tls.is_some() { "https" } else { "http" };
    let model = model.as_str();

    let force_shutdown = CancellationToken::new();
    let shutdown_deadline = Arc::new(OnceLock::new());
    let health_fut = monitor_llm_health(
        state.llm().subscribe_health(),
        server_shutdown.clone(),
        config.keep_alive_on_engine_death,
        drain.clone(),
    );

    // Spawn a task to trigger `force_shutdown` after shutdown deadline elapses.
    tokio::spawn({
        let shutdown = server_shutdown.clone();
        let force_shutdown = force_shutdown.clone();
        let shutdown_deadline = shutdown_deadline.clone();
        let mut shutdown_timeout = config.shutdown_timeout;
        let health = state.llm().subscribe_health();
        let drain = drain.clone();

        async move {
            shutdown.cancelled().await;
            if !*health.borrow() {
                shutdown_timeout = shutdown_timeout.max(UNHEALTHY_MIN_DRAIN_TIMEOUT);
            }
            let flush_grace = shutdown_flush_grace(drain.as_ref());
            let deadline = Instant::now() + shutdown_timeout;
            let _ = shutdown_deadline.set(deadline + flush_grace);

            if shutdown_timeout.is_zero() {
                force_shutdown.cancel();
            } else {
                sleep_until(deadline).await;
                force_shutdown.cancel();
            }
        }
    });

    // 0 disables keep-alive but still bounds the head read (default), so a
    // silent client cannot hold the connection open.
    let keep_alive_timeout = config.keep_alive_timeout;
    let timeouts = ConnectionTimeouts {
        header_read: if keep_alive_timeout.is_zero() {
            DEFAULT_KEEP_ALIVE_TIMEOUT
        } else {
            keep_alive_timeout
        },
        keep_alive_enabled: !keep_alive_timeout.is_zero(),
    };

    let http_fut = {
        let shutdown = server_shutdown.child_token();
        let server_shutdown = server_shutdown.clone();
        let force_shutdown = force_shutdown.clone();
        let drain = drain.clone();
        async move {
            let listener = match http_tls {
                Some(context) => MaybeTlsListener::tls(listener, context),
                None => MaybeTlsListener::plain(listener),
            };
            let server = serve_connections(listener, app, shutdown.cancelled_owned(), timeouts);
            tokio::pin!(server);

            info!(
                bind_address,
                scheme, model, "OpenAI server is ready to accept requests"
            );

            let result = tokio::select! {
                result = &mut server => {
                    result.context("HTTP server failed")
                }
                _ = force_shutdown.cancelled() => {
                    let flush_grace = shutdown_flush_grace(drain.as_ref());
                    if flush_grace.is_zero() {
                        warn!("HTTP graceful shutdown deadline elapsed; aborting server");
                        Ok(())
                    } else {
                        // The engines have already ended their requests; let
                        // final responses flush before closing connections.
                        tokio::select! {
                            result = &mut server => result.context("HTTP server failed"),
                            _ = tokio::time::sleep(flush_grace) => {
                                warn!("HTTP graceful shutdown deadline elapsed; aborting server");
                                Ok(())
                            }
                        }
                    }
                }
            };

            server_shutdown.cancel();
            result
        }
    };

    let grpc_fut = {
        let shutdown = server_shutdown.child_token();
        let server_shutdown = server_shutdown.clone();
        let force_shutdown = force_shutdown.clone();
        let drain = drain.clone();
        async move {
            let Some((addr, grpc_listener, svc, grpc_tls, health_monitor)) = grpc_setup else {
                // No gRPC configured: just wait for shutdown so we do not race the
                // join! by resolving early and tripping the cancellation token.
                shutdown.cancelled().await;
                return Ok(());
            };
            let tls = grpc_tls.is_some();
            let incoming = match grpc_tls {
                Some(context) => MaybeTlsListener::tls(grpc_listener, context),
                None => MaybeTlsListener::plain(grpc_listener),
            };
            let force = async move {
                force_shutdown.cancelled().await;
                let flush_grace = shutdown_flush_grace(drain.as_ref());
                if !flush_grace.is_zero() {
                    tokio::time::sleep(flush_grace).await;
                }
            };
            let server = health_monitor.serve(shutdown, force, |stop| {
                let server = svc.serve_with_incoming_shutdown(incoming, stop);
                async move {
                    let result = server.await.context("gRPC server failed");
                    server_shutdown.cancel();
                    result
                }
            });

            info!(%addr, tls, model, "gRPC server is ready to accept requests");

            server.await.unwrap_or_else(|| {
                warn!("gRPC graceful shutdown deadline elapsed; aborting server");
                Ok(())
            })
        }
    };

    let (http_res, grpc_res, health_res) = tokio::join!(http_fut, grpc_fut, health_fut);
    http_res.and(grpc_res)?;

    let shutdown_deadline = shutdown_deadline
        .get()
        .copied()
        .unwrap_or_else(|| Instant::now() + config.shutdown_timeout);
    let shutdown_result = state.shutdown(shutdown_deadline).await;
    health_res?;
    shutdown_result
}

/// Per-connection timeouts applied while serving HTTP/HTTPS.
#[derive(Clone, Copy)]
pub(crate) struct ConnectionTimeouts {
    /// HTTP/1 header-read timeout (bounds idle keep-alive and the head read).
    pub(crate) header_read: Duration,
    /// Whether HTTP/1 keep-alive is enabled; `false` closes after each response.
    pub(crate) keep_alive_enabled: bool,
}

/// Serve `app` per connection (HTTP/1) with a keep-alive idle timeout and
/// graceful drain. Hand-rolled on hyper because [`axum::serve()`] takes no config.
async fn serve_connections<L>(
    mut listener: L,
    app: Router,
    shutdown: impl Future<Output = ()> + Send,
    timeouts: ConnectionTimeouts,
) -> Result<()>
where
    L: axum::serve::Listener<Addr = ListenerAddr>,
{
    let graceful = GracefulShutdown::new();
    let mut shutdown = std::pin::pin!(shutdown);
    loop {
        let (io, addr) = tokio::select! {
            conn = listener.accept() => conn,
            () = &mut shutdown => break,
        };

        // Expose the TCP peer to handlers, as `ConnectInfo` does for `axum::serve`.
        let peer = match addr {
            ListenerAddr::Tcp(addr) => Some(ConnectInfo(addr)),
            ListenerAddr::Unix(_) => None,
        };
        let service =
            TowerToHyperService::new(app.clone().map_request(move |req: Request<Incoming>| {
                let mut req = req.map(Body::new);
                if let Some(peer) = peer {
                    req.extensions_mut().insert(peer);
                }
                req
            }));
        let mut builder = http1::Builder::new();
        builder.timer(TokioTimer::new()).header_read_timeout(timeouts.header_read);
        if !timeouts.keep_alive_enabled {
            builder.keep_alive(false);
        }
        let connection = builder.serve_connection(TokioIo::new(io), service);
        let connection = graceful.watch(connection);

        tokio::spawn(async move {
            if let Err(err) = connection.await {
                trace!(error = %err.as_report(), "failed to serve connection");
            }
        });
    }

    drop(listener);
    graceful.shutdown().await;
    Ok(())
}

/// The registry with the model families built into `vllm-chat`, for tests.
#[cfg(test)]
pub(crate) fn builtin_registry() -> ModelRegistry {
    let mut registry = ModelRegistry::new();
    registry.register(vllm_chat::register_builtin_models);
    registry
}

#[cfg(test)]
mod tests {
    use std::task::Poll;

    use super::*;

    #[test]
    fn effective_served_model_names_falls_back_to_backend_model() {
        assert_eq!(
            effective_served_model_names("backend-model", &[]),
            vec!["backend-model"]
        );
    }

    #[test]
    fn effective_served_model_names_preserves_public_names() {
        let served_names = vec!["public-model".to_string(), "public-alias".to_string()];

        assert_eq!(
            effective_served_model_names("backend-model", &served_names),
            served_names
        );
    }

    #[tokio::test]
    async fn unhealthy_llm_cancels_server_shutdown_and_returns_error() {
        let (health_tx, health) = watch::channel(true);
        let shutdown = CancellationToken::new();
        let mut monitor = Box::pin(monitor_llm_health(health, shutdown.clone(), false, None));

        assert!(futures::poll!(&mut monitor).is_pending());
        health_tx.send(false).expect("publish unhealthy LLM");

        let Poll::Ready(result) = futures::poll!(&mut monitor) else {
            panic!("health monitor did not react to an unhealthy LLM");
        };
        assert_eq!(
            result.unwrap_err().to_string(),
            "LLM became permanently unhealthy"
        );
        assert!(shutdown.is_cancelled());
    }

    #[tokio::test]
    async fn unhealthy_llm_remains_fatal_when_shutdown_is_already_requested() {
        let (health_tx, health) = watch::channel(true);
        let shutdown = CancellationToken::new();

        health_tx.send(false).expect("publish unhealthy LLM");
        shutdown.cancel();

        let result = monitor_llm_health(health, shutdown, false, None).await;
        assert_eq!(
            result.unwrap_err().to_string(),
            "LLM became permanently unhealthy"
        );
    }

    #[tokio::test]
    async fn keep_alive_ignores_unhealthy_llm_until_shutdown() {
        let (health_tx, health) = watch::channel(true);
        let shutdown = CancellationToken::new();
        let mut monitor = Box::pin(monitor_llm_health(health, shutdown.clone(), true, None));

        assert!(futures::poll!(&mut monitor).is_pending());
        health_tx.send(false).expect("publish unhealthy LLM");
        assert!(futures::poll!(&mut monitor).is_pending());
        assert!(!shutdown.is_cancelled());

        shutdown.cancel();
        let Poll::Ready(result) = futures::poll!(&mut monitor) else {
            panic!("health monitor did not finish during shutdown");
        };
        result.expect("keep-alive shutdown is graceful");
    }

    #[tokio::test]
    async fn unhealthy_llm_before_drain_is_still_fatal() {
        let (health_tx, health) = watch::channel(true);
        let shutdown = CancellationToken::new();
        let drain = CancellationToken::new();
        let mut monitor = Box::pin(monitor_llm_health(
            health,
            shutdown.clone(),
            false,
            Some(drain),
        ));

        assert!(futures::poll!(&mut monitor).is_pending());
        health_tx.send(false).expect("publish unhealthy LLM");

        let Poll::Ready(result) = futures::poll!(&mut monitor) else {
            panic!("health monitor did not react to an unhealthy LLM");
        };
        assert_eq!(
            result.unwrap_err().to_string(),
            "LLM became permanently unhealthy"
        );
        assert!(shutdown.is_cancelled());
    }

    #[tokio::test]
    async fn drained_engine_exit_is_expected_until_shutdown() {
        let (health_tx, health) = watch::channel(true);
        let shutdown = CancellationToken::new();
        let drain = CancellationToken::new();
        let mut monitor = Box::pin(monitor_llm_health(
            health,
            shutdown.clone(),
            false,
            Some(drain.clone()),
        ));

        assert!(futures::poll!(&mut monitor).is_pending());
        drain.cancel();
        assert!(futures::poll!(&mut monitor).is_pending());
        health_tx.send(false).expect("publish engine exit");
        assert!(futures::poll!(&mut monitor).is_pending());
        assert!(!shutdown.is_cancelled());

        shutdown.cancel();
        let Poll::Ready(result) = futures::poll!(&mut monitor) else {
            panic!("health monitor did not finish during shutdown");
        };
        result.expect("drained engine exit is expected");
    }
}
