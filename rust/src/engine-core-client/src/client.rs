// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use futures::future::join_all;
use itertools::Itertools;
use serde::Serialize;
use serde_json::Value as JsonValue;
use thiserror_ext::AsReport as _;
use tokio::sync::{Mutex, broadcast, mpsc};
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, info, trace, warn};

use crate::client::imp::{ClientInner, run_abort_loop, run_output_dispatcher_loop};
use crate::client::readiness::{RecheckGuard, run_readiness_loop};
use crate::coordinator::CoordinatorHandle;
use crate::error::{Error, Result, bail_invalid_client_config};
use crate::kv_events::{KvEventRelays, SequencedKvEventBatch};
use crate::metrics::{EngineLoadReport, EngineSleepState};
use crate::prompt_block_hasher::PromptBlockHasher;
use crate::protocol::dtype::ModelDtype;
use crate::protocol::handshake::EngineCoreReadyResponse;
use crate::protocol::lora::LoraRequest;
use crate::protocol::request::EngineCoreRequest;
use crate::protocol::utility::{
    CheckpointState, PauseMode, SleepLevel, StagingStatus, WeightUpdateState,
};
use crate::runtime::{BackgroundShutdownRuntime, build_zmq_runtime};
use crate::transport::{self, ConnectedEngine};

mod health;
pub(crate) mod imp;
mod output_channel;
mod readiness;
mod state;
mod stream;

pub use health::NotReady;
pub use state::RequestObserver;
pub use stream::{EngineCoreOutputStream, EngineCoreStreamDelivery, EngineCoreStreamOutput};

/// How often [`EngineCoreClient::wait_for_staging`] polls the workers, as
/// Python's `_STAGING_POLL_INTERVAL_S`: each poll costs the engines a step of
/// async-scheduling overlap.
const STAGING_POLL_INTERVAL: Duration = Duration::from_millis(500);

/// How the frontend acquires its request/response transport with Python
/// `EngineCoreProc`s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum TransportMode {
    /// The Rust process owns the startup handshake and allocates or binds the
    /// frontend transport addresses itself before replying to engine
    /// `HELLO` messages.
    HandshakeOwner {
        /// Shared handshake endpoint that engines dial during startup.
        handshake_address: String,
        /// Host/IP that engines should use to connect back to the frontend
        /// transport sockets.
        advertised_host: String,
        /// First data-parallel engine rank that this frontend connects to.
        ///
        /// The frontend whose range starts at rank 0 handshakes with every
        /// rank of the deployment; other frontends handshake only with their
        /// own engines.
        engine_start_index: u32,
        /// Total number of engines this frontend connects to.
        engine_count: usize,
        /// Deployment-wide data-parallel size. This is larger than
        /// `engine_count` when frontends partition ranks across nodes (hybrid
        /// or external DP LB).
        data_parallel_size: usize,
        /// Maximum time to wait for each startup phase to complete, or `None`
        /// to wait without limit.
        ready_timeout: Option<Duration>,
        /// Optional explicit bind address for the input ROUTER socket.
        local_input_address: Option<String>,
        /// Optional explicit bind address for the output PULL socket.
        local_output_address: Option<String>,
    },

    /// The Python supervisor has already bound the frontend transport
    /// listeners. Rust adopts them and waits for engine registration frames.
    /// `EngineCoreClient::connect` consumes each descriptor exactly once;
    /// copied integer values do not create additional descriptor ownership.
    Bootstrapped {
        /// Raw input ROUTER listener descriptor inherited from the supervisor.
        input_listener_fd: i32,
        /// Raw output PULL listener descriptor inherited from the supervisor.
        output_listener_fd: i32,
        /// First data-parallel engine rank expected to register on this
        /// transport.
        engine_start_index: u32,
        /// Total number of engines expected to register on this transport.
        engine_count: usize,
        /// Deployment-wide data-parallel size. This may be larger than
        /// `engine_count` when a supervisor partitions ranks across frontends.
        data_parallel_size: usize,
        /// Maximum time to wait for all expected engines to register, or
        /// `None` to wait without limit.
        ready_timeout: Option<Duration>,
    },
}

impl TransportMode {
    /// Return the deployment-wide data-parallel size for this transport.
    pub fn data_parallel_size(&self) -> usize {
        match self {
            Self::HandshakeOwner {
                data_parallel_size, ..
            }
            | Self::Bootstrapped {
                data_parallel_size, ..
            } => *data_parallel_size,
        }
    }

    /// Return the first data-parallel engine rank this frontend connects to.
    pub fn engine_start_index(&self) -> u32 {
        match self {
            Self::HandshakeOwner {
                engine_start_index, ..
            }
            | Self::Bootstrapped {
                engine_start_index, ..
            } => *engine_start_index,
        }
    }

    /// Validate the transport topology before opening any sockets.
    pub fn validate(&self) -> Result<()> {
        let data_parallel_size = self.data_parallel_size();
        if data_parallel_size == 0 {
            bail_invalid_client_config!("data parallel size must be at least 1");
        }
        if data_parallel_size > usize::from(u16::MAX) + 1 {
            bail_invalid_client_config!(
                "data parallel size ({data_parallel_size}) exceeds the two-byte engine identity limit"
            );
        }

        match self {
            Self::HandshakeOwner {
                engine_start_index,
                engine_count,
                ..
            }
            | Self::Bootstrapped {
                engine_start_index,
                engine_count,
                ..
            } => {
                if *engine_count == 0 {
                    bail_invalid_client_config!("engine count must be at least 1");
                }
                let engine_start_index = usize::try_from(*engine_start_index).map_err(|_| {
                    Error::InvalidClientConfig {
                        message: "engine start index does not fit usize".to_string(),
                    }
                })?;
                let engine_end_index =
                    engine_start_index.checked_add(*engine_count).ok_or_else(|| {
                        Error::InvalidClientConfig {
                            message: "engine start index + engine count overflows".to_string(),
                        }
                    })?;
                if engine_end_index > data_parallel_size {
                    bail_invalid_client_config!(
                        "connected engine range [{engine_start_index}, {engine_end_index}) exceeds data parallel size ({data_parallel_size})"
                    );
                }
            }
        }

        Ok(())
    }
}

/// Which coordinator implementation should be active when one is present for a
/// frontend client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoordinatorMode {
    /// Run the Rust in-process coordinator for managed `serve` deployments.
    InProc,
    /// Connect to an external coordinator owned by another process.
    External { address: String },
}

/// Configuration for connecting a Rust frontend client to an already running
/// Python `EngineCoreProc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineCoreClientConfig {
    /// Frontend-to-engine transport setup.
    pub transport_mode: TransportMode,
    /// Frontend-side coordinator behavior, or `None` when requests should flow
    /// directly to engines without any coordinator involvement.
    pub coordinator_mode: Option<CoordinatorMode>,
    /// Model name used for frontend-side metrics labels.
    pub model_name: String,
    /// Frontend client index stamped onto every request.
    pub client_index: u32,
    /// Whether the connected engines record stats, i.e. were not started with
    /// `--disable-log-stats`. When `false`, engines emit neither
    /// `SchedulerStats` nor request lifecycle events, so frontend metrics
    /// derived from them are not exported.
    pub engine_stats_enabled: bool,
    /// Whether to assign each engine a private KV event address during the
    /// handshake under [`TransportMode::HandshakeOwner`], so it publishes KV
    /// events to this frontend.
    pub assign_kv_event_addresses: bool,
}

impl EngineCoreClientConfig {
    /// Create a new client config with the given handshake address, expecting a
    /// single engine, and default values for all other fields.
    pub fn new_single(handshake_address: impl Into<String>) -> Self {
        Self {
            transport_mode: TransportMode::HandshakeOwner {
                handshake_address: handshake_address.into(),
                advertised_host: "127.0.0.1".to_string(),
                engine_start_index: 0,
                engine_count: 1,
                data_parallel_size: 1,
                ready_timeout: Some(Duration::from_secs(30)),
                local_input_address: None,
                local_output_address: None,
            },
            coordinator_mode: None,
            model_name: String::new(),
            client_index: 0,
            engine_stats_enabled: true,
            assign_kv_event_addresses: false,
        }
    }

    /// Validate the client topology before opening any transport sockets.
    pub fn validate(&self) -> Result<()> {
        self.transport_mode.validate()
    }

    /// Set the model name used by frontend-side metrics and diagnostics.
    pub fn with_model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = model_name.into();
        self
    }

    /// Override the client index stamped onto every outgoing request.
    pub fn with_client_index(mut self, client_index: u32) -> Self {
        self.client_index = client_index;
        self
    }

    /// Set whether the connected engines record stats.
    pub fn with_engine_stats_enabled(mut self, engine_stats_enabled: bool) -> Self {
        self.engine_stats_enabled = engine_stats_enabled;
        self
    }

    /// Override the optional coordinator mode for this client config.
    pub fn with_coordinator_mode(mut self, coordinator_mode: Option<CoordinatorMode>) -> Self {
        self.coordinator_mode = coordinator_mode;
        self
    }

    /// Override the locally bound input/output addresses for handshake-owned
    /// transport mode.
    ///
    /// This is primarily used by tests that want deterministic IPC endpoints
    /// while still exercising the handshake-owned startup path.
    pub fn with_local_input_output_addresses(
        mut self,
        local_input_address: Option<String>,
        local_output_address: Option<String>,
    ) -> Self {
        let TransportMode::HandshakeOwner {
            local_input_address: current_input,
            local_output_address: current_output,
            ..
        } = &mut self.transport_mode
        else {
            panic!("local input/output overrides are only valid in handshake-owned mode");
        };
        *current_input = local_input_address;
        *current_output = local_output_address;
        self
    }
}

/// The reason a request stream is being aborted when its output stream is
/// dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AbortCause {
    /// The consumer dropped the stream before the request reached a terminal
    /// engine output.
    #[default]
    DroppedStream,
    /// The frontend matched a stop string locally and intentionally stopped
    /// consuming the stream.
    StopStringMatched,
}

task_local::task_local! {
    static ABORT_CAUSE: AbortCause;
}

impl AbortCause {
    /// Return the abort cause currently associated with this task, or
    /// [`AbortCause::DroppedStream`] by default.
    pub fn current() -> Self {
        ABORT_CAUSE.try_get().unwrap_or_default()
    }

    /// Drop one value while marking the drop as happening for this abort cause.
    pub fn drop_as<T>(self, value: T) {
        ABORT_CAUSE.sync_scope(self, move || drop(value));
    }
}

/// Internal auto-abort work item sent from stream `Drop` handlers to the abort
/// worker.
#[derive(Debug, Clone)]
pub(crate) struct AbortRequest {
    request_id: String,
    cause: AbortCause,
}

/// Default ZMQ-based implementation that talks directly to a Python
/// `EngineCoreProc`.
pub struct EngineCoreClient {
    config: EngineCoreClientConfig,
    input_address: String,
    output_address: String,
    engines: Vec<ConnectedEngine>,
    inner: Arc<ClientInner>,
    coordinator: Option<CoordinatorHandle>,
    abort_tx: mpsc::UnboundedSender<AbortRequest>,
    /// Hashes prompt blocks for the engines, if they all accept the same hashes.
    prompt_block_hasher: Option<PromptBlockHasher>,
    /// Whether a profiling session is awaiting an explicit stop. Held across each
    /// start/stop utility call so a stale stop reply cannot clear a newer session.
    profile_active: Mutex<bool>,

    /// Runtime used to send messages to the engine and drive all background tasks.
    runtime: BackgroundShutdownRuntime,
    // Background tasks
    output_task: AbortOnDropHandle<()>,
    input_watch_task: AbortOnDropHandle<()>,
    dispatcher_task: AbortOnDropHandle<()>,
    abort_task: AbortOnDropHandle<()>,
    readiness_task: AbortOnDropHandle<()>,
    coordinator_output_task: Option<AbortOnDropHandle<()>>,
    coordinator_task: Option<AbortOnDropHandle<()>>,
    /// KV event relays, each started on the ZMQ runtime by its rank's first
    /// subscriber.
    kv_event_relays: KvEventRelays,
}

impl EngineCoreClient {
    /// Connect to Python `EngineCoreProc`s using the configured
    /// transport/coordinator modes.
    ///
    /// In handshake-owned mode this method drives the full engine startup
    /// handshake. In bootstrapped mode it binds the provided frontend
    /// sockets and waits for the expected engine registration frames.
    pub async fn connect(config: EngineCoreClientConfig) -> Result<Self> {
        config.validate()?;
        let runtime = build_zmq_runtime();
        let handle = runtime.handle().clone();
        let connect_task =
            AbortOnDropHandle::new(handle.spawn(Self::connect_on_runtime(config, runtime)));
        connect_task.await?
    }

    async fn connect_on_runtime(
        config: EngineCoreClientConfig,
        runtime: BackgroundShutdownRuntime,
    ) -> Result<Self> {
        let connected = match &config.transport_mode {
            TransportMode::HandshakeOwner {
                handshake_address,
                advertised_host,
                engine_start_index,
                engine_count,
                data_parallel_size,
                ready_timeout,
                local_input_address,
                local_output_address,
            } => {
                let enable_inproc_coordinator = match config.coordinator_mode {
                    None => false,
                    Some(CoordinatorMode::InProc) => true,
                    Some(CoordinatorMode::External { .. }) => {
                        return Err(Error::UnsupportedExternalCoordinator);
                    }
                };

                transport::connect_handshake(
                    handshake_address,
                    *engine_start_index,
                    *engine_count,
                    *data_parallel_size,
                    advertised_host,
                    local_input_address.as_deref(),
                    local_output_address.as_deref(),
                    enable_inproc_coordinator,
                    config.assign_kv_event_addresses,
                    *ready_timeout,
                )
                .await?
            }

            TransportMode::Bootstrapped {
                input_listener_fd,
                output_listener_fd,
                engine_start_index,
                engine_count,
                ready_timeout,
                ..
            } => {
                if let Some(CoordinatorMode::InProc) = config.coordinator_mode {
                    panic!("cannot use in-process coordinator with bootstrapped transport mode")
                }

                transport::connect_bootstrapped(
                    *input_listener_fd,
                    *output_listener_fd,
                    *engine_start_index,
                    *engine_count,
                    *ready_timeout,
                )
                .await?
            }
        };

        Self::from_connected(config, connected, runtime).await
    }

    /// Create a new client instance from the connected transport state after
    /// the startup handshake completes.
    async fn from_connected(
        config: EngineCoreClientConfig,
        connected: transport::ConnectedTransport,
        runtime: BackgroundShutdownRuntime,
    ) -> Result<Self> {
        validate_lora_capabilities(&connected.engines)?;
        let prompt_block_hasher = prompt_block_hasher(&connected.engines);
        let kv_event_relays = KvEventRelays::new(&connected.engines);
        let (output_tx, output_rx) = mpsc::channel(64);
        let (abort_tx, abort_rx) = mpsc::unbounded_channel();
        let engines = connected.engines;
        let inner = Arc::new(ClientInner::new(
            connected.input_send,
            runtime.handle().clone(),
            config.model_name.clone(),
            config.client_index,
            config.engine_stats_enabled,
            &engines,
        ));
        let input_watch_task =
            AbortOnDropHandle::new(runtime.spawn(transport::run_input_watch_loop(
                connected.input_recv,
                connected.input_events,
                engines.iter().map(|engine| engine.engine_id.clone()).collect(),
                output_tx.clone(),
            )));
        let output_task = AbortOnDropHandle::new(runtime.spawn(transport::run_output_loop(
            connected.output_socket,
            output_tx,
        )));
        let dispatcher_task = AbortOnDropHandle::new(
            runtime.spawn(run_output_dispatcher_loop(inner.clone(), output_rx)),
        );
        let abort_task =
            AbortOnDropHandle::new(runtime.spawn(run_abort_loop(inner.clone(), abort_rx)));
        let readiness_task =
            AbortOnDropHandle::new(runtime.spawn(run_readiness_loop(inner.clone())));

        // If any engine reported a dp_stats_address in its ready response, use it
        // as the external coordinator address.
        let dp_stats_address: Option<String> =
            engines.iter().find_map(|engine| engine.ready_response.dp_stats_address.clone());

        let (coordinator, coordinator_output_task, coordinator_task) =
            if let Some(coordinator_transport) = connected.coordinator {
                let (handle, runner) = CoordinatorHandle::new_inproc(
                    coordinator_transport.input_socket,
                    coordinator_transport.frontend_publish_socket,
                );
                let (coordinator_output_tx, coordinator_output_rx) = mpsc::channel(64);
                let coordinator_output_task =
                    AbortOnDropHandle::new(runtime.spawn(transport::run_output_loop(
                        coordinator_transport.output_socket,
                        coordinator_output_tx,
                    )));
                let coordinator_task = AbortOnDropHandle::new(
                    runtime.spawn(runner.run(coordinator_output_rx, inner.clone())),
                );
                (
                    Some(handle),
                    Some(coordinator_output_task),
                    Some(coordinator_task),
                )
            } else if let Some(address) =
                dp_stats_address.as_deref().or(match config.coordinator_mode.as_ref() {
                    Some(CoordinatorMode::External { address }) => Some(address.as_str()),
                    _ => None,
                })
            {
                let (handle, service) = CoordinatorHandle::connect_external(address).await?;
                let coordinator_task =
                    AbortOnDropHandle::new(runtime.spawn(service.run(inner.clone())));
                (Some(handle), None, Some(coordinator_task))
            } else {
                (None, None, None)
            };

        // Only engines with sleep mode can start paused, prepared for a
        // checkpoint. Asking here also fails startup with a clear error when
        // the engines predate the `is_inference_ready` utility.
        if engines.iter().all(|engine| engine.ready_response.enable_sleep_mode) {
            let ready = inner.is_inference_ready().await?;
            inner.readiness().start(ready);
        }

        Ok(Self {
            config,
            input_address: connected.input_address,
            output_address: connected.output_address,
            engines,
            inner,
            coordinator,
            abort_tx,
            prompt_block_hasher,
            profile_active: Mutex::new(false),
            runtime,
            output_task,
            input_watch_task,
            dispatcher_task,
            abort_task,
            readiness_task,
            coordinator_output_task,
            coordinator_task,
            kv_event_relays,
        })
    }

    /// Return the address of the input socket that the client uses to send
    /// requests to the engine.
    pub fn input_address(&self) -> &str {
        &self.input_address
    }

    /// Return the address of the output socket that the client listens on for
    /// engine responses.
    pub fn output_address(&self) -> &str {
        &self.output_address
    }

    /// Return the number of engines connected to this client.
    pub fn engine_count(&self) -> usize {
        self.engines.len()
    }

    /// Return the deployment-wide data-parallel size configured for this
    /// client.
    pub fn data_parallel_size(&self) -> usize {
        self.config.transport_mode.data_parallel_size()
    }

    #[cfg(test)]
    pub(crate) fn pending_utility_call_count(&self) -> usize {
        self.inner.pending_utility_call_count()
    }

    #[cfg(test)]
    pub(crate) fn readiness_recheck_pending(&self) -> bool {
        self.inner.readiness().pending_ask().is_some()
    }

    /// Return the engine-side indices connected to this client, as stamped on
    /// request output streams: an engine identity that does not encode an
    /// index maps to 0, as in [`Self::call`].
    pub fn engine_indices(&self) -> Vec<u32> {
        self.engines
            .iter()
            .map(|engine| engine.engine_id.engine_index().unwrap_or(0))
            .collect()
    }

    /// Return the engine identities of all engines connected to this client.
    pub fn engine_identities(&self) -> Vec<&[u8]> {
        self.engines.iter().map(|engine| &*engine.engine_id).collect()
    }

    /// Return the ready responses received from all engines on the input
    /// socket.
    pub fn ready_responses(&self) -> Vec<&EngineCoreReadyResponse> {
        self.engines.iter().map(|engine| &engine.ready_response).collect()
    }

    /// Subscribe to the KV event batches that the engine of a data-parallel
    /// rank publishes from now on. A subscriber that falls more than 1024
    /// batches behind skips ahead, leaving a gap in the sequence numbers.
    pub async fn subscribe_kv_events(
        &self,
        data_parallel_rank: u32,
    ) -> Result<broadcast::Receiver<Arc<SequencedKvEventBatch>>> {
        (self.kv_event_relays)
            .subscribe(data_parallel_rank, self.runtime.handle())
            .await
    }

    /// Return the first engine's ready response.
    ///
    /// Per-engine fields such as `data_parallel_rank` should be read through
    /// [`ready_responses`](Self::ready_responses).
    pub fn ready_response(&self) -> &EngineCoreReadyResponse {
        &self
            .engines
            .first()
            .expect("engine core client requires at least one engine")
            .ready_response
    }

    /// Whether every engine computes prompt logprobs. A request may go to any
    /// engine, so one engine without them (e.g. under
    /// `--kv-sharing-fast-prefill`) disables them for all.
    pub fn supports_prompt_logprobs(&self) -> bool {
        (self.engines.iter()).all(|engine| engine.ready_response.supports_prompt_logprobs)
    }

    /// The tightest engine-reported limit on the encoder cache tokens a
    /// request's multimodal items may need together, if any engine has one.
    pub fn max_mm_embeds_per_request(&self) -> Option<u64> {
        self.engines
            .iter()
            .filter_map(|engine| engine.ready_response.max_mm_embeds_per_request)
            .min()
    }

    /// Return the engine-reported effective model dtype.
    pub fn model_dtype(&self) -> ModelDtype {
        self.engines
            .first()
            .expect("engine core client requires at least one engine")
            .ready_response
            .dtype
    }

    /// Return the engine-reported Python vLLM version.
    pub fn vllm_version(&self) -> &str {
        self.engines
            .first()
            .expect("engine core client requires at least one engine")
            .ready_response
            .vllm_version
            .as_str()
    }

    /// Return the total number of GPU blocks summed across all connected
    /// engines.
    pub fn total_num_gpu_blocks(&self) -> u64 {
        self.engines.iter().map(|engine| engine.ready_response.num_gpu_blocks).sum()
    }

    /// Return the effective attention block size if all engines report the same value.
    pub fn effective_attention_block_size(&self) -> Option<u64> {
        let size = self.ready_response().effective_attention_block_size?;
        self.engines
            .iter()
            .all(|engine| engine.ready_response.effective_attention_block_size == Some(size))
            .then_some(size)
    }

    /// Return the tokens after each block that its prefix hash also covers, if
    /// every engine hashes blocks and all report the same value.
    pub fn num_hash_lookahead_tokens(&self) -> Option<u32> {
        let tokens = (self.engines.iter())
            .map(|engine| {
                Some(engine.ready_response.prefix_hash_config.as_ref()?.num_lookahead_tokens)
            })
            .all_equal_value()
            .ok()??;
        u32::try_from(tokens).ok()
    }

    /// Return the minimum engine-reported `max_model_len` across all engines.
    ///
    /// This is the auto-fitted value after KV cache profiling and may differ
    /// from the originally configured value.
    pub fn max_model_len(&self) -> u32 {
        self.engines
            .iter()
            .map(|engine| engine.ready_response.max_model_len as u32)
            .min()
            .expect("engine core client requires at least one engine")
    }

    /// Return the world size (TP * PP) from the parallel config, if available.
    pub fn world_size(&self) -> u64 {
        self.engines
            .first()
            .expect("engine core client requires at least one engine")
            .ready_response
            .world_size
    }

    /// Get the model name associated with this client used for metrics
    /// labeling.
    pub fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    /// Return whether the connected engines record stats.
    pub fn engine_stats_enabled(&self) -> bool {
        self.config.engine_stats_enabled
    }

    /// Return the latest load of the connected engines, combined across
    /// data-parallel engines. `None` when the engines do not record stats
    /// (`--disable-log-stats`) or none has sent them yet.
    pub fn load_report(&self) -> Option<EngineLoadReport> {
        self.inner.load_report()
    }

    /// Return whether the client still considers the engine healthy.
    pub fn is_healthy(&self) -> bool {
        self.inner.is_healthy()
    }

    /// Subscribe to engine health changes. The current value is `true` while
    /// the client is healthy and changes permanently to `false` on failure.
    pub fn subscribe_health(&self) -> tokio::sync::watch::Receiver<bool> {
        self.inner.subscribe_health()
    }

    /// Return the first persistent health error observed by the client, if any.
    pub fn health_error(&self) -> Option<Arc<Error>> {
        self.inner.health_error()
    }

    /// Subscribe to whether the engines can accept and process new requests.
    /// It is `false` while they are paused, asleep, or prepared for a
    /// checkpoint, or while a weight update has not finished successfully.
    pub fn subscribe_readiness(&self) -> tokio::sync::watch::Receiver<bool> {
        self.inner.readiness().subscribe()
    }
}

/// Build the prompt block hasher if every engine reports the same supported
/// prefix hash config. Requests can go to any engine, and an engine that
/// doesn't hash blocks has no use for the hashes.
fn prompt_block_hasher(engines: &[ConnectedEngine]) -> Option<PromptBlockHasher> {
    let config = (engines.iter())
        .map(|engine| engine.ready_response.prefix_hash_config.as_ref())
        .all_equal_value()
        .ok()??;
    let hasher = PromptBlockHasher::new(config);
    if hasher.is_none() {
        debug!(
            ?config,
            "engine prefix hash config not supported; engine hashes prompts"
        );
    }
    hasher
}

fn validate_lora_capabilities(engines: &[ConnectedEngine]) -> Result<()> {
    let first = engines.first().expect("engine core client requires at least one engine");
    for engine in engines {
        let ready = &engine.ready_response;
        if ready.supports_lora != (ready.max_loras > 0) {
            return Err(Error::UnexpectedHandshakeMessage {
                message: format!(
                    "engine {:?} reported inconsistent LoRA capability (supports_lora={}, max_loras={})",
                    engine.engine_id, ready.supports_lora, ready.max_loras
                ),
            });
        }
        if ready.supports_lora != first.ready_response.supports_lora
            || ready.max_loras != first.ready_response.max_loras
        {
            return Err(Error::UnexpectedHandshakeMessage {
                message: format!(
                    "engine {:?} reported LoRA capability inconsistent with engine {:?}",
                    engine.engine_id, first.engine_id
                ),
            });
        }
    }
    Ok(())
}

// Client API implementation.
impl EngineCoreClient {
    /// Add a new request to the engine and return a per-request raw output
    /// stream.
    ///
    /// With `sampling_params.stream_interval` above one, outputs after the
    /// first are delivered to the stream in batches of at least that many new
    /// tokens, and the terminal output is delivered immediately together with
    /// any held-back outputs. The stream still yields every raw output in
    /// order; batching only reduces how often the consuming task is woken.
    pub async fn call(&self, req: EngineCoreRequest) -> Result<EngineCoreOutputStream> {
        self.submit(req, None).await
    }

    /// Like [`Self::call`], with an observer that sees each of the request's
    /// outputs as the client receives it and is dropped when the request
    /// leaves the client. See [`RequestObserver`].
    pub async fn call_observed(
        &self,
        req: EngineCoreRequest,
        observer: Box<dyn RequestObserver>,
    ) -> Result<EngineCoreOutputStream> {
        self.submit(req, Some(observer)).await
    }

    async fn submit(
        &self,
        mut req: EngineCoreRequest,
        observer: Option<Box<dyn RequestObserver>>,
    ) -> Result<EngineCoreOutputStream> {
        req.client_index = self.config.client_index;
        req.validate()?;
        if req.block_hashes.is_none()
            && let Some(hasher) = &self.prompt_block_hasher
            && let Some(hash_request) = req.to_hash_request()
        {
            req.block_hashes = hasher.hash(hash_request);
        }
        trace!(
            request_id = %req.request_id,
            client_index = req.client_index,
            current_wave = req.current_wave,
            request = ?req,
            "sending add request"
        );

        let request_id = req.request_id.clone();
        let lora_name = req.lora_request.as_ref().map(|lora| lora.lora_name.clone());
        let data_parallel_rank = req.data_parallel_rank;
        let stream_interval = (req.sampling_params.as_ref())
            .and_then(|params| params.stream_interval)
            .unwrap_or(NonZeroU32::MIN);
        let sample_logprobs_width =
            (req.sampling_params.as_ref()).and_then(|params| params.sample_logprobs_width());
        let (engine_id, rx) = self.inner.register_request(
            request_id.clone(),
            lora_name,
            data_parallel_rank,
            stream_interval,
            observer,
        )?;

        // Construct the output stream first before actually sending the request to the engine.
        // This ensures that cancelling the future will properly clean up the request registration
        // via `Drop` of the stream.
        let stream = EngineCoreOutputStream::new(
            request_id.clone(),
            engine_id.engine_index().unwrap_or(0),
            sample_logprobs_width,
            self.abort_tx.clone(),
            rx,
        );

        // The engine that receives it wakes the other ranks if they are idle.
        if let Some(coordinator) = self.coordinator.as_ref() {
            req.current_wave = coordinator.snapshot().current_wave;
        }

        debug!(
            request_id = req.request_id,
            ?engine_id,
            "registered request to engine"
        );

        let result = self.inner.send_request_to_engine(&engine_id, req, stream).await;

        // Failed to send the request to the engine, roll back the registration.
        if result.is_err() {
            self.inner.rollback_request(&request_id);
        }

        result
    }

    /// Abort currently in-flight requests by request ID. Returns how many were
    /// still in flight.
    pub async fn abort(&self, ids: &[String]) -> Result<usize> {
        let abortable = self.inner.abortable_request_ids(ids)?;

        trace!(request_ids = ?ids, abortable_request_ids = ?abortable, "sending abort request ids");

        if abortable.is_empty() {
            return Ok(0);
        }

        // Finalize the consumer streams first, before the engine round-trip.
        let all_request_ids: Vec<String> = abortable.values().flatten().cloned().collect();
        let aborted = self.inner.abort_requests_locally(&all_request_ids).len();

        let mut first_error = None;
        for (engine_id, request_ids) in abortable {
            if let Err(error) = self.inner.do_abort_requests(&engine_id, &request_ids).await {
                if first_error.is_none() {
                    first_error = Some(error);
                } else {
                    warn!(
                        ?engine_id,
                        ?request_ids,
                        error = %error.as_report(),
                        "failed to abort request streams"
                    );
                }
            }
        }
        match first_error {
            Some(error) => Err(error),
            None => Ok(aborted),
        }
    }

    /// Call a typed utility method on all connected engines, returning one
    /// decoded result per connected engine if all calls succeed. The client
    /// waits for every engine outcome before returning an error so callers can
    /// safely compensate partially applied mutations.
    ///
    /// Callers should pass utility arguments using Rust tuple semantics so the
    /// encoded payload matches Python's `(client_index, call_id,
    /// method_name, args)` contract: `()`, `(arg,)`, `(arg1, arg2)`, etc.
    ///
    /// Once its requests are prepared, the call is not cancellable: dropping
    /// the returned future stops waiting, but the requests are still sent and
    /// their replies collected.
    pub async fn call_utility<T, A>(&self, method: &str, args: A) -> Result<Vec<T>>
    where
        T: serde::de::DeserializeOwned,
        A: serde::Serialize + std::fmt::Debug,
    {
        self.inner.call_utility(method, args, None).await
    }

    /// Call a utility method on all connected engines and return the shared
    /// result if every engine agrees.
    pub async fn call_utility_consensus<T, A>(&self, method: &str, args: A) -> Result<T>
    where
        T: serde::de::DeserializeOwned + std::fmt::Debug + PartialEq,
        A: serde::Serialize + std::fmt::Debug,
    {
        let results: Vec<T> = self.call_utility(method, args).await?;

        if results.iter().all_equal() {
            // `engine_count >= 1` is enforced during startup handshake so `results` must be
            // non-empty.
            Ok(results.into_iter().next().unwrap())
        } else {
            Err(Error::InconsistentUtilityResults {
                method: method.to_string(),
                values: format!("{results:?}"),
            })
        }
    }

    /// Execute `collective_rpc` on all engines and flatten all engine results
    /// into one list.
    pub async fn collective_rpc<A, K>(
        &self,
        method: &str,
        timeout: Option<f64>,
        args: A,
        kwargs: K,
    ) -> Result<Vec<rmpv::Value>>
    where
        A: serde::Serialize + std::fmt::Debug,
        K: serde::Serialize + std::fmt::Debug,
    {
        // Worker methods can change readiness, as a weight update does.
        let recheck = self.inner.readiness().recheck_after_call();
        self.collective_rpc_with(recheck, method, timeout, args, kwargs).await
    }

    /// [`Self::collective_rpc`] as a control call that passes `recheck`.
    async fn collective_rpc_with<A, K>(
        &self,
        recheck: RecheckGuard,
        method: &str,
        timeout: Option<f64>,
        args: A,
        kwargs: K,
    ) -> Result<Vec<rmpv::Value>>
    where
        A: serde::Serialize + std::fmt::Debug,
        K: serde::Serialize + std::fmt::Debug,
    {
        let results = self
            .inner
            .call_utility::<rmpv::Value, _>(
                "collective_rpc",
                (method, timeout, args, kwargs),
                Some(recheck),
            )
            .await?;

        Ok(results
            .into_iter()
            .flat_map(|result| match result {
                // Each engine's `collective_rpc` result is itself the worker-level result list.
                rmpv::Value::Array(results) => results,
                other => vec![other],
            })
            .collect())
    }

    /// Initialize the configured RL weight-transfer backend.
    pub async fn init_weight_transfer_engine(&self, init_info: JsonValue) -> Result<()> {
        self.collective_rpc(
            "init_weight_transfer_engine",
            None,
            Vec::<JsonValue>::new(),
            BTreeMap::from([("init_info".to_string(), init_info)]),
        )
        .await?;
        Ok(())
    }

    /// Release the trainer connection without shutting down inference.
    pub async fn shutdown_weight_transfer_engine(&self) -> Result<()> {
        self.collective_rpc(
            "shutdown_weight_transfer_engine",
            None,
            Vec::<JsonValue>::new(),
            BTreeMap::<String, JsonValue>::new(),
        )
        .await?;
        Ok(())
    }

    /// Stage the next weight version on every worker while the engines keep
    /// serving, and return once every worker has finished staging.
    pub async fn stage_weights(&self, update_info: JsonValue) -> Result<()> {
        self.collective_rpc(
            "stage_weights",
            None,
            Vec::<JsonValue>::new(),
            BTreeMap::from([("update_info".to_string(), update_info)]),
        )
        .await?;
        self.wait_for_staging().await
    }

    /// Wait until every worker has finished its last `stage_weights`, failing
    /// with [`Error::StagingFailed`] if any worker's stage failed.
    ///
    /// Workers cannot hold an RPC reply open without stalling model execution,
    /// so this polls their `staging_status`, which reports done when nothing
    /// was staged.
    async fn wait_for_staging(&self) -> Result<()> {
        loop {
            // A status read, so no readiness recheck as `collective_rpc` does.
            let per_engine: Vec<Vec<StagingStatus>> = self
                .call_utility(
                    "collective_rpc",
                    (
                        "staging_status",
                        None::<f64>,
                        Vec::<JsonValue>::new(),
                        BTreeMap::<String, JsonValue>::new(),
                    ),
                )
                .await?;
            let statuses = per_engine.into_iter().flatten().collect_vec();
            if statuses.iter().all(|status| status.done) {
                let errors = statuses.into_iter().filter_map(|status| status.error).collect_vec();
                return match errors.first() {
                    None => Ok(()),
                    Some(first_error) => Err(Error::StagingFailed {
                        failed_workers: errors.len(),
                        first_error: first_error.clone(),
                    }),
                };
            }
            tokio::time::sleep(STAGING_POLL_INTERVAL).await;
        }
    }

    /// Start a weight update for the base model, once staging has finished.
    ///
    /// Staging is checked on every worker first, so a failed stage fails the
    /// call before any worker starts.
    pub async fn start_weight_update(&self) -> Result<()> {
        self.wait_for_staging().await?;
        self.collective_rpc_with(
            self.inner.readiness().withdraw_until_recheck(),
            "start_weight_update",
            None,
            Vec::<JsonValue>::new(),
            BTreeMap::<String, JsonValue>::new(),
        )
        .await?;
        Ok(())
    }

    /// Start a weight update for the speculative draft model, once staging has
    /// finished, as [`Self::start_weight_update`].
    pub async fn start_draft_weight_update(&self) -> Result<()> {
        self.wait_for_staging().await?;
        self.collective_rpc_with(
            self.inner.readiness().withdraw_until_recheck(),
            "start_draft_weight_update",
            None,
            Vec::<JsonValue>::new(),
            BTreeMap::<String, JsonValue>::new(),
        )
        .await?;
        Ok(())
    }

    /// Apply one backend-specific weight metadata chunk.
    pub async fn update_weights(&self, update_info: JsonValue) -> Result<()> {
        self.collective_rpc(
            "update_weights",
            None,
            Vec::<JsonValue>::new(),
            BTreeMap::from([("update_info".to_string(), update_info)]),
        )
        .await?;
        Ok(())
    }

    /// Finish the current weight update and optionally commit `weight_version`.
    pub async fn finish_weight_update(&self, weight_version: Option<&str>) -> Result<()> {
        self.inner
            .call_utility::<(), _>(
                "finish_weight_update",
                (weight_version,),
                Some(self.inner.readiness().recheck_after_call()),
            )
            .await?;
        if let Some(weight_version) = weight_version {
            self.inner
                .call_utility::<(), _>("set_weight_version", (weight_version, true), None)
                .await?;
        }
        Ok(())
    }

    /// Set the committed weight version on every connected engine.
    pub async fn set_weight_version(&self, weight_version: &str) -> Result<()> {
        self.call_utility::<(), _>("set_weight_version", (weight_version,)).await?;
        Ok(())
    }

    /// Return the committed weight version agreed on by every connected engine.
    pub async fn get_weight_version(&self) -> Result<String> {
        self.call_utility_consensus("get_weight_version", ()).await
    }

    /// Return the committed weight version and worst weight update state across engines.
    pub async fn get_weight_info(&self) -> Result<(String, WeightUpdateState)> {
        let infos: Vec<(String, WeightUpdateState)> =
            self.call_utility("get_weight_info", ()).await?;
        if !infos.iter().map(|(version, _)| version).all_equal() {
            return Err(Error::InconsistentUtilityResults {
                method: "get_weight_info".to_string(),
                values: format!("{infos:?}"),
            });
        }
        let state = infos.iter().map(|(_, state)| *state).max().unwrap();
        let (version, _) = infos.into_iter().next().unwrap();
        Ok((version, state))
    }

    /// Check that every engine can run the model now, as Python's
    /// `AsyncLLM.check_health_generate`, waiting at most `timeout` for their
    /// answers: an idle engine runs a forward probe before it answers.
    pub async fn check_health_generate(
        &self,
        timeout: Duration,
    ) -> std::result::Result<(), NotReady> {
        self.inner.health_probes().check(&self.inner, timeout).await
    }

    /// Return whether the engine is currently sleeping at any level.
    pub async fn is_sleeping(&self) -> Result<bool> {
        self.call_utility_consensus("is_sleeping", ()).await
    }

    /// Reset the multi-modal cache.
    pub async fn reset_mm_cache(&self) -> Result<()> {
        self.call_utility::<(), _>("reset_mm_cache", ()).await?;
        Ok(())
    }

    /// Reset the encoder cache.
    pub async fn reset_encoder_cache(&self) -> Result<()> {
        self.call_utility::<(), _>("reset_encoder_cache", ()).await?;
        Ok(())
    }

    /// Reset the prefix cache and optionally the external connector cache.
    ///
    /// Under data parallel, returns `true` only when every engine confirms the
    /// reset (AND aggregation).
    pub async fn reset_prefix_cache(
        &self,
        reset_running_requests: bool,
        reset_connector: bool,
    ) -> Result<bool> {
        Ok(self
            .call_utility(
                "reset_prefix_cache",
                (reset_running_requests, reset_connector),
            )
            .await?
            .into_iter()
            .all(|reset| reset))
    }

    /// Load or refresh one LoRA adapter on every connected engine.
    pub async fn add_lora(&self, lora_request: &LoraRequest) -> Result<bool> {
        Ok(self
            .call_utility::<bool, _>("add_lora", (lora_request,))
            .await?
            .into_iter()
            .all(|loaded| loaded))
    }

    /// Remove one LoRA adapter from every connected engine.
    pub async fn remove_lora(&self, lora_id: u64) -> Result<bool> {
        Ok(self
            .call_utility::<bool, _>("remove_lora", (lora_id,))
            .await?
            .into_iter()
            .all(|removed| removed))
    }

    /// Put the engine to sleep.
    pub async fn sleep(
        &self,
        level: SleepLevel,
        mode: PauseMode,
        reset_connector: bool,
    ) -> Result<()> {
        let recheck = self.inner.readiness().withdraw_until_recheck();
        self.inner
            .call_utility::<(), _>("sleep", (level, mode, reset_connector), Some(recheck))
            .await?;
        self.inner.record_sleep_state(EngineSleepState::Asleep(level));
        Ok(())
    }

    /// Release KV cache memory while keeping model weights resident.
    pub async fn release_kv_cache_memory(&self, reset_connector: bool) -> Result<()> {
        self.call_utility::<(), _>("release_kv_cache_memory", (reset_connector,))
            .await?;
        self.inner.record_sleep_state(EngineSleepState::KvCacheReleased);
        Ok(())
    }

    /// Wake the engine from sleep, optionally limiting the wake-up to specific
    /// tags, and return whether every engine is fully awake.
    pub async fn wake_up(&self, tags: Option<Vec<String>>) -> Result<bool> {
        let recheck = self.inner.readiness().recheck_after_call();
        let fully_awake = self
            .inner
            .call_utility::<bool, _>("wake_up", (tags,), Some(recheck))
            .await?
            .into_iter()
            .all(|fully_awake| fully_awake);
        // A partial wake-up keeps the previous sleep state, as in Python.
        if fully_awake {
            self.inner.record_sleep_state(EngineSleepState::Awake);
        }
        Ok(fully_awake)
    }

    /// Pause generation (e.g. for weight updates). In `abort` and `wait` mode
    /// the engine rejects new requests with a retryable error until resume.
    pub async fn pause_generation(&self, mode: PauseMode, clear_cache: bool) -> Result<()> {
        let recheck = self.inner.readiness().withdraw_until_recheck();
        self.inner
            .call_utility::<(), _>("pause_generation", (mode, clear_cache), Some(recheck))
            .await?;
        Ok(())
    }

    /// Resume the scheduler after a pause
    pub async fn resume_scheduler(&self) -> Result<()> {
        let recheck = self.inner.readiness().recheck_after_call();
        self.inner.call_utility::<(), _>("resume_scheduler", (), Some(recheck)).await?;
        Ok(())
    }

    /// Start preparing every engine for a process checkpoint: drain with
    /// `mode`, then release the KV cache and what a checkpoint must not contain.
    /// Returns the first refusal from any engine. An engine that refuses
    /// changes nothing, but with data parallelism the others may have started.
    pub async fn checkpoint_prepare(&self, mode: PauseMode) -> Result<Option<String>> {
        let recheck = self.inner.readiness().withdraw_until_recheck();
        let refusals: Vec<Option<String>> =
            self.inner.call_utility("checkpoint_prepare", (mode,), Some(recheck)).await?;
        Ok(refusals.into_iter().flatten().next())
    }

    /// Bring back what `checkpoint_prepare` released and serve again.
    pub async fn checkpoint_restore(&self) -> Result<()> {
        let recheck = self.inner.readiness().recheck_after_call();
        self.inner
            .call_utility::<(), _>("checkpoint_restore", (), Some(recheck))
            .await?;
        Ok(())
    }

    /// Return the checkpoint lifecycle state and the error that failed it.
    ///
    /// Engines move independently: failed if any failed, otherwise the state
    /// all engines share, otherwise the transition in progress.
    pub async fn checkpoint_state(&self) -> Result<(CheckpointState, Option<String>)> {
        let mut states: Vec<(CheckpointState, Option<String>)> =
            self.call_utility("checkpoint_state", ()).await?;
        if let Some(index) = states.iter().position(|(state, _)| *state == CheckpointState::Failed)
        {
            return Ok(states.swap_remove(index));
        }
        let state = match states.iter().map(|(state, _)| *state).all_equal_value() {
            Ok(state) => state,
            Err(_) if states.iter().any(|(state, _)| *state == CheckpointState::Preparing) => {
                CheckpointState::Preparing
            }
            Err(_) => CheckpointState::Restoring,
        };
        Ok((state, None))
    }

    /// Return whether the scheduler is currently in any pause state.
    pub async fn is_scheduler_paused(&self) -> Result<bool> {
        self.call_utility_consensus("is_scheduler_paused", ()).await
    }

    /// Start profiling the engine.
    ///
    /// Fails with [`Error::ProfileAlreadyActive`] until [`Self::stop_profile`]
    /// ends the current session, even after the engine stopped collecting at
    /// `max_iterations`, and with [`Error::InvalidProfilePrefix`] for a prefix
    /// that is not a safe file name part.
    pub async fn start_profile(
        &self,
        profile_prefix: Option<&str>,
        delay_iterations: Option<u64>,
        max_iterations: Option<u64>,
        profiler_kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Result<()> {
        let mut active = self.profile_active.lock().await;
        if *active {
            return Err(Error::ProfileAlreadyActive);
        }
        if profile_prefix.is_some_and(|prefix| !valid_profile_prefix(prefix)) {
            return Err(Error::InvalidProfilePrefix);
        }

        // A cancelled start may still reach the engine, so only a reported
        // failure clears the session; otherwise a stop is needed.
        *active = true;
        if let Err(error) = self
            .call_utility::<(), _>(
                "profile",
                (
                    true,
                    profile_prefix,
                    delay_iterations,
                    max_iterations,
                    profiler_kwargs,
                ),
            )
            .await
        {
            *active = false;
            return Err(error);
        }
        Ok(())
    }

    /// Stop profiling the engine.
    pub async fn stop_profile(&self, profile_prefix: Option<&str>) -> Result<()> {
        let mut active = self.profile_active.lock().await;
        self.call_utility::<(), _>("profile", (false, profile_prefix)).await?;
        *active = false;
        Ok(())
    }

    /// Shut down local client tasks and close transport state.
    pub async fn shutdown(self) -> Result<()> {
        let Self {
            inner,
            abort_tx,
            runtime,
            output_task,
            input_watch_task,
            dispatcher_task,
            abort_task,
            readiness_task,
            coordinator_output_task,
            coordinator_task,
            kv_event_relays,
            ..
        } = self;

        info!("shutting down engine-core client");
        inner.shutdown();
        drop(abort_tx);

        // Abort all client tasks first, then await them.
        // Note the aborting orders here.
        let mut tasks = vec![
            readiness_task,
            abort_task,
            dispatcher_task,
            output_task,
            input_watch_task,
        ];
        tasks.extend(coordinator_task);
        tasks.extend(coordinator_output_task);
        tasks.extend(kv_event_relays.into_tasks());

        tasks.iter().for_each(|t| t.abort());
        join_all(tasks).await;
        drop(inner);
        drop(runtime);

        info!("engine-core client shut down");
        Ok(())
    }
}

/// Whether `prefix` is a safe trace file name prefix, as Python's
/// `validate_profile_prefix` decides.
pub(crate) fn valid_profile_prefix(prefix: &str) -> bool {
    let bytes = prefix.as_bytes();
    (1..=128).contains(&bytes.len())
        && bytes[0].is_ascii_alphanumeric()
        && bytes[1..]
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::time::Duration;

    use tokio::time::timeout;
    use zeromq::prelude::{Socket as _, SocketRecv as _, SocketSend as _};
    use zeromq::util::PeerIdentity;
    use zeromq::{DealerSocket, PullSocket, RouterSocket, SocketOptions};

    use super::*;
    use crate::EngineId;
    use crate::mock_engine::default_ready_response;
    use crate::protocol::output::EngineCoreFinishReason;
    use crate::protocol::request::EngineCoreRequestType;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn abort_still_notifies_other_engines_after_send_error() {
        let engine_0 = EngineId::from_engine_index(0);
        let engine_1 = EngineId::from_engine_index(1);
        assert!(engine_0 < engine_1);

        let mut router = RouterSocket::new();
        let input_events = router.monitor();
        let input_endpoint = router.bind("tcp://127.0.0.1:0").await.unwrap();

        let mut output_socket = PullSocket::new();
        let output_endpoint = output_socket.bind("tcp://127.0.0.1:0").await.unwrap();

        // Connect only engine 1 so sending to engine 0 fails immediately while
        // engine 1 remains reachable on the shared ROUTER socket.
        let mut options = SocketOptions::default();
        options.peer_identity(PeerIdentity::try_from(engine_1.clone()).unwrap());
        let mut dealer_1 = DealerSocket::with_options(options);
        dealer_1.connect(&input_endpoint.to_string()).await.unwrap();
        dealer_1.send("ready".into()).await.unwrap();
        let ready = router.recv().await.unwrap().into_vec();
        assert_eq!(EngineId::from(ready[0].to_vec()), engine_1);

        let (input_send, input_recv) = router.split();
        let connected = transport::ConnectedTransport {
            input_address: input_endpoint.to_string(),
            output_address: output_endpoint.to_string(),
            engines: vec![
                ConnectedEngine {
                    engine_id: engine_0.clone(),
                    ready_response: default_ready_response(),
                },
                ConnectedEngine {
                    engine_id: engine_1.clone(),
                    ready_response: default_ready_response(),
                },
            ],
            coordinator: None,
            input_send,
            input_recv,
            input_events,
            output_socket,
        };

        let config = EngineCoreClientConfig::new_single("tcp://127.0.0.1:0")
            .with_model_name("test-model")
            .with_engine_stats_enabled(false);
        let client = EngineCoreClient::from_connected(config, connected, build_zmq_runtime())
            .await
            .unwrap();

        let (routed_0, mut rx_0) = client
            .inner
            .register_request("req-0".to_string(), None, Some(0), NonZeroU32::MIN, None)
            .unwrap();
        assert_eq!(routed_0, engine_0);
        let (routed_1, mut rx_1) = client
            .inner
            .register_request("req-1".to_string(), None, Some(1), NonZeroU32::MIN, None)
            .unwrap();
        assert_eq!(routed_1, engine_1);

        let result = client.abort(&["req-0".to_string(), "req-1".to_string()]).await;
        assert!(result.is_err(), "abort must surface engine 0 send failure");

        for (rx, expected_id) in [(&mut rx_0, "req-0"), (&mut rx_1, "req-1")] {
            match rx.try_recv().unwrap().unwrap() {
                EngineCoreStreamDelivery::One(output) => {
                    assert_eq!(output.request_id, expected_id);
                    assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Abort));
                }
                other => panic!("expected single terminal abort output, got {other:?}"),
            }
        }

        let abort = timeout(Duration::from_secs(2), dealer_1.recv())
            .await
            .expect("healthy engine 1 must still receive Abort")
            .unwrap()
            .into_vec();
        assert_eq!(abort[0], EngineCoreRequestType::Abort.to_frame());
        let aborted_ids: Vec<String> = rmp_serde::from_slice(&abort[1]).unwrap();
        assert_eq!(aborted_ids, vec!["req-1".to_string()]);

        client.shutdown().await.unwrap();
    }
}
