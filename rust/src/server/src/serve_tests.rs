// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! End-to-end tests of a [`Server`] over a caller-built `Llm`
//! ([`LlmSource::Provided`]), serving HTTP on a Unix socket, and of the
//! engine-core connection it makes itself.

use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use hyper_util::rt::TokioIo;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::UnixStream;
use tokio::sync::{Notify, watch};
use tokio_util::sync::CancellationToken;
use tonic::transport::{Endpoint, Uri};
use tower::service_fn;
use vllm_chat::{ChatTemplateContentFormatOption, ParserSelection, RendererSelection};
use vllm_engine_core_client::protocol::output::{
    EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
};
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_engine_core_client::test_utils::{
    IpcNamespace, decode_add_request, spawn_mock_engine_task,
};
use vllm_engine_core_client::{EngineId, TransportMode};
use vllm_llm::{
    BoxGenerateOutputStream, GenerateRequest, GenerationTask, Llm, LlmFingerprint, LlmInfo,
    MmInputFormat,
};
use vllm_metrics::METRICS;
use vllm_mm_cache::{MmCacheConfig, MmProcessorShmCache};
use zeromq::ZmqMessage;
use zeromq::prelude::{SocketRecv, SocketSend};

use crate::config::{
    AccessLogConfig, ApiServerOptions, CoordinatorMode, CorsConfig, EngineCoreConfig,
    HttpListenerMode, ServerConfig,
};
use crate::grpc::pb;
use crate::grpc::pb::control_client::ControlClient;
use crate::server_info::ServerInfoSnapshot;
use crate::state::{AppState, EngineCoreState};
use crate::{LlmSource, Server, connect_engine_core};

/// An `Llm` that cannot take requests, fails for good when its generation
/// readiness is checked, and records whether it was shut down.
struct TestLlm {
    info: LlmInfo,
    health: watch::Sender<bool>,
    readiness: watch::Sender<bool>,
    shut_down: Arc<AtomicBool>,
    /// When set, the generation readiness check ends only once `abort` is
    /// called, like a request that is still generating.
    aborted: Option<Arc<Notify>>,
    /// Notified when a generation readiness check starts waiting for `abort`.
    entered: Arc<Notify>,
    /// Whether `abort` was called for every request (no request ids).
    aborted_all: Arc<AtomicBool>,
}

impl TestLlm {
    /// The `Llm`, and a flag that turns `true` once it is shut down.
    fn tracked() -> (Box<dyn Llm>, Arc<AtomicBool>) {
        let (llm, shut_down) = Self::build(None);
        (Box::new(llm), shut_down)
    }

    fn build(aborted: Option<Arc<Notify>>) -> (Self, Arc<AtomicBool>) {
        let shut_down = Arc::new(AtomicBool::new(false));
        let llm = Self {
            info: LlmInfo {
                max_model_len: 4096,
                mm_input_format: MmInputFormat::for_test(),
                supports_lora: false,
                allow_missing_mm_embeddings: false,
                is_kv_consumer: false,
                writes_aux_objects: false,
                vllm_version: "test".to_string(),
                fingerprint: Some(LlmFingerprint {
                    vllm_version: "test".to_string(),
                    config_hash: None,
                    tensor_parallel_size: 1,
                    pipeline_parallel_size: 1,
                    data_parallel_size: 1,
                    enable_expert_parallel: false,
                }),
                supported_tasks: vec![GenerationTask::Generate.into()],
                pooling_task: None,
            },
            health: watch::channel(true).0,
            readiness: watch::channel(true).0,
            shut_down: shut_down.clone(),
            aborted,
            entered: Arc::new(Notify::new()),
            aborted_all: Arc::new(AtomicBool::new(false)),
        };
        (llm, shut_down)
    }
}

#[async_trait::async_trait]
impl Llm for TestLlm {
    fn info(&self) -> &LlmInfo {
        &self.info
    }

    fn subscribe_health(&self) -> watch::Receiver<bool> {
        self.health.subscribe()
    }

    fn subscribe_readiness(&self) -> watch::Receiver<bool> {
        self.readiness.subscribe()
    }

    async fn check_health_generate(
        &self,
        _timeout: std::time::Duration,
    ) -> Result<(), vllm_llm::NotReady> {
        if let Some(aborted) = &self.aborted {
            self.entered.notify_one();
            aborted.notified().await;
            return Ok(());
        }
        self.health.send_replace(false);
        // Answer only once the server has reacted to the failure.
        tokio::time::sleep(Duration::from_millis(100)).await;
        Err(vllm_llm::NotReady::EngineDead)
    }

    async fn generate_n(
        &self,
        _request: GenerateRequest,
        _n: NonZeroU32,
    ) -> vllm_llm::Result<Vec<BoxGenerateOutputStream>> {
        Err(vllm_llm::Error::Unavailable {
            message: "no engine can take the request".to_string(),
        })
    }

    async fn abort(&self, external_ids: &[String]) -> vllm_llm::Result<usize> {
        if let Some(aborted) = &self.aborted {
            self.aborted_all.store(external_ids.is_empty(), Ordering::SeqCst);
            aborted.notify_one();
        }
        Ok(0)
    }

    async fn shutdown(self: Box<Self>) -> vllm_llm::Result<()> {
        self.shut_down.store(true, Ordering::SeqCst);
        Ok(())
    }
}

/// A config that serves the model in `model_dir`, which only needs a
/// `config.json` since no tokenizer is loaded, on the Unix socket `socket`,
/// with dev mode on.
fn server_config(model_dir: &Path, socket: &Path) -> ServerConfig {
    ServerConfig {
        model: model_dir.to_str().expect("utf-8 path").to_string(),
        revision: None,
        tokenizer: None,
        hf_config: None,
        skip_tokenizer_init: true,
        hf_token: None,
        hf_overrides: Default::default(),
        generation_config: Default::default(),
        override_generation_config: Default::default(),
        served_model_name: vec!["test-model".to_string()],
        listener_mode: HttpListenerMode::BindUnix {
            path: socket.to_str().expect("utf-8 path").to_string(),
        },
        grpc_listener_mode: None,
        tool_call_parser: ParserSelection::None,
        reasoning_parser: ParserSelection::None,
        tool_strict_level: None,
        structured_outputs_backend: StructuredOutputBackend::default(),
        renderer: RendererSelection::Auto,
        language_model_only: false,
        chat_template: None,
        decisions_read_strategy: None,
        default_chat_template_kwargs: None,
        reasoning_effort_map: HashMap::new(),
        trust_request_chat_template: false,
        exclude_tools_when_tool_choice_none: false,
        limit_mm_per_prompt: HashMap::new(),
        mm_processor_kwargs: HashMap::new(),
        media_access: Default::default(),
        media_concurrency: NonZeroUsize::MIN,
        chat_template_content_format: ChatTemplateContentFormatOption::Auto,
        max_logprobs: None,
        api_server_options: ApiServerOptions {
            server_dev_mode: true,
            ..ApiServerOptions::default()
        },
        fingerprint_mode: Default::default(),
        cors: CorsConfig::default(),
        access_log: AccessLogConfig::default(),
        tls: None,
        root_path: None,
        api_keys: Vec::new(),
        shutdown_timeout: Duration::from_secs(5),
        keep_alive_on_engine_death: false,
        keep_alive_timeout: Duration::from_secs(5),
    }
}

/// An engine-core config over `transport_mode` with every option at its default.
fn engine_core_config(transport_mode: TransportMode) -> EngineCoreConfig {
    EngineCoreConfig {
        transport_mode,
        coordinator_mode: CoordinatorMode::None,
        lora_modules: Vec::new(),
        default_mm_loras: Default::default(),
        allow_runtime_lora_updating: false,
        stream_interval: NonZeroU32::MIN,
        admission_limits: Default::default(),
        disable_log_stats: false,
        log_stats_interval: None,
        custom_histogram_buckets: Default::default(),
        disable_request_id_randomization: false,
        manages_engine: false,
        profiler: None,
    }
}

impl AppState {
    /// Set the engine-core connection of a state whose `EngineCoreLlm` the test
    /// connected itself, as if the server had with the config that `configure`
    /// changes from its defaults.
    pub(crate) fn with_test_engine_core(
        self,
        configure: impl FnOnce(&mut EngineCoreConfig),
    ) -> Self {
        // The client is connected already, so nothing reads the transport.
        let mut config = engine_core_config(TransportMode::Bootstrapped {
            input_listener_fd: -1,
            output_listener_fd: -1,
            engine_start_index: 0,
            engine_count: 1,
            data_parallel_size: 1,
            ready_timeout: None,
        });
        configure(&mut config);
        let server_info = ServerInfoSnapshot::new(
            &server_config(Path::new("model"), Path::new("server.sock")),
            &config,
            self.engine_core_client(),
        );
        self.with_engine_core(EngineCoreState {
            config,
            server_info,
        })
    }
}

/// Send one HTTP/1.1 request over the Unix socket at `socket`, retrying the
/// connection until the server listens, and return the status code.
async fn status_over_unix(socket: &Path, method: &str, uri: &str, body: &str) -> u16 {
    request_over_unix(socket, method, uri, body).await.0
}

/// Like [`status_over_unix`], with the response body.
async fn request_over_unix(socket: &Path, method: &str, uri: &str, body: &str) -> (u16, String) {
    let mut stream = None;
    for _ in 0..500 {
        if let Ok(connected) = UnixStream::connect(socket).await {
            stream = Some(connected);
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let mut stream = stream.expect("server should listen on its socket");
    let request = format!(
        "{method} {uri} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.expect("send request");
    let mut response = String::new();
    stream.read_to_string(&mut response).await.expect("read response");
    let status = response.split_whitespace().nth(1).expect("status line");
    let (_, body) = response.split_once("\r\n\r\n").expect("end of headers");
    (status.parse().expect("numeric status"), body.to_string())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn provided_llm_is_served_and_shut_down() {
    let model_dir = tempfile::tempdir().expect("create temp dir");
    std::fs::write(
        model_dir.path().join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )
    .expect("write config.json");
    let socket = model_dir.path().join("server.sock");
    let config = server_config(model_dir.path(), &socket);
    let (llm, shut_down) = TestLlm::tracked();
    let shutdown = CancellationToken::new();
    let server = tokio::spawn(
        Server::new(config, LlmSource::Provided(llm), crate::builtin_registry())
            .serve(shutdown.clone()),
    );

    assert_eq!(status_over_unix(&socket, "GET", "/health", "").await, 200);
    // Generation goes through the provided `Llm`, whose unavailability maps to
    // 503.
    let completion = r#"{"model":"test-model","prompt":[1,2,3],"max_tokens":1}"#;
    assert_eq!(
        status_over_unix(&socket, "POST", "/v1/completions", completion).await,
        503
    );
    // Routes that drive the engine-core client are not served, even in dev
    // mode.
    assert_eq!(
        status_over_unix(&socket, "POST", "/reset_prefix_cache", "").await,
        404
    );
    assert!(!shut_down.load(Ordering::SeqCst));

    shutdown.cancel();
    server.await.expect("join server").expect("serve");
    assert!(shut_down.load(Ordering::SeqCst));
}

/// Requests in flight when the engine dies get their error response before the
/// server exits, even under `--shutdown-timeout 0`.
#[tokio::test]
async fn engine_death_answers_in_flight_requests_before_exit() {
    let model_dir = tempfile::tempdir().expect("create temp dir");
    std::fs::write(
        model_dir.path().join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )
    .expect("write config.json");
    let socket = model_dir.path().join("server.sock");
    let mut config = server_config(model_dir.path(), &socket);
    config.shutdown_timeout = Duration::ZERO;
    let (llm, _) = TestLlm::tracked();
    // Like `vllm-rs`, drop the runtime, and the connections on it, as soon as
    // the server returns.
    let server = std::thread::spawn(move || {
        tokio::runtime::Runtime::new().expect("build runtime").block_on(
            Server::new(config, LlmSource::Provided(llm), crate::builtin_registry())
                .serve(CancellationToken::new()),
        )
    });

    assert_eq!(
        status_over_unix(&socket, "GET", "/health_generate", "").await,
        503
    );
    let error = server.join().expect("join server").expect_err("engine death is fatal");
    assert_eq!(error.to_string(), "LLM became permanently unhealthy");
}

/// A request still running at the drain deadline is aborted and gets its
/// response, and the server stops without waiting out the abort grace.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_deadline_aborts_in_flight_requests() {
    let model_dir = tempfile::tempdir().expect("create temp dir");
    std::fs::write(
        model_dir.path().join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )
    .expect("write config.json");
    let socket = model_dir.path().join("server.sock");
    let mut config = server_config(model_dir.path(), &socket);
    let drain = Duration::from_millis(300);
    config.shutdown_timeout = drain;
    let (llm, _) = TestLlm::build(Some(Arc::new(Notify::new())));
    let entered = llm.entered.clone();
    let aborted_all = llm.aborted_all.clone();
    let shutdown = CancellationToken::new();
    let server = tokio::spawn(
        Server::new(
            config,
            LlmSource::Provided(Box::new(llm)),
            crate::builtin_registry(),
        )
        .serve(shutdown.clone()),
    );

    assert_eq!(status_over_unix(&socket, "GET", "/health", "").await, 200);
    let request = tokio::spawn({
        let socket = socket.clone();
        async move { status_over_unix(&socket, "GET", "/health_generate", "").await }
    });
    entered.notified().await;

    let started = Instant::now();
    shutdown.cancel();

    let status = tokio::time::timeout(Duration::from_secs(3), request)
        .await
        .expect("the request ends once it is aborted")
        .expect("join request");
    assert_eq!(status, 200);
    assert!(aborted_all.load(Ordering::SeqCst));
    // Aborted at the deadline, not earlier.
    assert!(started.elapsed() >= drain, "{:?}", started.elapsed());

    tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .expect("the server stops once the request ends, before the grace ends")
        .expect("join server")
        .expect("serve");
}

/// A request still generating at the drain deadline is answered with the
/// retryable "shutting down" error, and the engine is told to stop it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drain_deadline_answers_in_flight_requests_with_retryable_error() {
    let model_dir = tempfile::tempdir().expect("create temp dir");
    std::fs::write(
        model_dir.path().join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":128}"#,
    )
    .expect("write config.json");
    let socket = model_dir.path().join("server.sock");
    let mut config = server_config(model_dir.path(), &socket);
    config.shutdown_timeout = Duration::from_millis(300);
    config.api_server_options.enable_scale_out = true;

    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (generating_tx, generating_rx) = tokio::sync::oneshot::channel();
    let (stop_engine, engine) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(0),
        move |dealer, push| {
            Box::pin(async move {
                let add = dealer.recv().await.expect("recv add request").into_vec();
                let request_id = decode_add_request(&add).request_id;
                let outputs: EngineCoreOutputs = RequestBatchOutputs {
                    outputs: vec![EngineCoreOutput {
                        request_id,
                        new_token_ids: vec![7],
                        ..Default::default()
                    }],
                    ..Default::default()
                }
                .into();
                push.send(ZmqMessage::from(
                    rmp_serde::to_vec_named(&outputs).expect("encode outputs"),
                ))
                .await
                .expect("send outputs");
                generating_tx.send(()).expect("report the first output");

                let abort = dealer.recv().await.expect("recv abort").into_vec();
                assert_eq!(abort[0].as_ref(), b"\x01");
            })
        },
    );
    let engine_core = engine_core_config(TransportMode::HandshakeOwner {
        handshake_address,
        advertised_host: "127.0.0.1".to_string(),
        engine_start_index: 0,
        engine_count: 1,
        data_parallel_size: 1,
        ready_timeout: Some(Duration::from_secs(10)),
        local_input_address: Some(ipc.input_endpoint()),
        local_output_address: Some(ipc.output_endpoint()),
    });
    let shutdown = CancellationToken::new();
    let server = tokio::spawn(
        Server::new(
            config,
            LlmSource::EngineCore(engine_core),
            crate::builtin_registry(),
        )
        .serve(shutdown.clone()),
    );

    let request = tokio::spawn({
        let socket = socket.clone();
        async move {
            let body = r#"{"token_ids":[11,22],"sampling_params":{"max_tokens":16}}"#;
            request_over_unix(&socket, "POST", "/inference/v1/generate", body).await
        }
    });
    generating_rx.await.expect("the engine got the request");
    shutdown.cancel();

    let (status, body) = tokio::time::timeout(Duration::from_secs(3), request)
        .await
        .expect("the request ends at the deadline")
        .expect("join request");
    assert_eq!(status, 503, "{body}");
    assert!(
        body.contains("Server is shutting down. Please retry on another instance."),
        "{body}"
    );

    tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .expect("the server stops once the request ends")
        .expect("join server")
        .expect("serve");
    let _ = stop_engine.send(());
    engine.await.expect("mock engine task");
}

/// The routes and services over engine-core follow its config.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn engine_core_config_selects_routes_and_services() {
    for enabled in [false, true] {
        let model_dir = tempfile::tempdir().expect("create temp dir");
        std::fs::write(
            model_dir.path().join("config.json"),
            r#"{"model_type":"qwen3","vocab_size":128}"#,
        )
        .expect("write config.json");
        let socket = model_dir.path().join("server.sock");
        let grpc_socket = model_dir.path().join("grpc.sock");
        let mut config = server_config(model_dir.path(), &socket);
        config.grpc_listener_mode = Some(HttpListenerMode::BindUnix {
            path: grpc_socket.to_str().expect("utf-8 path").to_string(),
        });

        let ipc = IpcNamespace::new().expect("create ipc namespace");
        let handshake_address = ipc.handshake_endpoint();
        let (stop_engine, engine) = spawn_mock_engine_task(
            handshake_address.clone(),
            EngineId::from_engine_index(0),
            |_dealer, _push| Box::pin(async {}),
        );
        let engine_core = EngineCoreConfig {
            allow_runtime_lora_updating: enabled,
            manages_engine: enabled,
            profiler: enabled.then(|| "torch".to_string()),
            ..engine_core_config(TransportMode::HandshakeOwner {
                handshake_address,
                advertised_host: "127.0.0.1".to_string(),
                engine_start_index: 0,
                engine_count: 1,
                data_parallel_size: 1,
                ready_timeout: Some(Duration::from_secs(10)),
                local_input_address: Some(ipc.input_endpoint()),
                local_output_address: Some(ipc.output_endpoint()),
            })
        };
        let shutdown = CancellationToken::new();
        let server = tokio::spawn(
            Server::new(
                config,
                LlmSource::EngineCore(engine_core),
                crate::builtin_registry(),
            )
            .serve(shutdown.clone()),
        );

        // A registered POST-only route answers GET with 405.
        let expected = if enabled { 405 } else { 404 };
        for uri in ["/v1/load_lora_adapter", "/start_profile"] {
            let status = status_over_unix(&socket, "GET", uri, "").await;
            assert_eq!(status, expected, "{uri} enabled={enabled}");
        }
        let (status, info) =
            request_over_unix(&socket, "GET", "/server_info?config_format=json", "").await;
        assert_eq!(status, 200, "{info}");
        let info: serde_json::Value = serde_json::from_str(&info).expect("decode server info");
        let config = &info["rust_frontend_config"];
        assert_eq!(config["allow_runtime_lora_updating"], enabled);
        assert_eq!(config["api_server_options"]["server_dev_mode"], true);

        let channel = Endpoint::from_static("http://localhost")
            .connect_with_connector(service_fn(move |_: Uri| {
                let socket = grpc_socket.clone();
                async move { UnixStream::connect(socket).await.map(TokioIo::new) }
            }))
            .await
            .expect("connect to the gRPC server");
        let accepted = ControlClient::new(channel).shutdown(pb::ShutdownRequest {}).await;
        assert_eq!(accepted.is_ok(), enabled, "{accepted:?}");
        // The RPC cancels the token of the caller that manages the engine.
        assert_eq!(shutdown.is_cancelled(), enabled);

        shutdown.cancel();
        server.await.expect("join server").expect("serve");
        let _ = stop_engine.send(());
        engine.await.expect("mock engine task");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mm_cache_lookups_are_labeled_with_the_engine_sharing_the_cache() {
    let cache = MmProcessorShmCache::create(MmCacheConfig {
        shm_name: MmCacheConfig::unique_shm_name(),
        data_buffer_size: 1 << 20,
        max_object_size: 1 << 16,
    })
    .expect("create shm cache");
    let cache = Arc::new(cache);

    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let (shutdown, engine) = spawn_mock_engine_task(
        handshake_address.clone(),
        EngineId::from_engine_index(3),
        |_dealer, _push| Box::pin(async {}),
    );
    let engine_core = engine_core_config(TransportMode::HandshakeOwner {
        handshake_address,
        advertised_host: "127.0.0.1".to_string(),
        engine_start_index: 3,
        engine_count: 1,
        data_parallel_size: 4,
        ready_timeout: Some(Duration::from_secs(10)),
        local_input_address: Some(ipc.input_endpoint()),
        local_output_address: Some(ipc.output_endpoint()),
    });
    let config = server_config(Path::new("model"), Path::new("server.sock"));
    let model_name = "with-mm-cache";
    let (llm, _) = connect_engine_core(
        &config,
        &engine_core,
        Some(&cache),
        false,
        model_name.to_string(),
    )
    .await
    .expect("connect to the mock engine");

    cache.pins().record_lookups(3, 1);
    let rendered = METRICS.render().expect("render metrics");
    let mut series: Vec<_> = rendered
        .lines()
        .filter(|line| line.starts_with("vllm:mm_cache_") && line.contains(model_name))
        .collect();
    series.sort_unstable();
    expect_test::expect![[r#"
        vllm:mm_cache_hits_total{model_name="with-mm-cache",engine="3"} 1
        vllm:mm_cache_queries_total{model_name="with-mm-cache",engine="3"} 3"#]]
    .assert_eq(&series.join("\n"));

    let _ = shutdown.send(());
    engine.await.expect("mock engine task");
    Box::new(llm).shutdown().await.expect("shut down");
}
