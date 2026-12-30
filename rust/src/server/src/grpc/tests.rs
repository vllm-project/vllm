// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;
use std::fs;
use std::future::Future;
use std::io;
use std::os::fd::IntoRawFd;
use std::os::unix::net::UnixListener;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use futures::StreamExt as _;
use hyper_util::rt::TokioIo;
use openssl::ssl::{SslConnector, SslFiletype, SslMethod};
use rmpv::Value;
use serial_test::serial;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpStream;
use tokio_openssl::SslStream;
use tonic::transport::{Channel, Endpoint, Server as TonicServer, Uri};
use tonic::{Code, Request, Status};
use tonic_health::pb::HealthCheckRequest;
use tonic_health::pb::health_check_response::ServingStatus as HealthServingStatus;
use tonic_health::pb::health_client::HealthClient;
use tonic_health::server::health_reporter;
use tower::service_fn;
use vllm_chat::multimodal::{MmLimitPerPrompt, MmLimitSpec, MmModality, MmProcessorCache};
use vllm_chat::{
    ChatBackend, ChatLlm, ChatRenderer, ChatRequest, ChatTextBackend, DefaultChatOutputProcessor,
    DynChatOutputProcessor, DynChatRenderer, NewChatOutputProcessorOptions, ParserSelection,
    RenderedPrompt, ResolvedParsers,
};
use vllm_engine_core_client::mock_engine::{
    DEFAULT_MOCK_BLOCK_SIZE, DEFAULT_MOCK_MAX_MODEL_LEN, DEFAULT_MOCK_NUM_GPU_BLOCKS,
    MockEngineConfig, connect_to_bootstrapped_frontend, default_ready_response,
};
use vllm_engine_core_client::protocol::decode_value;
use vllm_engine_core_client::protocol::dtype::TensorDtype;
use vllm_engine_core_client::protocol::handshake::{
    EngineCoreReadyResponse, KvEventsConfig, PrefixHashConfig,
};
use vllm_engine_core_client::protocol::kv_events::{
    BlockRemoved, BlockStored, ExternalBlockHash, ExtraKeyValue, KvCacheEvent, KvEventBatch,
};
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmKwargValue,
};
use vllm_engine_core_client::protocol::output::{
    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs, StopReason,
    UtilityCallOutput,
};
use vllm_engine_core_client::protocol::request::{BlockHash, EngineCoreRequest};
use vllm_engine_core_client::protocol::tensor::WireTensor;
use vllm_engine_core_client::protocol::utility::{UtilityOutput, UtilityResultEnvelope};
use vllm_engine_core_client::test_utils::{
    IpcNamespace, MockKvEventPublisher, decode_add_request, decode_prompt_token_ids,
    spawn_mock_engine_task_with_ready,
};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig, EngineId, TransportMode};
use vllm_llm::EngineCoreLlm;
use vllm_metrics::METRICS;
use vllm_mm_cache::{MmCacheConfig, MmHandouts, MmProcessorShmCache};
use vllm_text::tokenizer::DynTokenizer;
use vllm_text::{Prompt, SamplingHints, TextBackend};
use vllm_tokenizer::test_utils::{PanickingTokenizer, TestTokenizer};
use zeromq::prelude::{SocketRecv, SocketSend};
use zeromq::{DealerSocket, PushSocket, ZmqMessage};

use super::control::kv_event_sources;
use super::health::{EngineHealth, HealthMonitor};
use super::pb::control_client::ControlClient;
use super::pb::inference_client::InferenceClient;
use super::{
    ControlServer, ControlServiceImpl, InferenceServer, InferenceServiceImpl, KvEventsServiceImpl,
    pb,
};
use crate::listener::{Listener, MaybeTlsListener};
use crate::state::AppState;
use crate::tls;
use crate::tls::ReloadableTls;
use crate::tls::tests::{TestCerts, server_tls};

mod remote_llm;

// ========================================================================================
// Helpers (mirrors the patterns in routes/tests.rs)
// ========================================================================================

type TestFuture<'a> = Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

fn boxed_test_future<'a>(future: impl Future<Output = ()> + Send + 'a) -> TestFuture<'a> {
    Box::pin(future)
}

struct MockEngineTask {
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    join_handle: Option<tokio::task::JoinHandle<()>>,
}

impl MockEngineTask {
    fn new(
        (shutdown_tx, join_handle): (
            tokio::sync::oneshot::Sender<()>,
            tokio::task::JoinHandle<()>,
        ),
    ) -> Self {
        Self {
            shutdown_tx: Some(shutdown_tx),
            join_handle: Some(join_handle),
        }
    }
}

impl Future for MockEngineTask {
    type Output = Result<(), tokio::task::JoinError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(shutdown_tx) = self.shutdown_tx.take() {
            let _ = shutdown_tx.send(());
        }
        match self.join_handle.as_mut() {
            Some(join_handle) => Pin::new(join_handle).poll(cx),
            None => Poll::Ready(Ok(())),
        }
    }
}

impl Drop for MockEngineTask {
    fn drop(&mut self) {
        if let Some(join_handle) = &self.join_handle {
            join_handle.abort();
        }
    }
}

fn request_output(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
) -> EngineCoreOutput {
    EngineCoreOutput {
        request_id: request_id.to_string(),
        new_token_ids,
        stop_reason: (finish_reason == Some(EngineCoreFinishReason::Repetition))
            .then(|| StopReason::Text("repetition_detected".into())),
        finish_reason,
        ..Default::default()
    }
}

fn engine_outputs_for_request(
    request_id: &str,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
) -> EngineCoreOutputs {
    RequestBatchOutputs {
        outputs: output_specs
            .into_iter()
            .map(|(token_ids, finish_reason)| request_output(request_id, token_ids, finish_reason))
            .collect(),
        ..Default::default()
    }
    .into()
}

fn default_stream_output_specs() -> Vec<(Vec<u32>, Option<EngineCoreFinishReason>)> {
    vec![
        (vec![b'h' as u32], None),
        (vec![b'i' as u32], None),
        (vec![b'!' as u32], Some(EngineCoreFinishReason::Stop)),
    ]
}

async fn send_outputs(push: &mut PushSocket, outputs: EngineCoreOutputs) {
    push.send(ZmqMessage::from(
        rmp_serde::to_vec_named(&outputs).expect("encode outputs"),
    ))
    .await
    .expect("send outputs");
}

async fn reply_utility_bool(
    dealer: &mut DealerSocket,
    push: &mut PushSocket,
    expected_method: &str,
    result: bool,
) {
    reply_utility(dealer, push, expected_method, Value::Boolean(result)).await;
}

/// Answer the next utility call, which must be `expected_method`, and return
/// its arguments.
async fn reply_utility(
    dealer: &mut DealerSocket,
    push: &mut PushSocket,
    expected_method: &str,
    result: Value,
) -> Value {
    let frames = recv_engine_message(dealer).await;
    assert_eq!(frames[0].as_ref(), &[0x03]);
    let payload = decode_value(&frames[1]).expect("decode utility payload");
    let fields = payload.as_array().expect("utility payload array");
    let call_id = fields[1].as_u64().expect("utility call id");
    assert_eq!(fields[2].as_str(), Some(expected_method));
    send_outputs(
        push,
        UtilityCallOutput {
            output: UtilityOutput {
                call_id: call_id.into(),
                failure_message: None,
                result: Some(UtilityResultEnvelope::without_type_info(result)),
            },
            ..Default::default()
        }
        .into(),
    )
    .await;
    fields[3].clone()
}

async fn recv_engine_message(dealer: &mut DealerSocket) -> Vec<bytes::Bytes> {
    dealer.recv().await.expect("recv engine message").into_vec()
}

#[derive(Clone)]
struct FakeTextBackend {
    tokenizer: DynTokenizer,
    sampling_hints: SamplingHints,
    /// Serve as with `--skip-tokenizer-init`: token IDs only.
    skip_tokenizer_init: bool,
}

impl Default for FakeTextBackend {
    fn default() -> Self {
        Self {
            tokenizer: Arc::new(TestTokenizer::new()),
            sampling_hints: SamplingHints::default(),
            skip_tokenizer_init: false,
        }
    }
}

impl TextBackend for FakeTextBackend {
    fn tokenizer(&self) -> DynTokenizer {
        Arc::clone(&self.tokenizer)
    }

    fn has_tokenizer(&self) -> bool {
        !self.skip_tokenizer_init
    }

    fn model_id(&self) -> &str {
        "test-model"
    }

    fn sampling_hints(&self) -> vllm_text::Result<SamplingHints> {
        Ok(self.sampling_hints.clone())
    }
}

impl ChatBackend for FakeTextBackend {
    fn chat_renderer(&self) -> DynChatRenderer {
        Arc::new(self.clone())
    }

    fn new_chat_output_processor(
        &self,
        request: &mut ChatRequest,
        options: NewChatOutputProcessorOptions,
    ) -> vllm_chat::Result<DynChatOutputProcessor> {
        let parsers = ResolvedParsers::new(
            self.model_id(),
            self.tokenizer(),
            &ParserSelection::Auto,
            &ParserSelection::Auto,
            &crate::builtin_registry(),
        )?;
        Ok(Box::new(DefaultChatOutputProcessor::new(
            request,
            &parsers,
            options.tool_strict_level,
        )?))
    }
}

impl ChatRenderer for FakeTextBackend {
    fn render(&self, _request: &ChatRequest) -> vllm_chat::Result<RenderedPrompt> {
        Ok(RenderedPrompt {
            prompt: Prompt::Text(String::new()),
            media_order: None,
            effective_template_kwargs: Default::default(),
        })
    }
}

struct FakeMultimodalBackend {
    model_info: vllm_chat::multimodal::MultimodalModelInfo,
}

impl Default for FakeMultimodalBackend {
    fn default() -> Self {
        Self {
            model_info: qwen_multimodal_model_info(Default::default()),
        }
    }
}

impl TextBackend for FakeMultimodalBackend {
    fn tokenizer(&self) -> DynTokenizer {
        Arc::new(TestTokenizer::new().with_regular_token("<|image_pad|>", QWEN_IMAGE_TOKEN_ID))
    }

    fn model_id(&self) -> &str {
        "test-model"
    }
}

impl ChatBackend for FakeMultimodalBackend {
    fn chat_renderer(&self) -> DynChatRenderer {
        Arc::new(FakeTextBackend::default())
    }

    fn multimodal_model_info(&self) -> Option<&vllm_chat::multimodal::MultimodalModelInfo> {
        Some(&self.model_info)
    }

    fn new_chat_output_processor(
        &self,
        request: &mut ChatRequest,
        options: NewChatOutputProcessorOptions,
    ) -> vllm_chat::Result<DynChatOutputProcessor> {
        let parsers = ResolvedParsers::new(
            self.model_id(),
            self.tokenizer(),
            &ParserSelection::Auto,
            &ParserSelection::Auto,
            &crate::builtin_registry(),
        )?;
        Ok(Box::new(DefaultChatOutputProcessor::new(
            request,
            &parsers,
            options.tool_strict_level,
        )?))
    }
}

const QWEN_IMAGE_TOKEN_ID: u32 = 151655;
const TINY_PNG_DATA_URI: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

/// An image item from `source`, keyed by `uuid` unless it is empty.
fn image_media(source: pb::media_item::Source, uuid: &str) -> pb::MediaItem {
    pb::MediaItem {
        modality: pb::Modality::Image as i32,
        source: Some(source),
        uuid: uuid.to_string(),
        ..Default::default()
    }
}

/// The 1x1 test PNG as a `data_uri` image item.
fn tiny_png_media(uuid: &str) -> pb::MediaItem {
    image_media(
        pb::media_item::Source::DataUri(TINY_PNG_DATA_URI.to_string()),
        uuid,
    )
}

/// A `modality` item carrying preprocessed `features`.
fn features_media(
    modality: pb::Modality,
    features: pb::PreprocessedMediaFeatures,
) -> pb::MediaItem {
    pb::MediaItem {
        modality: modality as i32,
        source: Some(pb::media_item::Source::Features(features)),
        ..Default::default()
    }
}

fn multimodal_backend() -> Arc<dyn ChatTextBackend> {
    multimodal_backend_with_limits(Default::default())
}

fn multimodal_backend_with_limits(
    limit_mm_per_prompt: MmLimitPerPrompt,
) -> Arc<dyn ChatTextBackend> {
    Arc::new(FakeMultimodalBackend {
        model_info: qwen_multimodal_model_info(limit_mm_per_prompt),
    })
}

fn qwen_multimodal_model_info(
    limit_mm_per_prompt: MmLimitPerPrompt,
) -> vllm_chat::multimodal::MultimodalModelInfo {
    let config_path = std::env::temp_dir().join(format!(
        "vllm-grpc-qwen-config-{}.json",
        uuid::Uuid::new_v4()
    ));
    fs::write(
        &config_path,
        r#"{"model_type":"qwen2_vl","image_token_id":151655}"#,
    )
    .expect("write qwen test config");
    let model_info = vllm_chat::multimodal::MultimodalModelInfo::from_paths(
        "qwen2-vl-test".to_string(),
        Some("qwen2_vl".to_string()),
        vllm_chat::multimodal::MultimodalConfigFiles {
            config: Some(&config_path),
            ..Default::default()
        },
        Arc::new(TestTokenizer::new().with_regular_token("<|image_pad|>", QWEN_IMAGE_TOKEN_ID)),
        limit_mm_per_prompt,
        &std::collections::HashMap::new(),
        &Default::default(),
        &crate::builtin_registry().multimodal,
    )
    .expect("load multimodal info")
    .expect("qwen multimodal info is registered");
    let _ = fs::remove_file(config_path);
    model_info
}

/// Build the gRPC service + mock engine that serves a single request with the
/// given output specs. Shared by the plaintext and TLS server fixtures.
async fn setup_grpc_service(
    engine_id: impl Into<EngineId>,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
) -> (
    InferenceServer<InferenceServiceImpl>,
    ControlServer<ControlServiceImpl>,
    EngineHealth,
    MockEngineTask,
) {
    setup_grpc_service_with_backend(
        engine_id,
        output_specs,
        Arc::new(FakeTextBackend::default()),
        |_| {},
    )
    .await
}

async fn setup_grpc_service_with_backend<F>(
    engine_id: impl Into<EngineId>,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
    backend: Arc<dyn ChatTextBackend>,
    check_request: F,
) -> (
    InferenceServer<InferenceServiceImpl>,
    ControlServer<ControlServiceImpl>,
    EngineHealth,
    MockEngineTask,
)
where
    F: FnOnce(&EngineCoreRequest) + Send + 'static,
{
    setup_grpc_service_with_ready(
        engine_id,
        default_ready_response(),
        output_specs,
        backend,
        check_request,
    )
    .await
}

async fn setup_grpc_service_with_ready<F>(
    engine_id: impl Into<EngineId>,
    ready: EngineCoreReadyResponse,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
    backend: Arc<dyn ChatTextBackend>,
    check_request: F,
) -> (
    InferenceServer<InferenceServiceImpl>,
    ControlServer<ControlServiceImpl>,
    EngineHealth,
    MockEngineTask,
)
where
    F: FnOnce(&EngineCoreRequest) + Send + 'static,
{
    setup_grpc_service_with_engine_script(engine_id, ready, backend, None, move |dealer, push| {
        boxed_test_future(async move {
            let add = recv_engine_message(dealer).await;
            let request = decode_add_request(&add);
            check_request(&request);
            send_outputs(
                push,
                engine_outputs_for_request(&request.request_id, output_specs),
            )
            .await;
        })
    })
    .await
}

async fn setup_grpc_service_with_engine_script<F>(
    engine_id: impl Into<EngineId>,
    ready: EngineCoreReadyResponse,
    backend: Arc<dyn ChatTextBackend>,
    engine_shutdown: Option<tokio_util::sync::CancellationToken>,
    script: F,
) -> (
    InferenceServer<InferenceServiceImpl>,
    ControlServer<ControlServiceImpl>,
    EngineHealth,
    MockEngineTask,
)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    setup_grpc_service_with_state(
        engine_id,
        ready,
        backend,
        engine_shutdown,
        |state| state,
        script,
    )
    .await
}

/// Like [`setup_grpc_service_with_engine_script`], with `configure_state`
/// applied to the server state.
async fn setup_grpc_service_with_state<F>(
    engine_id: impl Into<EngineId>,
    ready: EngineCoreReadyResponse,
    backend: Arc<dyn ChatTextBackend>,
    engine_shutdown: Option<tokio_util::sync::CancellationToken>,
    configure_state: impl FnOnce(AppState) -> AppState,
    script: F,
) -> (
    InferenceServer<InferenceServiceImpl>,
    ControlServer<ControlServiceImpl>,
    EngineHealth,
    MockEngineTask,
)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let (state, engine_health, engine_task) =
        setup_app_state_with_chat(engine_id, ready, backend, None, configure_state, script).await;
    (
        InferenceServer::new(InferenceServiceImpl::new(state.clone()))
            .max_decoding_message_size(crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES),
        ControlServer::new(ControlServiceImpl::new(state).with_engine_shutdown(engine_shutdown)),
        engine_health,
        engine_task,
    )
}

/// Build the application state over a mock engine that reports `ready` and
/// then runs `script`.
async fn setup_app_state_with_engine_script<F>(
    engine_id: impl Into<EngineId>,
    ready: EngineCoreReadyResponse,
    backend: Arc<dyn ChatTextBackend>,
    script: F,
) -> (Arc<AppState>, EngineHealth, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    setup_app_state_with_chat(engine_id, ready, backend, None, |state| state, script).await
}

/// Like [`setup_app_state_with_engine_script`], with the shm processor cache
/// wired as `build_state` does and `configure_state` applied to the state.
async fn setup_app_state_with_chat<F>(
    engine_id: impl Into<EngineId>,
    ready: EngineCoreReadyResponse,
    backend: Arc<dyn ChatTextBackend>,
    mm_cache: Option<Arc<MmProcessorCache>>,
    configure_state: impl FnOnce(AppState) -> AppState,
    script: F,
) -> (Arc<AppState>, EngineHealth, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = engine_id.into();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        engine_id.clone(),
        ready,
        script,
    ));

    let client = EngineCoreClient::connect(
        EngineCoreClientConfig::new_single(handshake_address)
            .with_model_name("test-model")
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
    )
    .await
    .expect("connect client");
    let llm = EngineCoreLlm::new(client)
        .with_mm_handouts(mm_cache.clone().map(|cache| cache as Arc<dyn MmHandouts>));
    let engine_health = EngineHealth::subscribe(&llm);

    let chat = ChatLlm::from_shared_backend(llm, backend)
        .with_served_model_name("test-model")
        .with_mm_processor_cache(mm_cache);
    let state = Arc::new(configure_state(AppState::new(
        vec!["test-model".to_string()],
        chat,
    )));
    (state, engine_health, engine_task)
}

/// Spin up a plaintext gRPC server backed by a mock engine. Returns the client,
/// the gRPC server task, and the mock engine task.
async fn grpc_test_server(
    engine_id: impl Into<EngineId>,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
) -> (
    InferenceClient<tonic::transport::Channel>,
    tokio::task::JoinHandle<()>,
    MockEngineTask,
) {
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service(engine_id, output_specs).await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    (InferenceClient::new(channel), server_task, engine_task)
}

async fn start_grpc_test_server(
    inference_service: InferenceServer<InferenceServiceImpl>,
    control_service: impl Into<Option<ControlServer<ControlServiceImpl>>>,
    engine_health: EngineHealth,
    shutdown: tokio_util::sync::CancellationToken,
) -> (Channel, tokio::task::JoinHandle<()>) {
    let control_service = control_service.into();
    let (health_reporter, health_service) = health_reporter();
    let health_monitor = HealthMonitor::register(health_reporter, engine_health, true).await;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind grpc listener");
    let addr = listener.local_addr().expect("local addr");

    let server_task = tokio::spawn(async move {
        let incoming = MaybeTlsListener::plain(Listener::Tcp(listener));
        let server_shutdown = shutdown.clone();
        let server_result = health_monitor
            .serve(shutdown, std::future::pending(), |stop| {
                let server = TonicServer::builder()
                    .add_service(health_service)
                    .add_optional_service(control_service)
                    .add_service(inference_service)
                    .serve_with_incoming_shutdown(incoming, stop);
                async move {
                    let result = server.await;
                    server_shutdown.cancel();
                    result
                }
            })
            .await
            .expect("grpc server is never forced to abort");
        server_result.expect("grpc server");
    });

    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .expect("grpc endpoint")
        .connect()
        .await
        .expect("connect grpc channel");

    (channel, server_task)
}

/// Spin up a TLS gRPC server (server cert from `certs`, `cert_reqs` mTLS mode).
/// Returns the address, the server task, and the mock engine task.
async fn grpc_tls_test_server(
    engine_id: impl Into<EngineId>,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
    certs: &TestCerts,
    cert_reqs: i32,
) -> (String, tokio::task::JoinHandle<()>, MockEngineTask) {
    let (inference_service, control_service, _engine_health, engine_task) =
        setup_grpc_service(engine_id, output_specs).await;
    let context = tls::build_grpc_server_config(&server_tls(certs, cert_reqs))
        .expect("build grpc tls config");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind grpc listener");
    let addr = listener.local_addr().expect("local addr").to_string();

    let server_task = tokio::spawn(async move {
        let incoming = MaybeTlsListener::tls(Listener::Tcp(listener), ReloadableTls::new(context));
        TonicServer::builder()
            .add_service(control_service)
            .add_service(inference_service)
            .serve_with_incoming(incoming)
            .await
            .expect("grpc tls server");
    });

    (addr, server_task, engine_task)
}

/// Build a tonic `Generate` client over a tokio-openssl connector, optionally
/// with a client identity for mTLS. Hand-rolled because tonic 0.14 ships no
/// OpenSSL transport.
async fn grpc_tls_client(
    certs: &TestCerts,
    addr: &str,
    identity: Option<&str>,
) -> Result<InferenceClient<Channel>, tonic::transport::Error> {
    let ca = certs.path("ca.pem");
    let identity = identity.map(|name| {
        (
            certs.path(&format!("{name}.pem")),
            certs.path(&format!("{name}.key")),
        )
    });
    let target = addr.to_string();

    let connector = service_fn(move |_: Uri| {
        let ca = ca.clone();
        let identity = identity.clone();
        let target = target.clone();
        async move {
            let tcp = TcpStream::connect(&target).await?;
            let mut builder =
                SslConnector::builder(SslMethod::tls_client()).map_err(io::Error::other)?;
            builder.set_ca_file(&ca).map_err(io::Error::other)?;
            if let Some((cert, key)) = &identity {
                builder.set_certificate_chain_file(cert).map_err(io::Error::other)?;
                builder.set_private_key_file(key, SslFiletype::PEM).map_err(io::Error::other)?;
            }
            let mut config = builder.build().configure().map_err(io::Error::other)?;
            config.set_verify_hostname(false);
            config.set_alpn_protos(b"\x02h2").map_err(io::Error::other)?;
            let ssl = config.into_ssl("127.0.0.1").map_err(io::Error::other)?;
            let mut stream = SslStream::new(ssl, tcp).map_err(io::Error::other)?;
            Pin::new(&mut stream).connect().await.map_err(io::Error::other)?;
            Ok::<_, io::Error>(TokioIo::new(stream))
        }
    });

    let channel = Endpoint::from_shared(format!("https://{addr}"))
        .expect("grpc endpoint")
        .connect_with_connector(connector)
        .await?;
    Ok(InferenceClient::new(channel))
}

/// Complete a raw TLS handshake against the gRPC port (offering ALPN `h2`) for
/// the ALPN-negotiation assertion.
async fn grpc_tls_handshake(
    certs: &TestCerts,
    addr: &str,
) -> io::Result<Pin<Box<SslStream<TcpStream>>>> {
    let tcp = TcpStream::connect(addr).await?;
    let mut builder = SslConnector::builder(SslMethod::tls_client()).map_err(io::Error::other)?;
    builder.set_ca_file(certs.path("ca.pem")).map_err(io::Error::other)?;
    let mut config = builder.build().configure().map_err(io::Error::other)?;
    config.set_verify_hostname(false);
    config.set_alpn_protos(b"\x02h2").map_err(io::Error::other)?;
    let ssl = config.into_ssl("127.0.0.1").map_err(io::Error::other)?;
    let mut stream = Box::pin(SslStream::new(ssl, tcp).map_err(io::Error::other)?);
    stream.as_mut().connect().await.map_err(io::Error::other)?;
    Ok(stream)
}

/// Spin up a plaintext gRPC server, optionally with HTTP/2 keepalive set to
/// `keepalive` for both the PING interval and the unanswered-PING timeout.
async fn grpc_server_with_keepalive(
    engine_id: impl Into<EngineId>,
    keepalive: Option<Duration>,
) -> (String, tokio::task::JoinHandle<()>, MockEngineTask) {
    let (inference_service, control_service, _engine_health, engine_task) =
        setup_grpc_service(engine_id, default_stream_output_specs()).await;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind grpc listener");
    let addr = listener.local_addr().expect("local addr").to_string();

    let mut builder = TonicServer::builder();
    if let Some(interval) = keepalive {
        builder = builder
            .http2_keepalive_interval(Some(interval))
            .http2_keepalive_timeout(Some(interval));
    }

    let server_task = tokio::spawn(async move {
        let incoming = MaybeTlsListener::plain(Listener::Tcp(listener));
        builder
            .add_service(control_service)
            .add_service(inference_service)
            .serve_with_incoming(incoming)
            .await
            .expect("grpc server");
    });

    (addr, server_task, engine_task)
}

/// Establish an HTTP/2 connection (preface + SETTINGS exchange) then go silent,
/// ACKing the server's SETTINGS but never its keepalive PINGs. Returns whether
/// the SERVER closes the connection within `wait`. A minimal hand-rolled h2 peer
/// because a real client auto-ACKs PINGs and so can never be kept-alive-evicted.
async fn h2_unresponsive_peer_closed_within(addr: &str, wait: Duration) -> bool {
    let mut tcp = TcpStream::connect(addr).await.expect("connect");
    tcp.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n").await.expect("preface");
    tcp.write_all(&[0, 0, 0, 0x4, 0, 0, 0, 0, 0]).await.expect("client settings");

    let closed = tokio::time::timeout(wait, async {
        let mut header = [0u8; 9];
        while tcp.read_exact(&mut header).await.is_ok() {
            let len = u32::from_be_bytes([0, header[0], header[1], header[2]]) as usize;
            let frame_type = header[3];
            let flags = header[4];
            let mut payload = vec![0u8; len];
            if tcp.read_exact(&mut payload).await.is_err() {
                return;
            }
            // ACK the server's SETTINGS so the only thing left unanswered is PINGs.
            if frame_type == 0x4 && flags & 0x1 == 0 {
                let _ = tcp.write_all(&[0, 0, 0, 0x4, 0x1, 0, 0, 0, 0]).await;
            }
        }
    })
    .await;

    closed.is_ok()
}

// ========================================================================================
// Tests
// ========================================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_returns_collected_text() {
    let (mut client, server_task, engine_task) =
        grpc_test_server(b"engine-grpc-unary", default_stream_output_specs()).await;
    let before = render_duration_count();

    let response = client
        .generate(pb::GenerateRequest {
            request_id: "test-unary-1".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            response: Some(pb::ResponseOptions {
                output_text: Some(true),
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("unary generate")
        .into_inner();

    // Unary collects all tokens into one response.
    let outputs = response.outputs.expect("outputs present");
    assert_eq!(outputs.text, "hi");

    let finish = outputs.finish_info.expect("finish_info present");
    assert_eq!(
        finish.finish_reason,
        pb::finish_info::FinishReason::Stop as i32
    );
    assert_eq!(finish.num_output_tokens, 3);
    assert_eq!(finish.num_cached_tokens, Some(0));

    let prompt = response.prompt_info.expect("prompt_info present");
    assert_eq!(prompt.num_prompt_tokens, 5); // "hello" = 5 bytes

    // The text facade records the render, as for `/v1/completions`.
    assert_eq!(render_duration_count() - before, 1.0);

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_versions_cover_the_whole_output_for_unary_and_streaming() {
    let (inference, control, health, engine_task) = setup_grpc_service_with_engine_script(
        b"engine-grpc-weight-versions",
        default_ready_response(),
        Arc::new(FakeTextBackend::default()),
        None,
        |dealer, push| {
            boxed_test_future(async move {
                for finish in [
                    EngineCoreFinishReason::Length,
                    EngineCoreFinishReason::Abort,
                ] {
                    let request = decode_add_request(&recv_engine_message(dealer).await);
                    for (label, tokens, reason) in
                        [("v7", vec![65, 66], None), ("v8", vec![67], Some(finish))]
                    {
                        let batch = RequestBatchOutputs {
                            outputs: vec![request_output(&request.request_id, tokens, reason)],
                            weight_version: Some(label.into()),
                            ..Default::default()
                        };
                        send_outputs(push, batch.into()).await;
                    }
                }
            })
        },
    )
    .await;
    let (channel, server_task) =
        start_grpc_test_server(inference, control, health, Default::default()).await;
    let mut client = InferenceClient::new(channel);
    let request = pb::GenerateRequest {
        prompt: Some(pb::generate_request::Prompt::Text("hello".into())),
        ..Default::default()
    };
    let unary = client.generate(request.clone()).await.unwrap().into_inner();
    let mut stream = client.generate_stream(request).await.unwrap().into_inner();
    let mut streamed = Vec::new();
    while let Some(response) = stream.message().await.unwrap() {
        streamed.extend(response.outputs);
    }
    let last = streamed.pop().expect("terminal output");
    assert!(!streamed.is_empty());
    assert!(streamed.iter().all(|delta| delta.finish_info.is_none()));
    for output in [unary.outputs.unwrap(), last] {
        let versions = output.finish_info.unwrap().weight_versions.expect("weight versions");
        let spans: Vec<_> = versions
            .spans
            .iter()
            .map(|span| (span.version.as_str(), span.start, span.end))
            .collect();
        assert_eq!(spans, [("v7", 0, 2), ("v8", 2, 3)]);
    }
    engine_task.await.unwrap();
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_versions_distinguish_zero_tokens_from_unlabelled_tokens() {
    for (tokens, expected) in [(vec![], Some(vec![])), (vec![65], None)] {
        let (mut client, server_task, engine_task) = grpc_test_server(
            b"engine-grpc-unlabelled",
            vec![(tokens, Some(EngineCoreFinishReason::Abort))],
        )
        .await;
        let response = client
            .generate(pb::GenerateRequest {
                prompt: Some(pb::generate_request::Prompt::Text("hello".into())),
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let finish = response.outputs.unwrap().finish_info.unwrap();
        assert_eq!(
            finish.weight_versions.map(|versions| versions.spans),
            expected
        );
        engine_task.await.unwrap();
        server_task.abort();
    }
}

/// `vllm:request_render_duration_seconds` observations of `completion`
/// renders for the test model.
fn render_duration_count() -> f64 {
    let rendered = METRICS.render().expect("render metrics");
    let prefix = "vllm:request_render_duration_seconds_count{model_name=\"test-model\",\
                  request_type=\"completion\"} ";
    rendered
        .lines()
        .find_map(|line| line.strip_prefix(prefix))
        .map_or(0.0, |value| value.parse().expect("numeric sample"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_validates_repetition_detection_and_returns_repetition() {
    let (mut client, server_task, engine_task) = grpc_test_server(
        b"engine-grpc-repetition",
        vec![(vec![65, 65, 65], Some(EngineCoreFinishReason::Repetition))],
    )
    .await;
    let request = |min_count| pb::GenerateRequest {
        prompt: Some(pb::generate_request::Prompt::Text("hello".into())),
        decoding: Some(pb::DecodingParameters {
            repetition_detection: Some(pb::RepetitionDetectionParams {
                max_pattern_size: 1,
                min_count,
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    };

    let status = client.generate(request(1)).await.unwrap_err();
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("min_count"));

    let reply = client.generate(request(3)).await.unwrap().into_inner();
    let finish = reply.outputs.unwrap().finish_info.unwrap();
    assert_eq!(
        finish.finish_reason(),
        pb::finish_info::FinishReason::Repetition
    );
    assert_eq!(
        finish.stop_reason,
        Some(pb::finish_info::StopReason::StopString(
            "repetition_detected".into()
        ))
    );
    engine_task.await.unwrap();
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn engine_error_finish_returns_internal_for_unary_and_streaming() {
    for streaming in [false, true] {
        for prefix in [vec![], vec![b'h' as u32]] {
            let mut output_specs = Vec::new();
            if !prefix.is_empty() {
                output_specs.push((prefix.clone(), None));
            }
            output_specs.push((vec![], Some(EngineCoreFinishReason::Error)));
            let (mut client, server_task, engine_task) =
                grpc_test_server(b"engine-grpc-error", output_specs).await;
            let request = pb::GenerateRequest {
                request_id: "test-engine-error".to_string(),
                model: "test-model".to_string(),
                prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
                stopping: Some(pb::StoppingCriteria {
                    max_new_tokens: 10,
                    ..Default::default()
                }),
                response: Some(pb::ResponseOptions {
                    output_token_ids: true,
                    ..Default::default()
                }),
                ..Default::default()
            };

            let status = if streaming {
                let mut stream =
                    client.generate_stream(request).await.expect("start stream").into_inner();
                let mut received_tokens = Vec::new();
                let status = loop {
                    match stream.message().await {
                        Ok(Some(response)) => {
                            if let Some(output) = response.outputs {
                                assert!(
                                    output.finish_info.is_none(),
                                    "error became a finish event"
                                );
                                received_tokens.extend(output.token_ids);
                            }
                        }
                        Ok(None) => panic!("engine error ended as a successful stream"),
                        Err(status) => break status,
                    }
                };
                assert_eq!(received_tokens, prefix);
                status
            } else {
                client.generate(request).await.expect_err("engine error must fail the RPC")
            };
            assert_eq!(status.code(), tonic::Code::Internal);

            engine_task.await.expect("mock engine task");
            server_task.abort();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_with_token_ids_prompt() {
    let (mut client, server_task, engine_task) =
        grpc_test_server(b"engine-grpc-token-ids", default_stream_output_specs()).await;

    let response = client
        .generate(pb::GenerateRequest {
            request_id: "test-token-ids".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: vec![1, 2, 3],
            })),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("unary generate with token ids")
        .into_inner();

    let outputs = response.outputs.expect("outputs present");
    assert_eq!(outputs.text, "hi");
    assert_eq!(
        response.prompt_info.expect("prompt_info").num_prompt_tokens,
        3
    );

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

/// `output_text=false` turns detokenization off, so neither RPC may decode.
/// Token IDs and finish info stay the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_without_output_text_skips_detokenization() {
    for streaming in [false, true] {
        let (inference_service, control_service, engine_health, engine_task) =
            setup_grpc_service_with_backend(
                b"engine-grpc-token-only",
                default_stream_output_specs(),
                Arc::new(FakeTextBackend {
                    tokenizer: Arc::new(PanickingTokenizer),
                    ..Default::default()
                }),
                |_| {},
            )
            .await;
        let (channel, server_task) = start_grpc_test_server(
            inference_service,
            control_service,
            engine_health,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
        let mut client = InferenceClient::new(channel);
        let request = pb::GenerateRequest {
            request_id: "test-token-only".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: vec![1, 2, 3],
            })),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            response: Some(pb::ResponseOptions {
                output_text: Some(false),
                output_token_ids: true,
                ..Default::default()
            }),
            ..Default::default()
        };

        let outputs: Vec<_> = if streaming {
            let mut stream =
                client.generate_stream(request).await.expect("start stream").into_inner();
            let mut outputs = Vec::new();
            while let Some(response) = stream.message().await.expect("stream message") {
                outputs.extend(response.outputs);
            }
            outputs
        } else {
            client
                .generate(request)
                .await
                .expect("unary generate")
                .into_inner()
                .outputs
                .into_iter()
                .collect()
        };

        assert!(outputs.iter().all(|output| output.text.is_empty()));
        assert_eq!(
            outputs
                .iter()
                .flat_map(|output| output.token_ids.iter().copied())
                .collect::<Vec<_>>(),
            [b'h' as u32, b'i' as u32, b'!' as u32]
        );
        let finish = outputs
            .last()
            .and_then(|output| output.finish_info.as_ref())
            .expect("finish_info present");
        assert_eq!(
            finish.finish_reason,
            pb::finish_info::FinishReason::Stop as i32
        );
        assert_eq!(finish.num_output_tokens, 3);

        engine_task.await.expect("mock engine task");
        server_task.abort();
    }
}

/// Generate with unary or streaming RPC, returning the first frame's prompt
/// info.
async fn generate_prompt_info(
    client: &mut InferenceClient<Channel>,
    request: pb::GenerateRequest,
    stream: bool,
) -> Result<pb::PromptInfo, tonic::Status> {
    let prompt_info = if stream {
        let mut responses = client.generate_stream(request).await?.into_inner();
        let first = responses.message().await?.expect("first stream frame");
        while responses.message().await?.is_some() {}
        first.prompt_info
    } else {
        client.generate(request).await?.into_inner().prompt_info
    };
    Ok(prompt_info.expect("prompt info in the first frame"))
}

/// An encoder instance returns the media features it submitted with only
/// their CPU kwargs; sent back with the expanded prompt, they reach an EC or
/// KV consumer engine as the same features without the encoder inputs, while
/// transfer params pass through untouched. A language-model-only consumer,
/// which has no multimodal processor, takes them too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn prompt_media_round_trips_to_an_ec_or_kv_consumer() {
    for stream in [false, true] {
        let (submitted_tx, submitted_rx) = tokio::sync::oneshot::channel();
        let (inference_service, control_service, engine_health, engine_task) =
            setup_grpc_service_with_backend(
                b"engine-grpc-epd-encoder",
                default_stream_output_specs(),
                multimodal_backend(),
                move |request| {
                    let token_ids = decode_prompt_token_ids(request).expect("prompt token ids");
                    let features = request.mm_features.clone().expect("multimodal features");
                    submitted_tx.send((token_ids, features)).unwrap();
                },
            )
            .await;
        let (channel, encoder_task) = start_grpc_test_server(
            inference_service,
            control_service,
            engine_health,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
        let mut encoder = InferenceClient::new(channel);

        let raw_request = pb::GenerateRequest {
            request_id: "test-epd-encode".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: vec![11, QWEN_IMAGE_TOKEN_ID, 12, QWEN_IMAGE_TOKEN_ID, 13],
            })),
            media: ["image-1", "image-2"].into_iter().map(tiny_png_media).collect(),
            response: Some(pb::ResponseOptions {
                prompt_token_ids: true,
                prompt_media: true,
                ..Default::default()
            }),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        };
        let prompt_info = generate_prompt_info(&mut encoder, raw_request, stream)
            .await
            .expect("encoder generate");
        let (token_ids, features) = submitted_rx.await.expect("encoder engine request");
        engine_task.await.expect("mock engine task");

        assert_eq!(prompt_info.token_ids, token_ids);
        let returned: Vec<_> = prompt_info
            .media
            .iter()
            .map(|item| {
                let Some(pb::media_item::Source::Features(feature)) = &item.source else {
                    panic!("prompt media must be preprocessed features");
                };
                let kwargs = crate::mm_wire::decode_kwargs(feature.kwargs.as_deref().unwrap())
                    .expect("msgpack kwargs");
                assert_eq!(kwargs.keys().collect::<Vec<_>>(), ["image_grid_thw"]);
                assert_eq!(item.modality(), pb::Modality::Image);
                (
                    feature.identifier.clone(),
                    feature.mm_hash.clone(),
                    feature.offset as usize,
                    feature.length as usize,
                    kwargs,
                )
            })
            .collect();
        let submitted: Vec<_> = features
            .iter()
            .map(|feature| {
                (
                    feature.identifier.clone(),
                    feature.mm_hash.clone(),
                    feature.mm_position.offset,
                    feature.mm_position.length,
                    feature.cpu_subset().data.unwrap(),
                )
            })
            .collect();
        assert_eq!(returned, submitted);
        assert_eq!(
            features.iter().map(|feature| feature.identifier.as_str()).collect::<Vec<_>>(),
            ["uuid:image-1", "uuid:image-2"]
        );

        let kv_transfer_params = serde_json::json!({
            "do_remote_prefill": true,
            "remote_block_ids": [[7]],
        });
        let ec_transfer_params = serde_json::json!({
            "ec_items": [{"mm_hash": "uuid:image-1", "image_grid_thw": [[1, 2, 2]]}],
        });
        let consumer_request = pb::GenerateRequest {
            request_id: "test-epd-consume".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: prompt_info.token_ids,
            })),
            media: prompt_info.media,
            kv: Some(pb::KvCacheParameters {
                kv_transfer_params_encoding: Some(
                    pb::kv_cache_parameters::KvTransferParamsEncoding::KvTransferParamsJson(
                        kv_transfer_params.to_string(),
                    ),
                ),
                ec_transfer_params_encoding: Some(
                    pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParamsJson(
                        ec_transfer_params.to_string(),
                    ),
                ),
                ..Default::default()
            }),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        };

        // The encoder's engine is no EC or KV consumer.
        let status = generate_prompt_info(&mut encoder, consumer_request.clone(), stream)
            .await
            .expect_err("pixel-less features need an EC or KV consumer");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        encoder_task.abort();

        let mut ready = default_ready_response();
        ready.allow_missing_mm_embeddings = true;
        let expected_features: Vec<_> = features.iter().map(MmFeatureSpec::cpu_subset).collect();
        let lm_only = (
            consumer_request.clone(),
            token_ids.clone(),
            expected_features.clone(),
        );
        let (inference_service, control_service, engine_health, engine_task) =
            setup_grpc_service_with_ready(
                b"engine-grpc-epd-consumer",
                ready,
                default_stream_output_specs(),
                multimodal_backend(),
                move |request| {
                    assert_eq!(decode_prompt_token_ids(request), Some(token_ids));
                    assert_eq!(request.mm_features, Some(expected_features));
                    let xargs = request
                        .sampling_params
                        .as_ref()
                        .and_then(|params| params.extra_args.as_ref())
                        .expect("transfer params");
                    assert_eq!(xargs["kv_transfer_params"], kv_transfer_params);
                    assert_eq!(xargs["ec_transfer_params"], ec_transfer_params);
                },
            )
            .await;
        let (channel, consumer_task) = start_grpc_test_server(
            inference_service,
            control_service,
            engine_health,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
        let mut consumer = InferenceClient::new(channel);
        generate_prompt_info(&mut consumer, consumer_request, stream)
            .await
            .expect("consumer generate");
        engine_task.await.expect("mock engine task");
        consumer_task.abort();

        let (lm_only_request, token_ids, expected_features) = lm_only;
        let mut ready = default_ready_response();
        ready.allow_missing_mm_embeddings = true;
        ready.is_kv_consumer = true;
        let (inference_service, control_service, engine_health, engine_task) =
            setup_grpc_service_with_ready(
                b"engine-grpc-epd-lm-only-consumer",
                ready,
                default_stream_output_specs(),
                Arc::new(FakeTextBackend::default()),
                move |request| {
                    assert_eq!(decode_prompt_token_ids(request), Some(token_ids));
                    assert_eq!(request.mm_features, Some(expected_features));
                },
            )
            .await;
        let (channel, lm_only_task) = start_grpc_test_server(
            inference_service,
            control_service,
            engine_health,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
        generate_prompt_info(&mut InferenceClient::new(channel), lm_only_request, stream)
            .await
            .expect("language-model-only consumer generate");
        engine_task.await.expect("mock engine task");
        lm_only_task.abort();
    }
}

/// With the SHM processor cache, the engine receives a cache address for each
/// prepared item, on the put and on later hits, and `prompt_media` still
/// returns the item's CPU kwargs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn prompt_media_keeps_cpu_kwargs_with_the_shm_processor_cache() {
    let cache = Arc::new(
        MmProcessorShmCache::create(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            // Room for the image's `pixel_values`.
            data_buffer_size: 1 << 24,
            max_object_size: 1 << 23,
        })
        .expect("create shm cache"),
    );
    cache.set_n_readers(1);
    let (state, engine_health, engine_task) = setup_app_state_with_chat(
        b"engine-grpc-prompt-media-shm",
        default_ready_response(),
        multimodal_backend(),
        Some(Arc::clone(&cache)),
        |state| state,
        |dealer, push| {
            boxed_test_future(async move {
                for _ in 0..2 {
                    let request = decode_add_request(&recv_engine_message(dealer).await);
                    let features = request.mm_features.as_ref().expect("multimodal features");
                    let data = features[0].data.as_ref().expect("feature data");
                    assert_eq!(
                        data.keys().collect::<Vec<_>>(),
                        ["address", "image_grid_thw", "monotonic_id", "signature"]
                    );
                    send_outputs(
                        push,
                        engine_outputs_for_request(
                            &request.request_id,
                            default_stream_output_specs(),
                        ),
                    )
                    .await;
                }
            })
        },
    )
    .await;
    let (channel, server_task) = start_grpc_test_server(
        InferenceServer::new(InferenceServiceImpl::new(state.clone())),
        ControlServer::new(ControlServiceImpl::new(state)),
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = InferenceClient::new(channel);

    for request_id in ["test-prompt-media-shm-put", "test-prompt-media-shm-hit"] {
        let request = pb::GenerateRequest {
            request_id: request_id.to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: vec![11, QWEN_IMAGE_TOKEN_ID, 12],
            })),
            media: vec![tiny_png_media("image-1")],
            response: Some(pb::ResponseOptions {
                prompt_media: true,
                ..Default::default()
            }),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        };
        let prompt_info =
            generate_prompt_info(&mut client, request, false).await.expect("generate");
        let Some(pb::media_item::Source::Features(feature)) = &prompt_info.media[0].source else {
            panic!("prompt media must be preprocessed features");
        };
        let kwargs = crate::mm_wire::decode_kwargs(feature.kwargs.as_deref().unwrap())
            .expect("msgpack kwargs");
        assert_eq!(kwargs.keys().collect::<Vec<_>>(), ["image_grid_thw"]);
        assert!(cache.is_cached(&feature.identifier));
    }
    engine_task.await.expect("mock engine task");
    server_task.abort();
}

fn tiny_png_bytes() -> Vec<u8> {
    use base64::Engine as _;
    let encoded = TINY_PNG_DATA_URI.strip_prefix("data:image/png;base64,").expect("png data uri");
    base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .expect("decode tiny png")
}

/// `mm_hash` of the test PNG on the Qwen2-VL test model (policy
/// `composite_over_white`), computed from the recipe documented on
/// `ExpandedMedia.mm_hash` without the worker's hasher.
const TINY_PNG_MM_HASH: &str =
    "content:9c686c296de044f0ff67ecc0a8d0fee99e01c5e42dce03213cde6e2743bb80f8";

/// The 1x1 test PNG as `raw_bytes` whose prompt tokens are already expanded at
/// `[offset, offset + length)`.
fn png_media_at_placeholder(
    offset: usize,
    length: usize,
    mm_hash: Option<String>,
) -> pb::MediaItem {
    image_media(
        pb::media_item::Source::Expanded(pb::ExpandedMedia {
            source: Some(pb::expanded_media::Source::RawBytes(tiny_png_bytes())),
            offset: offset as u64,
            length: length as u64,
            mm_hash,
        }),
        "",
    )
}

/// A token-ID prompt with `media` that asks for its prompt token IDs and media
/// back.
fn media_generate_request(token_ids: Vec<u32>, media: Vec<pb::MediaItem>) -> pb::GenerateRequest {
    pb::GenerateRequest {
        request_id: "test-media".to_string(),
        model: "test-model".to_string(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: token_ids,
        })),
        media,
        response: Some(pb::ResponseOptions {
            prompt_token_ids: true,
            prompt_media: true,
            ..Default::default()
        }),
        stopping: Some(pb::StoppingCriteria {
            max_new_tokens: 10,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Serve `request` on the Qwen2-VL test model, returning its prompt info and
/// the prompt token IDs and features the engine received.
async fn generate_on_multimodal_engine(
    engine_id: impl Into<EngineId>,
    ready: EngineCoreReadyResponse,
    request: pb::GenerateRequest,
    stream: bool,
) -> (pb::PromptInfo, Vec<u32>, Vec<MmFeatureSpec>) {
    let (submitted_tx, submitted_rx) = tokio::sync::oneshot::channel();
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_ready(
            engine_id,
            ready,
            default_stream_output_specs(),
            multimodal_backend(),
            move |request| {
                let token_ids = decode_prompt_token_ids(request).expect("prompt token ids");
                let features = request.mm_features.clone().expect("multimodal features");
                submitted_tx.send((token_ids, features)).unwrap();
            },
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
<<<<<<< HEAD
    let mut client = InferenceClient::new(channel);

    client
        .generate(pb::GenerateRequest {
            request_id: "test-multimodal".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: vec![11, QWEN_IMAGE_TOKEN_ID, 12, QWEN_IMAGE_TOKEN_ID, 13],
            })),
            media: ["image-1", "image-2"]
                .into_iter()
                .map(|uuid| pb::MediaItem {
                    modality: pb::Modality::Image as i32,
                    source: Some(pb::media_item::Source::DataUri(
                        TINY_PNG_DATA_URI.to_string(),
                    )),
                    mime_type: String::new(),
                    uuid: uuid.to_string(),
                    ..Default::default()
                })
                .collect(),
            kv: Some(pb::KvCacheParameters {
                kv_transfer_params: Some(decode_kv_proto_struct()),
                ec_transfer_params: Some(ec_proto_struct(&["uuid:image-2", "uuid:image-1"])),
                ..Default::default()
            }),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        })
=======
    let prompt_info = generate_prompt_info(&mut InferenceClient::new(channel), request, stream)
>>>>>>> origin/main
        .await
        .expect("generate");
    let (token_ids, features) = submitted_rx.await.expect("engine request");
    engine_task.await.expect("engine task");
    server_task.abort();
    (prompt_info, token_ids, features)
}

/// Raw images at caller-expanded placeholders keep `token_ids` untouched,
/// verify `mm_hash` and the placeholder layout against the worker's own
/// preprocessing, and come back through `prompt_media` as the features the
/// worker's own expansion produces.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn raw_image_at_placeholder_validates_without_re_expanding() {
    let expected_hash = TINY_PNG_MM_HASH.to_string();
    let (_, expanded_tokens, baseline_features) = generate_on_multimodal_engine(
        b"engine-grpc-media-placeholder-probe",
        default_ready_response(),
        media_generate_request(
            vec![11, QWEN_IMAGE_TOKEN_ID, 12],
            vec![image_media(
                pb::media_item::Source::RawBytes(tiny_png_bytes()),
                "",
            )],
        ),
        false,
    )
    .await;
    let span = &baseline_features[0].mm_position;
    assert_eq!(baseline_features[0].identifier, expected_hash);

    for stream in [false, true] {
        let request = media_generate_request(
            expanded_tokens.clone(),
            vec![png_media_at_placeholder(
                span.offset,
                span.length,
                Some(expected_hash.clone()),
            )],
        );
        let (prompt_info, got_tokens, got_features) = generate_on_multimodal_engine(
            b"engine-grpc-media-placeholder-run",
            default_ready_response(),
            request,
            stream,
        )
        .await;

        assert_eq!(got_tokens, expanded_tokens);
        assert_eq!(prompt_info.token_ids, expanded_tokens);
        assert_eq!(got_features, baseline_features);
        assert_eq!(prompt_info.media.len(), 1);
        let Some(pb::media_item::Source::Features(returned)) = &prompt_info.media[0].source else {
            panic!("prompt_media must return preprocessed features");
        };
        assert_eq!(returned.identifier, expected_hash);
        assert_eq!(returned.offset as usize, span.offset);
        assert_eq!(returned.length as usize, span.length);
    }
}

/// Partial EC miss: metadata-only `features` (cache hit) and `raw_bytes` at a
/// placeholder (cache miss) may be mixed in either order within one request
/// without shifting `token_ids`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn raw_image_at_placeholder_can_mix_with_metadata_only_features() {
    let expected_hash = TINY_PNG_MM_HASH.to_string();
    let (probe_info, _, baseline) = generate_on_multimodal_engine(
        b"engine-grpc-partial-ec-probe",
        default_ready_response(),
        media_generate_request(
            vec![11, QWEN_IMAGE_TOKEN_ID, 12],
            vec![image_media(
                pb::media_item::Source::RawBytes(tiny_png_bytes()),
                "cached-img",
            )],
        ),
        false,
    )
    .await;

    let span_len = baseline[0].mm_position.length;
    let mut prompt_tokens = vec![11];
    prompt_tokens.extend(std::iter::repeat_n(QWEN_IMAGE_TOKEN_ID, span_len));
    prompt_tokens.push(12);
    let second_offset = prompt_tokens.len();
    prompt_tokens.extend(std::iter::repeat_n(QWEN_IMAGE_TOKEN_ID, span_len));
    prompt_tokens.push(13);

    for (cached_offset, raw_offset) in [(1, second_offset), (second_offset, 1)] {
        let mut cached = probe_info.media[0].clone();
        let Some(pb::media_item::Source::Features(feature)) = &mut cached.source else {
            panic!("prompt_media must return preprocessed features");
        };
        feature.offset = cached_offset as u64;
        let missed_raw =
            png_media_at_placeholder(raw_offset, span_len, Some(expected_hash.clone()));

        let mut ready = default_ready_response();
        ready.allow_missing_mm_embeddings = true;
        let (_, got_tokens, got_features) = generate_on_multimodal_engine(
            b"engine-grpc-partial-ec-consumer",
            ready,
            media_generate_request(prompt_tokens.clone(), vec![missed_raw, cached]),
            true,
        )
        .await;

        assert_eq!(got_tokens, prompt_tokens);
        let got = got_features
            .iter()
            .map(|feature| {
                (
                    feature.mm_position.offset,
                    feature.identifier.as_str(),
                    feature.is_metadata_only,
                )
            })
            .collect::<Vec<_>>();
        let mut expected = vec![
            (cached_offset, "uuid:cached-img", true),
            (raw_offset, expected_hash.as_str(), false),
        ];
        expected.sort_unstable();
        assert_eq!(got, expected);
    }
}

/// Every check on an item at a placeholder answers `INVALID_ARGUMENT`, each for its
/// own reason.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn raw_image_at_placeholder_rejects_mismatched_hash_span_and_tokens() {
    // The worker's own expansion of the test PNG, which each case departs
    // from in one way.
    let (probe_info, valid_tokens, baseline) = generate_on_multimodal_engine(
        b"engine-grpc-media-placeholder-errors-probe",
        default_ready_response(),
        media_generate_request(
            vec![11, QWEN_IMAGE_TOKEN_ID, 12],
            vec![image_media(
                pb::media_item::Source::RawBytes(tiny_png_bytes()),
                "",
            )],
        ),
        false,
    )
    .await;
    let (offset, span_len) = (
        baseline[0].mm_position.offset,
        baseline[0].mm_position.length,
    );
    let expected_hash = Some(TINY_PNG_MM_HASH.to_string());
    let valid = |length, mm_hash| png_media_at_placeholder(offset, length, mm_hash);

    let mut wrong_tokens = valid_tokens.clone();
    wrong_tokens[offset + 1] = 999;
    let video = pb::MediaItem {
        modality: pb::Modality::Video as i32,
        ..valid(span_len, None)
    };
    let with_uuid = pb::MediaItem {
        uuid: "image-1".to_string(),
        ..valid(span_len, expected_hash.clone())
    };
    let short_length = format!(
        "placeholder[0] length {} does not match expected {span_len}",
        span_len - 1
    );

    let valid_item = valid(span_len, expected_hash.clone());
    // The same image as a cache hit, at the raw image's own span.
    let overlapping = probe_info.media[0].clone();
    // `pixel_values` is flat in the worker's features, batched here.
    let other_batching = preprocessed_grpc_media(pb::Modality::Image, "image-b", 0, 1);

    let mut ready = default_ready_response();
    ready.allow_missing_mm_embeddings = true;
    let (inference_service, control_service, engine_health, _engine_task) =
        setup_grpc_service_with_ready(
            b"engine-grpc-media-placeholder-errors",
            ready,
            default_stream_output_specs(),
            multimodal_backend_with_limits(MmLimitPerPrompt::from([(
                MmModality::Image,
                MmLimitSpec::Count(2),
            )])),
            |_| {},
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = InferenceClient::new(channel);
    for (expected_message, tokens, media) in [
        (
            "mm_hash mismatch",
            valid_tokens.clone(),
            vec![valid(span_len, Some("content:0000000000000000".to_owned()))],
        ),
        (
            "both mm_hash and uuid",
            valid_tokens.clone(),
            vec![with_uuid],
        ),
        (
            short_length.as_str(),
            valid_tokens.clone(),
            vec![valid(span_len - 1, expected_hash.clone())],
        ),
        (
            "positive length",
            valid_tokens.clone(),
            vec![valid(0, expected_hash.clone())],
        ),
        ("prompt token_ids", wrong_tokens, vec![valid_item.clone()]),
        (
            "only supported for image media",
            valid_tokens.clone(),
            vec![video],
        ),
        (
            "ranges overlap",
            valid_tokens.clone(),
            vec![overlapping.clone(), valid_item.clone()],
        ),
        (
            "At most 2 image(s)",
            valid_tokens.clone(),
            vec![overlapping, valid_item.clone(), valid_item.clone()],
        ),
        (
            "incompatible batching",
            valid_tokens,
            vec![other_batching, valid_item],
        ),
    ] {
        let err = client
            .generate(media_generate_request(tokens, media))
            .await
            .expect_err(&format!("{expected_message} must be rejected"));
        assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err:?}");
        assert!(err.message().contains(expected_message), "{err:?}");
    }
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_forwards_preprocessed_multimodal_features() {
    for stream in [false, true] {
        let kwargs = BTreeMap::from([(
            "pixel_values".to_string(),
            MmFieldElem {
                data: Some(MmKwargValue::Tensor(WireTensor::from_raw(
                    TensorDtype::U8,
                    vec![3],
                    vec![1, 2, 3],
                ))),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
            },
        )]);
        let encoded_kwargs = rmp_serde::to_vec_named(&kwargs).expect("encode multimodal kwargs");
        let expected_kwargs = kwargs.clone();
        let (inference_service, control_service, engine_health, engine_task) =
            setup_grpc_service_with_backend(
                b"engine-grpc-preprocessed-multimodal",
                default_stream_output_specs(),
                multimodal_backend(),
                move |request| {
                    assert_eq!(
                        decode_prompt_token_ids(request).as_deref(),
                        Some(&[11, 99, 99, 12][..])
                    );
                    let features = request.mm_features.as_ref().expect("multimodal features");
                    assert_eq!(features.len(), 1);
                    let feature = &features[0];
                    assert_eq!(feature.modality.as_str(), "image");
                    assert_eq!(feature.identifier, "image-hash-a");
                    assert_eq!(feature.mm_hash.as_deref(), Some("image-hash-a"));
                    assert_eq!(feature.mm_position.offset, 1);
                    assert_eq!(feature.mm_position.length, 2);
                    assert_eq!(feature.data.as_ref(), Some(&expected_kwargs));
                    assert_eq!(
                        feature.mm_position.is_embed,
                        Some(WireTensor::from_bool(vec![2], vec![true, false]).unwrap())
                    );
                },
            )
            .await;
        let (channel, server_task) = start_grpc_test_server(
            inference_service,
            control_service,
            engine_health,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
        let mut client = InferenceClient::new(channel);

        let request = pb::GenerateRequest {
            request_id: "test-preprocessed-multimodal".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: vec![11, 99, 99, 12],
            })),
<<<<<<< HEAD
            media: vec![pb::MediaItem {
                modality: pb::Modality::Image as i32,
                source: Some(pb::media_item::Source::Features(
                    pb::PreprocessedMediaFeatures {
                        kwargs: Some(encoded_kwargs),
                        identifier: "image-hash-a".to_string(),
                        offset: 1,
                        length: 2,
                        mm_hash: Some("image-hash-a".to_string()),
                        is_embed: vec![true, false],
                        metadata: None,
                        tensors: Default::default(),
                    },
                )),
                mime_type: String::new(),
                uuid: String::new(),
                ..Default::default()
            }],
=======
            media: vec![features_media(
                pb::Modality::Image,
                pb::PreprocessedMediaFeatures {
                    kwargs: Some(encoded_kwargs),
                    identifier: "image-hash-a".to_string(),
                    offset: 1,
                    length: 2,
                    mm_hash: Some("image-hash-a".to_string()),
                    is_embed: vec![true, false],
                },
            )],
>>>>>>> origin/main
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        };
        if stream {
            let mut response =
                client.generate_stream(request).await.expect("preprocessed stream").into_inner();
            while response.message().await.expect("stream message").is_some() {}
        } else {
            client.generate(request).await.expect("preprocessed generate");
        }

        engine_task.await.expect("mock engine task");
        server_task.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn metadata_only_features_follow_engine_consumer_role() {
    for allow_missing_mm_embeddings in [true, false] {
        let ready = EngineCoreReadyResponse {
            allow_missing_mm_embeddings,
            ..default_ready_response()
        };
        let (inference_service, control_service, engine_health, engine_task) =
            setup_grpc_service_with_engine_script(
                b"engine-grpc-metadata-only",
                ready,
                multimodal_backend(),
                None,
                move |dealer, push| {
                    boxed_test_future(async move {
                        if !allow_missing_mm_embeddings {
                            return;
                        }
                        let add = recv_engine_message(dealer).await;
                        let request = decode_add_request(&add);
                        let feature = &request.mm_features.as_ref().expect("features")[0];
                        let data = feature.data.as_ref().expect("feature data");
                        assert!(data.contains_key("image_grid_thw"));
                        assert!(!data.contains_key("pixel_values"));
                        let xargs = request
                            .sampling_params
                            .as_ref()
                            .and_then(|params| params.extra_args.as_ref())
                            .expect("KV transfer args");
                        assert!(xargs.contains_key("kv_transfer_params"));
                        assert!(!xargs.contains_key("ec_transfer_params"));
                        send_outputs(
                            push,
                            engine_outputs_for_request(
                                &request.request_id,
                                default_stream_output_specs(),
                            ),
                        )
                        .await;
                    })
                },
            )
            .await;
        let (channel, server_task) = start_grpc_test_server(
            inference_service,
            control_service,
            engine_health,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
        let mut client = InferenceClient::new(channel);

        let grid = prost_types::Value {
            kind: Some(prost_types::value::Kind::ListValue(
                prost_types::ListValue {
                    values: [1.0, 2.0, 4.0]
                        .into_iter()
                        .map(|number| prost_types::Value {
                            kind: Some(prost_types::value::Kind::NumberValue(number)),
                        })
                        .collect(),
                },
            )),
        };
        let mut request = preprocessed_grpc_request(vec![pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::Features(
                pb::PreprocessedMediaFeatures {
                    kwargs: None,
                    identifier: "image-hash-a".to_string(),
                    offset: 1,
                    length: 2,
                    mm_hash: Some("image-hash-a".to_string()),
                    is_embed: Vec::new(),
                    metadata: Some(prost_types::Struct {
                        fields: BTreeMap::from([("image_grid_thw".to_string(), grid)]),
                    }),
                    tensors: Default::default(),
                },
            )),
            ..Default::default()
        }]);
        request.kv = Some(pb::KvCacheParameters {
            kv_transfer_params: Some(decode_kv_proto_struct()),
            ..Default::default()
        });

        let result = client.generate(request).await;
        if allow_missing_mm_embeddings {
            result.expect("KV consumer accepts metadata-only features");
            engine_task.await.expect("mock engine task");
        } else {
            let status = result.expect_err("non-consumer engines reject metadata-only features");
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            assert!(status.message().contains("EC or KV consumer"));
        }
        server_task.abort();
    }
}

fn preprocessed_grpc_media(
    modality: pb::Modality,
    identifier: &str,
    offset: u64,
    length: u64,
) -> pb::MediaItem {
    let kwargs = BTreeMap::from([(
        "pixel_values".to_string(),
        MmFieldElem {
            data: Some(MmKwargValue::Tensor(WireTensor::from_raw(
                TensorDtype::U8,
                vec![1],
                vec![1],
            ))),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
        },
    )]);
<<<<<<< HEAD
    pb::MediaItem {
        modality: modality as i32,
        source: Some(pb::media_item::Source::Features(
            pb::PreprocessedMediaFeatures {
                kwargs: Some(rmp_serde::to_vec_named(&kwargs).expect("encode kwargs")),
                identifier: identifier.to_string(),
                offset,
                length,
                mm_hash: Some(identifier.to_string()),
                is_embed: Vec::new(),
                metadata: None,
                tensors: Default::default(),
            },
        )),
        mime_type: String::new(),
        uuid: String::new(),
        ..Default::default()
    }
=======
    features_media(
        modality,
        pb::PreprocessedMediaFeatures {
            kwargs: Some(rmp_serde::to_vec_named(&kwargs).expect("encode kwargs")),
            identifier: identifier.to_string(),
            offset,
            length,
            mm_hash: Some(identifier.to_string()),
            is_embed: Vec::new(),
        },
    )
>>>>>>> origin/main
}

fn preprocessed_grpc_request(media: Vec<pb::MediaItem>) -> pb::GenerateRequest {
    pb::GenerateRequest {
        request_id: "test-preprocessed-validation".to_string(),
        model: "test-model".to_string(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: vec![11, 99, 99, 12],
        })),
        media,
        stopping: Some(pb::StoppingCriteria {
            max_new_tokens: 10,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// A feature without the model's encoder input (`pixel_values` here) needs an
/// engine that takes the encoder output from an EC or KV transfer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_accepts_features_without_encoder_input_only_on_ec_or_kv_consumers() {
    let kwargs = BTreeMap::from([(
        "image_grid_thw".to_string(),
        MmFieldElem {
            data: Some(MmKwargValue::Tensor(
                WireTensor::from_u32(vec![3], vec![1, 2, 2]).unwrap(),
            )),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
        },
    )]);
    let mut request = preprocessed_grpc_request(vec![preprocessed_grpc_media(
        pb::Modality::Image,
        "image-a",
        1,
        2,
    )]);
    let Some(pb::media_item::Source::Features(feature)) = &mut request.media[0].source else {
        unreachable!("preprocessed media");
    };
    feature.kwargs = Some(rmp_serde::to_vec_named(&kwargs).expect("encode kwargs"));

    for allow_missing_mm_embeddings in [false, true] {
        let mut ready = default_ready_response();
        ready.allow_missing_mm_embeddings = allow_missing_mm_embeddings;
        let expected_kwargs = kwargs.clone();
        let (inference_service, control_service, engine_health, engine_task) =
            setup_grpc_service_with_ready(
                b"engine-grpc-missing-encoder-input",
                ready,
                default_stream_output_specs(),
                multimodal_backend(),
                move |request| {
                    let features = request.mm_features.as_ref().expect("multimodal features");
                    assert_eq!(features[0].data.as_ref(), Some(&expected_kwargs));
                },
            )
            .await;
        let (channel, server_task) = start_grpc_test_server(
            inference_service,
            control_service,
            engine_health,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
        let mut client = InferenceClient::new(channel);

        if allow_missing_mm_embeddings {
            client.generate(request.clone()).await.expect("EC or KV consumer generate");
            engine_task.await.expect("mock engine task");
        } else {
            let unary = client.generate(request.clone()).await.expect_err("unary");
            let stream = client.generate_stream(request.clone()).await.expect_err("stream");
            for status in [unary, stream] {
                assert_eq!(status.code(), tonic::Code::InvalidArgument);
                assert_eq!(
                    status.message(),
                    "`image` features without encoder inputs require an engine that consumes \
                     encoder outputs from an EC or KV transfer"
                );
            }
        }
        server_task.abort();
    }
}

/// Precomputed embeddings, such as Qwen-VL's `image_embeds` with the grid and
/// no `pixel_values`, are an encoder input: any engine accepts them, and they
/// are not metadata-only.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_accepts_features_with_precomputed_embeddings_on_any_engine() {
    let kwargs = BTreeMap::from([
        (
            "image_embeds".to_string(),
            MmFieldElem {
                data: Some(MmKwargValue::Tensor(
                    WireTensor::from_f32(vec![1, 4], vec![0.0; 4]).unwrap(),
                )),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
            },
        ),
        (
            "image_grid_thw".to_string(),
            MmFieldElem {
                data: Some(MmKwargValue::Tensor(
                    WireTensor::from_u32(vec![3], vec![1, 2, 2]).unwrap(),
                )),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
            },
        ),
    ]);
    let mut request = preprocessed_grpc_request(vec![preprocessed_grpc_media(
        pb::Modality::Image,
        "image-a",
        1,
        2,
    )]);
    let Some(pb::media_item::Source::Features(feature)) = &mut request.media[0].source else {
        unreachable!("preprocessed media");
    };
    feature.kwargs = Some(rmp_serde::to_vec_named(&kwargs).expect("encode kwargs"));

    for allow_missing_mm_embeddings in [false, true] {
        let mut ready = default_ready_response();
        ready.allow_missing_mm_embeddings = allow_missing_mm_embeddings;
        let expected_kwargs = kwargs.clone();
        let (inference_service, control_service, engine_health, engine_task) =
            setup_grpc_service_with_ready(
                b"engine-grpc-precomputed-embeddings",
                ready,
                default_stream_output_specs(),
                multimodal_backend(),
                move |request| {
                    let features = request.mm_features.as_ref().expect("multimodal features");
                    assert_eq!(features[0].data.as_ref(), Some(&expected_kwargs));
                    assert!(!features[0].is_metadata_only);
                },
            )
            .await;
        let (channel, server_task) = start_grpc_test_server(
            inference_service,
            control_service,
            engine_health,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
        let mut client = InferenceClient::new(channel);

        client.generate(request.clone()).await.expect("generate");
        engine_task.await.expect("mock engine task");
        server_task.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_rejects_preprocessed_features_for_text_only_model() {
    let (inference_service, control_service, engine_health, _engine_task) =
        setup_grpc_service_with_backend(
            b"engine-grpc-preprocessed-text-only",
            default_stream_output_specs(),
            Arc::new(FakeTextBackend::default()),
            |_| {},
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = InferenceClient::new(channel);

    let status = client
        .generate(preprocessed_grpc_request(vec![preprocessed_grpc_media(
            pb::Modality::Image,
            "image-a",
            1,
            2,
        )]))
        .await
        .expect_err("text-only models must reject preprocessed features");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_validates_preprocessed_model_limits_and_prompt() {
    let limits = MmLimitPerPrompt::from([(MmModality::Image, MmLimitSpec::Count(1))]);
    let (inference_service, control_service, engine_health, _engine_task) =
        setup_grpc_service_with_backend(
            b"engine-grpc-preprocessed-limit",
            default_stream_output_specs(),
            multimodal_backend_with_limits(limits),
            |_| {},
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = InferenceClient::new(channel);

    let over_limit = preprocessed_grpc_request(vec![
        preprocessed_grpc_media(pb::Modality::Image, "image-a", 0, 1),
        preprocessed_grpc_media(pb::Modality::Image, "image-b", 2, 1),
    ]);
    let bad_range = preprocessed_grpc_request(vec![preprocessed_grpc_media(
        pb::Modality::Image,
        "image",
        3,
        2,
    )]);
    let unsupported = preprocessed_grpc_request(vec![preprocessed_grpc_media(
        pb::Modality::Audio,
        "audio",
        0,
        1,
    )]);
    let mut text = preprocessed_grpc_request(vec![preprocessed_grpc_media(
        pb::Modality::Image,
        "image",
        0,
        1,
    )]);
    let mut truncated = text.clone();
    text.prompt = Some(pb::generate_request::Prompt::Text("hello".to_owned()));
    truncated.truncate_prompt_tokens = 1;
    let empty_identifier =
        preprocessed_grpc_request(vec![preprocessed_grpc_media(pb::Modality::Image, "", 0, 1)]);
    for request in [
        over_limit,
        bad_range,
        unsupported,
        text,
        truncated,
        empty_identifier,
    ] {
        let status = client.generate(request.clone()).await.expect_err("invalid multimodal input");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        let status = client
            .generate_stream(request)
            .await
            .expect_err("invalid streaming multimodal input");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
    }
    server_task.abort();
}

/// Media whose placeholder the request's token IDs leave out is the request's
/// error, as in Python (`PromptUpdateMismatchError`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_rejects_media_without_placeholder_in_token_ids() {
    let (inference_service, control_service, engine_health, _engine_task) =
        setup_grpc_service_with_backend(
            b"engine-grpc-missing-placeholder",
            default_stream_output_specs(),
            multimodal_backend(),
            |_| {},
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = InferenceClient::new(channel);

    let status = client
        .generate(pb::GenerateRequest {
            request_id: "test-missing-placeholder".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: vec![11, 12, 13],
            })),
            media: vec![tiny_png_media("image-1")],
            ..Default::default()
        })
        .await
        .expect_err("media without a placeholder must be rejected");

    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    assert!(
        status.message().contains("was not found in tokenized prompt"),
        "{status:?}"
    );
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_rejects_untrusted_mm_kwargs() {
    let (mut client, server_task, _engine_task) =
        grpc_test_server(b"engine-grpc-mm-kwargs", default_stream_output_specs()).await;

    let kwargs = prost_types::Struct {
        fields: [(
            "max_pixels".to_string(),
            prost_types::Value {
                kind: Some(prost_types::value::Kind::NumberValue(4096.0)),
            },
        )]
        .into(),
    };
    let num_frames =
        super::convert::json_to_proto_struct(&serde_json::json!({"video": {"num_frames": 4}}));
    for (processor, io) in [(Some(kwargs), None), (None, num_frames)] {
        let status = client
            .generate_stream(pb::GenerateRequest {
                request_id: "test-mm-kwargs".to_string(),
                model: "test-model".to_string(),
                prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
                mm_processor_kwargs: processor,
                media_io_kwargs: io,
                ..Default::default()
            })
            .await
            .expect_err("untrusted per-request mm kwargs must be rejected");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(status.message().contains("--trust-request-mm-kwargs"));
    }
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_generate_rejects_text_prompt_with_media() {
    let (mut client, server_task, _engine_task) = grpc_test_server(
        b"engine-grpc-stream-media-text",
        default_stream_output_specs(),
    )
    .await;

    let status = client
        .generate_stream(pb::GenerateRequest {
            request_id: "test-stream-media-text".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text(
                "describe this".to_string(),
            )),
<<<<<<< HEAD
            media: vec![pb::MediaItem {
                modality: pb::Modality::Image as i32,
                source: Some(pb::media_item::Source::DataUri(
                    TINY_PNG_DATA_URI.to_string(),
                )),
                mime_type: String::new(),
                uuid: "image-1".to_string(),
                ..Default::default()
            }],
=======
            media: vec![tiny_png_media("image-1")],
>>>>>>> origin/main
            ..Default::default()
        })
        .await
        .expect_err("text prompts with media must be rejected");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert_eq!(
        status.message(),
        "multimodal gRPC requests must provide token_ids input"
    );
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_accepts_request_larger_than_tonic_default() {
    let (mut client, server_task, _engine_task) =
        grpc_test_server(b"engine-grpc-large-media", default_stream_output_specs()).await;

    let status = client
        .generate(pb::GenerateRequest {
            request_id: "test-large-media".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text(
                "describe this".to_string(),
            )),
            media: vec![pb::MediaItem {
                mime_type: "image/png".to_string(),
<<<<<<< HEAD
                uuid: "image-1".to_string(),
                ..Default::default()
=======
                ..image_media(
                    pb::media_item::Source::RawBytes(vec![0; 5 * 1024 * 1024]),
                    "image-1",
                )
>>>>>>> origin/main
            }],
            ..Default::default()
        })
        .await
        .expect_err("text prompts with media must be rejected after decoding");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert_eq!(
        status.message(),
        "multimodal gRPC requests must provide token_ids input"
    );
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_returns_token_ids_when_requested() {
    let (mut client, server_task, engine_task) =
        grpc_test_server(b"engine-grpc-tok-resp", default_stream_output_specs()).await;

    let response = client
        .generate(pb::GenerateRequest {
            request_id: "test-tok-resp".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            response: Some(pb::ResponseOptions {
                output_text: Some(true),
                output_token_ids: true,
                prompt_token_ids: true,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("unary generate")
        .into_inner();

    let outputs = response.outputs.expect("outputs present");
    assert_eq!(
        outputs.token_ids,
        vec![b'h' as u32, b'i' as u32, b'!' as u32]
    );

    let prompt = response.prompt_info.expect("prompt_info present");
    assert_eq!(prompt.token_ids, vec![b'h' as u32, b'i' as u32]);

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_missing_prompt_returns_invalid_argument() {
    let (mut client, server_task, _engine_task) =
        grpc_test_server(b"engine-grpc-no-prompt", default_stream_output_specs()).await;

    let status = client
        .generate(pb::GenerateRequest {
            request_id: "test-no-prompt".to_string(),
            model: "test-model".to_string(),
            prompt: None,
            ..Default::default()
        })
        .await
        .expect_err("should fail without prompt");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("prompt"));

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_unconnected_data_parallel_rank_returns_invalid_argument() {
    let (mut client, server_task, _engine_task) = grpc_test_server(
        EngineId::from_engine_index(3),
        default_stream_output_specs(),
    )
    .await;

    let mut request = tonic::Request::new(pb::GenerateRequest {
        request_id: "test-unconnected-dp-rank".to_string(),
        model: "test-model".to_string(),
        prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
        ..Default::default()
    });
    request.metadata_mut().insert(
        "x-data-parallel-rank",
        "0".parse().expect("valid metadata value"),
    );

    let status = client
        .generate(request)
        .await
        .expect_err("rank 0 should not select globally ranked engine 3");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("connected ranks: [3]"));

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_min_tokens_above_max_tokens_returns_invalid_argument() {
    let (mut client, server_task, _engine_task) =
        grpc_test_server(b"engine-grpc-min-above-max", default_stream_output_specs()).await;

    let status = client
        .generate(pb::GenerateRequest {
            request_id: "test-min-above-max".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 4,
                min_new_tokens: 5,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect_err("should fail when min_new_tokens exceeds max_new_tokens");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("min_tokens=5"));
    assert!(status.message().contains("max_tokens=4"));

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_empty_stop_string_returns_invalid_argument() {
    let (mut client, server_task, _engine_task) =
        grpc_test_server(b"engine-grpc-empty-stop", default_stream_output_specs()).await;

    let status = client
        .generate(pb::GenerateRequest {
            request_id: "test-empty-stop".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
            stopping: Some(pb::StoppingCriteria {
                stop_strings: vec!["".to_string()],
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect_err("should fail when stop_strings contains an empty string");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("stop strings cannot be empty"));

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_stop_strings_without_output_text_returns_invalid_argument() {
    let (mut client, server_task, _engine_task) = grpc_test_server(
        b"engine-grpc-stop-without-text",
        default_stream_output_specs(),
    )
    .await;

    let status = client
        .generate(pb::GenerateRequest {
            request_id: "test-stop-without-text".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
            stopping: Some(pb::StoppingCriteria {
                stop_strings: vec!["\n".to_string()],
                ..Default::default()
            }),
            response: Some(pb::ResponseOptions {
                output_text: Some(false),
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect_err("stop strings need detokenized output");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("stop strings require detokenization"));

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_invalid_sampling_params_returns_invalid_argument() {
    let (mut client, server_task, _engine_task) = grpc_test_server(
        b"engine-grpc-invalid-sampling",
        default_stream_output_specs(),
    )
    .await;

    for top_p in [0.0, 2.0] {
        let status = client
            .generate(pb::GenerateRequest {
                request_id: "test-invalid-sampling".to_string(),
                model: "test-model".to_string(),
                prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
                sampling: Some(pb::RandomSampling {
                    top_p: Some(top_p),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .await
            .expect_err("should fail when top_p is out of range");

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(status.message().contains("top_p"));
    }

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_invalid_structured_outputs_returns_invalid_argument() {
    use pb::structured_output::{Kind, StringChoices};

    let (mut client, server_task, _engine_task) = grpc_test_server(
        b"engine-grpc-invalid-structured-outputs",
        default_stream_output_specs(),
    )
    .await;

    for (structured_output, message) in [
        (
            Kind::Grammar("  ".to_string()),
            "grammar cannot be an empty string",
        ),
        (
            Kind::Choice(StringChoices { choices: vec![] }),
            "choice cannot be empty",
        ),
        (
            Kind::Regex("a\0b".to_string()),
            "must not contain a NUL character",
        ),
        // xgrammar would accept this schema but ignore `uniqueItems`.
        (
            Kind::Json(r#"{"type": "array", "uniqueItems": true}"#.to_string()),
            "not supported by xgrammar",
        ),
    ] {
        let status = client
            .generate(pb::GenerateRequest {
                request_id: "test-invalid-structured-outputs".to_string(),
                model: "test-model".to_string(),
                prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
                decoding: Some(pb::DecodingParameters {
                    structured_output: Some(pb::StructuredOutput {
                        kind: Some(structured_output),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .await
            .expect_err("invalid structured outputs must be rejected before the engine");

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(status.message().contains(message), "{}", status.message());
    }

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_prefill_progress_survives_a_mixed_output() {
    let (inference, control, health, engine_task) = setup_grpc_service_with_engine_script(
        b"engine-grpc-prefill-progress".to_vec(),
        default_ready_response(),
        Arc::new(FakeTextBackend::default()),
        None,
        |dealer, push| {
            boxed_test_future(async move {
                let frames = recv_engine_message(dealer).await;
                let request: EngineCoreRequest =
                    rmp_serde::from_slice(&frames[1]).expect("decode generation request");
                assert_eq!(request.external_req_id.as_deref(), Some("progress-request"));
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            EngineCoreOutput {
                                remaining_prefill_tokens: Some(1),
                                ..request_output(&request.request_id, vec![], None)
                            },
                            // One output, as the scheduler emits it: progress,
                            // the token and the finish reason.
                            EngineCoreOutput {
                                remaining_prefill_tokens: Some(0),
                                ..request_output(
                                    &request.request_id,
                                    vec![b'h' as u32],
                                    Some(EngineCoreFinishReason::Length),
                                )
                            },
                        ],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    )
    .await;
    let (channel, server_task) = start_grpc_test_server(
        inference,
        control,
        health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = InferenceClient::new(channel);
    let request = pb::GenerateRequest {
        request_id: "progress-request".to_string(),
        model: "test-model".to_string(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: vec![1, 2, 3, 4, 5],
        })),
        ..Default::default()
    };
    let mut stream = client.generate_stream(request).await.expect("stream request").into_inner();
    let first = tokio::time::timeout(Duration::from_secs(10), stream.message())
        .await
        .expect("progress timeout")
        .expect("progress response")
        .expect("progress frame");
    assert!(first.prompt_info.is_none());
    assert!(first.outputs.is_none());
    let progress = first.prefill_progress.expect("prefill progress");
    assert_eq!(progress.remaining_prefill_tokens, 1);

    let responses: Vec<_> = tokio::time::timeout(
        Duration::from_secs(10),
        stream.map(|item| item.expect("stream output")).collect(),
    )
    .await
    .expect("stream completion timeout");
    assert!(responses.iter().any(|response| response.prompt_info.is_some()));
    // The frontend splits that output, so the progress frame comes first.
    let terminal = responses
        .iter()
        .position(|response| {
            response.outputs.as_ref().is_some_and(|output| output.finish_info.is_some())
        })
        .expect("a terminal output frame");
    assert!(!responses[terminal].outputs.as_ref().unwrap().text.is_empty());
    assert_eq!(
        responses[..terminal]
            .iter()
            .filter_map(|response| response.prefill_progress.as_ref())
            .map(|progress| progress.remaining_prefill_tokens)
            .next_back(),
        Some(0)
    );
    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_generate_yields_incremental_responses() {
    let (mut client, server_task, engine_task) =
        grpc_test_server(b"engine-grpc-stream", default_stream_output_specs()).await;

    let stream = client
        .generate_stream(pb::GenerateRequest {
            request_id: "test-stream-1".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            response: Some(pb::ResponseOptions {
                output_text: Some(true),
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("streaming generate")
        .into_inner();

    let responses: Vec<pb::GenerateResponse> =
        stream.map(|r| r.expect("stream item")).collect().await;

    // First response carries prompt info, subsequent ones carry output deltas.
    assert!(
        responses.len() >= 2,
        "expected at least 2 streamed responses, got {}",
        responses.len()
    );

    // First message should have prompt info.
    let first = &responses[0];
    let prompt_info = first.prompt_info.as_ref().expect("first response has prompt_info");
    assert_eq!(prompt_info.num_prompt_tokens, 5); // "hello"

    // Collect all text deltas.
    let full_text: String = responses
        .iter()
        .filter_map(|r| r.outputs.as_ref())
        .map(|o| o.text.as_str())
        .collect();
    assert_eq!(full_text, "hi");

    // Last output response should have finish info.
    let last_output = responses
        .iter()
        .rev()
        .find_map(|r| r.outputs.as_ref())
        .expect("at least one output");
    let finish = last_output.finish_info.as_ref().expect("finish_info on last output");
    assert_eq!(finish.num_cached_tokens, Some(0));
    assert_eq!(
        finish.finish_reason,
        pb::finish_info::FinishReason::Stop as i32
    );

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_generate_batches_tokens_by_request_stream_interval() {
    for (stream_interval, expected) in [
        (None, vec![1; 10]),
        (Some(1), vec![1; 10]),
        (Some(4), vec![1, 4, 4, 1]),
        (Some(65_536), vec![1, 9]),
    ] {
        let output_specs = (0..10)
            .map(|i| {
                (
                    vec![u32::from(b'a') + i],
                    (i == 9).then_some(EngineCoreFinishReason::Length),
                )
            })
            .collect();
        let (mut client, server_task, engine_task) =
            grpc_test_server(b"engine-grpc-stream-interval", output_specs).await;

        let mut stream = client
            .generate_stream(pb::GenerateRequest {
                prompt: Some(pb::generate_request::Prompt::Text("hi".into())),
                stream_interval,
                ..Default::default()
            })
            .await
            .expect("start stream")
            .into_inner();
        let mut sizes = Vec::new();
        while let Some(reply) = stream.message().await.expect("stream message") {
            if let Some(output) = reply.outputs {
                sizes.push(output.num_tokens);
            }
        }
        assert_eq!(sizes, expected);

        engine_task.await.expect("mock engine task");
        server_task.abort();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_generate_missing_prompt_returns_invalid_argument() {
    let (mut client, server_task, _engine_task) = grpc_test_server(
        b"engine-grpc-stream-no-prompt",
        default_stream_output_specs(),
    )
    .await;

    let status = client
        .generate_stream(pb::GenerateRequest {
            request_id: "test-stream-no-prompt".to_string(),
            model: "test-model".to_string(),
            prompt: None,
            ..Default::default()
        })
        .await
        .expect_err("should fail without prompt");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_generate_min_tokens_above_max_tokens_returns_invalid_argument() {
    let (mut client, server_task, _engine_task) = grpc_test_server(
        b"engine-grpc-stream-min-above-max",
        default_stream_output_specs(),
    )
    .await;

    let status = client
        .generate_stream(pb::GenerateRequest {
            request_id: "test-stream-min-above-max".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 4,
                min_new_tokens: 5,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect_err("should fail when min_new_tokens exceeds max_new_tokens");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("min_tokens=5"));
    assert!(status.message().contains("max_tokens=4"));

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_with_sampling_params() {
    let (mut client, server_task, engine_task) =
        grpc_test_server(b"engine-grpc-sampling", default_stream_output_specs()).await;

    let response = client
        .generate(pb::GenerateRequest {
            request_id: "test-sampling".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("test".to_string())),
            temperature: Some(0.7),
            sampling: Some(pb::RandomSampling {
                top_k: Some(50),
                top_p: Some(0.9),
                seed: Some(42),
                ..Default::default()
            }),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 5,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("generate with sampling params")
        .into_inner();

    // Verify the request was accepted and produced output.
    let outputs = response.outputs.expect("outputs present");
    assert_eq!(outputs.text, "hi");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_without_temperature_uses_model_default() {
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_backend(
            b"engine-grpc-default-temperature",
            default_stream_output_specs(),
            Arc::new(FakeTextBackend {
                sampling_hints: SamplingHints {
                    default_temperature: Some(0.6),
                    ..Default::default()
                },
                ..Default::default()
            }),
            |request| {
                let params = request.sampling_params.as_ref().expect("sampling params");
                assert_eq!(params.temperature, 0.6);
            },
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;

    InferenceClient::new(channel)
        .generate(pb::GenerateRequest {
            request_id: "test-default-temperature".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("test".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 5,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("generate without temperature");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_rejects_wrong_model() {
    let (mut client, server_task, _engine_task) =
        grpc_test_server(b"engine-grpc-wrong-model", default_stream_output_specs()).await;

    let status = client
        .generate(pb::GenerateRequest {
            request_id: "test-wrong-model".to_string(),
            model: "other-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect_err("should fail with wrong model");

    assert_eq!(status.code(), tonic::Code::NotFound);
    assert!(status.message().contains("other-model"));

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_generate_rejects_wrong_model() {
    let (mut client, server_task, _engine_task) = grpc_test_server(
        b"engine-grpc-stream-wrong-model",
        default_stream_output_specs(),
    )
    .await;

    let status = client
        .generate_stream(pb::GenerateRequest {
            request_id: "test-stream-wrong-model".to_string(),
            model: "other-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect_err("should fail with wrong model");

    assert_eq!(status.code(), tonic::Code::NotFound);
    assert!(status.message().contains("other-model"));

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_accepts_empty_model() {
    let (mut client, server_task, engine_task) =
        grpc_test_server(b"engine-grpc-empty-model", default_stream_output_specs()).await;

    // Empty `model` (proto3 default) is treated as "unset" and should be accepted.
    let response = client
        .generate(pb::GenerateRequest {
            request_id: "test-empty-model".to_string(),
            model: String::new(),
            prompt: Some(pb::generate_request::Prompt::Text("hi".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("unary generate with empty model")
        .into_inner();

    let outputs = response.outputs.expect("outputs present");
    assert_eq!(outputs.text, "hi");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_output_text_defaults_to_true() {
    let (mut client, server_task, engine_task) =
        grpc_test_server(b"engine-grpc-default-text", default_stream_output_specs()).await;

    // No response options at all — output_text should default to true.
    let response = client
        .generate(pb::GenerateRequest {
            request_id: "test-default-text".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("x".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("unary generate")
        .into_inner();

    let outputs = response.outputs.expect("outputs present");
    assert_eq!(outputs.text, "hi");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_generate_succeeds_over_tls() {
    let certs = TestCerts::generate();
    let (addr, server_task, engine_task) = grpc_tls_test_server(
        b"engine-grpc-tls-unary",
        default_stream_output_specs(),
        &certs,
        0,
    )
    .await;

    let mut client = grpc_tls_client(&certs, &addr, None).await.expect("tls client");
    let response = client
        .generate(pb::GenerateRequest {
            request_id: "test-tls-unary".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            response: Some(pb::ResponseOptions {
                output_text: Some(true),
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("unary generate over tls")
        .into_inner();

    assert_eq!(response.outputs.expect("outputs present").text, "hi");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_tls_negotiates_h2_alpn() {
    let certs = TestCerts::generate();
    let (addr, server_task, _engine_task) = grpc_tls_test_server(
        b"engine-grpc-tls-alpn",
        default_stream_output_specs(),
        &certs,
        0,
    )
    .await;

    let stream = grpc_tls_handshake(&certs, &addr).await.expect("handshake");
    assert_eq!(
        stream.ssl().selected_alpn_protocol(),
        Some(&b"h2"[..]),
        "server must negotiate h2 ALPN"
    );

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_mtls_required_rejects_client_without_certificate() {
    let certs = TestCerts::generate();
    let (addr, server_task, _engine_task) = grpc_tls_test_server(
        b"engine-grpc-tls-mtls-reject",
        default_stream_output_specs(),
        &certs,
        2,
    )
    .await;

    // With TLS 1.3 the missing-client-cert rejection surfaces on first use, not
    // at the handshake, so drive an RPC and assert the call fails.
    let outcome = match grpc_tls_client(&certs, &addr, None).await {
        Err(_) => Err(()),
        Ok(mut client) => client
            .generate(pb::GenerateRequest {
                request_id: "test-tls-mtls-reject".to_string(),
                model: "test-model".to_string(),
                prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
                stopping: Some(pb::StoppingCriteria {
                    max_new_tokens: 10,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .await
            .map(|_| ())
            .map_err(|_| ()),
    };
    assert!(
        outcome.is_err(),
        "mTLS-required gRPC must reject a client without a certificate"
    );

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_mtls_required_accepts_valid_client_certificate() {
    let certs = TestCerts::generate();
    let (addr, server_task, engine_task) = grpc_tls_test_server(
        b"engine-grpc-tls-mtls-accept",
        default_stream_output_specs(),
        &certs,
        2,
    )
    .await;

    let mut client = grpc_tls_client(&certs, &addr, Some("client")).await.expect("mtls client");
    let response = client
        .generate(pb::GenerateRequest {
            request_id: "test-tls-mtls".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            response: Some(pb::ResponseOptions {
                output_text: Some(true),
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("mtls generate over tls")
        .into_inner();

    assert_eq!(response.outputs.expect("outputs present").text, "hi");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_keepalive_closes_unresponsive_connection() {
    let (addr, server_task, _engine_task) =
        grpc_server_with_keepalive(b"engine-grpc-keepalive", Some(Duration::from_millis(150)))
            .await;

    let closed = h2_unresponsive_peer_closed_within(&addr, Duration::from_secs(5)).await;
    assert!(
        closed,
        "keepalive must close a peer that stops answering PINGs"
    );

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_without_keepalive_keeps_unresponsive_connection_open() {
    // Without keepalive the same unresponsive peer is NOT
    // closed, proving the close above is attributable to keepalive.
    let (addr, server_task, _engine_task) =
        grpc_server_with_keepalive(b"engine-grpc-no-keepalive", None).await;

    let closed = h2_unresponsive_peer_closed_within(&addr, Duration::from_secs(1)).await;
    assert!(
        !closed,
        "without keepalive an idle h2 connection must stay open"
    );

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn dropping_generate_stream_aborts_before_engine_output() {
    let (submitted_tx, submitted_rx) = tokio::sync::oneshot::channel();
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-cancel-pending-output".to_vec(),
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            None,
            move |dealer, _push| {
                boxed_test_future(async move {
                    let add = recv_engine_message(dealer).await;
                    assert_eq!(add[0].as_ref(), &[0x00]);
                    let request = decode_add_request(&add);
                    submitted_tx.send(()).expect("signal submitted request");

                    // A queued request produces no output before cancellation.
                    let abort = recv_engine_message(dealer).await;
                    assert_eq!(abort[0].as_ref(), &[0x01]);
                    let request_ids: Vec<String> =
                        rmp_serde::from_slice(&abort[1]).expect("decode abort request IDs");
                    assert_eq!(request_ids, vec![request.request_id]);
                })
            },
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = InferenceClient::new(channel);
    let stream = client
        .generate_stream(pb::GenerateRequest {
            request_id: "test-cancel-pending-output".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("start generation")
        .into_inner();
    tokio::time::timeout(Duration::from_secs(5), submitted_rx)
        .await
        .expect("timed out waiting for engine submission")
        .expect("engine submission signal");

    drop(stream);

    let result = tokio::time::timeout(Duration::from_secs(5), engine_task).await;
    server_task.abort();
    result
        .expect("disconnect must abort without waiting for engine output")
        .expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn control_abort_resolves_external_id_and_empty_is_noop() {
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service(b"engine-grpc-abort-active", vec![(vec![b'h' as u32], None)]).await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut inference_client = InferenceClient::new(channel.clone());
    let mut control_client = ControlClient::new(channel);
    let request_id = "test-abort-active";

    let mut stream = inference_client
        .generate_stream(pb::GenerateRequest {
            request_id: request_id.to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 10,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("start generation")
        .into_inner();

    loop {
        let response = tokio::time::timeout(Duration::from_secs(2), stream.message())
            .await
            .expect("timed out waiting for active generation output")
            .expect("read active generation output")
            .expect("generation ended before producing output");
        if let Some(output) = response.outputs {
            assert!(
                output.finish_info.is_none(),
                "generation finished before abort behavior was exercised"
            );
            break;
        }
    }

    control_client
        .abort(pb::AbortRequest::default())
        .await
        .expect("empty abort should be a no-op");
    assert!(
        tokio::time::timeout(Duration::from_millis(100), stream.message())
            .await
            .is_err(),
        "empty abort unexpectedly ended the active generation"
    );

    control_client
        .abort(pb::AbortRequest {
            request_ids: vec![
                request_id.to_string(),
                request_id.to_string(),
                "unknown".to_string(),
            ],
        })
        .await
        .expect("abort active generation");

    let finish_reason = loop {
        let response = tokio::time::timeout(Duration::from_secs(2), stream.message())
            .await
            .expect("timed out waiting for aborted generation")
            .expect("read aborted generation")
            .expect("generation ended without an aborted response");
        if let Some(finish_info) = response.outputs.and_then(|output| output.finish_info) {
            break finish_info.finish_reason;
        }
    };
    assert_eq!(finish_reason, pb::finish_info::FinishReason::Aborted as i32);

    control_client
        .abort(pb::AbortRequest {
            request_ids: vec![request_id.to_string()],
        })
        .await
        .expect("repeated abort should be idempotent");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn control_reports_server_and_model_info() {
    let mut ready = default_ready_response();
    ready.effective_attention_block_size = Some(64);
    ready.prefix_hash_config = Some(PrefixHashConfig {
        hash_algo: "sha256".to_string(),
        hash_block_size: DEFAULT_MOCK_BLOCK_SIZE,
        none_hash: BlockHash(vec![0; 32]),
        num_lookahead_tokens: 1,
    });
    let (generate_service, control_service, engine_health, _engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-info".to_vec(),
            ready,
            Arc::new(FakeTextBackend::default()),
            None,
            |_, _| boxed_test_future(async {}),
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        generate_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = ControlClient::new(channel);

    let server = client
        .get_server_info(pb::GetServerInfoRequest {})
        .await
        .expect("get server info")
        .into_inner();
    assert_eq!(server.engine_version, "test-vllm-version");
    assert_eq!(server.effective_attention_block_size, Some(64));
    assert_eq!(server.num_hash_lookahead_tokens, Some(1));
    assert_eq!(server.api_version, "vllm");
    assert_eq!(server.proto_version, pb::VERSION);
    assert_eq!(server.instance_id, "test-instance");
    assert_eq!(server.max_model_len, DEFAULT_MOCK_MAX_MODEL_LEN as u32);
    assert_eq!(server.kv_block_size, DEFAULT_MOCK_BLOCK_SIZE as u32);
    assert_eq!(server.total_kv_blocks, DEFAULT_MOCK_NUM_GPU_BLOCKS);
    assert_eq!(server.max_running_requests, 256);
    assert_eq!(server.max_batched_tokens, 8_192);
    let parallelism = server.parallelism.expect("parallelism metadata");
    assert_eq!(parallelism.tensor_parallel_size, 1);
    assert_eq!(parallelism.pipeline_parallel_size, 1);
    assert_eq!(parallelism.data_parallel_size, 1);
    assert_eq!(parallelism.data_parallel_size_local, 1);
    assert_eq!(parallelism.data_parallel_rank, 0);
    assert_eq!(parallelism.decode_context_parallel_size, 1);
    let rl = server.rl_capabilities.expect("RL capabilities");
    assert!(!rl.weight_transfer_enabled);
    assert!(rl.weight_transfer_backend.is_empty());
    assert!(!rl.sleep_mode_enabled);
    assert!(!rl.draft_weight_updates_enabled);

    let model = client
        .get_model_info(pb::GetModelInfoRequest {})
        .await
        .expect("get model info")
        .into_inner();
    assert_eq!(model.model_id, "test-model");
    assert_eq!(model.served_model_name, "test-model");
    assert!(model.served_model_aliases.is_empty());
    assert!(model.supports_text_input);
    assert!(model.supports_token_ids_input);
    assert!(!model.supports_multimodal);
    assert!(model.reasoning_parser.is_empty());
    assert!(model.tool_call_parser.is_empty());

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn control_lora_lifecycle_selects_adapter_for_generation() {
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.max_loras = 4;
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-lora".to_vec(),
            ready,
            Arc::new(FakeTextBackend::default()),
            None,
            |dealer, push| {
                boxed_test_future(async move {
                    reply_utility_bool(dealer, push, "add_lora", true).await;

                    let frames = recv_engine_message(dealer).await;
                    assert_eq!(frames[0].as_ref(), &[0x00]);
                    let request: EngineCoreRequest =
                        rmp_serde::from_slice(&frames[1]).expect("decode generation request");
                    let lora = request.lora_request.expect("generation LoRA request");
                    assert_eq!(lora.lora_name, "adapter");
                    assert_eq!(lora.lora_int_id, 1);
                    send_outputs(
                        push,
                        engine_outputs_for_request(
                            &request.request_id,
                            vec![(vec![b'!' as u32], Some(EngineCoreFinishReason::Stop))],
                        ),
                    )
                    .await;

                    reply_utility_bool(dealer, push, "remove_lora", true).await;
                })
            },
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut control_client = ControlClient::new(channel.clone());
    let mut inference_client = InferenceClient::new(channel);

    let denied_source_path =
        std::env::temp_dir().join(format!("vllm-grpc-lora-denied-{}", std::process::id()));
    let denied = control_client
        .load_lora(pb::LoadLoraRequest {
            lora_name: "denied-adapter".to_string(),
            source_path: denied_source_path.to_string_lossy().into_owned(),
        })
        .await
        .expect_err("local LoRA path should be validated before engine load");
    assert_eq!(denied.code(), tonic::Code::InvalidArgument);

    let loaded = control_client
        .load_lora(pb::LoadLoraRequest {
            lora_name: "adapter".to_string(),
            source_path: "adapter".to_string(),
        })
        .await
        .expect("load LoRA")
        .into_inner();
    assert_eq!(
        loaded.adapter.as_ref().map(|adapter| adapter.lora_id),
        Some(1)
    );

    let duplicate = control_client
        .load_lora(pb::LoadLoraRequest {
            lora_name: "adapter".to_string(),
            source_path: "adapter".to_string(),
        })
        .await
        .expect_err("duplicate LoRA name should be rejected");
    assert_eq!(duplicate.code(), tonic::Code::AlreadyExists);

    let listed = control_client
        .list_loras(pb::ListLorasRequest {})
        .await
        .expect("list LoRAs")
        .into_inner();
    assert_eq!(listed.adapters.len(), 1);
    assert_eq!(listed.adapters[0].lora_name, "adapter");

    inference_client
        .generate(pb::GenerateRequest {
            request_id: "grpc-lora-request".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::Text("hello".to_string())),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 1,
                ..Default::default()
            }),
            lora_name: "adapter".to_string(),
            ..Default::default()
        })
        .await
        .expect("generate with LoRA");

    let unloaded = control_client
        .unload_lora(pb::UnloadLoraRequest {
            lora_name: "adapter".to_string(),
        })
        .await
        .expect("unload LoRA")
        .into_inner();
    assert_eq!(
        unloaded.adapter.as_ref().map(|adapter| adapter.lora_id),
        Some(1)
    );
    assert!(
        control_client
            .list_loras(pb::ListLorasRequest {})
            .await
            .expect("list LoRAs after unload")
            .into_inner()
            .adapters
            .is_empty()
    );

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn control_list_loras_requires_lora_enabled_engine() {
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-lora-disabled".to_vec(),
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            None,
            |_, _| boxed_test_future(async move {}),
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut control_client = ControlClient::new(channel);
    let status = control_client
        .list_loras(pb::ListLorasRequest {})
        .await
        .expect_err("list should require LoRA support");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition);
    assert_eq!(status.message(), "engine was not started with LoRA enabled");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn control_sleep_rejects_unknown_level() {
    let mut ready = default_ready_response();
    ready.enable_sleep_mode = true;
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-sleep-level".to_vec(),
            ready,
            Arc::new(FakeTextBackend::default()),
            None,
            // With sleep mode, the client asks for readiness at connect.
            |dealer, push| {
                boxed_test_future(reply_utility_bool(dealer, push, "is_inference_ready", true))
            },
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut control_client = ControlClient::new(channel);
    let status = control_client
        .sleep(pb::SleepRequest {
            level: Some(3),
            mode: pb::PauseMode::Unspecified.into(),
            reset_connector: None,
        })
        .await
        .expect_err("level 3 should be rejected");
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert_eq!(
        status.message(),
        "invalid sleep level `3`; expected one of: 0, 1, 2"
    );

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn control_forwards_weight_update_without_pause_guard() {
    let mut ready = default_ready_response();
    ready.weight_transfer_backend = Some("nccl".to_string());
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-rl".to_vec(),
            ready,
            Arc::new(FakeTextBackend::default()),
            None,
            |dealer, push| {
                boxed_test_future(async move {
                    let frames = recv_engine_message(dealer).await;
                    assert_eq!(frames[0].as_ref(), &[0x03]);
                    let payload = decode_value(&frames[1]).expect("decode utility payload");
                    let fields = payload.as_array().expect("utility payload array");
                    let call_id = fields[1].as_u64().expect("utility call id");
                    assert_eq!(fields[2].as_str(), Some("collective_rpc"));
                    let args = fields[3].as_array().expect("collective_rpc arguments");
                    assert_eq!(args[0].as_str(), Some("update_weights"));
                    send_outputs(
                        push,
                        UtilityCallOutput {
                            output: UtilityOutput {
                                call_id: call_id.into(),
                                failure_message: None,
                                result: Some(UtilityResultEnvelope::without_type_info(
                                    Value::Array(vec![Value::Nil]),
                                )),
                            },
                            ..Default::default()
                        }
                        .into(),
                    )
                    .await;
                })
            },
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = ControlClient::new(channel);

    client
        .update_weights(pb::UpdateWeightsRequest {
            update_info_json: br#"{"names":["model.weight"]}"#.to_vec(),
        })
        .await
        .expect("forward weight update without a pause probe");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn control_resets_prefix_cache() {
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-cache-reset".to_vec(),
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            None,
            |dealer, push| {
                boxed_test_future(async move {
                    // The engine declines while requests hold KV blocks.
                    let args =
                        reply_utility(dealer, push, "reset_prefix_cache", Value::Boolean(false))
                            .await;
                    assert_eq!(
                        args,
                        Value::Array(vec![Value::Boolean(false), Value::Boolean(true)])
                    );
                })
            },
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = ControlClient::new(channel);

    let response = client
        .reset_prefix_cache(pb::ResetPrefixCacheRequest {
            reset_running_requests: false,
            reset_external: true,
        })
        .await
        .expect("reset prefix cache")
        .into_inner();
    assert!(!response.success, "the engine's refusal reaches the caller");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn control_profile_requires_profiler() {
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-no-profiler".to_vec(),
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            None,
            |_, _| boxed_test_future(async move {}),
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = ControlClient::new(channel);

    let start = client
        .start_profile(pb::StartProfileRequest::default())
        .await
        .expect_err("start needs a profiler");
    let stop = client
        .stop_profile(pb::StopProfileRequest {})
        .await
        .expect_err("stop needs a profiler");
    for status in [start, stop] {
        assert_eq!(status.code(), tonic::Code::FailedPrecondition);
        assert_eq!(
            status.message(),
            "the profiler is not configured; start vLLM with --profiler-config"
        );
    }

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn control_profile_session_forwards_options() {
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_state(
            b"engine-grpc-profile".to_vec(),
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            None,
            |state| {
                state.with_test_engine_core(|config| config.profiler = Some("torch".to_string()))
            },
            |dealer, push| {
                boxed_test_future(async move {
                    let start = reply_utility(dealer, push, "profile", Value::Nil).await;
                    let stop = reply_utility(dealer, push, "profile", Value::Nil).await;
                    expect_test::expect![[r#"
                        (
                            Array(
                                [
                                    Boolean(
                                        true,
                                    ),
                                    String(
                                        Utf8String {
                                            s: Ok(
                                                "bench.1",
                                            ),
                                        },
                                    ),
                                    Integer(
                                        PosInt(
                                            2,
                                        ),
                                    ),
                                    Integer(
                                        PosInt(
                                            8,
                                        ),
                                    ),
                                    Map(
                                        [
                                            (
                                                String(
                                                    Utf8String {
                                                        s: Ok(
                                                            "with_stack",
                                                        ),
                                                    },
                                                ),
                                                Boolean(
                                                    true,
                                                ),
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            Array(
                                [
                                    Boolean(
                                        false,
                                    ),
                                    Nil,
                                ],
                            ),
                        )
                    "#]]
                    .assert_debug_eq(&(start, stop));
                })
            },
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut client = ControlClient::new(channel);
    let request = pb::StartProfileRequest {
        profile_prefix: Some("bench.1".to_string()),
        delay_iterations: Some(2),
        max_iterations: Some(8),
        profiler_kwargs_json: br#"{"with_stack":true}"#.to_vec(),
    };

    // Invalid requests are rejected before reaching the engine.
    for invalid in [
        pb::StartProfileRequest {
            profile_prefix: Some("../trace".to_string()),
            ..request.clone()
        },
        pb::StartProfileRequest {
            profiler_kwargs_json: b"[]".to_vec(),
            ..request.clone()
        },
    ] {
        let status = client.start_profile(invalid).await.expect_err("invalid start request");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
    }

    client.start_profile(request.clone()).await.expect("start profile");
    let status = client.start_profile(request).await.expect_err("one session at a time");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition);
    client.stop_profile(pb::StopProfileRequest {}).await.expect("stop profile");

    engine_task.await.expect("mock engine task");
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn control_aggregates_multi_engine_capacity() {
    // Local capacity and ownership must not expand to the deployment-wide DP size.
    for (start_rank, global_size) in [(0, 2), (0, 8), (4, 8)] {
        let ipc = IpcNamespace::new().expect("create ipc namespace");
        let input_address = ipc.input_endpoint();
        let output_address = ipc.output_endpoint();

        let mut ready_0 = default_ready_response();
        ready_0.max_model_len = 8_192;
        ready_0.num_gpu_blocks = 10;
        ready_0.effective_data_parallel_size = global_size as u64;
        ready_0.data_parallel_rank = start_rank;
        ready_0.tensor_parallel_size = 2;
        ready_0.pipeline_parallel_size = 3;
        ready_0.world_size = 12;
        ready_0.weight_transfer_backend = Some("nccl".to_string());
        ready_0.enable_sleep_mode = true;
        ready_0.supports_draft_weight_updates = true;
        ready_0.effective_attention_block_size = Some(64);
        ready_0.prefix_hash_config = Some(PrefixHashConfig {
            hash_algo: "sha256".to_string(),
            hash_block_size: DEFAULT_MOCK_BLOCK_SIZE,
            none_hash: BlockHash(vec![0; 32]),
            num_lookahead_tokens: 1,
        });

        let mut ready_1 = default_ready_response();
        ready_1.max_model_len = 4_096;
        ready_1.num_gpu_blocks = 20;
        ready_1.effective_data_parallel_size = global_size as u64;
        ready_1.tensor_parallel_size = 2;
        ready_1.pipeline_parallel_size = 3;
        ready_1.world_size = 12;
        ready_1.data_parallel_rank = start_rank + 1;
        // Both engines hash blocks, but with different lookaheads.
        ready_1.prefix_hash_config = Some(PrefixHashConfig {
            num_lookahead_tokens: 2,
            ..ready_0.prefix_hash_config.clone().expect("prefix hash config")
        });

        let listener_fd = |address: &str| {
            let path = address.strip_prefix("ipc://").expect("IPC test endpoint");
            UnixListener::bind(path).expect("bind inherited test listener").into_raw_fd()
        };
        let client_config = EngineCoreClientConfig {
            transport_mode: TransportMode::Bootstrapped {
                input_listener_fd: listener_fd(&input_address),
                output_listener_fd: listener_fd(&output_address),
                engine_start_index: start_rank,
                engine_count: 2,
                data_parallel_size: global_size,
                ready_timeout: Some(Duration::from_secs(2)),
            },
            coordinator_mode: None,
            model_name: "test-model".to_string(),
            client_index: 0,
            engine_stats_enabled: true,
            assign_kv_event_addresses: false,
        };
        let client_task = tokio::spawn(EngineCoreClient::connect(client_config));
        let mut engine_sockets = Vec::new();
        for ready in [ready_0, ready_1] {
            let engine_id = EngineId::from_engine_index(
                ready.data_parallel_rank.try_into().expect("test rank fits engine identity"),
            );
            engine_sockets.push(
                connect_to_bootstrapped_frontend(
                    &input_address,
                    &output_address,
                    engine_id,
                    MockEngineConfig {
                        ready_response: ready,
                        ..Default::default()
                    },
                )
                .await
                .expect("connect mock engine"),
            );
        }
        let client = client_task.await.unwrap().expect("connect multi-engine client");
        let chat = ChatLlm::from_shared_backend(
            EngineCoreLlm::new(client),
            Arc::new(FakeTextBackend::default()) as Arc<dyn ChatTextBackend>,
        );
        let state = AppState::new(vec!["test-model".to_string()], chat);
        let service = ControlServiceImpl::new(Arc::new(state));

        let server = pb::control_server::Control::get_server_info(
            &service,
            tonic::Request::new(pb::GetServerInfoRequest {}),
        )
        .await
        .expect("get server info")
        .into_inner();
        assert_eq!(server.max_model_len, 4_096);
        assert_eq!(server.total_kv_blocks, 30);
        assert!(server.effective_attention_block_size.is_none());
        assert!(server.num_hash_lookahead_tokens.is_none());
        let rl = server.rl_capabilities.expect("RL capabilities");
        assert!(!rl.weight_transfer_enabled);
        assert!(rl.weight_transfer_backend.is_empty());
        assert!(!rl.sleep_mode_enabled);
        assert!(!rl.draft_weight_updates_enabled);
        let parallelism = server.parallelism.unwrap();
        assert_eq!(parallelism.data_parallel_size, global_size as u32);
        assert_eq!(parallelism.data_parallel_rank, start_rank);
        assert_eq!(parallelism.data_parallel_size_local, 2);
        assert_eq!(parallelism.world_size, 12);

        drop(engine_sockets);
    }
}

#[test]
fn kv_event_sources_expose_the_zmq_publisher_and_this_frontends_stream() {
    let mut ready = default_ready_response();
    ready.data_parallel_rank = 2;
    ready.kv_events_config = Some(KvEventsConfig {
        enable_kv_cache_events: false,
        publisher: "null".to_string(),
        endpoint: "tcp://*:5559".to_string(),
        replay_endpoint: Some("tcp://*:5560".to_string()),
        snapshot_endpoint: None,
        buffer_steps: 10_000,
        hwm: 100_000,
        max_queue_size: 100_000,
        topic: "kv".to_string(),
        frontend_endpoint: None,
    });

    assert!(kv_event_sources(&ready).is_empty());

    let config = ready.kv_events_config.as_mut().unwrap();
    config.enable_kv_cache_events = true;
    config.publisher = "zmq".to_string();
    let [source] = kv_event_sources(&ready).try_into().expect("only the ZMQ publisher");
    assert_eq!(source.transport, "zmq");
    assert_eq!(source.endpoint, "tcp://*:5559");
    assert_eq!(source.topic, "kv");
    assert_eq!(source.replay_endpoint, "tcp://*:5560");
    assert_eq!(source.data_parallel_rank, Some(2));
    assert_eq!(source.encoding, "msgpack");
    assert_eq!(source.schema_version, 1);
    assert_eq!(source.buffer_steps, 10_000);
    assert_eq!(source.hwm, 100_000);
    assert_eq!(source.max_queue_size, 100_000);
    assert_eq!(source.snapshot_endpoint, "");

    let config = ready.kv_events_config.as_mut().unwrap();
    config.frontend_endpoint = Some("ipc:///tmp/vllm-rs-i-kv0".to_string());
    let [zmq, grpc] = kv_event_sources(&ready).try_into().expect("both sources");
    assert_eq!(zmq.transport, "zmq");
    assert_eq!(
        grpc,
        pb::KvEventSource {
            transport: "grpc".to_string(),
            data_parallel_rank: Some(2),
            encoding: "protobuf".to_string(),
            schema_version: 1,
            ..Default::default()
        }
    );

    let config = ready.kv_events_config.as_mut().unwrap();
    config.snapshot_endpoint = Some("tcp://10.0.0.2:5561".to_string());
    assert_eq!(
        kv_event_sources(&ready)[0].snapshot_endpoint,
        "tcp://10.0.0.2:5561"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_health_transitions_to_not_serving_when_engine_becomes_unhealthy() {
    let (inference_service, control_service, connected_engine_health, _engine_task) =
        setup_grpc_service(b"engine-grpc-health-failure", default_stream_output_specs()).await;
    let (engine_health_tx, liveness) = tokio::sync::watch::channel(true);
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        EngineHealth {
            liveness,
            ..connected_engine_health
        },
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut health_client = HealthClient::new(channel);

    let mut health_streams = Vec::new();
    for service in [
        "vllm.Inference",
        "vllm.Control",
        "",
        "liveness",
        "readiness",
    ] {
        let service_label = if service.is_empty() {
            "overall"
        } else {
            service
        };
        let mut stream = health_client
            .watch(HealthCheckRequest {
                service: service.to_string(),
            })
            .await
            .unwrap_or_else(|error| {
                panic!("failed to start health watch for {service_label}: {error}")
            })
            .into_inner();
        let initial = stream
            .message()
            .await
            .unwrap_or_else(|error| {
                panic!("failed to read initial health status for {service_label}: {error}")
            })
            .unwrap_or_else(|| {
                panic!("health watch for {service_label} ended before its initial status")
            });
        assert_eq!(
            initial.status,
            HealthServingStatus::Serving as i32,
            "unexpected initial health status for {service_label}"
        );
        health_streams.push((service_label, stream));
    }

    engine_health_tx.send(false).expect("publish unhealthy engine state");

    for (service_label, mut stream) in health_streams {
        let update = tokio::time::timeout(Duration::from_secs(2), stream.message())
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for health update for {service_label}"))
            .unwrap_or_else(|error| {
                panic!("failed to read health update for {service_label}: {error}")
            })
            .unwrap_or_else(|| panic!("health watch for {service_label} ended before its update"));
        assert_eq!(
            update.status,
            HealthServingStatus::NotServing as i32,
            "unexpected health status for {service_label}"
        );
    }

    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_shutdown_requires_managed_engine() {
    let (inference_service, control_service, engine_health, _engine_task) = setup_grpc_service(
        b"engine-grpc-external-shutdown",
        default_stream_output_specs(),
    )
    .await;
    let shutdown = tokio_util::sync::CancellationToken::new();
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        shutdown.clone(),
    )
    .await;
    let mut control_client = ControlClient::new(channel.clone());

    let status = control_client
        .shutdown(pb::ShutdownRequest {})
        .await
        .expect_err("external engine shutdown must be rejected");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition);
    assert!(!shutdown.is_cancelled());

    let health = HealthClient::new(channel)
        .check(HealthCheckRequest {
            service: "vllm.Inference".to_string(),
        })
        .await
        .expect("server remains healthy after rejected shutdown")
        .into_inner();
    assert_eq!(health.status, HealthServingStatus::Serving as i32);
    server_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_shutdown_closes_health_watch_and_server() {
    let shutdown = tokio_util::sync::CancellationToken::new();
    let (inference_service, control_service, engine_health, _engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-health-shutdown",
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            Some(shutdown.clone()),
            |_, _| boxed_test_future(async {}),
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        shutdown.child_token(),
    )
    .await;
    let mut control_client = ControlClient::new(channel.clone());
    let mut health_client = HealthClient::new(channel);
    let mut stream = health_client
        .watch(HealthCheckRequest {
            service: "vllm.Inference".to_string(),
        })
        .await
        .expect("start health watch for vllm.Inference")
        .into_inner();

    let initial = stream
        .message()
        .await
        .expect("read initial health status for vllm.Inference")
        .expect("health watch ended before its initial status");
    assert_eq!(
        initial.status,
        HealthServingStatus::Serving as i32,
        "unexpected initial health status for vllm.Inference"
    );
    let mut liveness = health_client
        .watch(HealthCheckRequest {
            service: "liveness".to_string(),
        })
        .await
        .expect("start health watch for liveness")
        .into_inner();
    assert_eq!(
        next_health_status(&mut liveness).await,
        HealthServingStatus::Serving
    );

    control_client
        .shutdown(pb::ShutdownRequest {})
        .await
        .expect("accept managed engine shutdown");
    assert!(
        shutdown.is_cancelled(),
        "engine owner must receive shutdown"
    );

    let update = tokio::time::timeout(Duration::from_secs(2), stream.message())
        .await
        .expect("timed out waiting for shutdown health update for vllm.Inference")
        .expect("failed to read shutdown health update for vllm.Inference")
        .expect("health watch ended before its shutdown update");
    assert_eq!(
        update.status,
        HealthServingStatus::NotServing as i32,
        "unexpected shutdown health status for vllm.Inference"
    );

    let stream_end = tokio::time::timeout(Duration::from_secs(2), stream.message())
        .await
        .expect("timed out waiting for vllm.Inference health watch to close")
        .expect("failed while closing vllm.Inference health watch");
    assert!(
        stream_end.is_none(),
        "vllm.Inference health watch remained open"
    );
    let liveness_end = tokio::time::timeout(Duration::from_secs(2), liveness.message())
        .await
        .expect("timed out waiting for liveness health watch to close")
        .expect("failed while closing liveness health watch");
    assert!(
        liveness_end.is_none(),
        "orderly shutdown must not fail liveness: {liveness_end:?}"
    );

    tokio::time::timeout(Duration::from_secs(2), server_task)
        .await
        .expect("timed out waiting for gRPC server shutdown")
        .expect("gRPC server task failed");
}

async fn next_health_status(
    stream: &mut tonic::Streaming<tonic_health::pb::HealthCheckResponse>,
) -> HealthServingStatus {
    let response = tokio::time::timeout(Duration::from_secs(2), stream.message())
        .await
        .expect("timed out waiting for a health update")
        .expect("failed to read health update")
        .expect("health watch ended");
    HealthServingStatus::try_from(response.status).expect("known health status")
}

/// Serve pause, resume, and readiness asks as an engine that is ready unless
/// paused, in whatever order the client sends them.
async fn serve_pausable_engine(dealer: &mut DealerSocket, push: &mut PushSocket) {
    let mut paused = false;
    loop {
        let frames = recv_engine_message(dealer).await;
        assert_eq!(frames[0].as_ref(), &[0x03]);
        let payload = decode_value(&frames[1]).expect("decode utility payload");
        let fields = payload.as_array().expect("utility payload array");
        let call_id = fields[1].as_u64().expect("utility call id");
        let result = match fields[2].as_str().expect("utility method") {
            "is_inference_ready" => Value::Boolean(!paused),
            "pause_generation" => {
                paused = true;
                Value::Nil
            }
            "resume_scheduler" => {
                paused = false;
                Value::Nil
            }
            method => panic!("unexpected utility call {method}"),
        };
        send_outputs(
            push,
            UtilityCallOutput {
                output: UtilityOutput {
                    call_id: call_id.into(),
                    failure_message: None,
                    result: Some(UtilityResultEnvelope::without_type_info(result)),
                },
                ..Default::default()
            }
            .into(),
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn grpc_pause_withdraws_readiness_but_not_liveness() {
    let (inference_service, control_service, engine_health, _engine_task) =
        setup_grpc_service_with_engine_script(
            b"engine-grpc-pause-readiness",
            default_ready_response(),
            Arc::new(FakeTextBackend::default()),
            None,
            |dealer, push| boxed_test_future(serve_pausable_engine(dealer, push)),
        )
        .await;
    let (channel, server_task) = start_grpc_test_server(
        inference_service,
        control_service,
        engine_health,
        tokio_util::sync::CancellationToken::new(),
    )
    .await;
    let mut control_client = ControlClient::new(channel.clone());
    let mut health_client = HealthClient::new(channel);
    let mut readiness_streams = Vec::new();
    for service in ["readiness", "vllm.Inference"] {
        let mut stream = health_client
            .watch(HealthCheckRequest {
                service: service.to_string(),
            })
            .await
            .expect("start health watch")
            .into_inner();
        assert_eq!(
            next_health_status(&mut stream).await,
            HealthServingStatus::Serving
        );
        readiness_streams.push(stream);
    }

    control_client
        .pause_generation(pb::PauseGenerationRequest::default())
        .await
        .expect("pause generation");
    for stream in &mut readiness_streams {
        assert_eq!(
            next_health_status(stream).await,
            HealthServingStatus::NotServing
        );
    }
    for service in ["liveness", "vllm.Control", ""] {
        let status = health_client
            .check(HealthCheckRequest {
                service: service.to_string(),
            })
            .await
            .expect("check health")
            .into_inner()
            .status;
        assert_eq!(
            status,
            HealthServingStatus::Serving as i32,
            "a pause must not fail {service:?}"
        );
    }

    control_client
        .resume_generation(pb::ResumeGenerationRequest {})
        .await
        .expect("resume generation");
    for stream in &mut readiness_streams {
        assert_eq!(
            next_health_status(stream).await,
            HealthServingStatus::Serving
        );
    }

    server_task.abort();
}

type KvEventStream =
    <KvEventsServiceImpl as pb::kv_events_server::KvEvents>::SubscribeKvEventsStream;

/// A KV event service over a mock engine that reports `config` as its
/// publisher.
async fn kv_events_service(
    config: Option<KvEventsConfig>,
) -> (KvEventsServiceImpl, MockEngineTask) {
    let mut ready = default_ready_response();
    ready.kv_events_config = config;
    let (state, _engine_health, engine_task) = setup_app_state_with_engine_script(
        b"engine-kv-events".to_vec(),
        ready,
        Arc::new(FakeTextBackend::default()),
        |_, _| boxed_test_future(std::future::pending()),
    )
    .await;
<<<<<<< HEAD
    let right = render_chat(&service, truncated(pb::prompt_truncation::Side::Right)).await;

    assert_eq!(left.prompt_token_ids, render_token_ids("ant:"));
    assert_eq!(right.prompt_token_ids, render_token_ids("user"));
}

/// Without a parser-built grammar, the constraint comes back as sent.
#[tokio::test]
async fn render_chat_echoes_structured_output_without_parsers() {
    let structured_output = pb::StructuredOutput {
        kind: Some(pb::structured_output::Kind::Json(
            r#"{"type": "object", "required": ["b", "a"]}"#.to_string(),
        )),
    };
    let state = render_state();
    let service = RenderServiceImpl::new(Arc::new(RenderState {
        chat: state.chat.with_parser_selections(
            vllm_chat::ParserSelection::None,
            vllm_chat::ParserSelection::None,
        ),
        ..state
    }));
    let chat = pb::ChatRequest {
        tools: Vec::new(),
        structured_output: Some(structured_output.clone()),
        ..weather_chat_request()
    };

    let rendered = render_chat(&service, chat).await;

    assert_eq!(rendered.structured_output, Some(structured_output));
}

/// Assistant blocks render in the order given, a tool call without arguments
/// renders them as an empty object, and continuing a final message that is not
/// an assistant's is the client's error.
#[tokio::test]
async fn render_chat_maps_assistant_blocks_and_generation_prompt_mode() {
    use pb::assistant_content_block::Block;

    let block = |block| pb::AssistantContentBlock { block: Some(block) };
    let assistant = pb::ChatMessage {
        message: Some(pb::chat_message::Message::Assistant(
            pb::chat_message::Assistant {
                blocks: vec![
                    block(Block::Reasoning("think".to_string())),
                    block(Block::Text("one ".to_string())),
                    block(Block::ToolCall(pb::ChatToolCall {
                        id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: String::new(),
                    })),
                    block(Block::Text("two".to_string())),
                ],
            },
        )),
    };
    let chat = |messages, mode: pb::GenerationPromptMode| pb::ChatRequest {
        messages,
        generation_prompt_mode: mode as i32,
        ..weather_chat_request()
    };
    let service = render_service();

    let rendered = render_chat(
        &service,
        chat(
            vec![user_text("Hi"), assistant],
            pb::GenerationPromptMode::ContinueFinalAssistant,
        ),
    )
    .await;
    assert_eq!(
        rendered.prompt_token_ids,
        render_token_ids("user: Hi\nassistant: one two get_weather({})\n")
    );

    let status = service
        .render_chat(tonic::Request::new(pb::RenderChatRequest {
            chat: Some(chat(
                vec![user_text("Hi")],
                pb::GenerationPromptMode::ContinueFinalAssistant,
            )),
            ..Default::default()
        }))
        .await
        .expect_err("no final assistant message");
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
}

#[tokio::test]
async fn render_chat_rejects_unknown_model() {
    let status = render_service()
        .render_chat(tonic::Request::new(pb::RenderChatRequest {
            chat: Some(pb::ChatRequest {
                model: "other-model".to_string(),
                ..weather_chat_request()
            }),
            ..Default::default()
        }))
        .await
        .expect_err("unknown model");

    assert_eq!(status.code(), tonic::Code::NotFound);
}

#[tokio::test]
async fn render_chat_accepts_lora_adapter_model() {
    let service = RenderServiceImpl::new(Arc::new(RenderState {
        lora_modules: vec!["adapter-a=org/adapter-a".parse().expect("lora module")],
        ..render_state()
    }));
    let chat = pb::ChatRequest {
        model: "adapter-a".to_string(),
        ..weather_chat_request()
    };

    let rendered = render_chat(&service, chat).await;

    assert_eq!(
        rendered.prompt_token_ids,
        render_token_ids("user: Weather in Paris?\nassistant:")
    );
}

#[tokio::test]
async fn render_chat_returns_parser_grammar_for_required_tool_choice() {
    let chat = pb::ChatRequest {
        tool_choice: Some(pb::ChatToolChoice {
            choice: Some(pb::chat_tool_choice::Choice::Mode(
                pb::chat_tool_choice::Mode::Required as i32,
            )),
        }),
        ..weather_chat_request()
    };

    let rendered = render_chat(&render_service(), chat).await;

    let Some(pb::StructuredOutput {
        kind: Some(pb::structured_output::Kind::StructuralTag(structural_tag)),
    }) = rendered.structured_output
    else {
        panic!(
            "expected a structural tag: {:?}",
            rendered.structured_output
        );
    };
    assert!(structural_tag.contains("get_weather"), "{structural_tag}");
    // The grammar covers the output from its first token.
    let gate = rendered.engine_reasoning_gate.expect("engine_reasoning_gate");
    assert_eq!(gate.reasoning_ended, Some(true));
}

#[tokio::test]
async fn render_chat_composes_structured_output_into_parser_grammar() {
    let chat = pb::ChatRequest {
        structured_output: Some(pb::StructuredOutput {
            kind: Some(pb::structured_output::Kind::Json(
                r#"{"type":"object","properties":{"forecast_summary":{"type":"string"}}}"#
                    .to_string(),
            )),
        }),
        ..weather_chat_request()
    };

    let rendered = render_chat(&render_service(), chat).await;

    let Some(pb::StructuredOutput {
        kind: Some(pb::structured_output::Kind::StructuralTag(structural_tag)),
    }) = rendered.structured_output
    else {
        panic!(
            "expected a structural tag: {:?}",
            rendered.structured_output
        );
    };
    assert!(
        structural_tag.contains("forecast_summary"),
        "{structural_tag}"
    );
}

/// Qwen2-VL-like backend whose renderer writes one `<|image_pad|>` per image.
struct FakeMultimodalRenderBackend {
    model_info: vllm_chat::multimodal::MultimodalModelInfo,
}

impl TextBackend for FakeMultimodalRenderBackend {
    fn tokenizer(&self) -> DynTokenizer {
        Arc::new(TestTokenizer::new().with_regular_token("<|image_pad|>", QWEN_IMAGE_TOKEN_ID))
    }

    fn model_id(&self) -> &str {
        "test-model"
    }
}

impl ChatBackend for FakeMultimodalRenderBackend {
    fn chat_renderer(&self) -> DynChatRenderer {
        Arc::new(FakeImagePadRenderer)
    }

    fn multimodal_model_info(&self) -> Option<&vllm_chat::multimodal::MultimodalModelInfo> {
        Some(&self.model_info)
    }

    fn new_chat_output_processor(
        &self,
        request: &mut ChatRequest,
        options: NewChatOutputProcessorOptions<'_>,
    ) -> vllm_chat::Result<DynChatOutputProcessor> {
        Ok(Box::new(DefaultChatOutputProcessor::new(
            request,
            self.model_id(),
            self.tokenizer(),
            options.tool_call_parser,
            options.reasoning_parser,
            options.tool_strict_level,
        )?))
    }
}

struct FakeImagePadRenderer;

impl ChatRenderer for FakeImagePadRenderer {
    fn render(&self, request: &ChatRequest) -> vllm_chat::Result<RenderedPrompt> {
        let mut prompt = String::new();
        for message in &request.messages {
            if let vllm_chat::ChatMessage::User {
                content: vllm_chat::ChatContent::Parts(parts),
            } = message
            {
                for part in parts {
                    match part {
                        vllm_chat::ChatContentPart::Text { text } => prompt.push_str(text),
                        _ => prompt.push_str("<|image_pad|>"),
                    }
                }
            }
        }
        Ok(RenderedPrompt {
            prompt: Prompt::Text(prompt),
            media_order: None,
            effective_template_kwargs: Default::default(),
        })
    }
}

fn multimodal_render_service() -> RenderServiceImpl<RenderState> {
    let backend = Arc::new(FakeMultimodalRenderBackend {
        model_info: qwen_multimodal_model_info(Default::default()),
    });
    RenderServiceImpl::new(Arc::new(RenderState {
        text: TextRequestProcessor::new(backend.clone(), 1024),
        chat: ChatRequestProcessor::new(backend, Some(ModelDtype::BFloat16), None),
        ..render_state()
    }))
}

fn image_chat_request() -> pb::ChatRequest {
    use pb::chat_content_part::Part;

    pb::ChatRequest {
        messages: vec![user_message(pb::chat_content::Content::Parts(
            pb::ChatContentParts {
                parts: vec![
                    pb::ChatContentPart {
                        part: Some(Part::ImageUrl(pb::ChatImageUrl {
                            url: TINY_PNG_DATA_URI.to_string(),
                            ..Default::default()
                        })),
                    },
                    pb::ChatContentPart {
                        part: Some(Part::Text("Describe".to_string())),
                    },
                ],
            },
        ))],
        ..Default::default()
    }
}

/// RenderChat preprocesses images into expanded placeholders plus the inline
/// features that `Inference.Generate` accepts as preprocessed media.
#[tokio::test]
async fn render_chat_returns_preprocessed_media_for_generate() {
    let rendered = render_chat(&multimodal_render_service(), image_chat_request()).await;

    let [item] = rendered.media.as_slice() else {
        panic!("expected one media item: {:?}", rendered.media);
    };
    let Some(pb::media_item::Source::Features(features)) = &item.source else {
        panic!("expected preprocessed features: {item:?}");
    };
    let placeholder =
        &rendered.prompt_token_ids[features.offset as usize..][..features.length as usize];
    assert!(placeholder.len() > 1, "placeholder is expanded");
    assert!(placeholder.iter().all(|&id| id == QWEN_IMAGE_TOKEN_ID));
    assert!(features.mm_hash.is_some());

    // The media decodes the way Inference.Generate decodes it.
    let decoded = super::media::from_proto(rendered.media, None, false).expect("decode media");
    let vllm_chat::multimodal::MultimodalInput::Preprocessed(features) = decoded else {
        panic!("expected preprocessed media");
    };
    assert!(!features.is_empty(), "expected preprocessed media");
    assert!(features[0].data.is_some());
}

#[tokio::test]
async fn render_chat_can_omit_media_kwargs() {
    let rendered = multimodal_render_service()
        .render_chat(tonic::Request::new(pb::RenderChatRequest {
            chat: Some(image_chat_request()),
            omit_media_kwargs: true,
        }))
        .await
        .expect("render chat")
        .into_inner();

    let Some(pb::media_item::Source::Features(features)) = &rendered.media[0].source else {
        panic!("expected preprocessed features");
    };
    assert_eq!(features.kwargs, None);
    assert!(features.mm_hash.is_some());
}

/// Input the server cannot map is rejected rather than dropped or defaulted.
#[tokio::test]
async fn render_chat_rejects_unset_parts_and_unknown_enum_values() {
    use pb::chat_content_part::Part;

    let unknown = 99;
    let with_part = |part| pb::ChatRequest {
        messages: vec![user_message(pb::chat_content::Content::Parts(
            pb::ChatContentParts {
                parts: vec![pb::ChatContentPart { part }],
            },
        ))],
        ..weather_chat_request()
    };
    let cases = [
        ("unset part", with_part(None)),
        (
            "image detail",
            with_part(Some(Part::ImageUrl(pb::ChatImageUrl {
                url: TINY_PNG_DATA_URI.to_string(),
                detail: unknown,
                ..Default::default()
            }))),
        ),
        (
            "generation prompt mode",
            pb::ChatRequest {
                generation_prompt_mode: unknown,
                ..weather_chat_request()
            },
        ),
        (
            "tool choice mode",
            pb::ChatRequest {
                tool_choice: Some(pb::ChatToolChoice {
                    choice: Some(pb::chat_tool_choice::Choice::Mode(unknown)),
                }),
                ..weather_chat_request()
            },
        ),
        (
            "truncation side",
            pb::ChatRequest {
                truncation: Some(pb::PromptTruncation {
                    limit: Some(pb::prompt_truncation::Limit::MaxTokens(4)),
                    side: unknown,
                }),
                ..weather_chat_request()
            },
        ),
    ];
    let service = render_service();

    for (case, chat) in cases {
        let status = service
            .render_chat(tonic::Request::new(pb::RenderChatRequest {
                chat: Some(chat),
                ..Default::default()
            }))
            .await
            .expect_err(case);
        assert_eq!(status.code(), tonic::Code::InvalidArgument, "{case}");
    }
}

/// Media that cannot be decoded is the client's error, as in HTTP render.
#[tokio::test]
async fn render_chat_rejects_undecodable_media_as_invalid_argument() {
    use pb::chat_content_part::Part;

    let chat = pb::ChatRequest {
        messages: vec![user_message(pb::chat_content::Content::Parts(
            pb::ChatContentParts {
                parts: vec![pb::ChatContentPart {
                    part: Some(Part::ImageUrl(pb::ChatImageUrl {
                        url: "data:image/png;base64,bm90IGFuIGltYWdl".to_string(),
                        ..Default::default()
                    })),
                }],
            },
        ))],
        ..Default::default()
    };

    let status = multimodal_render_service()
        .render_chat(tonic::Request::new(pb::RenderChatRequest {
            chat: Some(chat),
            ..Default::default()
        }))
        .await
        .expect_err("undecodable image");

    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
}

/// Tools sent while tool parsing is disabled are the client's error, as in
/// HTTP chat completions.
#[tokio::test]
async fn render_chat_rejects_tools_when_tool_parsing_is_disabled() {
    let state = render_state();
    let service = RenderServiceImpl::new(Arc::new(RenderState {
        chat: state.chat.with_parser_selections(
            vllm_chat::ParserSelection::None,
            vllm_chat::ParserSelection::None,
        ),
        ..state
    }));

    let status = service
        .render_chat(tonic::Request::new(pb::RenderChatRequest {
            chat: Some(weather_chat_request()),
            ..Default::default()
        }))
        .await
        .expect_err("tools need a tool parser");

    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
}

/// Shutdown ends open health watches, including one on the overall server
/// status, so the render gRPC server's drain finishes.
#[tokio::test]
async fn render_grpc_server_shutdown_ends_health_watches() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind grpc listener");
    let addr = listener.local_addr().expect("local addr");
=======
>>>>>>> origin/main
    let shutdown = tokio_util::sync::CancellationToken::new();
    (KvEventsServiceImpl::new(state, shutdown), engine_task)
}

/// Subscribe to rank 0.
async fn subscribe_kv_events(service: &KvEventsServiceImpl) -> Result<KvEventStream, Status> {
    use pb::kv_events_server::KvEvents as _;

    let request = pb::SubscribeKvEventsRequest {
        data_parallel_rank: 0,
    };
    Ok(service.subscribe_kv_events(Request::new(request)).await?.into_inner())
}

async fn next_kv_event_batch(stream: &mut KvEventStream) -> Result<pb::KvEventBatch, Status> {
    let response = stream.next().await.expect("the stream never ends on its own")?;
    match response.item {
        Some(pb::subscribe_kv_events_response::Item::Batch(batch)) => Ok(batch),
        item => panic!("expected a batch, got {item:?}"),
    }
}

fn kv_event_batch(events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        ts: 1.5,
        events,
        data_parallel_rank: Some(0),
    }
}

/// A batch with every event type and field: as the engine publishes it, and
/// as the stream carries it.
fn kv_event_batch_with_every_field() -> (KvEventBatch, pb::KvEventBatch) {
    use pb::block_hash::Value as Hash;
    use pb::extra_key_value::Value as Key;
    use pb::kv_cache_event::Event;

    let published = kv_event_batch(vec![
        KvCacheEvent::BlockStored(BlockStored {
            block_hashes: vec![
                ExternalBlockHash::Unsigned(1),
                ExternalBlockHash::Signed(-2),
            ],
            parent_block_hash: Some(ExternalBlockHash::Digest(vec![0xab])),
            token_ids: vec![11, 12],
            block_size: 1,
            lora_id: Some(7),
            medium: Some("GPU".to_string()),
            lora_name: Some("adapter".to_string()),
            extra_keys: Some(vec![
                Some(vec![
                    ExtraKeyValue::Text("adapter".to_string()),
                    ExtraKeyValue::Tuple(vec![
                        ExtraKeyValue::Text("image-hash".to_string()),
                        ExtraKeyValue::Integer(3),
                    ]),
                    ExtraKeyValue::Data(b"digest".to_vec()),
                ]),
                None,
            ]),
            group_idx: Some(1),
            kv_cache_spec_kind: Some("sliding_window".to_string()),
            kv_cache_spec_sliding_window: Some(4096),
            locality: Some("LOCAL".to_string()),
            ownership: Some("kvcr".to_string()),
            session_id: Some("session-1".to_string()),
            lookahead_token_ids: Some(vec![vec![12], vec![13]]),
        }),
        KvCacheEvent::BlockRemoved(BlockRemoved {
            block_hashes: vec![ExternalBlockHash::Unsigned(1)],
            medium: Some("GPU".to_string()),
            group_idx: Some(1),
            locality: Some("REMOTE".to_string()),
            ownership: Some("kvcr".to_string()),
        }),
        KvCacheEvent::AllBlocksCleared,
    ]);

    let hash = |value| pb::BlockHash { value: Some(value) };
    let key = |value| pb::ExtraKeyValue { value: Some(value) };
    let tokens = |ids: &[u32]| pb::TokenIds { ids: ids.to_vec() };
    let events = vec![
        Event::BlockStored(pb::BlockStored {
            block_hashes: vec![hash(Hash::UnsignedValue(1)), hash(Hash::SignedValue(-2))],
            parent_block_hash: Some(hash(Hash::Digest(vec![0xab]))),
            token_ids: vec![11, 12],
            block_size: 1,
            lora_id: Some(7),
            medium: Some("GPU".to_string()),
            lora_name: Some("adapter".to_string()),
            extra_keys: vec![
                pb::BlockExtraKeys {
                    keys: vec![
                        key(Key::Text("adapter".to_string())),
                        key(Key::Tuple(pb::ExtraKeyTuple {
                            items: vec![
                                key(Key::Text("image-hash".to_string())),
                                key(Key::Integer(3)),
                            ],
                        })),
                        key(Key::Data(b"digest".to_vec())),
                    ],
                },
                pb::BlockExtraKeys { keys: vec![] },
            ],
            group_idx: Some(1),
            kv_cache_spec_kind: Some("sliding_window".to_string()),
            kv_cache_spec_sliding_window: Some(4096),
            locality: Some("LOCAL".to_string()),
            ownership: Some("kvcr".to_string()),
            session_id: Some("session-1".to_string()),
            lookahead_token_ids: vec![tokens(&[12]), tokens(&[13])],
        }),
        Event::BlockRemoved(pb::BlockRemoved {
            block_hashes: vec![hash(Hash::UnsignedValue(1))],
            medium: Some("GPU".to_string()),
            group_idx: Some(1),
            locality: Some("REMOTE".to_string()),
            ownership: Some("kvcr".to_string()),
        }),
        Event::AllBlocksCleared(pb::AllBlocksCleared {}),
    ];
    let streamed = pb::KvEventBatch {
        sequence_number: 0,
        ts: 1.5,
        data_parallel_rank: Some(0),
        events: events
            .into_iter()
            .map(|event| pb::KvCacheEvent { event: Some(event) })
            .collect(),
    };
    (published, streamed)
}

/// Publish an empty batch until the stream yields it. A PUB socket drops what
/// it sends before the subscription reaches it; a late copy can still follow.
async fn publish_kv_events_until_received(
    publisher: &mut MockKvEventPublisher,
    sequence_number: u64,
    stream: &mut KvEventStream,
) {
    loop {
        publisher.publish(sequence_number, &kv_event_batch(vec![])).await;
        let received = tokio::time::timeout(Duration::from_millis(20), next_kv_event_batch(stream));
        if let Ok(batch) = received.await {
            batch.unwrap();
            return;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn kv_events_stream_live_batches_to_each_subscriber() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let mut publisher = MockKvEventPublisher::bind(&ipc).await;
    let (service, _engine_task) = kv_events_service(Some(publisher.config.clone())).await;
    let mut first = subscribe_kv_events(&service).await.unwrap();
    publish_kv_events_until_received(&mut publisher, 0, &mut first).await;
    let mut second = subscribe_kv_events(&service).await.unwrap();

    let (published, mut streamed) = kv_event_batch_with_every_field();
    streamed.sequence_number = 1;
    publisher.publish(1, &published).await;
    for stream in [&mut first, &mut second] {
        let mut batch = next_kv_event_batch(stream).await.unwrap();
        while batch.sequence_number == 0 {
            batch = next_kv_event_batch(stream).await.unwrap();
        }
        assert_eq!(batch, streamed);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn kv_events_require_an_engine_that_publishes_them() {
    let (service, _engine_task) = kv_events_service(None).await;
    let status = subscribe_kv_events(&service).await.err().unwrap();
    assert_eq!(status.code(), Code::FailedPrecondition);
}
