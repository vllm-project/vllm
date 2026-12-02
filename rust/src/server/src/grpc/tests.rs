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
use tonic_health::pb::HealthCheckRequest;
use tonic_health::pb::health_check_response::ServingStatus as HealthServingStatus;
use tonic_health::pb::health_client::HealthClient;
use tonic_health::server::health_reporter;
use tower::{ServiceExt as _, service_fn};
use vllm_chat::multimodal::{MmLimitPerPrompt, MmLimitSpec, MmModality};
use vllm_chat::{
    ChatBackend, ChatLlm, ChatRenderer, ChatRequest, ChatRequestProcessor, ChatTextBackend,
    DefaultChatOutputProcessor, DynChatOutputProcessor, DynChatRenderer,
    NewChatOutputProcessorOptions, ParserSelection, RenderedPrompt, ResolvedParsers,
};
use vllm_engine_core_client::mock_engine::{
    DEFAULT_MOCK_BLOCK_SIZE, DEFAULT_MOCK_MAX_MODEL_LEN, DEFAULT_MOCK_NUM_GPU_BLOCKS,
    MockEngineConfig, connect_to_bootstrapped_frontend, default_ready_response,
};
use vllm_engine_core_client::protocol::decode_value;
use vllm_engine_core_client::protocol::dtype::{ModelDtype, TensorDtype};
use vllm_engine_core_client::protocol::handshake::{EngineCoreReadyResponse, KvEventsConfig};
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmField, MmFieldElem, MmKwargValue,
};
use vllm_engine_core_client::protocol::output::{
    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
    UtilityCallOutput,
};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;
use vllm_engine_core_client::protocol::tensor::WireTensor;
use vllm_engine_core_client::protocol::utility::{UtilityOutput, UtilityResultEnvelope};
use vllm_engine_core_client::test_utils::{
    IpcNamespace, decode_add_request, decode_prompt_token_ids, spawn_mock_engine_task_with_ready,
};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig, EngineId, TransportMode};
use vllm_llm::EngineCoreLlm;
use vllm_metrics::METRICS;
use vllm_text::tokenizer::DynTokenizer;
use vllm_text::{Prompt, SamplingHints, TextBackend, TextRequestProcessor};
use vllm_tokenizer::test_utils::{PanickingTokenizer, TestTokenizer};
use zeromq::prelude::{SocketRecv, SocketSend};
use zeromq::{DealerSocket, PushSocket, ZmqMessage};

use super::control::kv_event_source;
use super::convert::json_to_proto_struct;
use super::health::{EngineHealth, HealthMonitor};
use super::pb::control_client::ControlClient;
use super::pb::inference_client::InferenceClient;
use super::pb::render_server::Render as _;
use super::{
    ControlServer, ControlServiceImpl, InferenceServer, InferenceServiceImpl, RenderServiceImpl, pb,
};
use crate::listener::{Listener, MaybeTlsListener};
use crate::model_names::ServedModelNames;
use crate::render::RenderState;
use crate::state::AppState;
use crate::tls;
use crate::tls_tests::{TestCerts, server_tls};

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

fn ec_proto_struct(mm_hashes: &[&str]) -> prost_types::Struct {
    let ec_items: Vec<_> = mm_hashes
        .iter()
        .map(|mm_hash| {
            serde_json::json!({
                "image_grid_thw": [[1, 16, 16]],
                "mm_hash": mm_hash,
            })
        })
        .collect();
    json_to_proto_struct(&serde_json::json!({ "ec_items": ec_items }))
        .expect("valid EC proto struct")
}

fn decode_kv_proto_struct() -> prost_types::Struct {
    json_to_proto_struct(&serde_json::json!({
        "do_remote_prefill": true,
        "pp_size": 1,
        "remote_block_ids": [[7]],
    }))
    .expect("valid KV proto struct")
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
                result: Some(UtilityResultEnvelope::without_type_info(Value::Boolean(
                    result,
                ))),
            },
            ..Default::default()
        }
        .into(),
    )
    .await;
}

async fn recv_engine_message(dealer: &mut DealerSocket) -> Vec<bytes::Bytes> {
    dealer.recv().await.expect("recv engine message").into_vec()
}

#[derive(Clone)]
struct FakeTextBackend {
    tokenizer: DynTokenizer,
    sampling_hints: SamplingHints,
}

impl Default for FakeTextBackend {
    fn default() -> Self {
        Self {
            tokenizer: Arc::new(TestTokenizer::new()),
            sampling_hints: SamplingHints::default(),
        }
    }
}

impl TextBackend for FakeTextBackend {
    fn tokenizer(&self) -> DynTokenizer {
        Arc::clone(&self.tokenizer)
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
    setup_grpc_service_with_engine_script(
        engine_id,
        default_ready_response(),
        backend,
        None,
        move |dealer, push| {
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
        },
    )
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
    let llm = EngineCoreLlm::new(client);
    let engine_health = EngineHealth::subscribe(&llm);

    let chat = ChatLlm::from_shared_backend(llm, backend).with_served_model_name("test-model");
    let state = Arc::new(AppState::new(vec!["test-model".to_string()], chat));
    (
        InferenceServer::new(InferenceServiceImpl::new(state.clone()))
            .max_decoding_message_size(crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES),
        ControlServer::new(ControlServiceImpl::new(state).with_engine_shutdown(engine_shutdown)),
        engine_health,
        engine_task,
    )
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
    control_service: ControlServer<ControlServiceImpl>,
    engine_health: EngineHealth,
    shutdown: tokio_util::sync::CancellationToken,
) -> (Channel, tokio::task::JoinHandle<()>) {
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
                    .add_service(control_service)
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
        let incoming = MaybeTlsListener::tls(Listener::Tcp(listener), context);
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unary_generate_prepares_multimodal_input_for_engine_core() {
    let (inference_service, control_service, engine_health, engine_task) =
        setup_grpc_service_with_backend(
            b"engine-grpc-multimodal",
            default_stream_output_specs(),
            multimodal_backend(),
            |request| {
                let token_ids = decode_prompt_token_ids(request).expect("prompt token ids");
                let features = request.mm_features.as_ref().expect("multimodal features");
                assert_eq!(features.len(), 2);

                for (feature, identifier) in features.iter().zip(["uuid:image-1", "uuid:image-2"]) {
                    assert_eq!(feature.modality.as_str(), "image");
                    assert_eq!(feature.identifier, identifier);
                    assert!(feature.mm_position.length > 1);
                    assert_eq!(
                        feature
                            .data
                            .as_ref()
                            .expect("multimodal feature data")
                            .keys()
                            .map(String::as_str)
                            .collect::<Vec<_>>(),
                        vec!["image_grid_thw"]
                    );
                }
                assert_eq!(features[0].mm_position.offset, 1);
                let xargs = request
                    .sampling_params
                    .as_ref()
                    .and_then(|params| params.extra_args.as_ref())
                    .expect("KV transfer args");
                let kv_transfer_params =
                    xargs.get("kv_transfer_params").expect("KV transfer params");
                assert_eq!(kv_transfer_params["pp_size"].as_i64(), Some(1));
                assert_eq!(
                    kv_transfer_params["remote_block_ids"][0][0].as_i64(),
                    Some(7)
                );
                assert!(!xargs.contains_key("ec_transfer_params"));
                assert_eq!(
                    token_ids.len(),
                    features.iter().map(|feature| feature.mm_position.length).sum::<usize>() + 3
                );
                assert_eq!(token_ids[0], 11);
                assert_eq!(token_ids.last(), Some(&13));
                for feature in features {
                    assert!(
                        token_ids[feature.mm_position.offset
                            ..feature.mm_position.offset + feature.mm_position.length]
                            .iter()
                            .all(|token_id| *token_id == QWEN_IMAGE_TOKEN_ID)
                    );
                }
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
        .await
        .expect("multimodal generate");

    engine_task.await.expect("mock engine task");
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
                    },
                )),
                mime_type: String::new(),
                uuid: String::new(),
            }],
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
            },
        )),
        mime_type: String::new(),
        uuid: String::new(),
    }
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
            media: vec![pb::MediaItem {
                modality: pb::Modality::Image as i32,
                source: Some(pb::media_item::Source::DataUri(
                    TINY_PNG_DATA_URI.to_string(),
                )),
                mime_type: String::new(),
                uuid: "image-1".to_string(),
            }],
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
            media: vec![pb::MediaItem {
                modality: pb::Modality::Image as i32,
                source: Some(pb::media_item::Source::DataUri(
                    TINY_PNG_DATA_URI.to_string(),
                )),
                mime_type: String::new(),
                uuid: "image-1".to_string(),
            }],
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
                modality: pb::Modality::Image as i32,
                source: Some(pb::media_item::Source::RawBytes(vec![0; 5 * 1024 * 1024])),
                mime_type: "image/png".to_string(),
                uuid: "image-1".to_string(),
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

        let mut ready_1 = default_ready_response();
        ready_1.max_model_len = 4_096;
        ready_1.num_gpu_blocks = 20;
        ready_1.effective_data_parallel_size = global_size as u64;
        ready_1.tensor_parallel_size = 2;
        ready_1.pipeline_parallel_size = 3;
        ready_1.world_size = 12;
        ready_1.data_parallel_rank = start_rank + 1;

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
                ready_timeout: Duration::from_secs(2),
            },
            coordinator_mode: None,
            model_name: "test-model".to_string(),
            client_index: 0,
            engine_stats_enabled: true,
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
fn kv_event_source_filters_and_exposes_zmq_publisher() {
    let mut ready = default_ready_response();
    ready.data_parallel_rank = 2;
    ready.kv_events_config = Some(KvEventsConfig {
        enable_kv_cache_events: false,
        publisher: "null".to_string(),
        endpoint: "tcp://*:5559".to_string(),
        replay_endpoint: Some("tcp://*:5560".to_string()),
        buffer_steps: 10_000,
        hwm: 100_000,
        max_queue_size: 100_000,
        topic: "kv".to_string(),
    });

    assert!(kv_event_source(&ready).is_none());

    let config = ready.kv_events_config.as_mut().unwrap();
    config.enable_kv_cache_events = true;
    config.publisher = "zmq".to_string();
    let source = kv_event_source(&ready).expect("configured ZMQ event source");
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

// ========================================================================================
// Render service
// ========================================================================================

const RENDER_EOS_TOKEN_ID: u32 = 0xF010;
const RENDER_MULTI_CHAR_TOKEN_ID: u32 = 0xF003;

/// Qwen3-like backend, so that `auto` parser selection resolves the reasoning
/// and tool-call parsers, rendering each message as `role: text\n`.
#[derive(Clone, Debug, Default)]
struct FakeRenderBackend {
    tool_call_parser: ParserSelection,
    reasoning_parser: ParserSelection,
}

impl TextBackend for FakeRenderBackend {
    fn tokenizer(&self) -> DynTokenizer {
        Arc::new(
            TestTokenizer::new()
                .with_regular_token("<think>", 0xF001)
                .with_regular_token("</think>", 0xF002)
                .with_regular_token("endgame", RENDER_MULTI_CHAR_TOKEN_ID)
                .with_special_token("<|im_end|>", RENDER_EOS_TOKEN_ID),
        )
    }

    fn model_id(&self) -> &str {
        "Qwen/Qwen3-0.6B"
    }
}

impl ChatBackend for FakeRenderBackend {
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
            &self.tool_call_parser,
            &self.reasoning_parser,
        )?;
        Ok(Box::new(DefaultChatOutputProcessor::new(
            request,
            &parsers,
            options.tool_strict_level,
        )?))
    }
}

impl ChatRenderer for FakeRenderBackend {
    fn render(&self, request: &ChatRequest) -> vllm_chat::Result<RenderedPrompt> {
        let mut prompt = String::new();
        for message in &request.messages {
            let mut text = message.text_content()?;
            if let vllm_chat::ChatMessage::Assistant { content } = message {
                for block in content {
                    if let vllm_chat::AssistantContentBlock::ToolCall(call) = block {
                        text.push_str(&format!(" {}({})", call.name, call.arguments));
                    }
                }
            }
            prompt.push_str(&format!("{}: {text}\n", message.role().as_str()));
        }
        if request.chat_options.add_generation_prompt() {
            prompt.push_str("assistant:");
        }
        Ok(RenderedPrompt {
            prompt: Prompt::Text(prompt),
            media_order: None,
            effective_template_kwargs: request.chat_options.template_kwargs.clone(),
        })
    }
}

fn render_state() -> RenderState {
    render_state_with(FakeRenderBackend::default())
}

fn render_state_with(backend: FakeRenderBackend) -> RenderState {
    let backend = Arc::new(backend);
    RenderState {
        model: "Qwen/Qwen3-0.6B".to_string(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_string()]),
        max_model_len: Some(1024),
        text: TextRequestProcessor::new(backend.clone(), 1024),
        chat: ChatRequestProcessor::new(backend, None, None),
        lora_modules: Vec::new(),
        api_server_options: Default::default(),
        system_fingerprint: None,
    }
}

fn render_service() -> RenderServiceImpl<RenderState> {
    RenderServiceImpl::new(Arc::new(render_state()))
}

fn user_message(content: pb::chat_content::Content) -> pb::ChatMessage {
    pb::ChatMessage {
        message: Some(pb::chat_message::Message::User(pb::chat_message::User {
            content: Some(pb::ChatContent {
                content: Some(content),
            }),
        })),
    }
}

fn user_text(text: &str) -> pb::ChatMessage {
    user_message(pb::chat_content::Content::Text(text.to_string()))
}

fn weather_chat_request() -> pb::ChatRequest {
    pb::ChatRequest {
        messages: vec![user_text("Weather in Paris?")],
        tools: vec![pb::ChatTool {
            name: "get_weather".to_string(),
            parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"}}}"#
                .to_string(),
            ..Default::default()
        }],
        chat_template_kwargs: json_to_proto_struct(&serde_json::json!({"enable_thinking": true})),
        ..Default::default()
    }
}

fn render_token_ids(text: &str) -> Vec<u32> {
    FakeRenderBackend::default().tokenizer().encode(text, false).expect("encode")
}

async fn render_chat(
    service: &RenderServiceImpl<RenderState>,
    chat: pb::ChatRequest,
) -> pb::RenderChatResponse {
    service
        .render_chat(tonic::Request::new(pb::RenderChatRequest {
            chat: Some(chat),
            ..Default::default()
        }))
        .await
        .expect("render chat")
        .into_inner()
}

/// `parameters_json` must be a JSON object or `null`, as the HTTP tool DTO
/// requires.
#[tokio::test]
async fn render_chat_rejects_non_object_tool_parameters() {
    let service = render_service();
    for parameters_json in [r#""schema""#, "[]", "1", "true"] {
        let mut chat = weather_chat_request();
        chat.tools[0].parameters_json = parameters_json.to_string();
        let status = service
            .render_chat(tonic::Request::new(pb::RenderChatRequest {
                chat: Some(chat),
                ..Default::default()
            }))
            .await
            .expect_err("non-object parameters_json should be rejected");
        assert_eq!(
            status.code(),
            tonic::Code::InvalidArgument,
            "{parameters_json}"
        );
    }

    let mut chat = weather_chat_request();
    chat.tools[0].parameters_json = "null".to_string();
    render_chat(&service, chat).await;
}

#[tokio::test]
async fn render_chat_returns_rendered_prompt_and_reasoning_gate() {
    let rendered = render_chat(&render_service(), weather_chat_request()).await;

    assert_eq!(
        rendered.prompt_token_ids,
        render_token_ids("user: Weather in Paris?\nassistant:")
    );
    assert_eq!(rendered.structured_output, None);
    // The engine's reasoning parser sees the same thinking mode as the template.
    let gate = rendered.engine_reasoning_gate.expect("engine_reasoning_gate");
    assert_eq!(
        gate.chat_template_kwargs,
        json_to_proto_struct(&serde_json::json!({"enable_thinking": true}))
    );
}

#[tokio::test]
async fn render_chat_truncates_prompt() {
    let truncated = |side: pb::prompt_truncation::Side| pb::ChatRequest {
        truncation: Some(pb::PromptTruncation {
            limit: Some(pb::prompt_truncation::Limit::MaxTokens(4)),
            side: side as i32,
        }),
        ..weather_chat_request()
    };
    let service = render_service();

    let left = render_chat(
        &service,
        truncated(pb::prompt_truncation::Side::Unspecified),
    )
    .await;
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
    let service = RenderServiceImpl::new(Arc::new(render_state_with(FakeRenderBackend {
        tool_call_parser: ParserSelection::None,
        reasoning_parser: ParserSelection::None,
    })));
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
        options: NewChatOutputProcessorOptions,
    ) -> vllm_chat::Result<DynChatOutputProcessor> {
        let parsers = ResolvedParsers::new(
            self.model_id(),
            self.tokenizer(),
            &ParserSelection::Auto,
            &ParserSelection::Auto,
        )?;
        Ok(Box::new(DefaultChatOutputProcessor::new(
            request,
            &parsers,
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
    let decoded = super::media::from_proto(rendered.media, None).expect("decode media");
    assert!(
        !decoded.preprocessed.is_empty(),
        "expected preprocessed media"
    );
    assert!(decoded.preprocessed[0].data.is_some());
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
    let service = RenderServiceImpl::new(Arc::new(render_state_with(FakeRenderBackend {
        tool_call_parser: ParserSelection::None,
        reasoning_parser: ParserSelection::None,
    })));

    let status = service
        .render_chat(tonic::Request::new(pb::RenderChatRequest {
            chat: Some(weather_chat_request()),
            ..Default::default()
        }))
        .await
        .expect_err("tools need a tool parser");

    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
}

async fn render_raw<S: crate::render::RenderContext>(
    service: &RenderServiceImpl<S>,
    request: pb::RenderRequest,
) -> Result<pb::RenderResponse, tonic::Status> {
    service
        .render(tonic::Request::new(request))
        .await
        .map(tonic::Response::into_inner)
}

#[tokio::test]
async fn render_raw_chat_returns_rendered_prompt_token_ids_and_reasoning_gate() {
    let body = serde_json::json!({
        "model": "render-model",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let request = pb::RenderRequest {
        api: pb::Api::Chat as i32,
        body: serde_json::to_vec(&body).unwrap(),
        ..Default::default()
    };
    let rendered = render_raw(&render_service(), request).await.expect("render raw chat");

    assert_eq!(
        rendered.prompt_token_ids,
        render_token_ids("user: Weather in Paris?\nassistant:")
    );
    assert_eq!(rendered.structured_output, None);
    let gate = rendered.engine_reasoning_gate.expect("engine_reasoning_gate");
    assert_eq!(
        gate.chat_template_kwargs,
        json_to_proto_struct(&serde_json::json!({"enable_thinking": true}))
    );
}

/// Exercise the actual HTTP route, including JSON validation and lowering.
#[tokio::test]
async fn render_raw_chat_parity_with_http_render_route() {
    for response_format in [
        None,
        Some(serde_json::json!({
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}}
        })),
    ] {
        let state = Arc::new(render_state());
        let service = RenderServiceImpl::new(state.clone());
        let mut body = serde_json::json!({
            "model": "render-model",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "chat_template_kwargs": {"enable_thinking": true}
        });
        if let Some(format) = response_format {
            body["response_format"] = format;
        }
        let body = serde_json::to_vec(&body).unwrap();
        let raw = render_raw(
            &service,
            pb::RenderRequest {
                api: pb::Api::Chat as i32,
                body: body.clone(),
                ..Default::default()
            },
        )
        .await
        .expect("gRPC render");
        let response = crate::routes::render::build_router(state)
            .oneshot(
                axum::http::Request::post("/v1/chat/completions/render")
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let http: serde_json::Value = serde_json::from_slice(&bytes).expect("HTTP render response");
        let http_token_ids: Vec<u32> = http["token_ids"]
            .as_array()
            .expect("token_ids array")
            .iter()
            .map(|id| id.as_u64().expect("token id u64") as u32)
            .collect();
        assert_eq!(raw.prompt_token_ids, http_token_ids);
        let structured_output: Option<StructuredOutputsParams> =
            serde_json::from_value(http["sampling_params"]["structured_outputs"].clone()).unwrap();
        assert_eq!(
            raw.structured_output,
            structured_output.as_ref().map(super::convert::structured_output_to_proto)
        );
        let gate = raw.engine_reasoning_gate.expect("reasoning gate");
        assert_eq!(gate.reasoning_ended, http["reasoning_ended"].as_bool());
        let kwargs = &http["reasoning_parser_kwargs"]["chat_template_kwargs"];
        assert_eq!(gate.chat_template_kwargs, json_to_proto_struct(kwargs));
        assert!(raw.media.is_empty());
        assert!(http.get("features").is_none());
    }
}

#[tokio::test]
async fn render_raw_chat_rejects_trailing_bytes() {
    let request = pb::RenderRequest {
        api: pb::Api::Chat as i32,
        body: b"{\"model\":\"render-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]} trailing".to_vec(),
        ..Default::default()
    };
    let status = render_raw(&render_service(), request)
        .await
        .expect_err("trailing bytes should fail");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(
        status.message().contains("trailing characters"),
        "{}",
        status.message()
    );
}

#[tokio::test]
async fn render_raw_chat_rejects_malformed_json() {
    let request = pb::RenderRequest {
        api: pb::Api::Chat as i32,
        body: b"{ invalid json ".to_vec(),
        ..Default::default()
    };
    let status = render_raw(&render_service(), request)
        .await
        .expect_err("malformed json should fail");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(
        status.message().starts_with("Failed to parse the request body as JSON"),
        "{}",
        status.message()
    );
}

#[tokio::test]
async fn render_raw_chat_rejects_unsupported_api() {
    let service = render_service();
    let body = serde_json::to_vec(&serde_json::json!({
        "model": "render-model",
        "messages": [{"role": "user", "content": "Hi"}]
    }))
    .unwrap();

    let test_cases = [
        (
            pb::Api::Unspecified as i32,
            tonic::Code::InvalidArgument,
            "api is required",
        ),
        (
            pb::Api::Completions as i32,
            tonic::Code::Unimplemented,
            "api `API_COMPLETIONS` is not supported",
        ),
        (
            pb::Api::AnthropicMessages as i32,
            tonic::Code::Unimplemented,
            "api `API_ANTHROPIC_MESSAGES` is not supported",
        ),
        (
            pb::Api::Responses as i32,
            tonic::Code::Unimplemented,
            "api `API_RESPONSES` is not supported",
        ),
        (999, tonic::Code::InvalidArgument, "unknown api value 999"),
    ];

    for (api, expected_code, expected_msg) in test_cases {
        let request = pb::RenderRequest {
            api,
            body: body.clone(),
            ..Default::default()
        };
        let status = render_raw(&service, request)
            .await
            .expect_err(&format!("api {api} should fail"));
        assert_eq!(status.code(), expected_code, "case: {api}");
        assert!(
            status.message().contains(expected_msg),
            "case: {api}, got: {}",
            status.message()
        );
    }
}

#[tokio::test]
async fn render_raw_chat_rejects_unknown_model() {
    let body = serde_json::json!({
        "model": "non-existent-model",
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let request = pb::RenderRequest {
        api: pb::Api::Chat as i32,
        body: serde_json::to_vec(&body).unwrap(),
        ..Default::default()
    };
    let status = render_raw(&render_service(), request)
        .await
        .expect_err("unknown model should fail");

    assert_eq!(status.code(), tonic::Code::NotFound);
    assert!(status.message().contains("The model `non-existent-model` does not exist."));
}

#[tokio::test]
async fn render_raw_chat_enforces_validation_parity() {
    let body = serde_json::json!({
        "model": "render-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": false,
        "stream_options": {"include_usage": true}
    });
    let request = pb::RenderRequest {
        api: pb::Api::Chat as i32,
        body: serde_json::to_vec(&body).unwrap(),
        ..Default::default()
    };
    let status = render_raw(&render_service(), request)
        .await
        .expect_err("stream_options without stream should fail validation");

    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert!(status.message().contains("stream_options"));
}

#[tokio::test]
async fn render_raw_chat_accepts_lora_adapter_model() {
    let service = RenderServiceImpl::new(Arc::new(RenderState {
        lora_modules: vec!["adapter-a=org/adapter-a".parse().expect("lora module")],
        ..render_state()
    }));
    let body = serde_json::json!({
        "model": "adapter-a",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let request = pb::RenderRequest {
        api: pb::Api::Chat as i32,
        body: serde_json::to_vec(&body).unwrap(),
        ..Default::default()
    };
    let rendered = render_raw(&service, request).await.expect("render raw chat lora");

    assert_eq!(
        rendered.prompt_token_ids,
        render_token_ids("user: Weather in Paris?\nassistant:")
    );
}

#[tokio::test]
async fn render_raw_chat_returns_parser_grammar_for_required_tool_choice() {
    let body = serde_json::json!({
        "model": "render-model",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }],
        "tool_choice": "required",
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let request = pb::RenderRequest {
        api: pb::Api::Chat as i32,
        body: serde_json::to_vec(&body).unwrap(),
        ..Default::default()
    };
    let rendered = render_raw(&render_service(), request).await.expect("render raw chat tools");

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
}

/// Only the proto field selects the gRPC payload mode, even when the JSON
/// body asks for the opposite HTTP mode.
#[tokio::test]
async fn render_raw_chat_uses_proto_mm_payload_only() {
    let service = multimodal_render_service();
    let mut reference = None;
    for (mode, json_mode, return_mm_kwargs, includes_kwargs) in [
        (pb::MmPayload::Unspecified, "none", false, true),
        (pb::MmPayload::Tensors, "none", false, true),
        (pb::MmPayload::None, "tensors", true, false),
    ] {
        let body = serde_json::json!({
            "model": "render-model",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}},
                {"type": "text", "text": "Describe"}
            ]}],
            "mm_payload": json_mode,
            "return_mm_kwargs": return_mm_kwargs
        });
        let rendered = render_raw(
            &service,
            pb::RenderRequest {
                api: pb::Api::Chat as i32,
                body: serde_json::to_vec(&body).unwrap(),
                mm_payload: mode as i32,
            },
        )
        .await
        .expect("multimodal render");
        let [item] = rendered.media.as_slice() else {
            panic!("expected one image")
        };
        let Some(pb::media_item::Source::Features(features)) = &item.source else {
            panic!("expected preprocessed features");
        };
        assert_eq!(features.kwargs.is_some(), includes_kwargs, "{mode:?}");
        assert!(features.mm_hash.is_some());
        let identity = (
            rendered.prompt_token_ids.clone(),
            features.mm_hash.clone(),
            features.offset,
            features.length,
        );
        if let Some(expected) = &reference {
            assert_eq!(&identity, expected);
        } else {
            reference = Some(identity);
        }
    }
}

#[tokio::test]
async fn render_raw_chat_rejects_unknown_mm_payload() {
    for mm_payload in [3, 999] {
        let status = render_raw(
            &render_service(),
            pb::RenderRequest {
                api: pb::Api::Chat as i32,
                body: br#"{"messages":[{"role":"user","content":"Hi"}]}"#.to_vec(),
                mm_payload,
            },
        )
        .await
        .expect_err("unsupported payload mode");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(status.message().contains("mm_payload"));
    }
}

#[tokio::test]
async fn render_raw_chat_enforces_output_token_limits() {
    let service = render_service();
    let body = serde_json::json!({
        "model": "render-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_completion_tokens": 1025
    });
    let status = render_raw(
        &service,
        pb::RenderRequest {
            api: pb::Api::Chat as i32,
            body: serde_json::to_vec(&body).unwrap(),
            ..Default::default()
        },
    )
    .await
    .expect_err("max_completion_tokens");
    assert_eq!(
        status.code(),
        tonic::Code::InvalidArgument,
        "status: {status}"
    );
}

#[tokio::test]
async fn render_raw_chat_rejects_unknown_model_with_engine_backed_state() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake = ipc.handshake_endpoint();
    let engine_task = MockEngineTask::new(spawn_mock_engine_task_with_ready(
        handshake.clone(),
        EngineId::from_engine_index(0),
        default_ready_response(),
        |_, _| boxed_test_future(async {}),
    ));
    let client = EngineCoreClient::connect(
        EngineCoreClientConfig::new_single(handshake)
            .with_model_name("test-model")
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
    )
    .await
    .expect("connect client");
    let chat = ChatLlm::from_shared_backend(
        EngineCoreLlm::new(client),
        Arc::new(FakeRenderBackend::default()) as Arc<dyn ChatTextBackend>,
    )
    .with_served_model_name("test-model");
    let service = RenderServiceImpl::new(Arc::new(AppState::new(vec!["test-model".into()], chat)));
    let status = render_raw(
        &service,
        pb::RenderRequest {
            api: pb::Api::Chat as i32,
            body: br#"{"model":"unknown-model","messages":[{"role":"user","content":"Hi"}]}"#
                .to_vec(),
            ..Default::default()
        },
    )
    .await
    .expect_err("unknown model");
    assert_eq!(status.code(), tonic::Code::NotFound);
    engine_task.await.expect("mock engine shutdown");
}

/// Shutdown ends open health watches, including one on the overall server
/// status, so the render gRPC server's drain finishes.
#[tokio::test]
async fn render_grpc_server_shutdown_ends_health_watches() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind grpc listener");
    let addr = listener.local_addr().expect("local addr");
    let shutdown = tokio_util::sync::CancellationToken::new();
    let server = tokio::spawn(crate::render::serve_render_grpc(
        Arc::new(render_state()),
        MaybeTlsListener::plain(Listener::Tcp(listener)),
        shutdown.clone(),
    ));
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .expect("grpc endpoint")
        .connect()
        .await
        .expect("connect grpc channel");
    // Held until the server stops: dropping the client could close the
    // connection and end the watch on its own.
    let mut client = HealthClient::new(channel);
    let mut watch = client
        .watch(HealthCheckRequest {
            service: String::new(),
        })
        .await
        .expect("watch overall health")
        .into_inner();
    let first = watch.message().await.expect("watch message").expect("status");
    assert_eq!(first.status, HealthServingStatus::Serving as i32);

    shutdown.cancel();

    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .expect("server drains")
        .expect("server task")
        .expect("server result");
    drop(client);
}

// ========================================================================================
// DerenderStream
// ========================================================================================

fn derender_body(extra: serde_json::Value) -> Vec<u8> {
    let mut body = serde_json::json!({
        "model": "render-model",
        "messages": [{"role": "user", "content": "Hi"}],
    });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    serde_json::to_vec(&body).unwrap()
}

async fn derender_start_request(body: Vec<u8>) -> pb::DerenderStreamRequest {
    derender_start_request_with(&render_service(), body).await
}

/// The `start` of `body`, with the prompt that `service` renders for it.
async fn derender_start_request_with(
    service: &RenderServiceImpl<RenderState>,
    body: Vec<u8>,
) -> pb::DerenderStreamRequest {
    let request = pb::RenderRequest {
        api: pb::Api::Chat as i32,
        body,
        ..Default::default()
    };
    let prompt_token_ids =
        render_raw(service, request.clone()).await.expect("render").prompt_token_ids;
    pb::DerenderStreamRequest {
        request: Some(pb::derender_stream_request::Request::Start(Box::new(
            pb::DerenderStart {
                context: Some(pb::derender_start::Context::Request(request)),
                prompt_token_ids,
            },
        ))),
    }
}

fn derender_output_request(
    text: &str,
    finish_info: Option<pb::FinishInfo>,
) -> pb::DerenderStreamRequest {
    derender_output_frame(derender_sequence_output(text, finish_info))
}

fn derender_sequence_output(text: &str, finish_info: Option<pb::FinishInfo>) -> pb::SequenceOutput {
    let mut token_ids = render_token_ids(text);
    // The worker's terminal output ends with the EOS token it stopped on.
    if let Some(pb::finish_info::StopReason::EosTokenId(id)) =
        finish_info.as_ref().and_then(|info| info.stop_reason.as_ref())
    {
        token_ids.push(*id);
    }
    pb::SequenceOutput {
        token_ids,
        finish_info,
        ..Default::default()
    }
}

fn derender_output_frame(output: pb::SequenceOutput) -> pb::DerenderStreamRequest {
    pb::DerenderStreamRequest {
        request: Some(pb::derender_stream_request::Request::Output(Box::new(
            pb::GenerateResponse {
                outputs: Some(output),
                ..Default::default()
            },
        ))),
    }
}

/// `output` with a logprob of -0.5 and rank 1 for every token, each its own
/// only candidate.
fn with_derender_logprobs(mut output: pb::SequenceOutput) -> pb::SequenceOutput {
    let len = output.token_ids.len();
    output.logprobs = vec![-0.5; len];
    output.ranks = vec![1; len];
    output.candidate_tokens = output
        .token_ids
        .iter()
        .map(|&id| pb::CandidateTokenInfo {
            tokens: vec![pb::candidate_token_info::TokenInfo {
                id,
                logprob: -0.5,
                rank: 1,
            }],
        })
        .collect();
    output
}

fn derender_eos() -> pb::FinishInfo {
    pb::FinishInfo {
        finish_reason: pb::finish_info::FinishReason::Stop as i32,
        stop_reason: Some(pb::finish_info::StopReason::EosTokenId(RENDER_EOS_TOKEN_ID)),
        num_cached_tokens: Some(3),
        kv_transfer_params: json_to_proto_struct(&serde_json::json!({"remote_host": "decode-0"})),
        ..Default::default()
    }
}

fn derender_stop_string(stop: &str) -> pb::FinishInfo {
    pb::FinishInfo {
        finish_reason: pb::finish_info::FinishReason::Stop as i32,
        stop_reason: Some(pb::finish_info::StopReason::StopString(stop.to_string())),
        ..Default::default()
    }
}

/// Send `requests`, close the request stream, and return every response.
async fn derender_stream_responses(
    requests: Vec<pb::DerenderStreamRequest>,
) -> Result<Vec<pb::DerenderStreamResponse>, tonic::Status> {
    derender_stream_responses_with_request_id(requests, None).await
}

/// `derender_stream_responses`, sending `request_id` as `x-request-id` metadata.
async fn derender_stream_responses_with_request_id(
    requests: Vec<pb::DerenderStreamRequest>,
    request_id: Option<&str>,
) -> Result<Vec<pb::DerenderStreamResponse>, tonic::Status> {
    let (responses, end) = derender_session(render_service(), requests, request_id).await?;
    end?;
    Ok(responses)
}

/// The status of a DerenderStream that rejects `requests` at `start`, before
/// the response headers.
async fn derender_stream_rejection(requests: Vec<pb::DerenderStreamRequest>) -> tonic::Status {
    match derender_session(render_service(), requests, None).await {
        Err(status) => status,
        Ok((responses, end)) => {
            panic!("expected a rejection at start, got {responses:?} ending with {end:?}")
        }
    }
}

/// Send `requests` to `service`, close the request stream, and return the
/// responses with the status that ended them. Fails with the status of a
/// stream that ends before its response headers.
async fn derender_session(
    service: RenderServiceImpl<RenderState>,
    requests: Vec<pb::DerenderStreamRequest>,
    request_id: Option<&str>,
) -> Result<(Vec<pb::DerenderStreamResponse>, Result<(), tonic::Status>), tonic::Status> {
    let (mut client, server) = render_grpc_client_with(service).await;
    let mut request = tonic::Request::new(futures::stream::iter(requests));
    if let Some(request_id) = request_id {
        request
            .metadata_mut()
            .insert("x-request-id", request_id.parse().expect("metadata value"));
    }
    let call = client.derender_stream(request).await;
    let mut responses = match call {
        Ok(responses) => responses.into_inner(),
        Err(status) => {
            server.abort();
            return Err(status);
        }
    };
    let mut collected = Vec::new();
    let end = loop {
        match tokio::time::timeout(Duration::from_secs(5), responses.message())
            .await
            .expect("timed out waiting for a DerenderStream response")
        {
            Ok(Some(response)) => collected.push(response),
            Ok(None) => break Ok(()),
            Err(status) => break Err(status),
        }
    };
    server.abort();
    Ok((collected, end))
}

/// A Render gRPC client connected to a server on a local port.
async fn render_grpc_client() -> (
    pb::render_client::RenderClient<Channel>,
    tokio::task::JoinHandle<()>,
) {
    render_grpc_client_with(render_service()).await
}

/// A Render gRPC client connected to `service` on a local port.
async fn render_grpc_client_with(
    service: RenderServiceImpl<RenderState>,
) -> (
    pb::render_client::RenderClient<Channel>,
    tokio::task::JoinHandle<()>,
) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind grpc listener");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn(async move {
        TonicServer::builder()
            .add_service(super::RenderGrpcService::new(service))
            .serve_with_incoming(MaybeTlsListener::plain(Listener::Tcp(listener)))
            .await
            .expect("grpc server");
    });
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .expect("grpc endpoint")
        .connect()
        .await
        .expect("connect grpc channel");
    (pb::render_client::RenderClient::new(channel), server)
}

/// The SSE `data:` payloads of `responses`, and the sequences they finished.
fn sse_payloads(
    responses: &[pb::DerenderStreamResponse],
) -> (Vec<String>, Vec<pb::SequenceFinish>) {
    let mut events = Vec::new();
    let mut finished = Vec::new();
    for response in responses {
        match &response.output {
            Some(pb::derender_stream_response::Output::Events(bytes)) => {
                events.extend_from_slice(bytes);
            }
            other => panic!("expected events, got {other:?}"),
        }
        finished.extend(response.finished.clone());
    }
    let events = String::from_utf8(events).expect("utf-8 events");
    let payloads = events
        .split_terminator("\n\n")
        .map(|event| event.strip_prefix("data: ").expect("data event").to_string())
        .collect();
    (payloads, finished)
}

/// The text content of the chunks among `payloads`.
fn streamed_content(payloads: &[String]) -> String {
    payloads
        .iter()
        .filter(|payload| *payload != "[DONE]")
        .filter_map(|payload| {
            let chunk: serde_json::Value = serde_json::from_str(payload).expect("chunk json");
            chunk["choices"][0]["delta"]["content"].as_str().map(str::to_string)
        })
        .collect()
}

#[tokio::test]
async fn derender_stream_emits_sse_events_and_the_finished_sequence() {
    let responses = derender_stream_responses(vec![
        derender_start_request(derender_body(serde_json::json!({"stream": true}))).await,
        derender_output_request("one", None),
        derender_output_request(" two", Some(derender_eos())),
    ])
    .await
    .expect("derender");

    let (payloads, finished) = sse_payloads(&responses);
    assert_eq!(streamed_content(&payloads), "one two");
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));
    let last: serde_json::Value = serde_json::from_str(&payloads[payloads.len() - 2]).unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    expect_test::expect![[r#"
        [
            SequenceFinish {
                index: 0,
                finish_info: Some(
                    FinishInfo {
                        num_output_tokens: 8,
                        finish_reason: Stop,
                        kv_transfer_params: Some(
                            Struct {
                                fields: {
                                    "remote_host": Value {
                                        kind: Some(
                                            StringValue(
                                                "decode-0",
                                            ),
                                        ),
                                    },
                                },
                            },
                        ),
                        ec_transfer_params: None,
                        num_cached_tokens: Some(
                            3,
                        ),
                        weight_versions: None,
                        stop_reason: Some(
                            EosTokenId(
                                61456,
                            ),
                        ),
                    },
                ),
            },
        ]"#]]
    .assert_eq(&format!("{finished:#?}"));
}

#[tokio::test]
async fn derender_stream_returns_the_json_body_for_a_non_streaming_request() {
    let responses = derender_stream_responses(vec![
        derender_start_request(derender_body(serde_json::json!({}))).await,
        derender_output_request("one", None),
        derender_output_request(" two", Some(derender_eos())),
    ])
    .await
    .expect("derender");

    assert_eq!(responses.len(), 1);
    let Some(pb::derender_stream_response::Output::Body(body)) = &responses[0].output else {
        panic!("expected a body, got {:?}", responses[0].output);
    };
    let body: serde_json::Value = serde_json::from_slice(body).expect("body json");
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["content"], "one two");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        body["usage"]["prompt_tokens_details"],
        serde_json::Value::Null
    );
    assert_eq!(responses[0].finished.len(), 1);
}

/// A gateway waits for the response headers before it submits `GenerateStream`,
/// so the server must send them once it accepts `start`, before any output.
#[tokio::test]
async fn derender_stream_sends_headers_when_it_accepts_start() {
    let (mut client, server) = render_grpc_client().await;
    let start = derender_start_request(derender_body(serde_json::json!({}))).await;
    let inbound = futures::stream::iter([start]).chain(futures::stream::pending());

    let call = tokio::time::timeout(Duration::from_secs(5), client.derender_stream(inbound))
        .await
        .expect("timed out waiting for the response headers");
    server.abort();
    call.expect("start accepted");
}

/// A gateway matches the client response to its own request by `x-request-id`,
/// as on the HTTP route.
#[tokio::test]
async fn derender_stream_uses_the_x_request_id_metadata() {
    let responses = derender_stream_responses_with_request_id(
        vec![
            derender_start_request(derender_body(serde_json::json!({}))).await,
            derender_output_request("one", Some(derender_eos())),
        ],
        Some("gateway-req-1"),
    )
    .await
    .expect("derender");

    let Some(pb::derender_stream_response::Output::Body(body)) = &responses[0].output else {
        panic!("expected a body, got {:?}", responses[0].output);
    };
    let body: serde_json::Value = serde_json::from_slice(body).expect("body json");
    assert_eq!(body["id"], "chatcmpl-gateway-req-1");
}

#[tokio::test]
async fn derender_stream_cuts_at_the_stop_string_the_worker_reports() {
    let body = derender_body(serde_json::json!({"stream": true, "stop": ["END"]}));
    let responses = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_request("Hello E", None),
        derender_output_request("ND!", Some(derender_stop_string("END"))),
    ])
    .await
    .expect("derender");

    let (payloads, finished) = sse_payloads(&responses);
    assert_eq!(streamed_content(&payloads), "Hello ");
    let finish_info = finished[0].finish_info.as_ref().unwrap();
    assert_eq!(
        finish_info.stop_reason,
        Some(pb::finish_info::StopReason::StopString("END".to_string()))
    );
}

#[tokio::test]
async fn derender_stream_finds_the_stop_string_the_worker_did_not_report() {
    let body = derender_body(serde_json::json!({"stream": true, "stop": ["END"]}));
    let responses = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_request("Hello E", None),
        derender_output_request("ND! more", None),
        derender_output_request(" ignored", None),
    ])
    .await
    .expect("derender");

    let (payloads, finished) = sse_payloads(&responses);
    assert_eq!(streamed_content(&payloads), "Hello ");
    assert_eq!(finished.len(), 1);
    assert_eq!(
        finished[0].finish_info.as_ref().unwrap().stop_reason,
        Some(pb::finish_info::StopReason::StopString("END".to_string()))
    );
}

#[tokio::test]
async fn derender_stream_rejects_a_reported_stop_string_outside_the_request() {
    let body = derender_body(serde_json::json!({"stream": true, "stop": ["END"]}));
    let status = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_request("Hello", Some(derender_stop_string("STOP"))),
    ])
    .await
    .expect_err("unknown stop string");

    assert_eq!(status.code(), tonic::Code::Internal, "{status:?}");
}

#[tokio::test]
async fn derender_stream_rejects_protocol_violations() {
    let start = derender_start_request(derender_body(serde_json::json!({"stream": true}))).await;
    let mut empty_prompt = start.clone();
    let Some(pb::derender_stream_request::Request::Start(inner)) = &mut empty_prompt.request else {
        unreachable!()
    };
    inner.prompt_token_ids.clear();
    for (name, requests) in [
        ("output first", vec![derender_output_request("Hi", None)]),
        (
            "empty prompt",
            vec![
                empty_prompt,
                derender_output_request("Hi", Some(derender_eos())),
            ],
        ),
    ] {
        let status = derender_stream_rejection(requests).await;
        assert_eq!(
            status.code(),
            tonic::Code::InvalidArgument,
            "{name}: {status:?}"
        );
    }

    let status = derender_stream_responses(vec![
        start.clone(),
        derender_output_request("Hi", None),
        start,
    ])
    .await
    .expect_err("second start");
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
}

/// Bad worker output is not the client's fault, so a gateway must be able to
/// tell it from a bad request.
#[tokio::test]
async fn derender_stream_rejects_bad_worker_output_as_internal() {
    let start = derender_start_request(derender_body(serde_json::json!({"stream": true}))).await;
    let mut second_sequence = derender_sequence_output("Hi", Some(derender_eos()));
    second_sequence.index = 1;
    // A GenerateRequest without `response.output_token_ids` reports only the
    // token count.
    let mut without_token_ids = derender_sequence_output("Hi", Some(derender_eos()));
    without_token_ids.num_tokens = without_token_ids.token_ids.len() as u32;
    without_token_ids.token_ids.clear();
    let cases = [
        (
            "closed before finish",
            vec![start.clone(), derender_output_request("Hi", None)],
        ),
        (
            "index out of range",
            vec![start.clone(), derender_output_frame(second_sequence)],
        ),
        (
            "no token ids",
            vec![start.clone(), derender_output_frame(without_token_ids)],
        ),
    ];
    for (name, requests) in cases {
        let status = derender_stream_responses(requests).await.expect_err(name);
        assert_eq!(status.code(), tonic::Code::Internal, "{name}: {status:?}");
    }
}

#[tokio::test]
async fn derender_stream_rejects_unsupported_requests() {
    for (name, api, extra, code) in [
        (
            "completions",
            pb::Api::Completions as i32,
            serde_json::json!({}),
            tonic::Code::Unimplemented,
        ),
        (
            "multiple choices",
            pb::Api::Chat as i32,
            serde_json::json!({"n": 2}),
            tonic::Code::Unimplemented,
        ),
        (
            "prompt logprobs",
            pb::Api::Chat as i32,
            serde_json::json!({"prompt_logprobs": 1}),
            tonic::Code::Unimplemented,
        ),
        (
            "prompt text",
            pb::Api::Chat as i32,
            serde_json::json!({"return_prompt_text": true}),
            tonic::Code::Unimplemented,
        ),
        (
            "weight versions",
            pb::Api::Chat as i32,
            serde_json::json!({"return_weight_versions": true}),
            tonic::Code::Unimplemented,
        ),
        (
            "non-string `chat_template` kwarg",
            pb::Api::Chat as i32,
            serde_json::json!({"chat_template_kwargs": {"chat_template": 1}}),
            tonic::Code::InvalidArgument,
        ),
    ] {
        let mut start = derender_start_request(derender_body(serde_json::json!({}))).await;
        let Some(pb::derender_stream_request::Request::Start(inner)) = &mut start.request else {
            unreachable!()
        };
        inner.context = Some(pb::derender_start::Context::Request(pb::RenderRequest {
            api,
            body: derender_body(extra),
            ..Default::default()
        }));
        let status = derender_stream_rejection(vec![start]).await;
        assert_eq!(status.code(), code, "{name}: {status:?}");
    }
}

#[tokio::test]
async fn derender_stream_rejects_a_reported_stop_string_the_output_does_not_contain() {
    let body = derender_body(serde_json::json!({"stream": true, "stop": ["END"]}));
    let status = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_request("Hello", Some(derender_stop_string("END"))),
    ])
    .await
    .expect_err("stop string not in the output");

    assert_eq!(status.code(), tonic::Code::Internal, "{status:?}");
}

#[tokio::test]
async fn derender_stream_keeps_the_stop_string_when_requested() {
    let body = derender_body(serde_json::json!({
        "stream": true,
        "stop": ["END"],
        "include_stop_str_in_output": true,
    }));
    let responses = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_request("Hello E", None),
        derender_output_request("ND!", Some(derender_stop_string("END"))),
    ])
    .await
    .expect("derender");

    let (payloads, finished) = sse_payloads(&responses);
    assert_eq!(streamed_content(&payloads), "Hello END");
    assert_eq!(
        finished[0].finish_info.as_ref().unwrap().stop_reason,
        Some(pb::finish_info::StopReason::StopString("END".to_string()))
    );
}

#[tokio::test]
async fn derender_stream_ends_on_an_aborted_output() {
    let aborted = pb::FinishInfo {
        finish_reason: pb::finish_info::FinishReason::Aborted as i32,
        ..Default::default()
    };
    let responses = derender_stream_responses(vec![
        derender_start_request(derender_body(serde_json::json!({"stream": true}))).await,
        derender_output_request("one", None),
        derender_output_request(" two", Some(aborted)),
    ])
    .await
    .expect("derender");

    let (payloads, finished) = sse_payloads(&responses);
    assert_eq!(streamed_content(&payloads), "one two");
    let last: serde_json::Value = serde_json::from_str(&payloads[payloads.len() - 2]).unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "abort");
    assert_eq!(
        finished[0].finish_info.as_ref().unwrap().finish_reason,
        pb::finish_info::FinishReason::Aborted as i32
    );
}

#[tokio::test]
async fn derender_stream_returns_output_logprobs() {
    let body = derender_body(serde_json::json!({"logprobs": true, "top_logprobs": 1}));
    let responses = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_frame(with_derender_logprobs(derender_sequence_output(
            "one", None,
        ))),
        derender_output_frame(with_derender_logprobs(derender_sequence_output(
            " two",
            Some(derender_eos()),
        ))),
    ])
    .await
    .expect("derender");

    let Some(pb::derender_stream_response::Output::Body(body)) = &responses[0].output else {
        panic!("expected a body, got {:?}", responses[0].output);
    };
    let body: serde_json::Value = serde_json::from_slice(body).expect("body json");
    let content = body["choices"][0]["logprobs"]["content"].as_array().expect("logprobs");
    let tokens: String = content.iter().map(|entry| entry["token"].as_str().unwrap()).collect();
    // The EOS token is hidden from the text, not from the logprobs.
    assert_eq!(tokens, "one two<|im_end|>");
    assert!(content.iter().all(|entry| entry["logprob"] == -0.5));
    assert!(content.iter().all(|entry| entry["top_logprobs"].as_array().unwrap().len() == 1));
}

#[tokio::test]
async fn derender_stream_rejects_misaligned_logprobs() {
    let mut short_ranks = with_derender_logprobs(derender_sequence_output("one", None));
    short_ranks.ranks.pop();
    let mut no_logprobs = with_derender_logprobs(derender_sequence_output("one", None));
    no_logprobs.logprobs.clear();
    for (name, output) in [
        ("short ranks", short_ranks),
        ("ranks without logprobs", no_logprobs),
    ] {
        let status = derender_stream_responses(vec![
            derender_start_request(derender_body(serde_json::json!({"logprobs": true}))).await,
            derender_output_frame(output),
        ])
        .await
        .expect_err(name);

        assert_eq!(status.code(), tonic::Code::Internal, "{name}: {status:?}");
    }
}

/// Both sides run the same stop matcher, so a different match means they
/// decoded different text.
#[tokio::test]
async fn derender_stream_rejects_a_reported_stop_string_the_decoder_did_not_match_first() {
    let body = derender_body(serde_json::json!({"stream": true, "stop": ["END", "STOP"]}));
    let status = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_request("Hello END STOP", Some(derender_stop_string("STOP"))),
    ])
    .await
    .expect_err("stop string mismatch");

    assert_eq!(status.code(), tonic::Code::Internal, "{status:?}");
    assert!(
        status.message().contains("stops on \"END\" first"),
        "{status:?}"
    );
}

#[tokio::test]
async fn derender_stream_cuts_a_stop_string_inside_one_token() {
    let body = derender_body(serde_json::json!({"stream": true, "stop": ["dg"]}));
    let output = derender_sequence_output("the endgame", Some(derender_stop_string("dg")));
    assert_eq!(output.token_ids.last(), Some(&RENDER_MULTI_CHAR_TOKEN_ID));
    let responses = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_frame(output),
    ])
    .await
    .expect("derender");

    let (payloads, finished) = sse_payloads(&responses);
    assert_eq!(streamed_content(&payloads), "the en");
    assert_eq!(
        finished[0].finish_info.as_ref().unwrap().stop_reason,
        Some(pb::finish_info::StopReason::StopString("dg".to_string()))
    );
}

#[tokio::test]
async fn derender_stream_ignores_stop_strings_before_min_tokens() {
    let body = derender_body(serde_json::json!({
        "stream": true,
        "stop": ["E"],
        "min_tokens": 3,
    }));
    let responses = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_request("Eab", None),
        derender_output_request("Ecd", Some(derender_stop_string("E"))),
    ])
    .await
    .expect("derender");

    let (payloads, finished) = sse_payloads(&responses);
    assert_eq!(streamed_content(&payloads), "Eab");
    assert_eq!(
        finished[0].finish_info.as_ref().unwrap().stop_reason,
        Some(pb::finish_info::StopReason::StopString("E".to_string()))
    );
}

#[tokio::test]
async fn derender_stream_hides_the_stop_token_the_worker_reports() {
    let stop_token_id = render_token_ids("!")[0];
    let body = derender_body(serde_json::json!({"stop_token_ids": [stop_token_id]}));
    let responses = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_request("one", None),
        derender_output_request(
            " two!",
            Some(pb::FinishInfo {
                finish_reason: pb::finish_info::FinishReason::Stop as i32,
                stop_reason: Some(pb::finish_info::StopReason::StopTokenId(stop_token_id)),
                ..Default::default()
            }),
        ),
    ])
    .await
    .expect("derender");

    let Some(pb::derender_stream_response::Output::Body(body)) = &responses[0].output else {
        panic!("expected a body, got {:?}", responses[0].output);
    };
    let body: serde_json::Value = serde_json::from_slice(body).expect("body json");
    assert_eq!(body["choices"][0]["message"]["content"], "one two");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["choices"][0]["stop_reason"], stop_token_id);
    assert_eq!(
        responses[0].finished[0].finish_info.as_ref().unwrap().stop_reason,
        Some(pb::finish_info::StopReason::StopTokenId(stop_token_id))
    );
}

/// Without logprobs the non-streaming body fails, so the stream must fail too
/// rather than end with status OK and no logprobs.
#[tokio::test]
async fn derender_stream_rejects_missing_logprobs_when_streaming() {
    let body = derender_body(serde_json::json!({"stream": true, "logprobs": true}));
    let status = derender_stream_responses(vec![
        derender_start_request(body).await,
        derender_output_request("one", Some(derender_eos())),
    ])
    .await
    .expect_err("no logprobs");

    assert_eq!(status.code(), tonic::Code::Internal, "{status:?}");
    assert!(status.message().contains("output_logprobs"), "{status:?}");
}

/// A client must not get a complete answer from a stream that then fails.
#[tokio::test]
async fn derender_stream_fails_before_the_terminal_chunk() {
    let body = derender_body(serde_json::json!({"stream": true, "stop": ["END"]}));
    let (responses, end) = derender_session(
        render_service(),
        vec![
            derender_start_request(body).await,
            derender_output_request("Hello", None),
            derender_output_request(" there", Some(derender_stop_string("END"))),
        ],
        None,
    )
    .await
    .expect("start accepted");

    let status = end.expect_err("stop string not in the output");
    assert_eq!(status.code(), tonic::Code::Internal, "{status:?}");
    let (payloads, finished) = sse_payloads(&responses);
    assert!(finished.is_empty());
    for payload in &payloads {
        let chunk: serde_json::Value = serde_json::from_str(payload).expect("chunk json");
        assert!(chunk["choices"][0]["finish_reason"].is_null(), "{payload}");
    }
}

#[tokio::test]
async fn derender_stream_reports_a_length_finish() {
    let length = pb::FinishInfo {
        finish_reason: pb::finish_info::FinishReason::Length as i32,
        ..Default::default()
    };
    let responses = derender_stream_responses(vec![
        derender_start_request(derender_body(serde_json::json!({"stream": true}))).await,
        derender_output_request("one", None),
        derender_output_request(" two", Some(length)),
    ])
    .await
    .expect("derender");

    let (payloads, finished) = sse_payloads(&responses);
    assert_eq!(streamed_content(&payloads), "one two");
    let last: serde_json::Value = serde_json::from_str(&payloads[payloads.len() - 2]).unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    assert_eq!(
        finished[0].finish_info.as_ref().unwrap().finish_reason,
        pb::finish_info::FinishReason::Length as i32
    );
}

/// A gateway forwards each delta to its client as the worker produces it, so
/// the server must respond before the output finishes.
#[tokio::test]
async fn derender_stream_sends_a_delta_before_the_output_finishes() {
    let (mut client, server) = render_grpc_client().await;
    let (tx, rx) = futures::channel::mpsc::unbounded();
    tx.unbounded_send(
        derender_start_request(derender_body(serde_json::json!({"stream": true}))).await,
    )
    .unwrap();
    tx.unbounded_send(derender_output_request("one", None)).unwrap();
    let mut responses = client.derender_stream(rx).await.expect("start accepted").into_inner();

    let mut payloads = Vec::new();
    while streamed_content(&payloads).is_empty() {
        let response = tokio::time::timeout(Duration::from_secs(5), responses.message())
            .await
            .expect("timed out waiting for the first delta")
            .expect("response")
            .expect("open stream");
        payloads.extend(sse_payloads(&[response]).0);
    }
    assert_eq!(streamed_content(&payloads), "one");

    tx.unbounded_send(derender_output_request(" two", Some(derender_eos())))
        .unwrap();
    drop(tx);
    while let Some(response) = responses.message().await.expect("response") {
        payloads.extend(sse_payloads(&[response]).0);
    }
    server.abort();
    assert_eq!(streamed_content(&payloads), "one two");
}

/// Like `vllm serve`, report the adapter a body names as `model`, although the
/// render server does not load it.
#[tokio::test]
async fn derender_stream_reports_the_lora_adapter_as_the_model() {
    let service = || {
        RenderServiceImpl::new(Arc::new(RenderState {
            lora_modules: vec!["adapter-a=org/adapter-a".parse().expect("lora module")],
            ..render_state()
        }))
    };
    let body = derender_body(serde_json::json!({"model": "adapter-a", "stream": true}));
    let (responses, end) = derender_session(
        service(),
        vec![
            derender_start_request_with(&service(), body).await,
            derender_output_request("one", Some(derender_eos())),
        ],
        None,
    )
    .await
    .expect("start accepted");

    end.expect("derender");
    let (payloads, _) = sse_payloads(&responses);
    let chunks: Vec<_> = payloads.iter().filter(|payload| *payload != "[DONE]").collect();
    assert!(!chunks.is_empty());
    for payload in chunks {
        let chunk: serde_json::Value = serde_json::from_str(payload).expect("chunk json");
        assert_eq!(chunk["model"], "adapter-a", "{payload}");
    }
}

/// The reasoning parser starts from `start.prompt_token_ids`: when the prompt
/// opens a reasoning block, the output is reasoning until `</think>`.
#[tokio::test]
async fn derender_stream_starts_the_reasoning_parser_from_the_prompt() {
    let body = derender_body(serde_json::json!({
        "stream": true,
        "chat_template_kwargs": {"enable_thinking": true},
    }));
    let mut start = derender_start_request(body).await;
    let Some(pb::derender_stream_request::Request::Start(inner)) = &mut start.request else {
        unreachable!()
    };
    inner.prompt_token_ids.extend(render_token_ids("<think>"));
    let responses = derender_stream_responses(vec![
        start,
        derender_output_request("plan", None),
        derender_output_request("</think>Answer", Some(derender_eos())),
    ])
    .await
    .expect("derender");

    let (payloads, _) = sse_payloads(&responses);
    let reasoning: String = payloads
        .iter()
        .filter(|payload| *payload != "[DONE]")
        .filter_map(|payload| {
            let chunk: serde_json::Value = serde_json::from_str(payload).expect("chunk json");
            chunk["choices"][0]["delta"]["reasoning"].as_str().map(str::to_string)
        })
        .collect();
    assert_eq!(reasoning, "plan");
    assert_eq!(streamed_content(&payloads), "Answer");
}

/// A failure after events went out reaches the client as an in-band error
/// event, as on the HTTP route, and the stream ends without `finished`.
#[tokio::test]
async fn derender_stream_ends_with_an_error_event_after_events_went_out() {
    let mut undecodable = derender_sequence_output("", Some(derender_eos()));
    undecodable.token_ids.insert(0, 0xFFFF0);
    let responses = derender_stream_responses(vec![
        derender_start_request(derender_body(serde_json::json!({"stream": true}))).await,
        derender_output_request("one", None),
        derender_output_frame(undecodable),
    ])
    .await
    .expect("an in-band error ends the stream with status OK");

    let (payloads, finished) = sse_payloads(&responses);
    assert!(finished.is_empty());
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));
    let error: serde_json::Value = serde_json::from_str(&payloads[payloads.len() - 2]).unwrap();
    assert!(error["error"]["message"].is_string(), "{error}");
}

fn derender_parity_outputs() -> Vec<(Vec<u32>, Option<EngineCoreFinishReason>)> {
    vec![
        (render_token_ids("Hello"), None),
        (render_token_ids(" world"), None),
        (
            vec![RENDER_EOS_TOKEN_ID],
            Some(EngineCoreFinishReason::Stop),
        ),
    ]
}

/// Run `body` through HTTP `/v1/chat/completions`, and through `Render`,
/// `Inference.GenerateStream` and `DerenderStream`, on one server whose mock
/// engine answers both requests with `output_specs`. Returns the HTTP body and
/// the DerenderStream responses.
async fn chat_over_http_and_derender(
    engine_id: impl Into<EngineId>,
    body: serde_json::Value,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
) -> (Vec<u8>, Vec<pb::DerenderStreamResponse>) {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_task = MockEngineTask::new(spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        engine_id.into(),
        default_ready_response(),
        move |dealer, push| {
            boxed_test_future(async move {
                for _ in 0..2 {
                    let request = decode_add_request(&recv_engine_message(dealer).await);
                    let outputs =
                        engine_outputs_for_request(&request.request_id, output_specs.clone());
                    send_outputs(push, outputs).await;
                }
            })
        },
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
    let chat = ChatLlm::from_shared_backend(
        EngineCoreLlm::new(client),
        Arc::new(FakeRenderBackend::default()) as Arc<dyn ChatTextBackend>,
    )
    .with_served_model_name("test-model");
    let state = Arc::new(AppState::new(vec!["test-model".to_string()], chat));
    let body = serde_json::to_vec(&body).unwrap();

    let response = crate::routes::build_router(state.clone())
        .oneshot(
            axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(axum::body::Body::from(body.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let http = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind grpc listener");
    let addr = listener.local_addr().expect("local addr");
    let server = tokio::spawn({
        let state = state.clone();
        async move {
            TonicServer::builder()
                .add_service(InferenceServer::new(InferenceServiceImpl::new(
                    state.clone(),
                )))
                .add_service(super::RenderGrpcService::new(RenderServiceImpl::new(state)))
                .serve_with_incoming(MaybeTlsListener::plain(Listener::Tcp(listener)))
                .await
                .expect("grpc server");
        }
    });
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .expect("grpc endpoint")
        .connect()
        .await
        .expect("connect grpc channel");
    let mut render_client = pb::render_client::RenderClient::new(channel.clone());

    let request = pb::RenderRequest {
        api: pb::Api::Chat as i32,
        body,
        ..Default::default()
    };
    let prompt_token_ids = render_client
        .render(request.clone())
        .await
        .expect("render")
        .into_inner()
        .prompt_token_ids;
    let frames: Vec<pb::GenerateResponse> = InferenceClient::new(channel)
        .generate_stream(pb::GenerateRequest {
            request_id: "derender-parity-worker".to_string(),
            model: "test-model".to_string(),
            prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: prompt_token_ids.clone(),
            })),
            stopping: Some(pb::StoppingCriteria {
                max_new_tokens: 16,
                ..Default::default()
            }),
            response: Some(pb::ResponseOptions {
                output_token_ids: true,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("generate stream")
        .into_inner()
        .map(|frame| frame.expect("generate frame"))
        .collect()
        .await;

    let start = pb::DerenderStreamRequest {
        request: Some(pb::derender_stream_request::Request::Start(Box::new(
            pb::DerenderStart {
                context: Some(pb::derender_start::Context::Request(request)),
                prompt_token_ids,
            },
        ))),
    };
    let requests: Vec<_> = std::iter::once(start)
        .chain(frames.into_iter().map(|frame| pb::DerenderStreamRequest {
            request: Some(pb::derender_stream_request::Request::Output(Box::new(
                frame,
            ))),
        }))
        .collect();
    let responses = render_client
        .derender_stream(futures::stream::iter(requests))
        .await
        .expect("derender")
        .into_inner()
        .map(|response| response.expect("derender response"))
        .collect()
        .await;

    server.abort();
    engine_task.await.expect("mock engine task");
    (http, responses)
}

/// `bytes` as text with every `"created"` timestamp set to 0.
fn zero_created(bytes: &[u8]) -> String {
    const KEY: &str = "\"created\":";
    let text = std::str::from_utf8(bytes).expect("utf-8");
    let mut normalized = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(KEY) {
        let (head, tail) = rest.split_at(at + KEY.len());
        normalized.push_str(head);
        normalized.push('0');
        rest = tail.trim_start_matches(|c: char| c.is_ascii_digit());
    }
    normalized.push_str(rest);
    normalized
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn derender_stream_sse_matches_http_chat_completions() {
    let (http, responses) = chat_over_http_and_derender(
        b"engine-derender-parity-sse",
        serde_json::json!({
            "model": "test-model",
            "request_id": "derender-parity",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": true,
            "stream_options": {"include_usage": true, "continuous_usage_stats": true},
        }),
        derender_parity_outputs(),
    )
    .await;

    let mut events = Vec::new();
    for response in &responses {
        match &response.output {
            Some(pb::derender_stream_response::Output::Events(bytes)) => {
                events.extend_from_slice(bytes);
            }
            other => panic!("expected events, got {other:?}"),
        }
    }
    assert_eq!(zero_created(&events), zero_created(&http));
    assert!(
        zero_created(&http).contains("\"content\":\" world\""),
        "{}",
        zero_created(&http)
    );
    assert_eq!(responses.last().unwrap().finished.len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn derender_stream_body_matches_http_chat_completions() {
    let (http, responses) = chat_over_http_and_derender(
        b"engine-derender-parity-body",
        serde_json::json!({
            "model": "test-model",
            "request_id": "derender-parity",
            "messages": [{"role": "user", "content": "Hi"}],
        }),
        derender_parity_outputs(),
    )
    .await;

    assert_eq!(responses.len(), 1);
    let Some(pb::derender_stream_response::Output::Body(body)) = &responses[0].output else {
        panic!("expected a body, got {:?}", responses[0].output);
    };
    assert_eq!(zero_created(body), zero_created(&http));
    assert!(
        zero_created(&http).contains("\"content\":\"Hello world\""),
        "{}",
        zero_created(&http)
    );
}

/// Reasoning in the output parses as on the HTTP route. See
/// `derender_stream_starts_the_reasoning_parser_from_the_prompt` for a prompt
/// that opens the reasoning block.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn derender_stream_reasoning_matches_http_chat_completions() {
    let (http, responses) = chat_over_http_and_derender(
        b"engine-derender-parity-reasoning",
        serde_json::json!({
            "model": "test-model",
            "request_id": "derender-parity",
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"enable_thinking": true},
            "stream": true,
        }),
        vec![
            (render_token_ids("<think>plan"), None),
            (render_token_ids("</think>Answer"), None),
            (
                vec![RENDER_EOS_TOKEN_ID],
                Some(EngineCoreFinishReason::Stop),
            ),
        ],
    )
    .await;

    let events: Vec<u8> = responses
        .iter()
        .flat_map(|response| match &response.output {
            Some(pb::derender_stream_response::Output::Events(bytes)) => bytes.to_vec(),
            other => panic!("expected events, got {other:?}"),
        })
        .collect();
    assert_eq!(zero_created(&events), zero_created(&http));
    let http = zero_created(&http);
    assert!(http.contains("\"reasoning\":\"plan\""), "{http}");
    assert!(http.contains("\"content\":\"Answer\""), "{http}");
}

/// The tool-call parser turns a call in the output into `tool_calls`, as on
/// the HTTP route.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn derender_stream_tool_calls_match_http_chat_completions() {
    let (http, responses) = chat_over_http_and_derender(
        b"engine-derender-parity-tools",
        serde_json::json!({
            "model": "test-model",
            "request_id": "derender-parity",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }],
        }),
        vec![
            (
                render_token_ids(
                    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
                ),
                None,
            ),
            (
                vec![RENDER_EOS_TOKEN_ID],
                Some(EngineCoreFinishReason::Stop),
            ),
        ],
    )
    .await;

    assert_eq!(responses.len(), 1);
    let Some(pb::derender_stream_response::Output::Body(body)) = &responses[0].output else {
        panic!("expected a body, got {:?}", responses[0].output);
    };
    let mut body: serde_json::Value = serde_json::from_slice(body).expect("body json");
    let mut http: serde_json::Value = serde_json::from_slice(&http).expect("http json");
    // Tool-call IDs are random.
    for response in [&mut body, &mut http] {
        response["choices"][0]["message"]["tool_calls"][0]["id"] = "<id>".into();
    }
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{body}");
    let call = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(call["name"], "get_weather", "{body}");
    assert_eq!(call["arguments"], "{\"city\": \"Paris\"}", "{body}");
    assert_eq!(choice["message"], http["choices"][0]["message"]);
}
