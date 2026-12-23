// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Route tests should use `Service::call` rather than `ServiceExt::oneshot`.
// `oneshot` consumes the router and can drop `AppState` before a streaming
// response body is fully drained, which closes the mock engine connection too
// early and causes flaky `closed unexpectedly` failures.

use std::collections::BTreeSet;
use std::future::Future;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use std::{fmt, fs};

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use bytes::Bytes;
use rmpv::Value;
use serde_json::json;
use serial_test::serial;
use tower::{Service as _, ServiceExt as _};
use vllm_chat::{
    ChatBackend, ChatContent, ChatContentPart, ChatLlm, ChatMessage, ChatRenderer, ChatRequest,
    ChatRequestProcessor, ChatTextBackend, DefaultChatOutputProcessor, DynChatOutputProcessor,
    DynChatRenderer, NewChatOutputProcessorOptions, ParserSelection, ResolvedParsers,
};
use vllm_engine_core_client::mock_engine::DEFAULT_MOCK_MAX_MODEL_LEN;
use vllm_engine_core_client::mock_engine::default_ready_response;
use vllm_engine_core_client::protocol::decode_value;
use vllm_engine_core_client::protocol::dtype::{ModelDtype, TensorDtype};
use vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse;
use vllm_engine_core_client::protocol::logprobs::{
    Logprobs, MaybeWireLogprobs, PositionLogprobs, TokenLogprob,
};
use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmField, MmFieldElem, MmKwargValue, MmKwargsItem, MmModality,
};
use vllm_engine_core_client::protocol::output::{
    AuxObject, EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
    RequestError, StopReason, UtilityCallOutput,
};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::stats::{
    PrefillStats, QueuedWorkload, SchedulerIterationDetails, SchedulerStats,
};
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_engine_core_client::protocol::utility::{
    EngineCoreUtilityRequest, UtilityOutput, UtilityResultEnvelope,
};
use vllm_engine_core_client::test_utils::{
    IpcNamespace, decode_add_request, decode_prompt_token_ids, spawn_mock_engine_task,
    spawn_mock_engine_task_with_ready,
};
use vllm_engine_core_client::{
    ENGINE_CORE_DEAD_SENTINEL, EngineCoreClient, EngineCoreClientConfig, EngineId,
};
use vllm_llm::{
    BoxGenerateOutputStream, EngineCoreLlm, GenerateRequest, GenerationTask, Llm, LlmFingerprint,
    LlmInfo,
};
use vllm_metrics::METRICS;
use vllm_mm_cache::{MmCacheConfig, MmHandouts, MmProcessorShmCache};
use vllm_text::tokenizer::DynTokenizer;
use vllm_text::{Prompt, TextBackend, TextLlm, TextRequestProcessor};
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{Tokenizer as _, UnavailableTokenizer};
use zeromq::prelude::{SocketRecv, SocketSend};
use zeromq::{DealerSocket, PushSocket, ZmqMessage};

use super::{
    RouteGates, build_router, build_router_with_gates, render::build_router as build_render_router,
    strip_root_path, with_root_path,
};
use crate::config::{
    AccessLogConfig, ApiServerOptions, CorsConfig, DEFAULT_REQUEST_BODY_LIMIT_BYTES, LoraModulePath,
};
use crate::lora::LoadLoraError;
use crate::model_names::ServedModelNames;
use crate::render::RenderState;
use crate::state::AppState;

mod anthropic;
mod decisions;
mod responses;

fn request_output(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
) -> EngineCoreOutput {
    request_output_with_stop_reason(request_id, new_token_ids, finish_reason, None)
}

fn request_output_with_stop_reason(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
    stop_reason: Option<StopReason>,
) -> EngineCoreOutput {
    EngineCoreOutput {
        request_id: request_id.to_string(),
        new_token_ids,
        finish_reason,
        stop_reason,
        ..Default::default()
    }
}

fn request_output_with_logprobs(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
    stop_reason: Option<StopReason>,
    new_logprobs: Option<Logprobs>,
    new_prompt_logprobs_tensors: Option<Logprobs>,
) -> EngineCoreOutput {
    EngineCoreOutput {
        request_id: request_id.to_string(),
        new_token_ids,
        new_logprobs: new_logprobs.map(MaybeWireLogprobs::Direct),
        new_prompt_logprobs_tensors: new_prompt_logprobs_tensors.map(MaybeWireLogprobs::Direct),
        finish_reason,
        stop_reason,
        ..Default::default()
    }
}

fn request_output_with_logprobs_and_kv(
    request_id: &str,
    new_token_ids: Vec<u32>,
    finish_reason: Option<EngineCoreFinishReason>,
    stop_reason: Option<StopReason>,
    new_logprobs: Option<Logprobs>,
    new_prompt_logprobs_tensors: Option<Logprobs>,
    kv_transfer_params: Option<serde_json::Value>,
    ec_transfer_params: Option<serde_json::Value>,
) -> EngineCoreOutput {
    EngineCoreOutput {
        request_id: request_id.to_string(),
        new_token_ids,
        new_logprobs: new_logprobs.map(MaybeWireLogprobs::Direct),
        new_prompt_logprobs_tensors: new_prompt_logprobs_tensors.map(MaybeWireLogprobs::Direct),
        finish_reason,
        stop_reason,
        kv_transfer_params: kv_transfer_params.map(Box::new),
        ec_transfer_params: ec_transfer_params.map(Box::new),
        ..Default::default()
    }
}

fn bytes_to_token_ids(bytes: &[u8]) -> Vec<u32> {
    bytes.iter().map(|byte| u32::from(*byte)).collect()
}

/// Encode `text` with the fake chat tokenizer, so markers spelled in full are
/// their dedicated tokens, as the model emits them.
fn token_ids(text: &str) -> Vec<u32> {
    fake_chat_tokenizer().encode(text, false).unwrap()
}

fn default_stream_output_specs() -> Vec<(Vec<u32>, Option<EngineCoreFinishReason>)> {
    vec![
        (vec![b'h' as u32], None),
        (vec![b'i' as u32], None),
        (vec![b'!' as u32], Some(EngineCoreFinishReason::Stop)),
    ]
}

fn weather_tool_call_output_specs() -> Vec<(Vec<u32>, Option<EngineCoreFinishReason>)> {
    vec![
        (token_ids("<think>Need tool.</think>"), None),
        (
            bytes_to_token_ids(b"<tool_call>\n{\"name\":\"get_weather\", "),
            None,
        ),
        (
            bytes_to_token_ids(b"\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>"),
            Some(EngineCoreFinishReason::Stop),
        ),
    ]
}

fn assert_adapter_a_lora_request(request: &EngineCoreRequest) {
    let lora = request.lora_request.as_ref().expect("lora request");
    assert_eq!(lora.lora_name, "adapter-a");
    assert_eq!(lora.lora_int_id, 1);
    assert_eq!(lora.lora_path, "org/adapter-a");
}

fn sse_data_payloads(text: &str) -> Vec<&str> {
    text.lines().filter_map(|line| line.strip_prefix("data: ")).collect()
}

pub(crate) fn sse_json_payloads(text: &str) -> Vec<serde_json::Value> {
    sse_data_payloads(text)
        .into_iter()
        .filter(|payload| *payload != "[DONE]")
        .map(|payload| serde_json::from_str(payload).expect("sse json payload"))
        .collect()
}

fn assert_shared_openai_stream_envelope(payloads: &[serde_json::Value], object: &str, model: &str) {
    let first = payloads.first().expect("at least one SSE JSON payload");
    assert!(first["id"].as_str().is_some_and(|id| !id.is_empty()));
    assert!(first["created"].is_u64());
    assert_eq!(first["object"], object);
    assert_eq!(first["model"], model);

    for payload in payloads {
        assert_eq!(payload["id"], first["id"]);
        assert_eq!(payload["object"], first["object"]);
        assert_eq!(payload["created"], first["created"]);
        assert_eq!(payload["model"], first["model"]);
        assert!(payload.get("envelope").is_none());
    }
}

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

    async fn finish(self) {
        self.await.expect("mock engine task");
    }

    fn abort(&self) {
        if let Some(join_handle) = &self.join_handle {
            join_handle.abort();
        }
    }

    async fn abort_and_join(mut self) {
        if let Some(join_handle) = self.join_handle.take() {
            join_handle.abort();
            let _ = join_handle.await;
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

fn test_llm(client: EngineCoreClient) -> EngineCoreLlm {
    EngineCoreLlm::new(client).with_request_id_randomization(false)
}

fn sample_logprobs_for_token(token_id: u32, alternate_token_id: u32) -> Logprobs {
    Logprobs {
        positions: vec![PositionLogprobs {
            entries: vec![
                TokenLogprob {
                    token_id,
                    logprob: -0.1,
                    rank: 1,
                },
                TokenLogprob {
                    token_id: alternate_token_id,
                    logprob: -0.2,
                    rank: 1,
                },
            ],
        }],
    }
}

fn sample_logprobs_for_tokens(token_ids: &[u32]) -> Logprobs {
    Logprobs {
        positions: token_ids
            .iter()
            .map(|&token_id| PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id,
                        logprob: -0.1,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: token_id.saturating_add(1),
                        logprob: -0.2,
                        rank: 2,
                    },
                ],
            })
            .collect(),
    }
}

fn prompt_logprobs_for_hello() -> Logprobs {
    Logprobs {
        positions: vec![
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: b'e' as u32,
                        logprob: -0.3,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: b'a' as u32,
                        logprob: -0.5,
                        rank: 1,
                    },
                ],
            },
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: b'l' as u32,
                        logprob: -0.4,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: b'r' as u32,
                        logprob: -0.6,
                        rank: 1,
                    },
                ],
            },
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: b'l' as u32,
                        logprob: -0.45,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: b'i' as u32,
                        logprob: -0.65,
                        rank: 1,
                    },
                ],
            },
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: b'o' as u32,
                        logprob: -0.5,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: b'u' as u32,
                        logprob: -0.7,
                        rank: 1,
                    },
                ],
            },
        ],
    }
}

fn prompt_logprobs_for_tokens(token_ids: &[u32]) -> Logprobs {
    Logprobs {
        positions: token_ids
            .iter()
            .skip(1)
            .map(|&token_id| PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id,
                        logprob: -0.3,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: token_id.saturating_add(1),
                        logprob: -0.5,
                        rank: 2,
                    },
                ],
            })
            .collect(),
    }
}

fn utility_result_value<T>(value: T) -> UtilityResultEnvelope
where
    T: serde::Serialize,
{
    UtilityResultEnvelope::without_type_info(rmpv::ext::to_value(value).expect("encode result"))
}

fn utility_none_result() -> UtilityResultEnvelope {
    UtilityResultEnvelope::without_type_info(Value::Nil)
}

fn utility_outputs(call_id: u64, result: UtilityResultEnvelope) -> EngineCoreOutputs {
    UtilityCallOutput {
        output: UtilityOutput {
            call_id: call_id.into(),
            failure_message: None,
            result: Some(result),
        },
        ..Default::default()
    }
    .into()
}

async fn send_outputs(push: &mut PushSocket, outputs: EngineCoreOutputs) {
    push.send(ZmqMessage::from(
        rmp_serde::to_vec_named(&outputs).expect("encode outputs"),
    ))
    .await
    .expect("send outputs");
}

async fn recv_engine_message(dealer: &mut DealerSocket) -> Vec<Bytes> {
    dealer.recv().await.expect("recv engine message").into_vec()
}

#[derive(Clone)]
struct FakeChatBackend {
    model_id: String,
    multimodal_model_info: Option<vllm_chat::multimodal::MultimodalModelInfo>,
    sampling_hints: vllm_text::SamplingHints,
    /// Serve without a tokenizer, like `--skip-tokenizer-init`.
    skip_tokenizer_init: bool,
    /// A model's own renderer replacing the fake chat format.
    chat_renderer: Option<DynChatRenderer>,
    parsers: ResolvedParsers,
    /// A tokenizer replacing [`fake_chat_tokenizer`].
    tokenizer: Option<Arc<TestTokenizer>>,
}

/// Synthetic BOS id used when `add_special_tokens` is true in tests.
const FAKE_BOS_TOKEN_ID: u32 = 256;
const UNKNOWN_DECODE_TOKEN_ID: u32 = 10_000;

fn fake_chat_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_bos_token("<bos>", FAKE_BOS_TOKEN_ID)
        .with_regular_token("<image>", 999)
        .with_regular_token("<|image_pad|>", 151655)
        .with_regular_token("<think>", 0xF001)
        .with_regular_token("</think>", 0xF002)
        .with_regular_token("<|START_THINKING|>", 0xF003)
        .with_regular_token("<|END_THINKING|>", 0xF004)
        .with_regular_token("◁think▷", 0xF005)
        .with_regular_token("◁/think▷", 0xF006)
        .with_regular_token("<｜fim▁hole｜>", 128800)
        .with_regular_token("<｜fim▁begin｜>", 128801)
        .with_regular_token("<｜fim▁end｜>", 128802)
}

async fn hf_chat_backend(chat_template: &str) -> vllm_chat::DynChatBackend {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
    fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
    fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({
            "chat_template": chat_template
        })
        .to_string(),
    )
    .unwrap();
    let files = vllm_text::backend::hf::ResolvedModelFiles::new(dir.path().to_str().unwrap(), None)
        .await
        .unwrap();
    Arc::new(
        vllm_chat::HfChatBackend::from_resolved_model_files(
            files,
            "test-model".into(),
            vllm_chat::LoadModelBackendsOptions {
                language_model_only: true,
                ..Default::default()
            },
            Arc::new(fake_chat_tokenizer()),
            &crate::builtin_registry(),
        )
        .unwrap(),
    )
}

const REASONING_TEMPLATE: &str = concat!(
    "{{ prompt_prefix | default('') }}",
    "{{ reasoning_effort | default('unset') }}|",
    "{% if enable_thinking is defined %}{{ enable_thinking | tojson }}{% else %}unset{% endif %}|",
    "{% for message in messages %}{{ message.role }}:{{ message.reasoning or '' }}:{{ message.content }};",
    "{% for call in message.tool_calls %}{{ call.function.name }}({{ call.id }});{% endfor %}",
    "{% if message.tool_call_id %}{{ message.tool_call_id }};{% endif %}{% endfor %}",
);

impl FakeChatBackend {
    fn new() -> Self {
        Self::with_model_id("test-model")
    }

    fn with_chat_renderer(chat_renderer: DynChatRenderer) -> Self {
        Self {
            chat_renderer: Some(chat_renderer),
            ..Self::new()
        }
    }

    fn without_tokenizer() -> Self {
        Self {
            skip_tokenizer_init: true,
            ..Self::new()
        }
    }

    fn with_model_id(model_id: impl Into<String>) -> Self {
        let model_id = model_id.into();
        let parsers = ResolvedParsers::new(
            &model_id,
            Arc::new(fake_chat_tokenizer()),
            &ParserSelection::Auto,
            &ParserSelection::Auto,
            &crate::builtin_registry(),
        )
        .unwrap();
        Self {
            model_id,
            multimodal_model_info: None,
            sampling_hints: Default::default(),
            skip_tokenizer_init: false,
            chat_renderer: None,
            parsers,
            tokenizer: None,
        }
    }

    fn with_parser_selections(
        mut self,
        tool_call_parser: ParserSelection,
        reasoning_parser: ParserSelection,
    ) -> Self {
        self.parsers = ResolvedParsers::new(
            &self.model_id,
            Arc::new(fake_chat_tokenizer()),
            &tool_call_parser,
            &reasoning_parser,
            &crate::builtin_registry(),
        )
        .unwrap();
        self
    }

    fn with_multimodal_model_info(
        multimodal_model_info: vllm_chat::multimodal::MultimodalModelInfo,
    ) -> Self {
        Self {
            multimodal_model_info: Some(multimodal_model_info),
            ..Self::new()
        }
    }
}

impl fmt::Debug for FakeChatBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FakeChatBackend")
            .field("model_id", &self.model_id)
            .finish_non_exhaustive()
    }
}

impl TextBackend for FakeChatBackend {
    fn sampling_hints(&self) -> vllm_text::Result<vllm_text::SamplingHints> {
        Ok(self.sampling_hints.clone())
    }

    fn tokenizer(&self) -> DynTokenizer {
        if self.skip_tokenizer_init {
            return Arc::new(UnavailableTokenizer::new(1024));
        }
        if let Some(tokenizer) = &self.tokenizer {
            return tokenizer.clone();
        }
        Arc::new(fake_chat_tokenizer())
    }

    fn has_tokenizer(&self) -> bool {
        !self.skip_tokenizer_init
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }
}

impl ChatBackend for FakeChatBackend {
    fn chat_renderer(&self) -> DynChatRenderer {
        (self.chat_renderer.clone()).unwrap_or_else(|| Arc::new(self.clone()))
    }

    fn multimodal_model_info(&self) -> Option<&vllm_chat::multimodal::MultimodalModelInfo> {
        self.multimodal_model_info.as_ref()
    }

    fn new_chat_output_processor(
        &self,
        request: &mut ChatRequest,
        options: NewChatOutputProcessorOptions,
    ) -> vllm_chat::Result<DynChatOutputProcessor> {
        Ok(Box::new(DefaultChatOutputProcessor::new(
            request,
            &self.parsers,
            options.tool_strict_level,
        )?))
    }

    fn tool_call_parser_name(&self) -> Option<&str> {
        self.parsers.tool_call_parser_name()
    }

    fn reasoning_parser_name(&self) -> Option<&str> {
        self.parsers.reasoning_parser_name()
    }
}

impl ChatRenderer for FakeChatBackend {
    fn render(&self, request: &ChatRequest) -> vllm_chat::Result<vllm_chat::RenderedPrompt> {
        let placeholder = self
            .multimodal_model_info
            .as_ref()
            .and_then(|info| info.placeholder_token(llm_multimodal::Modality::Image))
            .unwrap_or("<image>");
        let mut prompt = String::new();
        for message in &request.messages {
            prompt.push_str(message.role().as_str());
            prompt.push_str(": ");
            prompt.push_str(&render_fake_message_content(message, placeholder)?);
            prompt.push('\n');
        }
        if request.chat_options.add_generation_prompt() {
            prompt.push_str("assistant:");
        }
        Ok(vllm_chat::RenderedPrompt {
            prompt: Prompt::Text(prompt),
            media_order: None,
            effective_template_kwargs: request.chat_options.template_kwargs.clone(),
        })
    }
}

fn render_fake_message_content(
    message: &ChatMessage,
    placeholder: &str,
) -> vllm_chat::Result<String> {
    match message.content() {
        Some(content) => render_fake_content(content, placeholder),
        None => message.text_content(),
    }
}

fn render_fake_content(content: &ChatContent, placeholder: &str) -> vllm_chat::Result<String> {
    Ok(match content {
        ChatContent::Text(text) => text.clone(),
        ChatContent::Parts(parts) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    ChatContentPart::Text { text }
                    | ChatContentPart::ToolReference { name: text } => out.push_str(text),
                    ChatContentPart::ImageUrl { .. }
                    | ChatContentPart::VideoUrl { .. }
                    | ChatContentPart::InputAudio { .. }
                    | ChatContentPart::AudioUrl { .. } => out.push_str(placeholder),
                }
            }
            out
        }
    })
}

fn qwen_multimodal_model_info() -> vllm_chat::multimodal::MultimodalModelInfo {
    qwen_multimodal_model_info_with_options(
        Default::default(),
        Default::default(),
        &Default::default(),
    )
}

fn qwen_multimodal_model_info_with_limits(
    limit_mm_per_prompt: vllm_chat::multimodal::MmLimitPerPrompt,
) -> vllm_chat::multimodal::MultimodalModelInfo {
    qwen_multimodal_model_info_with_options(
        limit_mm_per_prompt,
        Default::default(),
        &Default::default(),
    )
}

fn qwen_multimodal_model_info_with_options(
    limit_mm_per_prompt: vllm_chat::multimodal::MmLimitPerPrompt,
    mm_processor_kwargs: std::collections::HashMap<String, serde_json::Value>,
    media_access: &vllm_chat::multimodal::MediaAccess,
) -> vllm_chat::multimodal::MultimodalModelInfo {
    let config_path = std::env::temp_dir().join(format!(
        "vllm-server-qwen-config-{}.json",
        uuid::Uuid::new_v4()
    ));
    fs::write(
        &config_path,
        r#"{"model_type":"qwen2_vl","image_token_id":151655}"#,
    )
    .expect("write qwen test config");
    let info = vllm_chat::multimodal::MultimodalModelInfo::from_paths(
        "qwen2-vl-test".to_string(),
        Some("qwen2_vl".to_string()),
        vllm_chat::multimodal::MultimodalConfigFiles {
            config: Some(&config_path),
            ..Default::default()
        },
        Arc::new(fake_chat_tokenizer()),
        limit_mm_per_prompt,
        &mm_processor_kwargs,
        media_access,
        &crate::builtin_registry().multimodal,
    )
    .expect("load multimodal info")
    .expect("qwen multimodal info is registered");
    let _ = fs::remove_file(config_path);
    info
}

/// Step5-VL reuses Step3-VL's six multimodal special tokens.
const STEP3_IM_PATCH_ID: u32 = 151680;
const STEP3_IM_START_ID: u32 = 151681;
const STEP3_IM_END_ID: u32 = 151682;
const STEP3_PATCH_START_ID: u32 = 151683;
const STEP3_PATCH_END_ID: u32 = 151684;
const STEP3_PATCH_NEWLINE_ID: u32 = 151685;

fn step5_vl_chat_tokenizer() -> TestTokenizer {
    fake_chat_tokenizer()
        .with_regular_token("<im_patch>", STEP3_IM_PATCH_ID)
        .with_regular_token("<im_start>", STEP3_IM_START_ID)
        .with_regular_token("<im_end>", STEP3_IM_END_ID)
        .with_regular_token("<patch_start>", STEP3_PATCH_START_ID)
        .with_regular_token("<patch_end>", STEP3_PATCH_END_ID)
        .with_regular_token("<patch_newline>", STEP3_PATCH_NEWLINE_ID)
}

fn step5_vl_multimodal_model_info() -> vllm_chat::multimodal::MultimodalModelInfo {
    step5_vl_multimodal_model_info_with_limits(std::collections::HashMap::new())
}

fn step5_vl_multimodal_model_info_with_limits(
    limit_mm_per_prompt: vllm_chat::multimodal::MmLimitPerPrompt,
) -> vllm_chat::multimodal::MultimodalModelInfo {
    let config_path = std::env::temp_dir().join(format!(
        "vllm-server-step5-vl-config-{}.json",
        uuid::Uuid::new_v4()
    ));
    let preprocessor_config_path = std::env::temp_dir().join(format!(
        "vllm-server-step5-vl-preprocessor-config-{}.json",
        uuid::Uuid::new_v4()
    ));
    fs::write(&config_path, r#"{"model_type":"step5_vl"}"#).expect("write step5_vl test config");
    fs::write(
        &preprocessor_config_path,
        r#"{"image_size":728,"patch_size":504}"#,
    )
    .expect("write step5_vl test preprocessor config");
    let info = vllm_chat::multimodal::MultimodalModelInfo::from_paths(
        "step5-vl-test".to_string(),
        Some("step5_vl".to_string()),
        vllm_chat::multimodal::MultimodalConfigFiles {
            config: Some(&config_path),
            preprocessor_config: Some(&preprocessor_config_path),
            ..Default::default()
        },
        Arc::new(step5_vl_chat_tokenizer()),
        limit_mm_per_prompt,
        &std::collections::HashMap::new(),
        &Default::default(),
        &crate::builtin_registry().multimodal,
    )
    .expect("load multimodal info")
    .expect("step5_vl multimodal info is registered");
    let _ = fs::remove_file(config_path);
    let _ = fs::remove_file(preprocessor_config_path);
    info
}

async fn test_models_with_engine_outputs_and_backend_inner(
    engine_id: impl Into<EngineId>,
    outputs: impl FnOnce(&str) -> EngineCoreOutputs + Send + 'static,
    check_request: impl FnOnce(&EngineCoreRequest) + Send + 'static,
    backend: Arc<dyn ChatTextBackend>,
) -> (ChatLlm, MockEngineTask) {
    test_models_with_ready_engine_outputs_and_backend(
        engine_id,
        default_ready_response(),
        outputs,
        check_request,
        backend,
    )
    .await
}

async fn test_models_with_ready_engine_outputs_and_backend(
    engine_id: impl Into<EngineId>,
    ready_response: EngineCoreReadyResponse,
    outputs: impl FnOnce(&str) -> EngineCoreOutputs + Send + 'static,
    check_request: impl FnOnce(&EngineCoreRequest) + Send + 'static,
    backend: Arc<dyn ChatTextBackend>,
) -> (ChatLlm, MockEngineTask) {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = engine_id.into();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        engine_id.clone(),
        ready_response,
        move |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                check_request(&request);
                send_outputs(push, outputs(&request.request_id)).await;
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

    (
        ChatLlm::from_shared_backend(test_llm(client), backend)
            .with_served_model_name("test-model"),
        engine_task,
    )
}

async fn test_models_with_engine_outputs_and_backend(
    engine_id: impl Into<EngineId>,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
    backend: Arc<dyn ChatTextBackend>,
) -> (ChatLlm, MockEngineTask) {
    test_models_with_engine_outputs_and_backend_inner(
        engine_id,
        move |request_id| engine_outputs_for_request(request_id, output_specs),
        |_| {},
        backend,
    )
    .await
}

async fn test_chat_with_engine_outputs(
    engine_id: impl Into<EngineId>,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
) -> (ChatLlm, MockEngineTask) {
    test_models_with_engine_outputs_and_backend(
        engine_id,
        output_specs,
        Arc::new(FakeChatBackend::new()),
    )
    .await
}

async fn test_app() -> (axum::Router, MockEngineTask) {
    test_app_with_dev_mode(false).await
}

fn test_render_app() -> axum::Router {
    test_render_app_with_max_model_len(Some(128))
}

fn test_render_app_with_max_model_len(max_model_len: Option<u32>) -> axum::Router {
    build_render_router(Arc::new(test_render_state(max_model_len)))
}

fn test_render_state(max_model_len: Option<u32>) -> RenderState {
    let backend = Arc::new(FakeChatBackend::new());
    RenderState {
        model: "backend-model".to_string(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_string()]),
        max_model_len,
        text: TextRequestProcessor::new(backend.clone(), max_model_len.unwrap_or(u32::MAX)),
        chat: ChatRequestProcessor::new(backend, None, None),
        lora_modules: Vec::new(),
    }
}

async fn test_app_with_dev_mode(dev_mode_enabled: bool) -> (axum::Router, MockEngineTask) {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let app = build_router_with_gates(
        Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        )),
        RouteGates {
            dev_mode: dev_mode_enabled,
            scale_out: true,
            ..RouteGates::default()
        },
    );
    (app, engine_task)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_with_tools_returns_400_without_tool_parser() {
    // `auto` resolves no tool parser for `test-model`.
    let cases = [
        (
            ParserSelection::None,
            "tool parsing is disabled by frontend configuration",
        ),
        (
            ParserSelection::Auto,
            "tool parsing is not available for model `test-model`",
        ),
    ];
    for (tool_call_parser, message) in cases {
        let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
            b"engine-no-tool-parser",
            default_stream_output_specs(),
            Arc::new(
                FakeChatBackend::new()
                    .with_parser_selections(tool_call_parser, ParserSelection::Auto),
            ),
        )
        .await;
        let mut app = build_router_with_gates(
            Arc::new(AppState::new(
                vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
                chat,
            )),
            RouteGates::default(),
        );

        let (status, json) = post_json(
            &mut app,
            "/v1/chat/completions",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{"role": "user", "content": "What is the weather in Taipei?"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"]
                        }
                    }
                }]
            }),
        )
        .await;

        assert_eq!(status, StatusCode::BAD_REQUEST, "{message}");
        assert_eq!(json["error"]["type"], "BadRequestError");
        assert_eq!(json["error"]["message"], message);
    }
}

/// A malformed field is located in FastAPI's `loc` form (`body.<path>`) on
/// every route, including fields Serde reads through a `#[serde(flatten)]`
/// member. The location names the field Rust's reader rejected: where Rust
/// accepts a value Python rejects (an integer `role`, a `mode` object), it
/// names the next malformed field rather than Python's. `/v1/messages` answers
/// in the Anthropic error shape, which has no `param`, so its path shows in the
/// message.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn malformed_fields_are_located_through_flattened_members() {
    let (mut app, _engine_task) = test_app().await;
    let messages = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let responses = json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "input": "hi"});
    let with = |base: &serde_json::Value, pointer: &str, value: serde_json::Value| {
        let (parent, key) = pointer.rsplit_once('/').expect("pointer");
        let mut body = base.clone();
        body.pointer_mut(parent).expect("field parent")[key] = value;
        body
    };
    let cases = [
        ("/v1/messages", with(&messages, "/system", json!(1))),
        ("/v1/messages", with(&messages, "/max_tokens", json!("bad"))),
        (
            "/v1/messages",
            with(&messages, "/tool_choice", json!({"type": "oops"})),
        ),
        (
            "/v1/messages/count_tokens",
            with(&messages, "/tool_choice", json!({"type": "oops"})),
        ),
        (
            "/v1/messages/render",
            with(&messages, "/messages", json!("bad")),
        ),
        (
            "/v1/messages/render",
            with(&messages, "/tool_choice", json!({"type": "oops"})),
        ),
        (
            "/v1/messages/render",
            with(&messages, "/max_tokens", json!("bad")),
        ),
        (
            "/v1/messages/render",
            with(&messages, "/mm_payload", json!("all")),
        ),
        ("/v1/responses", with(&responses, "/user", json!(1))),
        (
            "/v1/responses",
            with(&responses, "/max_output_tokens", json!("bad")),
        ),
        (
            "/v1/responses/render",
            with(&responses, "/metadata", json!([])),
        ),
        ("/v1/responses/render", with(&responses, "/input", json!(1))),
        (
            "/v1/responses/render",
            with(&responses, "/return_mm_kwargs", json!({})),
        ),
        // An error Serde already located is kept, and a non-object where a
        // member is flattened is not read as the member's fields.
        (
            "/v1/responses",
            with(
                &with(&responses, "/max_output_tokens", json!("bad")),
                "/user",
                json!(1),
            ),
        ),
        ("/v1/responses", json!([responses])),
        // Options are read before the request, so their error comes first.
        ("/v1/responses/render", json!({"return_mm_kwargs": {}})),
        // Errors Serde's buffer words differently from a direct read.
        (
            "/v1/messages/render",
            with(&messages, "/tool_choice", json!({"type": 4})),
        ),
        (
            "/v1/responses",
            with(&responses, "/prompt_cache_retention", json!(1)),
        ),
        (
            "/v1/responses/render",
            with(&responses, "/prompt_cache_retention", json!(1)),
        ),
        (
            "/v1/responses",
            with(&responses, "/prompt_cache_options", json!({"mode": []})),
        ),
        // A body that is not an object is not read as the render options.
        ("/v1/responses/render", json!(["bogus"])),
        ("/v1/messages/render", json!([null, {}])),
    ]
    .map(|(route, body)| (route, body.to_string()));
    let mut cases = cases.to_vec();
    cases.extend([
        // Root-level errors no flattened member causes stay as Serde reports
        // them.
        ("/v1/responses", json!({"user": 1}).to_string()),
        (
            "/v1/responses",
            r#"{"input": "hi", "user": "ok", "user": 1}"#.to_string(),
        ),
        // The member's buffered read fails at the first duplicate.
        (
            "/v1/responses",
            r#"{"input": "hi", "user": 1, "user": "ok", "safety_identifier": 1}"#.to_string(),
        ),
        (
            "/v1/messages/count_tokens",
            r#"{"model": "m", "messages": [], "tool_choice": {"type": "oops"}, "tool_choice": {"type": "none"}}"#
                .to_string(),
        ),
        // The path comes from Serde's buffered read itself, which accepts
        // some values a direct read rejects (an integer `role`, `{}` for a
        // unit variant) and stops at the first of two malformed fields.
        (
            "/v1/messages/render",
            with(
                &with(&messages, "/messages", json!([{"role": 1, "content": "hi"}])),
                "/system",
                json!(1),
            )
            .to_string(),
        ),
        (
            "/v1/responses/render",
            with(&responses, "/prompt_cache_options", json!({"mode": [], "ttl": []})).to_string(),
        ),
        (
            "/v1/responses/render",
            r#"{"input": "hi", "prompt_cache_options": {"mode": {"implicit": {}}}, "user": 1}"#.to_string(),
        ),
        (
            "/v1/responses",
            r#"{"input": "hi", "prompt_cache_options": {"mode": {"implicit": {}}, "comparison_response_id": 1}}"#.to_string(),
        ),
    ]);
    let mut located = Vec::new();
    for (route, body) in cases {
        let (status, json) = post_json_text(&mut app, route, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{route} {body}: {json}");
        let error = &json["error"];
        let location = match error.get("param") {
            Some(param) => param.to_string(),
            None => {
                let message = error["message"].as_str().expect("message");
                let detail = message.split_once("target type: ").expect("JSON body error").1;
                format!(
                    "message {:?}",
                    detail.split_once(':').map_or(".", |(path, _)| path)
                )
            }
        };
        located.push(format!("{route}: {location}"));
    }
    expect_test::expect![[r#"
        /v1/messages: message "system"
        /v1/messages: message "max_tokens"
        /v1/messages: message "tool_choice.type"
        /v1/messages/count_tokens: message "tool_choice.type"
        /v1/messages/render: "body.messages"
        /v1/messages/render: "body.tool_choice.type"
        /v1/messages/render: "body.max_tokens"
        /v1/messages/render: "body.mm_payload"
        /v1/responses: "body.user"
        /v1/responses: "body.max_output_tokens"
        /v1/responses/render: "body.metadata"
        /v1/responses/render: "body.input"
        /v1/responses/render: "body.return_mm_kwargs"
        /v1/responses: "body.max_output_tokens"
        /v1/responses: null
        /v1/responses/render: "body.return_mm_kwargs"
        /v1/messages/render: "body.tool_choice.type"
        /v1/responses: "body.prompt_cache_retention"
        /v1/responses/render: "body.prompt_cache_retention"
        /v1/responses: "body.prompt_cache_options.mode"
        /v1/responses/render: null
        /v1/messages/render: null
        /v1/responses: null
        /v1/responses: null
        /v1/responses: "body.user"
        /v1/messages/count_tokens: message "tool_choice.type"
        /v1/messages/render: "body.system"
        /v1/responses/render: "body.prompt_cache_options.mode"
        /v1/responses/render: "body.user"
        /v1/responses: "body.prompt_cache_options.comparison_response_id""#]]
    .assert_eq(&located.join("\n"));

    for body in [
        r#"{"input": "hi", "prompt_cache_options": {"mode": "implicit"}, "user": "ok"}"#,
        r#"{"input": "hi", "prompt_cache_options": {"mode": "implicit", "comparison_response_id": "ok"}}"#,
    ] {
        let (status, json) =
            post_json_text(&mut app, "/v1/responses/render", body.to_string()).await;
        assert_eq!(status, StatusCode::OK, "{body}: {json}");
    }
}

/// Like Python and OpenAI, a function tool's `parameters` must be a JSON
/// object (or `null`) on chat and Responses, for every model.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_and_responses_reject_non_object_tool_parameters() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-tool-parameters-object",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let mut app = build_router_with_gates(
        Arc::new(AppState::new(vec!["model".to_string()], chat)),
        RouteGates::default(),
    );

    let mut errors = Vec::new();
    for parameters in [json!("object"), json!([]), json!(1), json!(true)] {
        for (route, body) in [
            (
                "/v1/chat/completions",
                json!({
                    "model": "model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "f", "parameters": parameters}}],
                    "tool_choice": "none",
                }),
            ),
            (
                "/v1/responses",
                json!({
                    "model": "model",
                    "input": "hi",
                    "tools": [{"type": "function", "name": "f", "parameters": parameters}],
                    "tool_choice": "none",
                }),
            ),
        ] {
            let (status, json) = post_json(&mut app, route, body).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{route} {parameters}: {json}"
            );
            errors.push(format!("{route} {parameters}: {}", json["error"]["param"]));
        }
    }
    expect_test::expect![[r#"
        /v1/chat/completions "object": "body.tools.0.function.parameters"
        /v1/responses "object": "body.tools.0"
        /v1/chat/completions []: "body.tools.0.function.parameters"
        /v1/responses []: "body.tools.0"
        /v1/chat/completions 1: "body.tools.0.function.parameters"
        /v1/responses 1: "body.tools.0"
        /v1/chat/completions true: "body.tools.0.function.parameters"
        /v1/responses true: "body.tools.0""#]]
    .assert_eq(&errors.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn openai_routes_strip_billing_headers_only_from_system_messages() {
    let header = "x-anthropic-billing-header: cch=123";
    let system_text = format!("{header}\nInstructions");
    let system_parts = json!([
        {"type": "text", "text": system_text},
        {"type": "text", "text": header},
    ]);
    let model = "Qwen/Qwen1.5-0.5B-Chat";
    for (route, body) in [
        (
            "/v1/chat/completions",
            json!({"model": model, "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": header},
            ]}),
        ),
        (
            "/v1/chat/completions",
            json!({"model": model, "messages": [
                {"role": "system", "content": system_parts},
                {"role": "user", "content": header},
            ]}),
        ),
        (
            "/v1/responses",
            json!({"model": model, "instructions": system_text, "input": header}),
        ),
        (
            "/v1/responses",
            json!({"model": model, "input": [
                {"type": "message", "role": "system", "content": system_text},
                {"type": "message", "role": "user", "content": header},
            ]}),
        ),
    ] {
        let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
            Arc::new(FakeChatBackend::new()),
            move |request| {
                let prompt =
                    token_ids(&format!("system: Instructions\nuser: {header}\nassistant:"));
                assert_eq!(decode_prompt_token_ids(request).unwrap(), prompt, "{route}");
            },
        )
        .await;
        let (status, response) = post_json(&mut app, route, body).await;
        assert_eq!(status, StatusCode::OK, "{route}: {response}");
        engine_task.finish().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn scale_out_generate_route_follows_api_server_options() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-scale-out-api-server-options",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let state = Arc::new(
        AppState::new(vec!["model".to_string()], chat).with_api_server_options(ApiServerOptions {
            enable_scale_out: true,
            ..Default::default()
        }),
    );
    let mut app = build_router(state);

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

/// `VLLM_SERVER_DEV_MODE` reaches the router through `ApiServerOptions`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn dev_routes_follow_api_server_options() {
    for (server_dev_mode, expected) in [(false, StatusCode::NOT_FOUND), (true, StatusCode::OK)] {
        let (chat, engine_task) = test_chat_with_engine_handle().await;
        let app = build_router(Arc::new(
            (AppState::new(vec!["model".to_string()], chat).with_engine_core_client())
                .with_api_server_options(ApiServerOptions {
                    server_dev_mode,
                    ..Default::default()
                }),
        ));

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/get_world_size")
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(
            response.status(),
            expected,
            "server_dev_mode={server_dev_mode}"
        );

        engine_task.abort_and_join().await;
    }
}

/// `VLLM_ALLOW_RUNTIME_LORA_UPDATING` reaches the router through
/// `ApiServerOptions`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn lora_routes_follow_api_server_options() {
    // A registered POST-only route answers GET with 405.
    for (allow_runtime_lora_updating, expected) in [
        (false, StatusCode::NOT_FOUND),
        (true, StatusCode::METHOD_NOT_ALLOWED),
    ] {
        let (chat, engine_task) = test_chat_with_engine_handle().await;
        let app = build_router(Arc::new(
            (AppState::new(vec!["model".to_string()], chat).with_engine_core_client())
                .with_api_server_options(ApiServerOptions {
                    allow_runtime_lora_updating,
                    ..Default::default()
                }),
        ));

        for uri in ["/v1/load_lora_adapter", "/v1/unload_lora_adapter"] {
            let response = app
                .clone()
                .oneshot(Request::builder().uri(uri).body(Body::empty()).expect("build request"))
                .await
                .expect("call app");
            assert_eq!(
                response.status(),
                expected,
                "{uri} allow_runtime_lora_updating={allow_runtime_lora_updating}"
            );
        }

        engine_task.abort_and_join().await;
    }
}

/// Assert that `method uri` hits the 501 placeholder for the Python route
/// `route`.
async fn assert_route_not_supported(app: &axum::Router, method: &str, uri: &str, route: &str) {
    let response = app
        .clone()
        .call(
            Request::builder()
                .method(method)
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(
        response.status(),
        StatusCode::NOT_IMPLEMENTED,
        "{method} {uri}"
    );
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read response");
    let error: serde_json::Value = serde_json::from_slice(&body).expect("decode error");
    assert_eq!(
        error["error"]["type"], "NotImplementedError",
        "{method} {uri}"
    );
    assert_eq!(
        error["error"]["message"],
        format!(
            "{method} {route} is not supported by the Rust frontend yet. \
             Set VLLM_USE_RUST_FRONTEND=0 to use the Python frontend."
        ),
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unimplemented_python_routes_return_not_implemented() {
    let (app, _engine_task) = test_app().await;

    for (method, uri) in [
        ("POST", "/v1/chat/completions/batch"),
        ("POST", "/scale_elastic_ep"),
        ("POST", "/is_scaling_elastic_ep"),
    ] {
        assert_route_not_supported(&app, method, uri, uri).await;
    }
}

/// Engine script for `/generative_scoring`: receive one add request per
/// item, answer item `i` with `label_logprobs[i][j]` for its label `j`, and
/// hand the requests, in item order, to `requests`.
fn generative_scoring_script(
    label_logprobs: Vec<Vec<f32>>,
    requests: Arc<std::sync::Mutex<Vec<EngineCoreRequest>>>,
) -> impl for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static
{
    move |dealer, push| {
        boxed_test_future(async move {
            let mut received = Vec::new();
            for _ in &label_logprobs {
                received.push(decode_add_request(&recv_engine_message(dealer).await));
            }
            received.sort_by(|a, b| a.request_id.cmp(&b.request_id));
            // Like the engine, every row in the step has the step's widest
            // width, padded with token 0 at -inf.
            let width = label_logprobs.iter().map(Vec::len).max().unwrap_or(0);
            let outputs = received
                .iter()
                .zip(&label_logprobs)
                .map(|(request, logprobs)| {
                    let labels = request
                        .sampling_params
                        .as_ref()
                        .and_then(|params| params.logprob_token_ids.clone())
                        .expect("label token IDs");
                    // The sampled token first, then the requested ones.
                    let entries = std::iter::once((labels[0], logprobs[0]))
                        .chain(labels.iter().copied().zip(logprobs.iter().copied()))
                        .chain(std::iter::repeat_n(
                            (0, f32::NEG_INFINITY),
                            width - logprobs.len(),
                        ))
                        .map(|(token_id, logprob)| TokenLogprob {
                            token_id,
                            logprob,
                            rank: 1,
                        })
                        .collect();
                    request_output_with_logprobs(
                        &request.request_id,
                        vec![labels[0]],
                        Some(EngineCoreFinishReason::Length),
                        None,
                        Some(Logprobs {
                            positions: vec![PositionLogprobs { entries }],
                        }),
                        None,
                    )
                })
                .collect();
            send_outputs(
                push,
                RequestBatchOutputs {
                    outputs,
                    ..Default::default()
                }
                .into(),
            )
            .await;
            *requests.lock().unwrap() = received;
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generative_scoring_reads_label_logprobs_with_plain_sampling_params() {
    // Generation-config defaults must not change the scored distribution.
    let backend = FakeChatBackend {
        sampling_hints: vllm_text::SamplingHints {
            default_temperature: Some(0.25),
            default_top_p: Some(0.5),
            default_top_k: Some(20),
            default_repetition_penalty: Some(1.5),
            ..Default::default()
        },
        ..FakeChatBackend::new()
    };
    let requests = Arc::default();
    let (state, engine_task) = test_admin_state_with_backend_and_engine_script(
        default_ready_response(),
        Arc::new(backend),
        |state| state,
        generative_scoring_script(
            vec![vec![-1.0, -2.0], vec![-2.0, -1.0]],
            Arc::clone(&requests),
        ),
    )
    .await;
    let mut app = build_router(state);

    let (status, mut json) = post_json(
        &mut app,
        "/generative_scoring",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "query": "Q:",
            "items": ["a", "b"],
            "label_token_ids": [89, 78],
            "cache_salt": "salt",
            "priority": 3,
            "request_id": "req",
        }),
    )
    .await;
    engine_task.finish().await;
    assert_eq!(status, StatusCode::OK, "{json}");
    json["created"] = json!("<created>");

    let engine_requests = requests
        .lock()
        .unwrap()
        .iter()
        .map(|request| {
            let params = request.sampling_params.as_ref().expect("sampling params");
            format!(
                "{}: prompt {:?}, temperature {}, top_p {}, top_k {}, min_p {}, \
                 penalties {}/{}/{}, watermarking {}, max_tokens {}, logprobs {:?}, \
                 logprob_token_ids {:?}, cache_salt {:?}, priority {}",
                request.request_id,
                decode_prompt_token_ids(request).expect("prompt token IDs"),
                params.temperature,
                params.top_p,
                params.top_k,
                params.min_p,
                params.repetition_penalty,
                params.presence_penalty,
                params.frequency_penalty,
                params.watermarking,
                params.max_tokens,
                params.logprobs,
                params.logprob_token_ids,
                request.cache_salt,
                request.priority,
            )
        })
        .collect::<Vec<_>>();
    expect_test::expect![[r#"
        [
            "generative-scoring-req-0: prompt [256, 81, 58, 97], temperature 1, top_p 1, top_k 0, min_p 0, penalties 1/0/0, watermarking false, max_tokens 1, logprobs None, logprob_token_ids Some([89, 78]), cache_salt Some(\"salt\"), priority 3",
            "generative-scoring-req-1: prompt [256, 81, 58, 98], temperature 1, top_p 1, top_k 0, min_p 0, penalties 1/0/0, watermarking false, max_tokens 1, logprobs None, logprob_token_ids Some([89, 78]), cache_salt Some(\"salt\"), priority 3",
        ]
    "#]].assert_debug_eq(&engine_requests);
    expect_test::expect![[r#"
        {
          "id": "generative-scoring-req",
          "object": "list",
          "created": "<created>",
          "model": "Qwen/Qwen1.5-0.5B-Chat",
          "data": [
            {
              "index": 0,
              "object": "score",
              "score": 0.7310585786300049
            },
            {
              "index": 1,
              "object": "score",
              "score": 0.2689414213699951
            }
          ],
          "usage": {
            "prompt_tokens": 8,
            "total_tokens": 10,
            "completion_tokens": 2,
            "completion_tokens_details": null
          }
        }"#]]
    .assert_eq(&serde_json::to_string_pretty(&json).unwrap());
}

/// Like Python, labels are read by ID without `logprobs`, so a request may
/// have more labels than `--max-logprobs` (20 by default).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generative_scoring_reads_more_labels_than_max_logprobs() {
    let requests = Arc::default();
    let logprobs: Vec<f32> = (0..21).map(|i| -0.1 * i as f32).collect();
    let (state, engine_task) = test_admin_state_with_backend_and_engine_script(
        default_ready_response(),
        Arc::new(FakeChatBackend::new()),
        |state| state,
        generative_scoring_script(vec![logprobs.clone()], Arc::clone(&requests)),
    )
    .await;
    let (status, json) = post_json(
        &mut build_router(state),
        "/generative_scoring",
        json!({
            "query": "q",
            "items": ["a"],
            "label_token_ids": (32..53).collect::<Vec<u32>>(),
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.finish().await;
    let expected = 1.0 / logprobs.iter().map(|&logprob| f64::from(logprob).exp()).sum::<f64>();
    let score = json["data"][0]["score"].as_f64().expect("score");
    assert!((score - expected).abs() < 1e-6, "{score} != {expected}");
    let requests = requests.lock().unwrap();
    let params = requests[0].sampling_params.as_ref().unwrap();
    assert_eq!(params.logprobs, None);
    assert_eq!(params.logprob_token_ids.as_ref().map(Vec::len), Some(21));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generative_scoring_joins_and_truncates_item_prompts() {
    let mut ready = default_ready_response();
    ready.max_model_len = 6;
    let mut results = Vec::new();
    for (backend, body) in [
        (
            FakeChatBackend::new(),
            json!({"query": "ab", "items": ["c"]}),
        ),
        (
            FakeChatBackend::new(),
            json!({"query": "ab", "items": ["c"], "item_first": true}),
        ),
        (
            FakeChatBackend::new(),
            json!({"query": "ab", "items": ["c"], "add_special_tokens": false}),
        ),
        // Truncated to `max_model_len - 1`, keeping the start.
        (
            FakeChatBackend::new(),
            json!({"query": [1, 2], "items": [[3, 4, 5, 6, 7]], "apply_softmax": false}),
        ),
        // Token IDs need no tokenizer.
        (
            FakeChatBackend::without_tokenizer(),
            json!({"query": [1, 2], "items": [[3]], "apply_softmax": false}),
        ),
    ] {
        let requests = Arc::<std::sync::Mutex<Vec<EngineCoreRequest>>>::default();
        let (state, engine_task) = test_admin_state_with_backend_and_engine_script(
            ready.clone(),
            Arc::new(backend),
            |state| state,
            generative_scoring_script(vec![vec![-1.0]], Arc::clone(&requests)),
        )
        .await;
        let mut request = body.clone();
        request["label_token_ids"] = json!([1]);
        let (status, json) =
            post_json(&mut build_router(state), "/generative_scoring", request).await;
        engine_task.finish().await;
        assert_eq!(status, StatusCode::OK, "{json}");
        let prompt = decode_prompt_token_ids(&requests.lock().unwrap()[0]).expect("prompt");
        results.push(format!(
            "{body} -> prompt {prompt:?}, prompt_tokens {}, score {}",
            json["usage"]["prompt_tokens"], json["data"][0]["score"]
        ));
    }
    expect_test::expect![[r#"
        [
            "{\"query\":\"ab\",\"items\":[\"c\"]} -> prompt [256, 97, 98, 99], prompt_tokens 4, score 1.0",
            "{\"query\":\"ab\",\"items\":[\"c\"],\"item_first\":true} -> prompt [99, 256, 97, 98], prompt_tokens 4, score 1.0",
            "{\"query\":\"ab\",\"items\":[\"c\"],\"add_special_tokens\":false} -> prompt [97, 98, 99], prompt_tokens 3, score 1.0",
            "{\"query\":[1,2],\"items\":[[3,4,5,6,7]],\"apply_softmax\":false} -> prompt [1, 2, 3, 4, 5], prompt_tokens 5, score 0.36787944117144233",
            "{\"query\":[1,2],\"items\":[[3]],\"apply_softmax\":false} -> prompt [1, 2, 3], prompt_tokens 3, score 0.36787944117144233",
        ]
    "#]].assert_debug_eq(&results);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generative_scoring_rejects_invalid_requests_before_submission() {
    let (mut app, _engine_task) = test_app().await;
    let mut errors = Vec::new();
    for extra in [
        json!({"model": "missing"}),
        json!({"label_token_ids": []}),
        json!({"items": []}),
        json!({"cache_salt": "a/b"}),
    ] {
        let mut body = json!({"query": "q", "items": ["a"], "label_token_ids": [1]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let (status, json) = post_json(&mut app, "/generative_scoring", body).await;
        errors.push(format!("{extra} -> {status}: {}", json["error"]["message"]));
    }
    expect_test::expect![[r#"
        [
            "{\"model\":\"missing\"} -> 404 Not Found: \"The model `missing` does not exist. Valid aliases: Qwen/Qwen1.5-0.5B-Chat.\"",
            "{\"label_token_ids\":[]} -> 400 Bad Request: \"label_token_ids must contain at least one token ID.\"",
            "{\"items\":[]} -> 400 Bad Request: \"items must contain at least one item.\"",
            "{\"cache_salt\":\"a/b\"} -> 400 Bad Request: \"Parameter 'cache_salt' must be a non-empty string of at most 128 characters and must not contain '@', '/', '\\\\', or NUL.\"",
        ]
    "#]].assert_debug_eq(&errors);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn scale_out_generate_and_abort_routes_are_disabled_by_default() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-scale-out-disabled",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let app = build_router(Arc::new(AppState::new(vec!["model".to_string()], chat)));

    for uri in ["/inference/v1/generate", "/inference/v1/abort_requests"] {
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from("not JSON"))
                    .expect("build request"),
            )
            .await
            .expect("call app");

        assert_eq!(response.status(), StatusCode::FORBIDDEN, "{uri}");
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read response");
        let error: serde_json::Value = serde_json::from_slice(&body).expect("decode error");
        assert_eq!(error["error"]["type"], "PermissionDeniedError");
        assert!(
            error["error"]["message"]
                .as_str()
                .expect("error message")
                .contains("--enable-scale-out")
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn scale_out_generate_route_can_be_enabled() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-scale-out-enabled",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let mut app = build_router_with_gates(
        Arc::new(AppState::new(vec!["model".to_string()], chat)),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_rejects_unparsable_data_parallel_rank_header() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-generate-dp-rank-header",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let mut app = build_router_with_gates(
        Arc::new(AppState::new(vec!["model".to_string()], chat)),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .header("X-data-parallel-rank", "rank-1")
                .body(Body::from(
                    json!({"token_ids": [1, 2], "sampling_params": {}}).to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    assert_eq!(
        json["error"]["message"],
        "Invalid X-data-parallel-rank header \"rank-1\": invalid digit found in string."
    );
}

/// Like Python, `/inference/v1/abort_requests` parses its body as JSON
/// whatever the `Content-Type`, and `request_ids` is a required string or list.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn scale_out_abort_requests_validates_body() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    let mut results = Vec::new();
    for (content_type, body) in [
        (None, r#"{"request_ids": ["unknown"]}"#),
        (Some("text/plain"), r#"{"request_ids": "unknown"}"#),
        (Some("application/json"), r#"{}"#),
        (Some("application/json"), r#"{"request_ids": null}"#),
        (Some("application/json"), r#"{"request_ids": [1]}"#),
        (Some("application/json"), r#"{"request_ids": "#),
        (None, ""),
    ] {
        let mut request = Request::builder().method("POST").uri("/inference/v1/abort_requests");
        if let Some(content_type) = content_type {
            request = request.header("content-type", content_type);
        }
        let response = app
            .clone()
            .call(request.body(Body::from(body)).expect("build request"))
            .await
            .expect("call app");
        let status = response.status();
        let response_body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        results.push(format!(
            "{content_type:?} {body} -> {status} {}",
            String::from_utf8_lossy(&response_body)
        ));
    }
    expect_test::expect![[r#"
        None {"request_ids": ["unknown"]} -> 200 OK 
        Some("text/plain") {"request_ids": "unknown"} -> 200 OK 
        Some("application/json") {} -> 400 Bad Request {"error":{"message":"Failed to deserialize the JSON body into the target type: missing field `request_ids` at line 1 column 2","type":"Bad Request","param":null,"code":400}}
        Some("application/json") {"request_ids": null} -> 400 Bad Request {"error":{"message":"Failed to deserialize the JSON body into the target type: request_ids: data did not match any variant of untagged enum StringOrArray at line 1 column 21","type":"Bad Request","param":"body.request_ids","code":400}}
        Some("application/json") {"request_ids": [1]} -> 400 Bad Request {"error":{"message":"Failed to deserialize the JSON body into the target type: request_ids: data did not match any variant of untagged enum StringOrArray at line 1 column 20","type":"Bad Request","param":"body.request_ids","code":400}}
        Some("application/json") {"request_ids":  -> 400 Bad Request {"error":{"message":"Failed to parse the request body as JSON: request_ids: EOF while parsing a value at line 1 column 16","type":"Bad Request","param":null,"code":400}}
        None  -> 400 Bad Request {"error":{"message":"Failed to parse the request body as JSON: EOF while parsing a value at line 1 column 0","type":"Bad Request","param":null,"code":400}}"#]].assert_eq(&results.join("\n"));
    engine_task.abort_and_join().await;
}

/// An abort by the request ID that `/inference/v1/generate` returned, the
/// `X-Request-Id` header (which wins over the body `request_id`) with Python's
/// `generate-tokens-` prefix, finishes its stream with `finish_reason: "abort"`.
/// An empty `request_ids` list, an unknown ID, or the caller's unprefixed ID
/// aborts nothing, unlike the dev-mode `/abort_requests`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn scale_out_abort_requests_finishes_generate_stream() {
    use futures::StreamExt as _;

    let (resume_tx, resume_rx) = tokio::sync::oneshot::channel();
    let (app, engine_task) = test_admin_app_with_engine_script(move |dealer, push| {
        boxed_test_future(async move {
            let request_id = decode_add_request(&recv_engine_message(dealer).await).request_id;
            send_outputs(
                push,
                engine_outputs_for_request(&request_id, vec![(vec![7], None)]),
            )
            .await;
            resume_rx.await.expect("resume after the no-op aborts");
            send_outputs(
                push,
                engine_outputs_for_request(&request_id, vec![(vec![8], None)]),
            )
            .await;

            let abort = recv_engine_message(dealer).await;
            assert_eq!(abort[0].as_ref(), b"\x01");
            assert_eq!(
                decode_value(&abort[1]).expect("decode abort payload"),
                Value::Array(vec![Value::from(request_id)])
            );
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .header("X-Request-Id", "abort-me")
                .body(Body::from(
                    json!({
                        "request_id": "body-id",
                        "token_ids": [11, 22],
                        "stream": true,
                        "sampling_params": {"max_tokens": 16},
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let mut chunks = Vec::<serde_json::Value>::new();
    let mut next_chunk = async || {
        let frame = tokio::time::timeout(Duration::from_secs(5), body.next())
            .await
            .expect("stream chunk timeout")?
            .expect("read stream chunk");
        Some(String::from_utf8(frame.to_vec()).expect("utf8 chunk"))
    };
    let abort = async |body: &str| {
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/inference/v1/abort_requests")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "{body}");
    };

    let first = next_chunk().await.expect("first chunk");
    chunks.extend(sse_json_payloads(&first));
    abort(r#"{"request_ids": []}"#).await;
    abort(r#"{"request_ids": ["unknown"]}"#).await;
    abort(r#"{"request_ids": ["abort-me"]}"#).await;
    abort(r#"{"request_ids": ["generate-tokens-body-id"]}"#).await;
    resume_tx.send(()).expect("resume engine");
    let second = next_chunk().await.expect("second chunk");
    chunks.extend(sse_json_payloads(&second));
    abort(r#"{"request_ids": ["generate-tokens-abort-me"]}"#).await;
    while let Some(rest) = next_chunk().await {
        chunks.extend(sse_json_payloads(&rest));
    }
    engine_task.finish().await;

    let choices = chunks
        .iter()
        .map(|chunk| {
            let choice = &chunk["choices"][0];
            format!(
                "{} {} {}",
                chunk["request_id"], choice["token_ids"], choice["finish_reason"]
            )
        })
        .collect::<Vec<_>>();
    expect_test::expect![[r#"
        "generate-tokens-abort-me" [7] null
        "generate-tokens-abort-me" [8] null
        "generate-tokens-abort-me" [] "abort""#]]
    .assert_eq(&choices.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unimplemented_scale_out_routes_follow_scale_out_gate() {
    const ROUTES: [&str; 2] = ["/v1/chat/completions/derender", "/v1/completions/derender"];
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-scale-out-unimplemented",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let state = Arc::new(AppState::new(vec!["model".to_string()], chat));

    let enabled = build_router_with_gates(
        state.clone(),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );
    for uri in ROUTES {
        assert_route_not_supported(&enabled, "POST", uri, uri).await;
    }

    let disabled = build_router_with_gates(state, RouteGates::default());
    for uri in ROUTES {
        let response = disabled
            .clone()
            .call(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .body(Body::from("not JSON"))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::FORBIDDEN, "{uri}");
    }
}

/// Build a dev-mode router backed by a mock engine using a custom ready
/// response, returning the router and the engine task handle so the engine
/// stays alive for the duration of the test.
async fn test_dev_mode_app_with_ready(
    ready_response: vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse,
) -> (axum::Router, MockEngineTask) {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-world-size".to_vec();
    let answers_readiness = ready_response.enable_sleep_mode;
    let engine_task = MockEngineTask::new(spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        engine_id,
        ready_response,
        move |dealer, push| {
            boxed_test_future(async move {
                // With sleep mode, the client asks for readiness at connect.
                if answers_readiness {
                    let utility = recv_engine_message(dealer).await;
                    let payload = decode_value(&utility[1]).expect("decode utility payload");
                    let array = payload.as_array().expect("utility payload array");
                    assert_eq!(array[2], Value::from("is_inference_ready"));
                    let call_id = array[1].as_u64().expect("call id");
                    send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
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

    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let app = build_router_with_gates(
        Arc::new(
            AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
                .with_engine_core_client(),
        ),
        RouteGates {
            dev_mode: true,
            ..RouteGates::default()
        },
    );
    (app, engine_task)
}

async fn test_app_with_request_id_headers() -> (axum::Router, MockEngineTask) {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-request-id",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                enable_request_id_headers: true,
                ..Default::default()
            },
        ),
    ));
    (app, engine_task)
}

async fn test_app_with_api_keys(api_keys: Vec<String>) -> (axum::Router, MockEngineTask) {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-api-key",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
            .with_api_keys(api_keys)
            .expect("hash configured API keys"),
    ));
    (app, engine_task)
}

async fn test_app_with_cors_and_keys(
    cors: CorsConfig,
    api_keys: Vec<String>,
) -> (axum::Router, MockEngineTask) {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-cors",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
            .with_cors(cors)
            .with_api_keys(api_keys)
            .expect("hash configured API keys"),
    ));
    (app, engine_task)
}

async fn test_app_with_cors(cors: CorsConfig) -> (axum::Router, MockEngineTask) {
    test_app_with_cors_and_keys(cors, vec![]).await
}

fn header_value<'a>(response: &'a axum::response::Response, name: &str) -> Option<&'a str> {
    response
        .headers()
        .get(name)
        .map(|value| value.to_str().expect("header is valid utf-8"))
}

async fn test_health_app_with_engine_script<F>(
    script: F,
) -> (axum::Router, Arc<AppState>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-health".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        move |_dealer, push| script(push),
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

    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let state = Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    ));
    (build_router(state.clone()), state, engine_task)
}

async fn test_admin_app_with_engine_script<F>(script: F) -> (axum::Router, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.max_loras = 4;
    test_admin_app_with_ready_and_engine_script(ready, script).await
}

async fn test_admin_app_with_ready_and_engine_script<F>(
    ready: EngineCoreReadyResponse,
    script: F,
) -> (axum::Router, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let (state, engine_task) = test_admin_state_with_ready_and_engine_script(ready, script).await;
    (
        build_router_with_gates(
            state,
            RouteGates {
                dev_mode: true,
                runtime_lora_updating: true,
                scale_out: true,
                fault_tolerance: false,
            },
        ),
        engine_task,
    )
}

async fn test_admin_state_with_ready_and_engine_script<F>(
    ready: EngineCoreReadyResponse,
    script: F,
) -> (Arc<AppState>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    test_admin_state_with_backend_and_engine_script(
        ready,
        Arc::new(FakeChatBackend::new()),
        |state| state,
        script,
    )
    .await
}

/// Like [`test_admin_state_with_ready_and_engine_script`], with the given chat
/// backend and `configure` applied to the state before it is shared.
async fn test_admin_state_with_backend_and_engine_script<F>(
    ready: EngineCoreReadyResponse,
    backend: Arc<FakeChatBackend>,
    configure: impl FnOnce(AppState) -> AppState,
    script: F,
) -> (Arc<AppState>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    test_admin_state_with_mm_cache_and_engine_script(ready, backend, None, configure, script).await
}

/// Like [`test_admin_state_with_backend_and_engine_script`], with the shm
/// processor cache wired as `build_state` does.
async fn test_admin_state_with_mm_cache_and_engine_script<F>(
    ready: EngineCoreReadyResponse,
    backend: Arc<FakeChatBackend>,
    mm_cache: Option<Arc<vllm_chat::multimodal::MmProcessorCache>>,
    configure: impl FnOnce(AppState) -> AppState,
    script: F,
) -> (Arc<AppState>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    test_admin_state_on_engine(
        b"engine-openai-admin".to_vec(),
        ready,
        backend,
        mm_cache,
        configure,
        script,
    )
    .await
}

/// [`test_admin_state_with_backend_and_engine_script`] with the engine's
/// identity, such as a data parallel rank.
async fn test_admin_state_on_engine<F>(
    engine_id: impl Into<EngineId>,
    ready: EngineCoreReadyResponse,
    backend: Arc<FakeChatBackend>,
    mm_cache: Option<Arc<vllm_chat::multimodal::MmProcessorCache>>,
    configure: impl FnOnce(AppState) -> AppState,
    script: F,
) -> (Arc<AppState>, MockEngineTask)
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
        move |dealer, push| script(dealer, push),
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

    let llm = test_llm(client)
        .with_mm_handouts(mm_cache.clone().map(|cache| cache as Arc<dyn MmHandouts>));
    let chat = ChatLlm::from_shared_backend(llm, backend).with_mm_processor_cache(mm_cache);
    (
        Arc::new(configure(
            AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
                .with_engine_core_client(),
        )),
        engine_task,
    )
}

/// Engine script that answers one `add_lora` utility call with `loaded` and
/// hands the decoded LoRA request tuple to `check`.
fn add_lora_script(
    loaded: bool,
    check: impl FnOnce(&[Value]) + Send + 'static,
) -> impl for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static
{
    move |dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);
            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");
            assert_eq!(array[2], Value::from("add_lora"));
            let args = array[3].as_array().expect("utility args");
            check(args[0].as_array().expect("lora request tuple"));
            send_outputs(push, utility_outputs(call_id, utility_result_value(loaded))).await;
        })
    }
}

/// With scale-out enabled, the engine-backed server renders chat, completions,
/// Messages and Responses with its own processors, so the engine's context window
/// bounds the output budget; with scale-out disabled the routes answer 403.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn scale_out_render_routes_follow_scale_out_gate() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-scale-out-render",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let state = Arc::new(AppState::new(vec!["model".to_string()], chat));

    let mut enabled = build_router_with_gates(
        state.clone(),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );
    let (status, json) = post_json(
        &mut enabled,
        "/v1/chat/completions/render",
        json!({
            "request_id": "chat",
            "messages": [{"role": "user", "content": "hello"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["request_id"], "chatcmpl-chat");
    assert_eq!(json["model"], "model");
    assert!(!json["token_ids"].as_array().expect("token IDs").is_empty());

    let (status, json) = post_json(
        &mut enabled,
        "/v1/completions/render",
        json!({"request_id": "completion", "prompt": "hello"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let [request] = json.as_array().expect("generate requests").as_slice() else {
        panic!("expected one generate request: {json}");
    };
    assert_eq!(request["request_id"], "cmpl-completion");
    assert_eq!(request["model"], "model");

    let (status, json) = post_json(
        &mut enabled,
        "/v1/completions/render",
        json!({"prompt": "hello", "max_tokens": DEFAULT_MOCK_MAX_MODEL_LEN + 1}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert_eq!(json["error"]["param"], "max_tokens");

    let messages = json!({"model": "model", "messages": [{"role": "user", "content": "hello"}]});
    let mut body = messages.clone();
    body["max_tokens"] = json!(8);
    let (status, json) = post_json(&mut enabled, "/v1/messages/render", body).await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert!(
        json["request_id"].as_str().unwrap().starts_with("chatcmpl-"),
        "{json}"
    );
    assert_eq!(json["model"], "model");
    assert!(!json["token_ids"].as_array().expect("token IDs").is_empty());

    let mut body = messages;
    body["max_tokens"] = json!(DEFAULT_MOCK_MAX_MODEL_LEN + 1);
    let (status, json) = post_json(&mut enabled, "/v1/messages/render", body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert_eq!(json["error"]["param"], "max_tokens");

    let (status, json) = post_json(
        &mut enabled,
        "/v1/responses/render",
        json!({"request_id": "responses", "input": "hello", "max_output_tokens": 8}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["request_id"], "resp_responses");
    assert_eq!(json["model"], "model");
    assert!(!json["token_ids"].as_array().expect("token IDs").is_empty());

    let (status, json) = post_json(
        &mut enabled,
        "/v1/responses/render",
        json!({"input": "hello", "max_output_tokens": DEFAULT_MOCK_MAX_MODEL_LEN + 1}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert_eq!(json["error"]["param"], "max_output_tokens");

    let disabled = build_router_with_gates(state, RouteGates::default());
    for uri in [
        "/v1/chat/completions/render",
        "/v1/completions/render",
        "/v1/messages/render",
        "/v1/responses/render",
    ] {
        let response = disabled
            .clone()
            .call(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .body(Body::from("not JSON"))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::FORBIDDEN, "{uri}");
    }
}

/// Like `/inference/v1/generate`, the engine-backed render routes resolve the
/// model against the loaded LoRA adapters.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn scale_out_render_accepts_loaded_lora_adapter() {
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.max_loras = 4;
    let (state, _engine_task) =
        test_admin_state_with_ready_and_engine_script(ready, add_lora_script(true, |_| {})).await;
    let module = LoraModulePath {
        name: "alice".to_string(),
        path: "/adapters/alice".to_string(),
        base_model_name: None,
        is_3d_lora_weight: false,
    };
    state.load_static_lora(&module).await.expect("load static lora");
    let mut app = build_router_with_gates(
        state,
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );

    for (model, expected) in [("alice", StatusCode::OK), ("bob", StatusCode::NOT_FOUND)] {
        let (status, json) = post_json(
            &mut app,
            "/v1/chat/completions/render",
            json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
            }),
        )
        .await;
        assert_eq!(status, expected, "{model}: {json}");
        if status == StatusCode::OK {
            assert_eq!(json["model"], model);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn static_lora_module_loads_and_lists_with_parent() {
    // An absolute local path: the runtime endpoint would reject it without
    // VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES, static config trusts it.
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.max_loras = 4;
    let (state, _engine_task) = test_admin_state_with_ready_and_engine_script(
        ready,
        add_lora_script(true, |lora| {
            assert_eq!(lora[0], Value::from("alice"));
            assert_eq!(lora[1], Value::from(1));
            assert_eq!(lora[2], Value::from("/adapters/alice"));
            assert_eq!(lora[3], Value::from("base-model"));
        }),
    )
    .await;

    let module = LoraModulePath {
        name: "alice".to_string(),
        path: "/adapters/alice".to_string(),
        base_model_name: Some("base-model".to_string()),
        is_3d_lora_weight: false,
    };
    let request = state.load_static_lora(&module).await.expect("load static lora");
    assert_eq!(request.lora_name, "alice");
    assert_eq!(request.lora_int_id, 1);

    let mut app = build_router_with_gates(
        state,
        RouteGates {
            dev_mode: true,
            ..RouteGates::default()
        },
    );
    let models = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    let body = to_bytes(models.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["data"][1]["id"], "alice");
    assert_eq!(json["data"][1]["root"], "/adapters/alice");
    assert_eq!(json["data"][1]["parent"], "base-model");
}

async fn test_app_with_default_image_lora<const N: usize>(
    expected_loras: [Option<&'static str>; N],
    check_request: impl Fn(&EngineCoreRequest) + Send + 'static,
) -> (axum::Router, MockEngineTask) {
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.max_loras = 4;
    let (state, engine_task) = test_admin_state_with_backend_and_engine_script(
        ready,
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
        |state| state.with_default_mm_lora_modalities(vec![MmModality::Image]),
        move |dealer, push| {
            boxed_test_future(async move {
                add_lora_script(true, |lora| assert_eq!(lora[0], Value::from("image")))(
                    dealer, push,
                )
                .await;
                for expected_lora in expected_loras {
                    let add = recv_engine_message(dealer).await;
                    assert_eq!(add[0].as_ref(), &[0x00]);
                    let request = decode_add_request(&add);
                    let lora = request.lora_request.as_ref().map(|lora| lora.lora_name.as_str());
                    assert_eq!(lora, expected_lora);
                    check_request(&request);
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
    let module = LoraModulePath {
        name: "image".to_string(),
        path: "org/image-lora".to_string(),
        base_model_name: None,
        is_3d_lora_weight: false,
    };
    state.load_static_lora(&module).await.expect("load default mm lora");
    (
        build_router_with_gates(state, RouteGates::default()),
        engine_task,
    )
}

/// Like Python, a chat request that names no adapter takes the
/// `--default-mm-loras` adapter of the modality it carries and reports it as
/// the response `model`; a text-only request stays on the base model.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_with_media_uses_default_mm_lora() {
    let (mut app, engine_task) =
        test_app_with_default_image_lora([Some("image"), None], |_| {}).await;

    let image_content = json!([
        {"type": "text", "text": "describe "},
        {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}}
    ]);
    for (content, expected_model) in [
        (image_content, "image"),
        (json!("hello"), "Qwen/Qwen1.5-0.5B-Chat"),
    ] {
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "Qwen/Qwen1.5-0.5B-Chat",
                            "messages": [{"role": "user", "content": content}],
                            "max_completion_tokens": 8
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
        assert_eq!(json["model"], expected_model);
    }
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn static_lora_module_requires_lora_enabled_engine() {
    let (state, _engine_task) = test_admin_state_with_ready_and_engine_script(
        default_ready_response(),
        |_dealer, _push| boxed_test_future(async {}),
    )
    .await;

    let module = LoraModulePath {
        name: "alice".to_string(),
        path: "org/alice".to_string(),
        base_model_name: None,
        is_3d_lora_weight: false,
    };
    let error = state.load_static_lora(&module).await.expect_err("engine has no lora");
    assert!(matches!(error, LoadLoraError::Disabled(_)), "{error:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn static_lora_module_fails_when_engine_rejects_it() {
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.max_loras = 4;
    let (state, _engine_task) =
        test_admin_state_with_ready_and_engine_script(ready, add_lora_script(false, |_| {})).await;

    let module = LoraModulePath {
        name: "alice".to_string(),
        path: "org/alice".to_string(),
        base_model_name: None,
        is_3d_lora_weight: false,
    };
    let error = state.load_static_lora(&module).await.expect_err("engine rejected");
    assert!(
        matches!(error, LoadLoraError::NotLoaded { .. }),
        "{error:?}"
    );
    assert!(state.served_loras().await.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn static_lora_module_rejects_empty_name_or_path() {
    // The JSON form of `--lora-modules` is not validated at parse time; the
    // manager rejects empty fields before any engine RPC.
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.max_loras = 4;
    let (state, _engine_task) =
        test_admin_state_with_ready_and_engine_script(ready, |_dealer, _push| {
            boxed_test_future(async {})
        })
        .await;

    for (name, path) in [("", "org/alice"), ("alice", "")] {
        let module = LoraModulePath {
            name: name.to_string(),
            path: path.to_string(),
            base_model_name: None,
            is_3d_lora_weight: false,
        };
        let error = state.load_static_lora(&module).await.expect_err("empty field");
        assert!(
            matches!(error, LoadLoraError::InvalidAdapter { .. }),
            "{error:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn static_dp_lora_rejects_eviction_and_replacement_over_http() {
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.effective_data_parallel_size = 2;
    ready.max_loras = 1;
    let (mut app, engine_task) =
        test_admin_app_with_ready_and_engine_script(ready, add_lora_script(true, |_| {})).await;
    let (status, body) = post_json(
        &mut app,
        "/v1/load_lora_adapter",
        json!({"lora_name": "alice", "lora_path": "org/alice"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    for (uri, body, message) in [
        (
            "/v1/load_lora_adapter",
            json!({"lora_name": "alice", "lora_path": "org/replacement", "load_inplace": true}),
            "load_inplace",
        ),
        (
            "/v1/load_lora_adapter",
            json!({"lora_name": "bob", "lora_path": "org/bob"}),
            "slots are full",
        ),
        (
            "/v1/unload_lora_adapter",
            json!({"lora_name": "alice"}),
            "cannot be unloaded",
        ),
        (
            "/v1/load_lora_adapter",
            json!({"lora_name": "alice", "lora_path": "org/alice"}),
            "already been loaded",
        ),
    ] {
        let (status, json) =
            tokio::time::timeout(Duration::from_secs(5), post_json(&mut app, uri, body))
                .await
                .expect("static DP rejection must not reach the engine");
        assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
        assert!(
            json["error"]["message"].as_str().unwrap().contains(message),
            "{json}"
        );
    }
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn static_dp_lora_load_failure_recovers_only_when_no_rank_kept_the_adapter() {
    for (partial, retry_status) in [(false, StatusCode::OK), (true, StatusCode::BAD_REQUEST)] {
        let mut ready = default_ready_response();
        ready.supports_lora = true;
        ready.effective_data_parallel_size = 2;
        ready.max_loras = 1;
        let (mut app, engine_task) =
            test_admin_app_with_ready_and_engine_script(ready, move |dealer, push| {
                boxed_test_future(async move {
                    let results = [
                        ("add_lora", utility_result_value(false)),
                        (
                            "list_loras",
                            utility_result_value(if partial { vec![1] } else { vec![] }),
                        ),
                        ("add_lora", utility_result_value(true)),
                    ];
                    for (method, result) in results.into_iter().take(if partial { 2 } else { 3 }) {
                        let frames = recv_engine_message(dealer).await;
                        let value = decode_value(&frames[1]).unwrap();
                        let call = value.as_array().unwrap();
                        assert_eq!(call[2], Value::from(method));
                        send_outputs(push, utility_outputs(call[1].as_u64().unwrap(), result))
                            .await;
                    }
                })
            })
            .await;
        for (name, expected) in [
            ("alice", StatusCode::INTERNAL_SERVER_ERROR),
            ("bob", retry_status),
        ] {
            let (status, body) = tokio::time::timeout(
                Duration::from_secs(5),
                post_json(
                    &mut app,
                    "/v1/load_lora_adapter",
                    json!({"lora_name": name, "lora_path": format!("org/{name}")}),
                ),
            )
            .await
            .expect("DP load reconciliation must complete");
            assert_eq!(status, expected, "{body}");
            if partial && name == "bob" {
                assert!(body["error"]["message"].as_str().unwrap().contains("Restart"));
            }
        }
        engine_task.finish().await;
    }
}

/// A LoRA load whose caller goes away still finishes on the engines, so the
/// registry records it, with or without static DP (where an unrecorded load
/// would also block every later one).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn lora_load_completes_after_the_caller_goes_away() {
    for data_parallel_size in [1, 2] {
        let mut ready = default_ready_response();
        ready.supports_lora = true;
        ready.effective_data_parallel_size = data_parallel_size;
        ready.max_loras = 2;
        let (received_tx, received_rx) = tokio::sync::oneshot::channel::<()>();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let (state, engine_task) =
            test_admin_state_with_ready_and_engine_script(ready, move |dealer, push| {
                boxed_test_future(async move {
                    let mut hold = Some((received_tx, release_rx));
                    for name in ["alice", "bob"] {
                        let frames = recv_engine_message(dealer).await;
                        let value = decode_value(&frames[1]).unwrap();
                        let call = value.as_array().unwrap();
                        assert_eq!(call[2], Value::from("add_lora"), "{name}");
                        if let Some((received, release)) = hold.take() {
                            received.send(()).unwrap();
                            release.await.unwrap();
                        }
                        send_outputs(
                            push,
                            utility_outputs(call[1].as_u64().unwrap(), utility_result_value(true)),
                        )
                        .await;
                    }
                })
            })
            .await;
        let app = build_router_with_gates(
            state.clone(),
            RouteGates {
                runtime_lora_updating: true,
                ..RouteGates::default()
            },
        );

        let load = |name: &str| {
            let body = json!({"lora_name": name, "lora_path": format!("org/{name}")});
            let mut app = app.clone();
            async move { post_json(&mut app, "/v1/load_lora_adapter", body).await }
        };
        // Drop the first load's handler once the engine holds its `add_lora`.
        let first = tokio::spawn(load("alice"));
        received_rx.await.unwrap();
        first.abort();
        assert!(first.await.unwrap_err().is_cancelled());
        release_tx.send(()).unwrap();

        // The update lock orders `bob` after the dropped `alice` load.
        let (status, body) = load("bob").await;
        assert_eq!(status, StatusCode::OK, "DP={data_parallel_size}: {body}");
        let names = (state.served_loras().await.into_iter())
            .map(|adapter| adapter.lora_name)
            .collect::<Vec<_>>();
        assert_eq!(names, ["alice", "bob"], "DP={data_parallel_size}");
        engine_task.finish().await;
    }
}

/// Static DP LoRA keeps every rank's adapter slots equal, so a frontend that
/// reaches only some of the DP ranks (external or hybrid load balancing)
/// fails startup.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn static_dp_lora_requires_every_rank_at_startup() {
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.effective_data_parallel_size = 2;
    ready.max_loras = 1;
    let (state, _engine_task) =
        test_admin_state_with_ready_and_engine_script(ready, |_dealer, _push| {
            boxed_test_future(async {})
        })
        .await;

    let error = crate::lora::load_static_loras(&state, &[], &Default::default())
        .await
        .expect_err("one of two DP ranks");
    assert!(
        error.to_string().contains("internal load balancing"),
        "{error:#}"
    );
}

async fn test_app_with_engine_handle() -> (axum::Router, MockEngineTask) {
    test_app_with_stream_output_specs(default_stream_output_specs()).await
}

async fn test_app_with_stream_output_specs(
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
) -> (axum::Router, MockEngineTask) {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai",
        output_specs,
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    (
        build_router_with_gates(
            Arc::new(AppState::new(
                vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
                chat,
            )),
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        ),
        engine_task,
    )
}

async fn test_app_with_backend_and_stream_output_specs(
    backend: Arc<dyn ChatTextBackend>,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
) -> (axum::Router, MockEngineTask) {
    let (chat, engine_task) =
        test_models_with_engine_outputs_and_backend(b"engine-openai", output_specs, backend).await;
    (
        build_router(Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        ))),
        engine_task,
    )
}

async fn test_app_with_backend_and_engine_request_check<F>(
    backend: Arc<dyn ChatTextBackend>,
    check_request: F,
) -> (axum::Router, MockEngineTask)
where
    F: FnOnce(&EngineCoreRequest) + Send + 'static,
{
    test_app_with_chat_and_engine_request_check(
        |llm| ChatLlm::from_shared_backend(llm, backend),
        check_request,
    )
    .await
}

async fn test_app_with_chat_and_engine_request_check<F>(
    build_chat: impl FnOnce(EngineCoreLlm) -> ChatLlm,
    check_request: F,
) -> (axum::Router, MockEngineTask)
where
    F: FnOnce(&EngineCoreRequest) + Send + 'static,
{
    test_app_with_ready_and_engine_request_check(
        default_ready_response(),
        build_chat,
        check_request,
    )
    .await
}

/// Like [`test_app_with_chat_and_engine_request_check`], with a custom engine
/// ready response.
async fn test_app_with_ready_and_engine_request_check<F>(
    ready_response: vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse,
    build_chat: impl FnOnce(EngineCoreLlm) -> ChatLlm,
    check_request: F,
) -> (axum::Router, MockEngineTask)
where
    F: FnOnce(&EngineCoreRequest) + Send + 'static,
{
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-check-request".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task_with_ready(
        handshake_address.clone(),
        engine_id.clone(),
        ready_response,
        move |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                check_request(&request);
                send_outputs(
                    push,
                    engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
                )
                .await;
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

    let chat = build_chat(test_llm(client));
    (
        build_router(Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        ))),
        engine_task,
    )
}

async fn test_chat_with_engine_handle() -> (ChatLlm, MockEngineTask) {
    test_chat_with_engine_outputs(b"engine-openai-chat", default_stream_output_specs()).await
}

async fn server_load(app: &axum::Router) -> u64 {
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("GET")
                .uri("/load")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let value: serde_json::Value = serde_json::from_slice(&body).expect("json body");
    value["server_load"].as_u64().expect("server_load")
}

async fn health_status(app: &axum::Router) -> (StatusCode, Bytes) {
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("GET")
                .uri("/health")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    (status, body)
}

async fn health_response(app: &axum::Router, request_id: Option<&str>) -> axum::response::Response {
    let mut builder = Request::builder().method("GET").uri("/health");
    if let Some(request_id) = request_id {
        builder = builder.header("X-Request-Id", request_id);
    }

    app.clone()
        .call(builder.body(Body::empty()).expect("build request"))
        .await
        .expect("call app")
}

/// Sum of all series of `metric` whose labels include every pair in `labels`,
/// like PromQL `sum(metric{labels})`. Tests share the global registry, so a
/// partial selector can match series that other tests created, such as other
/// engine indexes of the same model.
fn metric_value(rendered: &str, metric: &str, labels: Option<&str>) -> Option<f64> {
    let values = rendered.lines().filter_map(|line| {
        let rest = line.strip_prefix(metric)?;

        match labels {
            Some(labels) => {
                let (encoded_labels, value) = rest.split_once("} ")?;
                if !encoded_labels.starts_with('{') {
                    return None;
                }
                let expected_parts = labels.split(',');
                if expected_parts.into_iter().all(|part| encoded_labels.contains(part)) {
                    value.parse::<f64>().ok()
                } else {
                    None
                }
            }
            None => rest.strip_prefix(' ').and_then(|value| value.parse::<f64>().ok()),
        }
    });
    values.reduce(|sum, value| sum + value)
}

fn metric_delta(
    rendered_before: &str,
    rendered_after: &str,
    metric: &str,
    labels: Option<&str>,
) -> f64 {
    metric_value(rendered_after, metric, labels).unwrap_or(0.0)
        - metric_value(rendered_before, metric, labels).unwrap_or(0.0)
}

#[tokio::test]
async fn render_chat_returns_generate_request_with_header_request_id() {
    let mut app = test_render_app();
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions/render")
                .header("content-type", "application/json")
                .header("X-Request-Id", "header-req")
                .body(Body::from(
                    json!({
                        "request_id": "body-req",
                        "model": "render-model",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_completion_tokens": 8,
                        "stream": true,
                        "stream_options": {"include_usage": true},
                        "cache_salt": "render-cache-salt",
                        "priority": -3
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["request_id"], "chatcmpl-header-req");
    assert_eq!(json["model"], "render-model");
    assert_eq!(json["stream"], true);
    assert_eq!(json["stream_options"]["include_usage"], true);
    assert_eq!(json["cache_salt"], "render-cache-salt");
    assert_eq!(json["priority"], -3);
    assert_eq!(json["sampling_params"]["max_tokens"], 8);
    assert!(!json["token_ids"].as_array().unwrap().is_empty());
    assert!(json.get("prompt_token_ids").is_none());
    assert!(json.get("mm_features").is_none());
}

#[tokio::test]
async fn render_chat_omits_unset_sampling_params() {
    let mut app = test_render_app();
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions/render")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "render-model",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_completion_tokens": 8
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    let sampling_params = json["sampling_params"].as_object().expect("sampling_params object");
    assert!(
        sampling_params.values().all(|value| !value.is_null()),
        "unexpected null in {sampling_params:?}"
    );
    assert_eq!(sampling_params["max_tokens"], 8);
}

#[tokio::test]
async fn render_completion_returns_generate_request_with_body_request_id() {
    let mut app = test_render_app();
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions/render")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "request_id": "body-req",
                        "model": "render-model",
                        "prompt": "hello",
                        "max_tokens": 8,
                        "return_token_ids": true
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json[0]["request_id"], "cmpl-body-req");
    assert_eq!(json[0]["model"], "render-model");
    assert_eq!(json[0]["stream"], false);
    assert_eq!(json[0]["sampling_params"]["max_tokens"], 8);
    assert_eq!(json[0]["return_token_ids"], true);
    assert!(!json[0]["token_ids"].as_array().unwrap().is_empty());
    assert!(json[0].get("stream_options").is_none());
    assert!(json[0].get("prompt_token_ids").is_none());
    assert!(json[0].get("mm_features").is_none());
    assert!(json[0].get("reasoning_ended").is_none());
    assert!(json[0].get("reasoning_parser_kwargs").is_none());
}

#[tokio::test]
async fn render_completion_returns_one_generate_request_per_prompt() {
    let mut app = test_render_app();
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions/render")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "request_id": "body-req",
                        "model": "render-model",
                        "prompt": ["ab", "cde"],
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    // Like Python, the prompt index is appended to the request ID of a batch.
    let requests = json.as_array().expect("generate requests");
    let requests = requests
        .iter()
        .map(|request| (&request["request_id"], &request["token_ids"]))
        .collect::<Vec<_>>();
    assert_eq!(
        requests,
        [
            (&json!("cmpl-body-req-0"), &json!([256, 97, 98])),
            (&json!("cmpl-body-req-1"), &json!([256, 99, 100, 101])),
        ]
    );
}

#[tokio::test]
async fn render_list_models_reports_configured_max_model_len() {
    for (configured, expected) in [(Some(128), json!(128)), (None, serde_json::Value::Null)] {
        let mut app = test_render_app_with_max_model_len(configured);
        let response = app
            .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
        let card = json["data"][0].as_object().expect("card object");
        assert!(card.contains_key("max_model_len"));
        assert_eq!(
            card["max_model_len"], expected,
            "configured: {configured:?}"
        );
    }
}

/// Like Python, render accepts a LoRA adapter name as the model and passes it
/// through to the generate request; `/v1/models` lists the adapter.
#[tokio::test]
async fn render_accepts_lora_adapter_model() {
    let mut app = build_render_router(Arc::new(RenderState {
        lora_modules: vec!["adapter-a=org/adapter-a".parse().expect("lora module")],
        ..test_render_state(Some(128))
    }));

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions/render")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "adapter-a",
                        "messages": [{"role": "user", "content": "hello"}],
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["model"], "adapter-a");

    let response = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    let lora_card = &json["data"][1];
    assert_eq!(lora_card["id"], "adapter-a");
    assert_eq!(lora_card["root"], "org/adapter-a");
    assert_eq!(lora_card["parent"], "render-model");
}

/// Like Python's `CompletionRequest` validator, a missing or null prompt
/// without prompt embeddings is a 400 naming `prompt`, and an empty
/// `prompt_embeds` list counts as absent.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_reject_missing_prompt() {
    let (mut app, engine_task) = test_app().await;

    let mut results = Vec::new();
    for body in [
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat"}),
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": null}),
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": null, "prompt_embeds": []}),
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt_embeds": ["AAAA"]}),
    ] {
        let (status, json) = post_json(&mut app, "/v1/completions", body.clone()).await;
        results.push(format!("{body} -> {status} {json}"));
    }
    expect_test::expect![[r#"
        {"model":"Qwen/Qwen1.5-0.5B-Chat"} -> 400 Bad Request {"error":{"message":"Either prompt or prompt_embeds must be provided and non-empty.","type":"BadRequestError","param":"prompt","code":400}}
        {"model":"Qwen/Qwen1.5-0.5B-Chat","prompt":null} -> 400 Bad Request {"error":{"message":"Either prompt or prompt_embeds must be provided and non-empty.","type":"BadRequestError","param":"prompt","code":400}}
        {"model":"Qwen/Qwen1.5-0.5B-Chat","prompt":null,"prompt_embeds":[]} -> 400 Bad Request {"error":{"message":"Either prompt or prompt_embeds must be provided and non-empty.","type":"BadRequestError","param":"prompt","code":400}}
        {"model":"Qwen/Qwen1.5-0.5B-Chat","prompt_embeds":["AAAA"]} -> 400 Bad Request {"error":{"message":"prompt_embeds is not supported.","type":"BadRequestError","param":"prompt_embeds","code":400}}"#]].assert_eq(&results.join("\n"));
    engine_task.abort_and_join().await;
}

/// A non-`text` `response_format` together with `structured_outputs` names two
/// constraints and is a 400 on chat and completions, also when both are of the
/// same kind.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_and_completions_reject_response_format_with_structured_outputs() {
    let response_format = json!({
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": {"type": "integer"}},
    });
    let structured_outputs = json!({"json": {"type": "string"}});
    let mut results = Vec::new();
    for (route, body) in [
        (
            "/v1/chat/completions",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": response_format,
                "structured_outputs": structured_outputs,
            }),
        ),
        (
            "/v1/completions",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "prompt": "hi",
                "response_format": response_format,
                "structured_outputs": structured_outputs,
            }),
        ),
    ] {
        // A fresh app per route: the mock engine answers one request, so an
        // accepted pair would leave a second request on the same app hanging.
        let (mut app, engine_task) = test_app().await;
        let (status, json) = post_json(&mut app, route, body).await;
        results.push(format!("{route} -> {status} {json}"));
        engine_task.abort_and_join().await;
    }
    expect_test::expect![[r#"
        /v1/chat/completions -> 400 Bad Request {"error":{"message":"Cannot specify both structured_outputs and a non-text response_format.","type":"BadRequestError","param":"structured_outputs","code":400}}
        /v1/completions -> 400 Bad Request {"error":{"message":"Cannot specify both structured_outputs and a non-text response_format.","type":"BadRequestError","param":"structured_outputs","code":400}}"#]].assert_eq(&results.join("\n"));
}

/// A request over a queue limit gets a retryable 503 before it reaches the
/// engine, on both the text and the chat path.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn requests_over_a_queue_limit_return_503() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-queue-limit".to_vec(),
        |_dealer, _push| boxed_test_future(async {}),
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
    let llm = test_llm(client).with_admission_limits(crate::AdmissionLimits {
        max_num_queued_reqs: Some(0),
        max_num_queued_tokens: None,
    });
    let chat = ChatLlm::from_shared_backend(llm, Arc::new(FakeChatBackend::new()))
        .with_served_model_name("test-model");
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let mut results = Vec::new();
    for (uri, body) in [
        (
            "/v1/completions",
            json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "hello"}),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{"role": "user", "content": "hello"}],
            }),
        ),
    ] {
        let (status, json) = post_json(&mut app, uri, body).await;
        results.push(format!("{uri} -> {status} {json}"));
    }
    expect_test::expect![[r#"
        /v1/completions -> 503 Service Unavailable {"error":{"message":"The engine is currently busy and cannot accept new requests. Please try again later or on a different instance.","type":"ServiceUnavailableError","param":null,"code":503}}
        /v1/chat/completions -> 503 Service Unavailable {"error":{"message":"The engine is currently busy and cannot accept new requests. Please try again later or on a different instance.","type":"ServiceUnavailableError","param":null,"code":503}}"#]].assert_eq(&results.join("\n"));
    engine_task.abort_and_join().await;
}

/// The render route lowers the same request, so it rejects a missing prompt
/// too and shows the tokens of the accepted ones. Unlike Python, which rejects
/// `prompt: ""` before tokenizing, an empty text prompt is left to
/// tokenization: it is accepted when the tokenizer adds a BOS token, and
/// otherwise fails as an empty token prompt.
#[tokio::test]
async fn completions_render_checks_prompt_presence() {
    let mut app = test_render_app();

    let mut results = Vec::new();
    for body in [
        json!({"model": "render-model"}),
        json!({"model": "render-model", "prompt": ""}),
        json!({"model": "render-model", "prompt": "", "add_special_tokens": false}),
        json!({"model": "render-model", "prompt": "hello", "prompt_embeds": []}),
    ] {
        let (status, json) = post_json(&mut app, "/v1/completions/render", body.clone()).await;
        let summary = if status == StatusCode::OK {
            json[0]["token_ids"].to_string()
        } else {
            json.to_string()
        };
        results.push(format!("{body} -> {status} {summary}"));
    }
    expect_test::expect![[r#"
        {"model":"render-model"} -> 400 Bad Request {"error":{"message":"Either prompt or prompt_embeds must be provided and non-empty.","type":"BadRequestError","param":"prompt","code":400}}
        {"model":"render-model","prompt":""} -> 200 OK [256]
        {"model":"render-model","prompt":"","add_special_tokens":false} -> 400 Bad Request {"error":{"message":"token_ids must contain at least one token ID.","type":"BadRequestError","param":"token_ids","code":400}}
        {"model":"render-model","prompt":"hello","prompt_embeds":[]} -> 200 OK [256,104,101,108,108,111]"#]].assert_eq(&results.join("\n"));
}

fn completion_suffix_render_app(chat_renderer: DynChatRenderer) -> axum::Router {
    let backend = Arc::new(FakeChatBackend::with_chat_renderer(chat_renderer));
    build_render_router(Arc::new(RenderState {
        model: "backend-model".to_string(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_string()]),
        max_model_len: Some(128),
        text: TextRequestProcessor::new(backend.clone(), 128),
        chat: ChatRequestProcessor::new(backend, None, None),
        lora_modules: Vec::new(),
    }))
}

/// Like Python's DeepSeek V4 and V4.1 renderers, a completions `suffix` turns
/// each text prompt into a fill-in-the-middle prompt before tokenization; an
/// empty prompt is an empty prefix.
#[tokio::test]
async fn completions_render_suffix_as_fill_in_the_middle_prompt() {
    let renderers: [DynChatRenderer; 2] = [
        Arc::new(vllm_chat::DeepSeekV4ChatRenderer::default()),
        Arc::new(vllm_chat::DeepSeekV41ChatRenderer::default()),
    ];
    for chat_renderer in renderers {
        let mut app = completion_suffix_render_app(chat_renderer);
        let mut results = Vec::new();
        for body in [
            json!({"model": "render-model", "prompt": "a", "suffix": "z"}),
            json!({"model": "render-model", "prompt": ["a", ""], "suffix": "z", "add_special_tokens": false}),
        ] {
            let (status, json) = post_json(&mut app, "/v1/completions/render", body.clone()).await;
            assert_eq!(status, StatusCode::OK, "{body} -> {json}");
            let token_ids = (json.as_array().unwrap().iter())
                .map(|request| request["token_ids"].to_string())
                .collect::<Vec<_>>()
                .join(" ");
            results.push(format!("{body} -> {token_ids}"));
        }
        expect_test::expect![[r#"
            {"model":"render-model","prompt":"a","suffix":"z"} -> [256,128801,97,128800,122,128802]
            {"model":"render-model","prompt":["a",""],"suffix":"z","add_special_tokens":false} -> [128801,97,128800,122,128802] [128801,128800,122,128802]"#]]
        .assert_eq(&results.join("\n"));
    }
}

/// Like Python, a `suffix` is rejected with `echo`, prompt truncation, which
/// could cut off the fill-in-the-middle markers, token-ID prompts, and models
/// without a fill-in-the-middle format.
#[tokio::test]
async fn completions_render_suffix_rejects_unsupported_inputs() {
    let mut fim_app =
        completion_suffix_render_app(Arc::new(vllm_chat::DeepSeekV4ChatRenderer::default()));
    let mut results = Vec::new();
    for body in [
        json!({"model": "render-model", "prompt": "a", "suffix": "z", "echo": true}),
        json!({"model": "render-model", "prompt": "a", "suffix": "z", "truncate_prompt_tokens": 4}),
        json!({"model": "render-model", "prompt": [97], "suffix": "z"}),
    ] {
        let (status, json) = post_json(&mut fim_app, "/v1/completions/render", body.clone()).await;
        results.push(format!("{body} -> {status} {}", json["error"]));
    }
    let body = json!({"model": "render-model", "prompt": "a", "suffix": "z"});
    let (status, json) = post_json(
        &mut test_render_app(),
        "/v1/completions/render",
        body.clone(),
    )
    .await;
    results.push(format!("{body} without FIM -> {status} {}", json["error"]));
    expect_test::expect![[r#"
        {"model":"render-model","prompt":"a","suffix":"z","echo":true} -> 400 Bad Request {"message":"Echo is unsupported with suffix.","type":"BadRequestError","param":"suffix","code":400}
        {"model":"render-model","prompt":"a","suffix":"z","truncate_prompt_tokens":4} -> 400 Bad Request {"message":"suffix is not supported with truncate_prompt_tokens","type":"BadRequestError","param":"suffix","code":400}
        {"model":"render-model","prompt":[97],"suffix":"z"} -> 400 Bad Request {"message":"suffix requires text prompt input for FIM completion rendering","type":"BadRequestError","param":"suffix","code":400}
        {"model":"render-model","prompt":"a","suffix":"z"} without FIM -> 400 Bad Request {"message":"suffix is only supported for models with FIM completion rendering","type":"BadRequestError","param":"suffix","code":400}"#]].assert_eq(&results.join("\n"));
}

/// `/v1/completions` lowers a `suffix` like the render route and submits the
/// fill-in-the-middle prompt to the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_suffix_submits_fill_in_the_middle_prompt() {
    let (app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::with_chat_renderer(Arc::new(
            vllm_chat::DeepSeekV4ChatRenderer::default(),
        ))),
        |request| {
            assert_eq!(
                decode_prompt_token_ids(request),
                Some(vec![256, 128801, 97, 128800, 122, 128802])
            );
        },
    )
    .await;
    let (status, json) = post_json(
        &mut app.clone(),
        "/v1/completions",
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "a", "suffix": "z"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");
}

/// Like Python's `TokenizeParams` check, a requested output budget above the
/// context window is a 400, while one that fits the window is accepted.
#[tokio::test]
async fn render_rejects_max_tokens_above_max_model_len() {
    let mut app = test_render_app_with_max_model_len(Some(64));

    let mut errors = Vec::new();
    for (uri, body) in [
        (
            "/v1/chat/completions/render",
            json!({
                "model": "render-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 65,
            }),
        ),
        (
            "/v1/completions/render",
            json!({"model": "render-model", "prompt": "hello", "max_tokens": 65}),
        ),
    ] {
        let (status, json) = post_json(&mut app, uri, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
        errors.push(json.to_string());
    }
    expect_test::expect![[r#"
        {"error":{"message":"max_completion_tokens=65 cannot be greater than max_model_len=64. Please request fewer output tokens.","type":"BadRequestError","param":"max_completion_tokens","code":400}}
        {"error":{"message":"max_tokens=65 cannot be greater than max_model_len=64. Please request fewer output tokens.","type":"BadRequestError","param":"max_tokens","code":400}}"#]].assert_eq(&errors.join("\n"));

    let (status, json) = post_json(
        &mut app,
        "/v1/completions/render",
        json!({"model": "render-model", "prompt": "hello", "max_tokens": 64}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
}

/// Like Python, render rejects beam search: the generate request it returns cannot carry it.
#[tokio::test]
async fn render_rejects_beam_search() {
    let mut app = test_render_app();

    let mut errors = Vec::new();
    for (uri, body, expected_status) in [
        (
            "/v1/chat/completions/render",
            json!({
                "model": "render-model",
                "messages": [{"role": "user", "content": "hello"}],
                "use_beam_search": true,
            }),
            StatusCode::BAD_REQUEST,
        ),
        (
            "/v1/completions/render",
            json!({
                "model": "render-model",
                "prompt": "hello",
                "use_beam_search": true,
                "n": 2,
                "length_penalty": 0.7,
            }),
            StatusCode::BAD_REQUEST,
        ),
        (
            "/v1/chat/completions/render",
            json!({
                "model": "unknown-model",
                "messages": [{"role": "user", "content": "hello"}],
                "use_beam_search": true,
            }),
            StatusCode::NOT_FOUND,
        ),
        (
            "/v1/completions/render",
            json!({
                "model": "unknown-model",
                "prompt": "hello",
                "use_beam_search": true,
            }),
            StatusCode::NOT_FOUND,
        ),
    ] {
        let (status, json) = post_json(&mut app, uri, body).await;
        assert_eq!(status, expected_status, "{uri}: {json}");
        errors.push(json.to_string());
    }
    expect_test::expect![[r#"
        {"error":{"message":"Beam search is not supported by the render endpoint","type":"BadRequestError","param":"use_beam_search","code":400}}
        {"error":{"message":"Beam search is not supported by the render endpoint","type":"BadRequestError","param":"use_beam_search","code":400}}
        {"error":{"message":"The model `unknown-model` does not exist. Valid aliases: render-model.","type":"NotFoundError","param":"model","code":404}}
        {"error":{"message":"The model `unknown-model` does not exist. Valid aliases: render-model.","type":"NotFoundError","param":"model","code":404}}"#]].assert_eq(&errors.join("\n"));

    for (uri, body) in [
        (
            "/v1/chat/completions/render",
            json!({
                "model": "render-model",
                "messages": [{"role": "user", "content": "hello"}],
                "use_beam_search": false,
                "length_penalty": 1.0,
            }),
        ),
        (
            "/v1/completions/render",
            json!({
                "model": "render-model",
                "prompt": "hello",
                "use_beam_search": false,
                "length_penalty": 1.0,
            }),
        ),
    ] {
        let (status, json) = post_json(&mut app, uri, body).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {json}");
    }
}

/// Render classifies a renderer's errors like the chat route: a refusal of
/// the request is 400 with its parameter, the model's template failing on
/// this request is 400, and a renderer failure is 500.
#[tokio::test]
async fn render_chat_classifies_renderer_errors_by_fault() {
    type MakeError = fn() -> vllm_chat::Error;
    struct FailingRenderer(MakeError);

    impl ChatRenderer for FailingRenderer {
        fn render(&self, _request: &ChatRequest) -> vllm_chat::Result<vllm_chat::RenderedPrompt> {
            Err((self.0)())
        }
    }

    let cases: [(MakeError, StatusCode, serde_json::Value); 4] = [
        (
            || vllm_chat::Error::InvalidMessages {
                message: "unknown tool_call_id `call-unknown`".to_string(),
            },
            StatusCode::BAD_REQUEST,
            json!("messages"),
        ),
        (
            || vllm_chat::Error::InvalidContinueFinalMessage {
                message: "nothing to continue".to_string(),
            },
            StatusCode::BAD_REQUEST,
            json!("continue_final_message"),
        ),
        (
            || vllm_chat::Error::ChatTemplateRender {
                message: "unknown filter".to_string(),
            },
            StatusCode::BAD_REQUEST,
            serde_json::Value::Null,
        ),
        (
            || vllm_chat::Error::ChatTemplate("renderer state is inconsistent".to_string()),
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::Value::Null,
        ),
    ];
    for (error, status, param) in cases {
        let backend = Arc::new(FakeChatBackend::with_chat_renderer(Arc::new(
            FailingRenderer(error),
        )));
        let mut app = build_render_router(Arc::new(RenderState {
            text: TextRequestProcessor::new(backend.clone(), 128),
            chat: ChatRequestProcessor::new(backend, None, None),
            ..test_render_state(Some(128))
        }));

        let (actual_status, json) = post_json(
            &mut app,
            "/v1/chat/completions/render",
            json!({
                "model": "render-model",
                "messages": [{"role": "user", "content": "hello"}],
            }),
        )
        .await;

        assert_eq!(actual_status, status, "{json}");
        assert_eq!(json["error"]["param"], param, "{json}");
    }
}

/// Python renders an empty user turn, so the render route must accept empty
/// message content instead of rejecting it.
#[tokio::test]
async fn render_chat_accepts_empty_message_content() {
    let mut app = test_render_app();

    for content in [json!(""), json!([])] {
        let (status, json) = post_json(
            &mut app,
            "/v1/chat/completions/render",
            json!({
                "model": "render-model",
                "messages": [{"role": "user", "content": content}],
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK, "{json}");
        assert!(!json["token_ids"].as_array().expect("token_ids").is_empty());
    }
}

/// Python passes a deprecated `function` role message to the chat template
/// under its own role, like any custom role.
#[tokio::test]
async fn render_chat_passes_function_role_messages_to_the_template() {
    let mut app = test_render_app();
    let (status, json) = post_json(
        &mut app,
        "/v1/chat/completions/render",
        json!({
            "model": "render-model",
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "function", "name": "get_weather", "content": "sunny"},
            ],
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(
        json["token_ids"],
        json!(token_ids("user: weather?\nfunction: sunny\nassistant:")),
    );
}

/// Python renders an assistant turn with null, missing, or `[]` content and no
/// tool calls as an empty turn, the same as `content: ""`.
#[tokio::test]
async fn render_chat_accepts_assistant_turn_without_content() {
    let mut app = test_render_app();
    let mut token_ids = Vec::new();

    for assistant in [
        json!({"role": "assistant", "content": ""}),
        json!({"role": "assistant", "content": null}),
        json!({"role": "assistant"}),
        json!({"role": "assistant", "content": []}),
        json!({"role": "assistant", "content": null, "tool_calls": []}),
        json!({"role": "assistant", "content": null, "reasoning": ""}),
    ] {
        let (status, json) = post_json(
            &mut app,
            "/v1/chat/completions/render",
            json!({
                "model": "render-model",
                "messages": [
                    {"role": "user", "content": "hi"},
                    assistant,
                    {"role": "user", "content": "hi"},
                ],
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK, "{assistant}: {json}");
        token_ids.push(json["token_ids"].clone());
    }
    assert!(
        token_ids.windows(2).all(|pair| pair[0] == pair[1]),
        "{token_ids:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn render_glm_tools_for_none_follow_server_exclusion_setting() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"glm_moe_dsa"}"#,
    )
    .unwrap();
    fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
    let files = vllm_text::backend::hf::ResolvedModelFiles::new(dir.path().to_str().unwrap(), None)
        .await
        .unwrap();
    let mut tokenizer = TestTokenizer::new();
    for (index, token) in "[gMASK] <sop> <|system|> <|user|> <|assistant|> <|observation|> \
        <think> </think> <tool_call> </tool_call> <arg_key> </arg_key> <arg_value> </arg_value> \
        <tool_response> </tool_response> <|begin_of_image|> <|image|> <|end_of_image|> \
        <|begin_of_video|> <|video|> <|end_of_video|> <|begin_of_audio|> <|end_of_audio|>"
        .split_whitespace()
        .enumerate()
    {
        tokenizer = tokenizer.with_regular_token(token, 256 + index as u32);
    }
    let backend = Arc::new(
        vllm_chat::HfChatBackend::from_resolved_model_files(
            files,
            "glm-test".into(),
            vllm_chat::LoadModelBackendsOptions {
                renderer: vllm_chat::RendererSelection::Explicit("glm5_next".to_string()),
                language_model_only: true,
                ..Default::default()
            },
            Arc::new(tokenizer.clone()),
            &crate::builtin_registry(),
        )
        .unwrap(),
    );
    for exclude in [false, true] {
        let mut app = build_render_router(Arc::new(RenderState {
            model: "glm-test".into(),
            served_model_names: ServedModelNames::new(vec!["glm-test".into()]),
            max_model_len: Some(4096),
            text: TextRequestProcessor::new(Arc::new(FakeChatBackend::new()), 4096),
            chat: ChatRequestProcessor::new(backend.clone(), None, None)
                .with_exclude_tools_when_tool_choice_none(exclude),
            lora_modules: Vec::new(),
        }));
        let (status, json) = post_json(
            &mut app,
            "/v1/chat/completions/render",
            json!({
                "model": "glm-test",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {
                    "name": "get_weather", "parameters": {"type": "object"},
                }}],
                "tool_choice": "none",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{json}");
        let ids: Vec<u32> = serde_json::from_value(json["token_ids"].clone()).unwrap();
        let prompt = tokenizer.decode(&ids, false).unwrap();
        assert_eq!(
            prompt.contains("get_weather"),
            !exclude,
            "exclude={exclude}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn render_chat_handles_strftime_formats() {
    let backend = hf_chat_backend("{{ strftime_now(date_format) }}").await;
    let mut app = build_render_router(Arc::new(RenderState {
        chat: ChatRequestProcessor::new(backend, None, None),
        ..test_render_state(Some(128))
    }));
    let request = |format: &str| {
        json!({
            "model": "render-model",
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"date_format": format},
        })
    };
    let uri = "/v1/chat/completions/render";
    // Chrono accepts %#z for parsing only.
    let (status, body) = post_json(&mut app, uri, request("%#z")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["error"]["message"].as_str().unwrap().contains("invalid strftime format"));

    let (status, body) = post_json(&mut app, uri, request("%Q %% %")).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["token_ids"], json!(token_ids("%Q % %")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn render_chat_response_can_be_submitted_to_generate_unchanged() {
    let mut render_app = test_render_app();
    let render_response = render_app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions/render")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "request_id": "round-trip",
                        "model": "render-model",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_completion_tokens": 8,
                        "bad_words": ["blocked"],
                        "vllm_xargs": {"custom": 1},
                        "kv_transfer_params": {"do_remote_decode": true},
                        "ec_transfer_params": {"do_remote_encode": true},
                        "chat_template_kwargs": {"enable_thinking": false},
                        "return_token_ids": true
                    })
                    .to_string(),
                ))
                .expect("build render request"),
        )
        .await
        .expect("call render app");

    assert_eq!(render_response.status(), StatusCode::OK);
    let render_body = to_bytes(render_response.into_body(), usize::MAX)
        .await
        .expect("read render response");
    let render_json: serde_json::Value =
        serde_json::from_slice(&render_body).expect("decode render response");
    let token_ids: Vec<u32> = serde_json::from_value(render_json["token_ids"].clone())
        .expect("decode rendered token IDs");

    assert_eq!(
        render_json["sampling_params"]["bad_words"],
        json!(["blocked"])
    );
    // Transfer params move to the top level, like Python render.
    assert_eq!(
        render_json["sampling_params"]["vllm_xargs"],
        json!({"custom": 1})
    );
    assert_eq!(
        render_json["kv_transfer_params"],
        json!({"do_remote_decode": true})
    );
    assert_eq!(
        render_json["ec_transfer_params"],
        json!({"do_remote_encode": true})
    );
    assert_eq!(
        render_json["reasoning_parser_kwargs"],
        json!({"chat_template_kwargs": {"enable_thinking": false}})
    );
    assert_eq!(render_json["return_token_ids"], true);

    let expected_prompt_token_ids = json!(token_ids);
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
        b"engine-render-generate-round-trip",
        |request_id| engine_outputs_for_request(request_id, default_stream_output_specs()),
        move |request| {
            assert_eq!(
                decode_prompt_token_ids(request).as_deref(),
                Some(token_ids.as_slice())
            );
            assert_eq!(
                request
                    .reasoning_parser_kwargs
                    .as_ref()
                    .map(|kwargs| &kwargs.chat_template_kwargs["enable_thinking"]),
                Some(&json!(false))
            );
            let extra_args = request
                .sampling_params
                .as_ref()
                .and_then(|params| params.extra_args.as_ref())
                .expect("extra args");
            assert_eq!(extra_args["custom"], json!(1));
            assert_eq!(
                extra_args["kv_transfer_params"],
                json!({"do_remote_decode": true})
            );
            assert_eq!(
                extra_args["ec_transfer_params"],
                json!({"do_remote_encode": true})
            );
        },
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let mut generate_app = build_router_with_gates(
        Arc::new(AppState::new(vec!["render-model".to_string()], chat)),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );
    let generate_response = generate_app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(render_body))
                .expect("build generate request"),
        )
        .await
        .expect("call generate app");

    assert_eq!(generate_response.status(), StatusCode::OK);
    let generate_body = to_bytes(generate_response.into_body(), usize::MAX)
        .await
        .expect("read generate response");
    let generate_json: serde_json::Value =
        serde_json::from_slice(&generate_body).expect("decode generate response");
    // The request's `return_token_ids` survives render, so generate echoes
    // the prompt as the chat route would.
    assert_eq!(generate_json["prompt_token_ids"], expected_prompt_token_ids);
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn render_preserves_decode_options_and_stops_on_generate() {
    let mut render_app = test_render_app();

    let (status, mut chat_rendered) = post_json(
        &mut render_app,
        "/v1/chat/completions/render",
        json!({
            "request_id": "decode-opts-chat",
            "model": "render-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 12,
            "stop": ["END"],
            "include_stop_str_in_output": true,
            "skip_special_tokens": false
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{chat_rendered}");
    assert_eq!(chat_rendered["sampling_params"]["stop"], json!(["END"]));
    assert_eq!(
        chat_rendered["sampling_params"]["include_stop_str_in_output"],
        json!(true)
    );
    assert_eq!(
        chat_rendered["sampling_params"]["skip_special_tokens"],
        json!(false)
    );

    // Submitting the rendered body to `/inference/v1/generate` enforces the
    // stop string, keeps it in the decoded text, and preserves special tokens.
    chat_rendered["output_mode"] = json!("text");
    let mut first_chunk = vec![FAKE_BOS_TOKEN_ID];
    first_chunk.extend(bytes_to_token_ids(b"say "));
    let output_specs = vec![
        (first_chunk, None),
        (
            bytes_to_token_ids(b"ENDmore"),
            Some(EngineCoreFinishReason::Length),
        ),
    ];
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
        b"engine-render-decode-options",
        move |request_id| engine_outputs_for_request(request_id, output_specs.clone()),
        |_request| {},
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let mut generate_app = build_router_with_gates(
        Arc::new(AppState::new(vec!["render-model".to_string()], chat)),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );
    let (status, generate_json) =
        post_json(&mut generate_app, "/inference/v1/generate", chat_rendered).await;
    assert_eq!(status, StatusCode::OK, "{generate_json}");
    assert_eq!(generate_json["choices"][0]["text"], "<bos>say END");
    assert_eq!(generate_json["choices"][0]["finish_reason"], "stop");
    assert_eq!(generate_json["choices"][0]["stop_reason"], "END");
    engine_task.finish().await;

    let (status, completion_rendered) = post_json(
        &mut render_app,
        "/v1/completions/render",
        json!({
            "request_id": "decode-opts-cmpl",
            "model": "render-model",
            "prompt": "hello",
            "max_tokens": 8,
            "stop": "END",
            "include_stop_str_in_output": true,
            "skip_special_tokens": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{completion_rendered}");
    assert_eq!(
        completion_rendered[0]["sampling_params"]["stop"],
        json!(["END"])
    );
    assert_eq!(
        completion_rendered[0]["sampling_params"]["include_stop_str_in_output"],
        json!(true)
    );
    assert_eq!(
        completion_rendered[0]["sampling_params"]["skip_special_tokens"],
        json!(true)
    );

    let (status, empty_stop_rendered) = post_json(
        &mut render_app,
        "/v1/chat/completions/render",
        json!({
            "model": "render-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 8,
            "stop": []
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{empty_stop_rendered}");
    let sampling_params = empty_stop_rendered["sampling_params"]
        .as_object()
        .expect("sampling_params object");
    assert!(!sampling_params.contains_key("stop"));
    assert!(!sampling_params.contains_key("include_stop_str_in_output"));
    assert!(!sampling_params.contains_key("skip_special_tokens"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn list_models_returns_configured_model() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["data"][0]["id"], "Qwen/Qwen1.5-0.5B-Chat");
    // No model path configured: `root` falls back to the served name.
    assert_eq!(json["data"][0]["root"], "Qwen/Qwen1.5-0.5B-Chat");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn list_models_base_card_includes_metadata() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-models-meta",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    // `id` is the served alias; `root` is the underlying model path.
    let mut app = build_router(Arc::new(
        AppState::new(vec!["public-alias".to_string()], chat)
            .with_model_path("org/backend-model".to_string()),
    ));

    let response = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    let card = json["data"][0].as_object().expect("card object");
    assert_eq!(card["id"], "public-alias");
    assert_eq!(card["owned_by"], "vllm-frontend-rs");
    assert_eq!(card["root"], "org/backend-model");
    assert!(card["max_model_len"].as_u64().expect("max_model_len") > 0);
    assert!(card["created"].as_i64().expect("created") > 0);
    // `parent` must be emitted as null, not omitted.
    assert!(card.contains_key("parent") && card["parent"].is_null());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn list_models_lists_loras_in_load_order() {
    // Load out of lexicographic order; the list must preserve load order, not sort.
    let (mut app, _engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            for _ in 0..2 {
                let utility = recv_engine_message(dealer).await;
                let payload = decode_value(&utility[1]).expect("decode utility payload");
                let call_id =
                    payload.as_array().expect("utility array")[1].as_u64().expect("call id");
                send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
            }
        })
    })
    .await;

    for name in ["zebra", "alpha"] {
        let path = format!("org/{name}");
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/v1/load_lora_adapter")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "lora_name": name, "lora_path": path }).to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK);
    }

    let models = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    let body = to_bytes(models.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["data"][0]["id"], "Qwen/Qwen1.5-0.5B-Chat");
    assert_eq!(json["data"][1]["id"], "zebra");
    assert_eq!(json["data"][2]["id"], "alpha");
    // `max_model_len` must be emitted as null on LoRA cards, not omitted.
    let lora_card = json["data"][1].as_object().expect("lora card object");
    assert_eq!(lora_card["root"], "org/zebra");
    assert_eq!(lora_card["parent"], "Qwen/Qwen1.5-0.5B-Chat");
    assert!(lora_card.contains_key("max_model_len") && lora_card["max_model_len"].is_null());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn request_id_header_is_absent_by_default() {
    let (app, _engine_task) = test_app().await;
    let response = health_response(&app, None).await;

    assert_eq!(response.status(), StatusCode::OK);
    assert!(!response.headers().contains_key("x-request-id"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn request_id_header_generates_uuid_hex_when_enabled() {
    let (app, _engine_task) = test_app_with_request_id_headers().await;
    let response = health_response(&app, None).await;

    assert_eq!(response.status(), StatusCode::OK);
    let request_id = response
        .headers()
        .get("x-request-id")
        .expect("x-request-id header")
        .to_str()
        .expect("header is ascii");
    assert_eq!(request_id.len(), 32);
    assert!(request_id.chars().all(|ch| ch.is_ascii_hexdigit()));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn request_id_header_echoes_incoming_header_when_enabled() {
    let (app, _engine_task) = test_app_with_request_id_headers().await;
    let response = health_response(&app, Some("req-123")).await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers().get("x-request-id").unwrap(), "req-123");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn api_key_auth_rejects_missing_token_on_guarded_route() {
    let (mut app, _engine_task) = test_app_with_api_keys(vec!["secret".to_string()]).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json body");
    assert_eq!(json, json!({ "error": "Unauthorized" }));
}

/// The root path is stripped up to a path segment boundary, like Starlette's
/// `get_route_path`, keeping the query.
#[test]
fn strip_root_path_keeps_query_and_segment_boundary() {
    let rewritten = [
        "/llm/v1/models?limit=1",
        "/llm/v1/models",
        "/llm",
        "/llmx/v1/models",
        "/v1/models",
    ]
    .map(|uri| {
        let request = Request::builder().uri(uri).body(Body::empty()).expect("build request");
        strip_root_path(request, "/llm").uri().to_string()
    });
    expect_test::expect![[r#"
        [
            "/v1/models?limit=1",
            "/v1/models",
            "/",
            "/llmx/v1/models",
            "/v1/models",
        ]
    "#]]
    .assert_debug_eq(&rewritten);
}

/// Like FastAPI's `root_path`, routes are served both under the prefix and at
/// their bare paths, and API-key auth guards the prefixed paths too. The
/// prefix only matches up to a path segment boundary.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn root_path_serves_routes_under_prefix_and_at_bare_paths() {
    let (app, _engine_task) = test_app_with_api_keys(vec!["secret".to_string()]).await;
    let mut app = with_root_path(app, "/llm".to_string());

    for (uri, authorization, expected) in [
        ("/v1/models", Some("Bearer secret"), StatusCode::OK),
        ("/llm/v1/models", Some("Bearer secret"), StatusCode::OK),
        ("/llm/v1/models", None, StatusCode::UNAUTHORIZED),
        (
            "/llmx/v1/models",
            Some("Bearer secret"),
            StatusCode::NOT_FOUND,
        ),
        ("/llm", Some("Bearer secret"), StatusCode::NOT_FOUND),
    ] {
        let mut request = Request::builder().uri(uri);
        if let Some(authorization) = authorization {
            request = request.header("authorization", authorization);
        }
        let response = app
            .call(request.body(Body::empty()).expect("build request"))
            .await
            .expect("call app");
        assert_eq!(response.status(), expected, "{uri} {authorization:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn api_key_auth_rejects_wrong_token_on_guarded_route() {
    let (mut app, _engine_task) = test_app_with_api_keys(vec!["secret".to_string()]).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .header("authorization", "Bearer wrong")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn api_key_auth_accepts_matching_bearer_token_on_guarded_route() {
    let (mut app, _engine_task) = test_app_with_api_keys(vec!["secret".to_string()]).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .header("authorization", "Bearer secret")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn api_key_auth_allows_options_without_token() {
    let (mut app, _engine_task) = test_app_with_api_keys(vec!["secret".to_string()]).await;
    let response = app
        .call(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/models")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_ne!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn api_key_auth_allows_unguarded_route_without_token() {
    let (mut app, _engine_task) = test_app_with_api_keys(vec!["secret".to_string()]).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/health")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_default_simple_request_omits_allow_origin() {
    let (mut app, _engine_task) = test_app_with_cors(CorsConfig::default()).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .header("origin", "http://example.com")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(header_value(&response, "access-control-allow-origin"), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_default_preflight_omits_allow_origin() {
    let (mut app, _engine_task) = test_app_with_cors(CorsConfig::default()).await;
    let response = app
        .call(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/chat/completions")
                .header("origin", "http://example.com")
                .header("access-control-request-method", "POST")
                .header("access-control-request-headers", "content-type")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(header_value(&response, "access-control-allow-origin"), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_wildcard_preflight_returns_explicit_methods_and_max_age() {
    let cors = CorsConfig {
        allow_origins: vec!["*".to_string()],
        ..CorsConfig::default()
    };
    let (mut app, _engine_task) = test_app_with_cors(cors).await;
    let response = app
        .call(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/chat/completions")
                .header("origin", "http://example.com")
                .header("access-control-request-method", "POST")
                .header("access-control-request-headers", "content-type")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    // `*` methods expand to the explicit method list, matching Starlette
    // (never the literal `*`).
    assert_eq!(
        header_value(&response, "access-control-allow-methods"),
        Some("DELETE,GET,HEAD,OPTIONS,PATCH,POST,PUT")
    );
    assert_eq!(
        header_value(&response, "access-control-max-age"),
        Some("600")
    );
    // `*` headers mirror the requested headers.
    assert_eq!(
        header_value(&response, "access-control-allow-headers"),
        Some("content-type")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_no_origin_request_has_no_cors_headers() {
    let (mut app, _engine_task) = test_app_with_cors(CorsConfig::default()).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/health")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(header_value(&response, "access-control-allow-origin"), None);
    assert_eq!(header_value(&response, "vary"), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_explicit_origin_allowed_reflects_origin_with_vary() {
    let cors = CorsConfig {
        allow_origins: vec!["http://allowed.com".to_string()],
        ..CorsConfig::default()
    };
    let (mut app, _engine_task) = test_app_with_cors(cors).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .header("origin", "http://allowed.com")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(
        header_value(&response, "access-control-allow-origin"),
        Some("http://allowed.com")
    );
    assert_eq!(header_value(&response, "vary"), Some("origin"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_explicit_origin_disallowed_omits_allow_origin() {
    let cors = CorsConfig {
        allow_origins: vec!["http://allowed.com".to_string()],
        ..CorsConfig::default()
    };
    let (mut app, _engine_task) = test_app_with_cors(cors).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .header("origin", "http://evil.com")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(header_value(&response, "access-control-allow-origin"), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_wildcard_with_credentials_reflects_origin_without_panic() {
    let cors = CorsConfig {
        allow_origins: vec!["*".to_string()],
        allow_credentials: true,
        ..CorsConfig::default()
    };
    let (mut app, _engine_task) = test_app_with_cors(cors).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .header("origin", "http://example.com")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    // `*` + credentials reflects the request origin instead of `*` (Starlette
    // parity, and avoids tower-http's wildcard+credentials panic).
    assert_eq!(
        header_value(&response, "access-control-allow-origin"),
        Some("http://example.com")
    );
    assert_eq!(
        header_value(&response, "access-control-allow-credentials"),
        Some("true")
    );
    assert_eq!(header_value(&response, "vary"), Some("origin"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_unauthorized_response_has_no_cors_headers() {
    let (mut app, _engine_task) =
        test_app_with_cors_and_keys(CorsConfig::default(), vec!["secret".to_string()]).await;
    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .header("origin", "http://example.com")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    // Auth sits outside CORS, so a 401 carries no CORS headers.
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(header_value(&response, "access-control-allow-origin"), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_preflight_bypasses_auth_and_returns_cors_headers() {
    let cors = CorsConfig {
        allow_origins: vec!["*".to_string()],
        ..CorsConfig::default()
    };
    let (mut app, _engine_task) =
        test_app_with_cors_and_keys(cors, vec!["secret".to_string()]).await;
    let response = app
        .call(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/chat/completions")
                .header("origin", "http://example.com")
                .header("access-control-request-method", "POST")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_ne!(response.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        header_value(&response, "access-control-allow-origin"),
        Some("*")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_explicit_methods_preflight_returns_that_list() {
    let cors = CorsConfig {
        allow_methods: vec!["GET".to_string(), "POST".to_string()],
        ..CorsConfig::default()
    };
    let (mut app, _engine_task) = test_app_with_cors(cors).await;
    let response = app
        .call(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/chat/completions")
                .header("origin", "http://example.com")
                .header("access-control-request-method", "POST")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    // Explicit methods are emitted verbatim, not expanded and not `*`.
    assert_eq!(
        header_value(&response, "access-control-allow-methods"),
        Some("GET,POST")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cors_explicit_headers_union_safelisted_headers() {
    let cors = CorsConfig {
        allow_headers: vec!["X-Custom".to_string()],
        ..CorsConfig::default()
    };
    let (mut app, _engine_task) = test_app_with_cors(cors).await;
    let response = app
        .call(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/chat/completions")
                .header("origin", "http://example.com")
                .header("access-control-request-method", "POST")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    // Explicit headers are unioned with the safelisted set, lowercased + sorted.
    assert_eq!(
        header_value(&response, "access-control-allow-headers"),
        Some("accept,accept-language,content-language,content-type,x-custom")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn version_returns_engine_vllm_version() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(Request::builder().uri("/version").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(
        json,
        json!({
            "version": "test-vllm-version",
            "rust_frontend_version": vllm_build_info::version(),
        })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn kv_event_sources_reports_each_ready_engine() {
    let ready = vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse {
        data_parallel_rank: 1,
        kv_events_config: Some(
            vllm_engine_core_client::protocol::handshake::KvEventsConfig {
                enable_kv_cache_events: true,
                publisher: "zmq".to_string(),
                endpoint: "tcp://10.0.0.2:41233".to_string(),
                replay_endpoint: None,
                buffer_steps: 10_000,
                hwm: 100_000,
                max_queue_size: 100_000,
                topic: "kv".to_string(),
                frontend_endpoint: Some("ipc:///tmp/vllm-rs-i-kv0".to_string()),
            },
        ),
        ..default_ready_response()
    };
    let (mut app, _engine_task) = test_dev_mode_app_with_ready(ready).await;
    let response = app
        .call(
            Request::builder()
                .uri("/kv_event_sources")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(
        json,
        json!({
            "1": {
                "enable_kv_cache_events": true,
                "publisher": "zmq",
                "endpoint": "tcp://10.0.0.2:41233",
                "replay_endpoint": null,
                "buffer_steps": 10000,
                "hwm": 100000,
                "max_queue_size": 100000,
                "topic": "kv",
                "_frontend_endpoint": null,
            }
        })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn server_info_endpoint_is_dev_mode_only() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(
            Request::builder()
                .uri("/server_info")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn load_lora_adapter_registers_model_and_forwards_lora_request() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");
            assert_eq!(array[2], Value::from("add_lora"));

            let args = array[3].as_array().expect("utility args");
            let lora = args[0].as_array().expect("lora request tuple");
            assert_eq!(lora[0], Value::from("adapter-a"));
            assert_eq!(lora[1], Value::from(1));
            assert_eq!(lora[2], Value::from("org/adapter-a"));

            send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;

            let add = recv_engine_message(dealer).await;
            assert_eq!(add[0].as_ref(), &[0x00]);
            let request = decode_add_request(&add);
            assert_adapter_a_lora_request(&request);

            send_outputs(
                push,
                engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
            )
            .await;

            let add = recv_engine_message(dealer).await;
            assert_eq!(add[0].as_ref(), &[0x00]);
            let request = decode_add_request(&add);
            assert_adapter_a_lora_request(&request);

            send_outputs(
                push,
                engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
            )
            .await;

            let add = recv_engine_message(dealer).await;
            assert_eq!(add[0].as_ref(), &[0x00]);
            let request = decode_add_request(&add);
            assert_eq!(
                decode_prompt_token_ids(&request).as_deref(),
                Some(&[11, 22][..])
            );
            assert_adapter_a_lora_request(&request);

            send_outputs(
                push,
                engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
            )
            .await;

            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");
            assert_eq!(array[2], Value::from("remove_lora"));

            let args = array[3].as_array().expect("utility args");
            assert_eq!(args[0], Value::from(1));

            send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
        })
    })
    .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/load_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "lora_name": "adapter-a",
                        "lora_path": "org/adapter-a"
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let models = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    let body = to_bytes(models.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["data"][1]["id"], "adapter-a");

    // A loaded adapter is selectable but not listed among the valid aliases.
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "missing",
                        "prompt": "hello",
                        "max_tokens": 2
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    expect_test::expect![[r#"{"error":{"message":"The model `missing` does not exist. Valid aliases: Qwen/Qwen1.5-0.5B-Chat.","type":"NotFoundError","param":"model","code":404}}"#]].assert_eq(std::str::from_utf8(&body).expect("utf-8 body"));

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "adapter-a",
                        "prompt": "hello",
                        "max_tokens": 2
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "adapter-a",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "adapter-a",
                        "token_ids": [11, 22],
                        "stream": false,
                        "sampling_params": {
                            "max_tokens": 2
                        }
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/unload_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "lora_name": "adapter-a",
                        "lora_int_id": 1
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let models = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    let body = to_bytes(models.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["data"].as_array().expect("model data").len(), 1);

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "adapter-a",
                        "prompt": "hello",
                        "max_tokens": 2
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    // Unloading an adapter that is not loaded reports the adapter, not a model.
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/unload_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(json!({"lora_name": "adapter-a"}).to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    expect_test::expect![[r#"{"error":{"message":"LoRA adapter `adapter-a` is not loaded","type":"NotFoundError","param":null,"code":404}}"#]].assert_eq(std::str::from_utf8(&body).expect("utf-8 body"));

    drop(app);
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn server_info_endpoint_returns_not_found_without_snapshot() {
    let (mut app, _engine_task) = test_app_with_dev_mode(true).await;
    let response = app
        .call(
            Request::builder()
                .uri("/server_info")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unload_lora_adapter_succeeds_when_engine_already_evicted_it() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            for (method, result) in [("add_lora", true), ("remove_lora", false)] {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);

                let payload = decode_value(&utility[1]).expect("decode utility payload");
                let array = payload.as_array().expect("utility payload array");
                let call_id = array[1].as_u64().expect("call id");
                assert_eq!(array[2], Value::from(method));

                // The engine answers `false` for an adapter its LRU cache already evicted.
                send_outputs(push, utility_outputs(call_id, utility_result_value(result))).await;
            }
        })
    })
    .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/load_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "lora_name": "adapter-a",
                        "lora_path": "org/adapter-a"
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/unload_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(json!({ "lora_name": "adapter-a" }).to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let models = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    let body = to_bytes(models.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["data"].as_array().expect("model data").len(), 1);

    drop(app);
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn unload_lora_adapter_rejects_mismatched_lora_int_id() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");
            assert_eq!(array[2], Value::from("add_lora"));

            send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
        })
    })
    .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/load_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "lora_name": "adapter-a",
                        "lora_path": "org/adapter-a"
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/unload_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "lora_name": "adapter-a",
                        "lora_int_id": 99
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let models = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    let body = to_bytes(models.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["data"][1]["id"], "adapter-a");

    drop(app);
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn load_lora_adapter_rejects_engine_false_result() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");
            assert_eq!(array[2], Value::from("add_lora"));

            send_outputs(push, utility_outputs(call_id, utility_result_value(false))).await;
        })
    })
    .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/load_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "lora_name": "adapter-a",
                        "lora_path": "org/adapter-a"
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let models = app
        .call(Request::builder().uri("/v1/models").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    let body = to_bytes(models.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["data"].as_array().expect("model data").len(), 1);

    drop(app);
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn load_lora_adapter_inplace_does_not_reach_generate_requests() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            add_lora_script(true, |lora| {
                let lora: LoraRequest =
                    rmpv::ext::from_value(Value::Array(lora.to_vec())).expect("decode lora");
                assert!(lora.load_inplace, "the reload itself carries load_inplace");
            })(dealer, push)
            .await;

            let add = recv_engine_message(dealer).await;
            assert_eq!(add[0].as_ref(), &[0x00]);
            let request = decode_add_request(&add);
            // Reply before asserting, so a failure surfaces without waiting
            // for the HTTP call to time out.
            send_outputs(
                push,
                engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
            )
            .await;

            assert_adapter_a_lora_request(&request);
            assert!(
                !request.lora_request.as_ref().expect("lora request").load_inplace,
                "a generate request must not make the engine reload the adapter"
            );
        })
    })
    .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/load_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "lora_name": "adapter-a",
                        "lora_path": "org/adapter-a",
                        "load_inplace": true
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "adapter-a",
                        "prompt": "hello",
                        "max_tokens": 2
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    drop(app);
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn load_lora_adapter_rejects_base_model_name_collision() {
    let (mut app, engine_task) =
        test_admin_app_with_engine_script(|_, _| boxed_test_future(async move {})).await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/load_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "lora_name": "Qwen/Qwen1.5-0.5B-Chat",
                        "lora_path": "org/adapter-a"
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    drop(app);
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn http_metrics_record_list_models_requests() {
    let (mut app, _engine_task) = test_app().await;
    let before = METRICS.render().unwrap();

    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/v1/models")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    to_bytes(response.into_body(), usize::MAX).await.expect("read body");

    let after = METRICS.render().unwrap();
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"GET\",status=\"2xx\",handler=\"/v1/models\""),
        ),
        1.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_seconds_count",
            Some("method=\"GET\",handler=\"/v1/models\""),
        ),
        1.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_highr_seconds_count",
            None,
        ),
        1.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn request_metrics_use_served_model_name_label() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-served-model-metrics".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                // One chat, one completion and one Responses request.
                for _ in 0..3 {
                    let add = recv_engine_message(dealer).await;
                    let request = decode_add_request(&add);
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
    ));

    let client = EngineCoreClient::connect(
        EngineCoreClientConfig::new_single(handshake_address)
            .with_model_name("served-model-metrics")
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
    )
    .await
    .expect("connect client");
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()))
        .with_served_model_name("served-model-metrics");
    let mut app = build_router(Arc::new(AppState::new(
        vec![
            "served-model-metrics".to_string(),
            "served-model-alias".to_string(),
        ],
        chat,
    )));
    let before = METRICS.render().unwrap();

    // A failed render is not recorded: the fake renderer cannot render a
    // request chat template.
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "served-model-alias",
                        "messages": [{"role": "user", "content": "hello"}],
                        "chat_template": "{{ messages }}"
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    // Nor is a prompt over the context window, which the rendered prompt's
    // length check rejects.
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "served-model-alias",
                        "messages": [{
                            "role": "user",
                            "content": "x".repeat(DEFAULT_MOCK_MAX_MODEL_LEN as usize),
                        }],
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "served-model-alias",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "served-model-alias",
                        "prompt": "hello"
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();

    // Responses renders through the chat renderer, so it counts as `chat`.
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "served-model-alias",
                        "input": "hello"
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();

    let after = METRICS.render().unwrap();
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "vllm:request_success_total",
            Some("model_name=\"served-model-metrics\",engine=\"0\",finished_reason=\"stop\""),
        ),
        3.0
    );
    for (request_type, count) in [("chat", 2.0), ("completion", 1.0)] {
        assert_eq!(
            metric_delta(
                &before,
                &after,
                "vllm:request_render_duration_seconds_count",
                Some(&format!(
                    "model_name=\"served-model-metrics\",request_type=\"{request_type}\""
                )),
            ),
            count,
            "{request_type}"
        );
    }
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn wrong_model_returns_not_found() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "wrong-model",
                        "stream": true,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn skip_model_name_validation_serves_unknown_model_with_base_model() {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-skip-model-name",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let mut app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                skip_model_name_validation: true,
                ..Default::default()
            },
        ),
    ));

    let (status, json) = post_json(
        &mut app,
        "/v1/chat/completions",
        json!({
            "model": "wrong-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hello"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["model"], "Qwen/Qwen1.5-0.5B-Chat");

    let (status, json) = post_json(
        &mut app,
        "/tokenize",
        json!({"model": "wrong-model", "prompt": "hello"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");

    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_rejects_invalid_response_format() {
    let (mut app, _engine_task) = test_app().await;
    let (status, body) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": {"type": "not-a-format"},
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], 400);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn invalid_request_returns_openai_error() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "stream_options": {"include_usage": true},
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "BadRequestError");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_unconnected_data_parallel_rank_reports_connected_ranks() {
    let (chat, _engine_task) = test_chat_with_engine_outputs(
        EngineId::from_engine_index(3),
        default_stream_output_specs(),
    )
    .await;
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("X-data-parallel-rank", "0")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    expect_test::expect![[r#""engine-core error: data parallel rank 0 is not connected to this frontend; connected ranks: [3]""#]]
    .assert_eq(&json["error"]["message"].to_string());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_empty_allowed_token_ids_returns_openai_error() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hello"}],
                        "allowed_token_ids": []
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "BadRequestError");
    assert!(
        json["error"]["message"]
            .as_str()
            .expect("message string")
            .contains("allowed_token_ids should not be empty")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_chat_returns_json_response() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.starts_with("application/json"))
    );

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["object"], "chat.completion");
    assert_eq!(json["choices"][0]["message"]["role"], "assistant");
    assert_eq!(json["choices"][0]["message"]["content"], "hi");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["usage"]["prompt_tokens"], 22);
    assert_eq!(json["usage"]["completion_tokens"], 3);
    assert_eq!(json["usage"]["total_tokens"], 25);

    // Unset optional fields are serialized as explicit `null` on
    // non-streaming responses...
    let response_object = json.as_object().expect("response object");
    let choice = json["choices"][0].as_object().expect("choice object");
    let message = choice["message"].as_object().expect("message object");
    let usage = json["usage"].as_object().expect("usage object");
    for (object, key) in [
        (response_object, "service_tier"),
        (response_object, "system_fingerprint"),
        (response_object, "prompt_token_ids"),
        (response_object, "prompt_text"),
        (response_object, "kv_transfer_params"),
        (choice, "logprobs"),
        (choice, "stop_reason"),
        (choice, "token_ids"),
        (choice, "routed_experts"),
        (choice, "weight_versions"),
        (message, "refusal"),
        (message, "audio"),
        (message, "function_call"),
        (message, "reasoning"),
        // No reasoning parser is configured, so reasoning tokens are unknown.
        (usage, "completion_tokens_details"),
    ] {
        assert!(
            object.contains_key(key) && object[key].is_null(),
            "expected explicit null `{key}`: {json}"
        );
    }
    // ...except `tool_calls`, which Python pops from the payload when empty,
    // and the fields the OpenAI spec types as non-nullable.
    for (object, key) in [
        (message, "tool_calls"),
        (message, "annotations"),
        (usage, "prompt_tokens_details"),
    ] {
        assert!(!object.contains_key(key), "expected no `{key}`: {json}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn system_fingerprint_is_reported_on_the_last_message_like_python() {
    let mut lines = Vec::new();
    let cases = [
        ("/v1/chat/completions", false),
        ("/v1/completions", false),
        // `echo` with `max_tokens=0` streams the prompt on its own branch.
        ("/v1/completions", true),
    ];
    for (uri, prompt_only) in cases {
        for (stream, include_usage) in [(false, false), (true, false), (true, true)] {
            let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
                b"engine-openai-fingerprint",
                default_stream_output_specs(),
                Arc::new(FakeChatBackend::new()),
            )
            .await;
            let mut app = build_router(Arc::new(
                AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
                    .with_system_fingerprint(Some("vllm-0.33.0-c84c7d4f".to_string())),
            ));
            let mut body = json!({"stream": stream});
            if include_usage {
                body["stream_options"] = json!({"include_usage": true});
            }
            if uri == "/v1/chat/completions" {
                body["messages"] = json!([{"role": "user", "content": "hello"}]);
            } else {
                body["prompt"] = json!("hello");
            }
            if prompt_only {
                body["echo"] = json!(true);
                body["max_tokens"] = json!(0);
            }
            let response = app
                .call(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .expect("build request"),
                )
                .await
                .expect("call app");
            assert_eq!(response.status(), StatusCode::OK);
            let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
            engine_task.await.expect("mock engine task");

            // One entry per message: whether it carries the fingerprint, and
            // which kind of message it is.
            let messages = if stream {
                sse_json_payloads(std::str::from_utf8(&body).expect("utf8 body"))
            } else {
                vec![serde_json::from_slice(&body).expect("decode json")]
            };
            let summary = messages
                .iter()
                .map(|message| {
                    let kind = if message["choices"].as_array().is_some_and(Vec::is_empty) {
                        "usage"
                    } else if message["choices"][0]["finish_reason"].is_string() {
                        "finish"
                    } else {
                        "delta"
                    };
                    match message.get("system_fingerprint") {
                        Some(fingerprint) => format!("{kind}={fingerprint}"),
                        None => kind.to_string(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            lines.push(format!(
                "{uri} prompt_only={prompt_only} stream={stream} include_usage={include_usage}: {summary}"
            ));
        }
    }
    expect_test::expect![[r#"
        /v1/chat/completions prompt_only=false stream=false include_usage=false: finish="vllm-0.33.0-c84c7d4f"
        /v1/chat/completions prompt_only=false stream=true include_usage=false: delta delta delta finish="vllm-0.33.0-c84c7d4f"
        /v1/chat/completions prompt_only=false stream=true include_usage=true: delta delta delta finish usage="vllm-0.33.0-c84c7d4f"
        /v1/completions prompt_only=false stream=false include_usage=false: finish="vllm-0.33.0-c84c7d4f"
        /v1/completions prompt_only=false stream=true include_usage=false: delta delta delta finish="vllm-0.33.0-c84c7d4f"
        /v1/completions prompt_only=false stream=true include_usage=true: delta delta delta finish usage="vllm-0.33.0-c84c7d4f"
        /v1/completions prompt_only=true stream=false include_usage=false: finish="vllm-0.33.0-c84c7d4f"
        /v1/completions prompt_only=true stream=true include_usage=false: delta finish="vllm-0.33.0-c84c7d4f"
        /v1/completions prompt_only=true stream=true include_usage=true: delta finish usage="vllm-0.33.0-c84c7d4f""#]].assert_eq(&lines.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_return_prompt_text_reports_the_rendered_prompt() {
    for stream in [false, true] {
        let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
            Arc::new(FakeChatBackend::new()),
            |_| {},
        )
        .await;
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "stream": stream,
                            "messages": [{"role": "user", "content": "hello"}],
                            "return_prompt_text": true,
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");

        let prompt_texts = if stream {
            let text = String::from_utf8(body.to_vec()).expect("utf8 body");
            sse_json_payloads(&text)
                .into_iter()
                .map(|chunk| chunk.get("prompt_text").cloned())
                .collect::<Vec<_>>()
        } else {
            let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
            vec![json.get("prompt_text").cloned()]
        };
        // Streaming sends it on the first chunk only.
        let (first, rest) = prompt_texts.split_first().expect("response");
        assert_eq!(
            first,
            &Some(json!("user: hello\nassistant:")),
            "stream={stream}"
        );
        assert!(
            rest.iter().all(Option::is_none),
            "stream={stream}: {prompt_texts:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn openai_watermarking_defaults_and_opt_out_reach_engine_core() {
    for endpoint in ["/v1/chat/completions", "/v1/completions"] {
        for stream in [false, true] {
            // `null` and omission both request watermarking, like `true`.
            for (watermarking, expected) in [
                (None, true),
                (Some(json!(null)), true),
                (Some(json!(true)), true),
                (Some(json!(false)), false),
            ] {
                let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
                    Arc::new(FakeChatBackend::new()),
                    move |request| {
                        let params = request.sampling_params.as_ref().expect("sampling params");
                        assert_eq!(params.watermarking, expected);
                    },
                )
                .await;

                let mut body = json!({"stream": stream, "max_tokens": 2});
                if endpoint == "/v1/chat/completions" {
                    body["messages"] = json!([{"role": "user", "content": "hi"}]);
                } else {
                    body["prompt"] = json!("hi");
                }
                if let Some(watermarking) = watermarking {
                    body["watermarking"] = watermarking;
                }
                let response = app
                    .call(
                        Request::builder()
                            .method("POST")
                            .uri(endpoint)
                            .header("content-type", "application/json")
                            .body(Body::from(body.to_string()))
                            .expect("build request"),
                    )
                    .await
                    .expect("call app");
                assert_eq!(response.status(), StatusCode::OK);
                to_bytes(response.into_body(), usize::MAX).await.expect("drain response");
                engine_task.await.expect("mock engine task");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn openai_bad_words_reach_engine_core_as_token_ids() {
    for endpoint in ["/v1/chat/completions", "/v1/completions"] {
        let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
            Arc::new(FakeChatBackend::new()),
            |request| {
                let params = request.sampling_params.as_ref().expect("sampling params");
                let bad_words_token_ids =
                    params.bad_words_token_ids.as_ref().expect("bad words token ids");
                assert!(!bad_words_token_ids.is_empty());
            },
        )
        .await;

        let mut body = json!({"max_tokens": 2, "bad_words": ["blocked"]});
        if endpoint == "/v1/chat/completions" {
            body["messages"] = json!([{"role": "user", "content": "hi"}]);
        } else {
            body["prompt"] = json!("hi");
        }
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri(endpoint)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "{endpoint}");
        to_bytes(response.into_body(), usize::MAX).await.expect("drain response");
        engine_task.await.expect("mock engine task");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_structured_outputs_use_configured_backend() {
    use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;

    for backend in [
        StructuredOutputBackend::Xgrammar,
        StructuredOutputBackend::Guidance,
    ] {
        let chat_backend = Arc::new(FakeChatBackend::new().with_parser_selections(
            ParserSelection::Explicit("qwen3_coder".to_string()),
            ParserSelection::Auto,
        ));
        let (app, engine_task) = test_app_with_chat_and_engine_request_check(
            |llm| {
                let text = TextLlm::new(llm, chat_backend.clone())
                    .with_structured_outputs_backend(backend);
                ChatLlm::new(text, chat_backend)
            },
            move |request| {
                let params = request.sampling_params.as_ref().expect("sampling params");
                let structured_outputs =
                    params.structured_outputs.as_ref().expect("structured outputs");
                assert_eq!(structured_outputs.backend, backend);
                // Only xgrammar compiles the parser's grammar of the answer or a
                // call; other backends keep the request's own constraint.
                let constraint = &structured_outputs.params.constraint;
                match backend {
                    StructuredOutputBackend::Xgrammar => {
                        assert!(constraint.as_structural_tag().is_some(), "{constraint:?}");
                    }
                    _ => assert!(constraint.as_json().is_some(), "{constraint:?}"),
                }
            },
        )
        .await;

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "Qwen/Qwen1.5-0.5B-Chat",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 2,
                            "tools": [{
                                "type": "function",
                                "function": {
                                    "name": "lookup",
                                    "parameters": {"type": "object"},
                                    "strict": true,
                                },
                            }],
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {"name": "answer", "schema": {"type": "object"}},
                            },
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "{backend:?}");
        to_bytes(response.into_body(), usize::MAX).await.expect("drain response");
        engine_task.await.expect("mock engine task");
    }
}

/// A JSON schema xgrammar would enforce only in part is rejected with the same
/// error whether it stays on its own field (no tools) or a parser composes it
/// into the output grammar (with tools).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_rejects_unsupported_json_schema_composed_into_output_grammar() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-composed-schema-check",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new().with_parser_selections(
            ParserSelection::Explicit("qwen3_coder".to_string()),
            ParserSelection::Auto,
        )),
    )
    .await;
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let mut errors = Vec::new();
    for with_tools in [false, true] {
        let mut body = json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "array", "uniqueItems": true},
                },
            },
        });
        if with_tools {
            body["tools"] = json!([{
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}, "strict": true},
            }]);
        }
        let (status, json) = post_json(&mut app, "/v1/chat/completions", body).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "with_tools={with_tools}: {json}"
        );
        errors.push(json["error"].clone());
    }
    assert_eq!(errors[0], errors[1]);
    expect_test::expect![[r#"
        {
          "message": "invalid structured outputs params: The provided JSON schema contains features not supported by xgrammar.",
          "type": "BadRequestError",
          "param": "structured_outputs",
          "code": 400
        }"#]].assert_eq(&serde_json::to_string_pretty(&errors[0]).unwrap());
}

/// An answer constraint that must sit next to tool calls is a 400 when the
/// tool parser builds no tool-call grammar, instead of a grammar that admits
/// the answer alone and so excludes every call.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_rejects_answer_with_calls_without_tool_grammar() {
    let mut results = Vec::new();
    for tool_choice in [json!("auto"), json!("required")] {
        // A fresh app per case: the mock engine answers one request, so an
        // accepted request would leave the next one hanging.
        let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
            b"engine-answer-without-tool-grammar",
            default_stream_output_specs(),
            Arc::new(FakeChatBackend::new().with_parser_selections(
                ParserSelection::Explicit("internlm".to_string()),
                ParserSelection::Auto,
            )),
        )
        .await;
        let mut app = build_router(Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        )));
        let body = json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "tools": [{
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}},
            }],
            "tool_choice": tool_choice,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": {"type": "object"}},
            },
        });
        let (status, json) = post_json(&mut app, "/v1/chat/completions", body).await;
        results.push(format!("{tool_choice} -> {status} {json}"));
    }
    expect_test::expect![[r#"
        "auto" -> 400 Bad Request {"error":{"message":"failed to build output grammar: the tool parser builds no tool-call grammar, so `response_format` or `structured_outputs` cannot be combined with tool calls; set `tool_choice` to \"none\" or drop the constraint","type":"BadRequestError","param":null,"code":400}}
        "required" -> 400 Bad Request {"error":{"message":"failed to build output grammar: the tool parser builds no tool-call grammar, so `response_format` or `structured_outputs` cannot be combined with tool calls; set `tool_choice` to \"none\" or drop the constraint","type":"BadRequestError","param":null,"code":400}}"#]].assert_eq(&results.join("\n"));
}

/// `allowed_tools` restricts the calls the grammar admits to the allowed
/// subset, in both modes, while plain `required` admits every tool.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_allowed_tools_restrict_the_call_grammar() {
    let allowed = |mode| {
        json!({
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": mode,
                "tools": [{"type": "function", "function": {"name": "get_time"}}],
            },
        })
    };
    for (tool_choice, callable) in [
        (json!("required"), ["get_weather", "get_time"].as_slice()),
        (allowed("required"), ["get_time"].as_slice()),
        (allowed("auto"), ["get_time"].as_slice()),
    ] {
        let case = tool_choice.to_string();
        let chat_backend = Arc::new(FakeChatBackend::new().with_parser_selections(
            ParserSelection::Explicit("qwen3_coder".to_string()),
            ParserSelection::Auto,
        ));
        let (app, engine_task) = test_app_with_chat_and_engine_request_check(
            |llm| ChatLlm::new(TextLlm::new(llm, chat_backend.clone()), chat_backend),
            {
                let case = case.clone();
                move |request| {
                    let params = request.sampling_params.as_ref().expect("sampling params");
                    let structured_outputs =
                        params.structured_outputs.as_ref().expect("structured outputs");
                    let tag = structured_outputs
                        .params
                        .constraint
                        .as_structural_tag()
                        .expect("structural tag");
                    for name in ["get_weather", "get_time"] {
                        let grammar_name = format!("<function={name}>");
                        assert_eq!(
                            tag.contains(&grammar_name),
                            callable.contains(&name),
                            "{case}: {name} in {tag}"
                        );
                    }
                }
            },
        )
        .await;

        let tool = |name: &str| {
            json!({
                "type": "function",
                "function": {"name": name, "parameters": {"type": "object"}},
            })
        };
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "Qwen/Qwen1.5-0.5B-Chat",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 2,
                            "tools": [tool("get_weather"), tool("get_time")],
                            "tool_choice": tool_choice,
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "{case}");
        to_bytes(response.into_body(), usize::MAX).await.expect("drain response");
        engine_task.await.expect("mock engine task");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn openai_return_weight_versions_reports_spans_on_final_choice() {
    for endpoint in ["/v1/chat/completions", "/v1/completions"] {
        for stream in [false, true] {
            for opt_in in [false, true] {
                let ipc = IpcNamespace::new().expect("create ipc namespace");
                let handshake_address = ipc.handshake_endpoint();
                let engine_task = MockEngineTask::new(spawn_mock_engine_task(
                    handshake_address.clone(),
                    b"engine-openai-weight-versions".to_vec(),
                    |dealer, push| {
                        boxed_test_future(async move {
                            let add = recv_engine_message(dealer).await;
                            let request: EngineCoreRequest =
                                rmp_serde::from_slice(&add[1]).expect("decode request");
                            // The weights change from `v1` to `v2` before the last token.
                            for (token_id, version, finish_reason) in [
                                (b'h', "v1", None),
                                (b'i', "v1", None),
                                (b'!', "v2", Some(EngineCoreFinishReason::Length)),
                            ] {
                                send_outputs(
                                    push,
                                    RequestBatchOutputs {
                                        outputs: vec![request_output(
                                            &request.request_id,
                                            vec![token_id as u32],
                                            finish_reason,
                                        )],
                                        weight_version: Some(version.into()),
                                        ..Default::default()
                                    }
                                    .into(),
                                )
                                .await;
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
                    test_llm(client),
                    Arc::new(FakeChatBackend::new()),
                );
                let mut app = build_router(Arc::new(AppState::new(
                    vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
                    chat,
                )));

                let mut body = json!({
                    "stream": stream,
                    "max_tokens": 3,
                    "return_weight_versions": opt_in,
                });
                if endpoint == "/v1/chat/completions" {
                    body["messages"] = json!([{"role": "user", "content": "hi"}]);
                } else {
                    body["prompt"] = json!("hi");
                }
                let response = app
                    .call(
                        Request::builder()
                            .method("POST")
                            .uri(endpoint)
                            .header("content-type", "application/json")
                            .body(Body::from(body.to_string()))
                            .expect("build request"),
                    )
                    .await
                    .expect("call app");
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
                engine_task.await.expect("mock engine task");
                let text = String::from_utf8(bytes.to_vec()).expect("utf8 body");

                let expected = json!([
                    {"version": "v1", "start": 0, "end": 2},
                    {"version": "v2", "start": 2, "end": 3},
                ]);
                let case = format!("{endpoint} stream={stream} opt_in={opt_in}: {text}");
                if stream {
                    // Only the final chunk carries the spans, covering the whole output.
                    let choices: Vec<_> = sse_json_payloads(&text)
                        .into_iter()
                        .flat_map(|chunk| chunk["choices"].as_array().cloned().unwrap_or_default())
                        .collect();
                    let (finished, unfinished): (Vec<_>, Vec<_>) =
                        choices.iter().partition(|choice| !choice["finish_reason"].is_null());
                    assert_eq!(finished.len(), 1, "{case}");
                    let expected = opt_in.then_some(&expected);
                    assert_eq!(finished[0].get("weight_versions"), expected, "{case}");
                    for choice in unfinished {
                        assert_eq!(choice.get("weight_versions"), None, "{case}");
                    }
                } else {
                    let json: serde_json::Value = serde_json::from_str(&text).expect("json body");
                    let spans = &json["choices"][0]["weight_versions"];
                    let expected = if opt_in { expected } else { json!(null) };
                    assert_eq!(spans, &expected, "{case}");
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn openai_non_stream_returns_routed_experts_cut_at_stop_string() {
    use base64::Engine as _;

    for endpoint in ["/v1/chat/completions", "/v1/completions"] {
        let ipc = IpcNamespace::new().expect("create ipc namespace");
        let handshake_address = ipc.handshake_endpoint();
        let engine_task = MockEngineTask::new(spawn_mock_engine_task(
            handshake_address.clone(),
            b"engine-openai-routed-experts".to_vec(),
            |dealer, push| {
                boxed_test_future(async move {
                    let add = recv_engine_message(dealer).await;
                    let request: EngineCoreRequest =
                        rmp_serde::from_slice(&add[1]).expect("decode request");
                    let params = request.sampling_params.as_ref().expect("sampling params");
                    assert_eq!(params.routed_experts_prompt_start, 1);
                    // One `[layer, top_k] = [1, 2]` row per token, plus a
                    // leading prompt row on the first output. The stop string
                    // `!` ends the request locally inside the last output, so
                    // the row of the trailing `x` is cut.
                    for (token_ids, rows) in
                        [(&b"h"[..], &[0, b'h'][..]), (b"i", b"i"), (b"!x", b"!x")]
                    {
                        let mut output = request_output(
                            &request.request_id,
                            token_ids.iter().map(|&token| token as u32).collect(),
                            None,
                        );
                        output.routed_experts = Some(Box::new(WireNdArray::from_raw(
                            TensorDtype::U8,
                            vec![rows.len(), 1, 2],
                            rows.iter().flat_map(|&row| [row, 7]).collect(),
                        )));
                        send_outputs(
                            push,
                            RequestBatchOutputs {
                                outputs: vec![output],
                                ..Default::default()
                            }
                            .into(),
                        )
                        .await;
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
        let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
        let mut app = build_router(Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        )));

        let mut body = json!({
            "max_tokens": 8,
            "stop": ["!"],
            "routed_experts_prompt_start": 1,
        });
        if endpoint == "/v1/chat/completions" {
            body["messages"] = json!([{"role": "user", "content": "hi"}]);
        } else {
            body["prompt"] = json!("hi");
        }
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri(endpoint)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "{endpoint}");
        let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");

        let encoded = json["choices"][0]["routed_experts"].as_str().expect("routed_experts");
        let npy = base64::engine::general_purpose::STANDARD.decode(encoded).expect("base64");
        let header = String::from_utf8_lossy(&npy[10..npy.len() - 8]);
        assert!(
            header.contains("'shape': (4, 1, 2)"),
            "{endpoint}: {header}"
        );
        assert_eq!(
            &npy[npy.len() - 8..],
            [0, 7, b'h', 7, b'i', 7, b'!', 7],
            "{endpoint}"
        );
    }
}

/// Like Python, the generate route ends the output at the token that
/// completes a stop string, with the routed-expert rows of the kept tokens,
/// although it returns token IDs only.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_stop_string_cuts_tokens_and_routed_experts() {
    use base64::Engine as _;

    for stream in [false, true] {
        let ipc = IpcNamespace::new().expect("create ipc namespace");
        let handshake_address = ipc.handshake_endpoint();
        let engine_task = MockEngineTask::new(spawn_mock_engine_task(
            handshake_address.clone(),
            b"engine-generate-stop-string".to_vec(),
            |dealer, push| {
                boxed_test_future(async move {
                    let add = recv_engine_message(dealer).await;
                    let request = decode_add_request(&add);
                    // One `[layer, top_k] = [1, 2]` row per token, plus a
                    // leading prompt row on the first output. The stop string
                    // `!` ends the request inside the last output, so the
                    // trailing `x` and its row are cut.
                    for (token_ids, rows) in
                        [(&b"h"[..], &[0, b'h'][..]), (b"i", b"i"), (b"!x", b"!x")]
                    {
                        let mut output = request_output(
                            &request.request_id,
                            bytes_to_token_ids(token_ids),
                            None,
                        );
                        output.routed_experts = Some(Box::new(WireNdArray::from_raw(
                            TensorDtype::U8,
                            vec![rows.len(), 1, 2],
                            rows.iter().flat_map(|&row| [row, 7]).collect(),
                        )));
                        send_outputs(
                            push,
                            RequestBatchOutputs {
                                outputs: vec![output],
                                ..Default::default()
                            }
                            .into(),
                        )
                        .await;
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
        let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
        let mut app = build_router_with_gates(
            Arc::new(AppState::new(
                vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
                chat,
            )),
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        );

        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/inference/v1/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "token_ids": [11, 22],
                            "stream": stream,
                            "sampling_params": {
                                "max_tokens": 8,
                                "stop": ["!"],
                                "routed_experts_prompt_start": 1
                            }
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "stream={stream}");
        let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let text = String::from_utf8(bytes.to_vec()).expect("utf8 body");

        let choices: Vec<serde_json::Value> = if stream {
            sse_json_payloads(&text)
                .into_iter()
                .flat_map(|chunk| chunk["choices"].as_array().cloned().unwrap_or_default())
                .collect()
        } else {
            let json: serde_json::Value = serde_json::from_str(&text).expect("json body");
            json["choices"].as_array().cloned().expect("choices")
        };
        let token_ids: Vec<u64> = choices
            .iter()
            .flat_map(|choice| choice["token_ids"].as_array().cloned().unwrap_or_default())
            .map(|token_id| token_id.as_u64().expect("token id"))
            .collect();
        assert_eq!(token_ids, b"hi!".map(u64::from), "stream={stream}: {text}");
        let last = choices.last().expect("final choice");
        assert_eq!(last["finish_reason"], "stop", "stream={stream}");
        assert_eq!(last["stop_reason"], "!", "stream={stream}");

        let encoded = last["routed_experts"].as_str().expect("routed_experts");
        let npy = base64::engine::general_purpose::STANDARD.decode(encoded).expect("base64");
        let header = String::from_utf8_lossy(&npy[10..npy.len() - 8]);
        assert!(
            header.contains("'shape': (4, 1, 2)"),
            "stream={stream}: {header}"
        );
        assert_eq!(
            &npy[npy.len() - 8..],
            [0, 7, b'h', 7, b'i', 7, b'!', 7],
            "stream={stream}"
        );
    }
}

/// Like Python, on an engine that writes auxiliary outputs to an object store,
/// the generate route returns each sample's object listing on its final
/// choice, or on the final chunk of its choice when streaming.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_returns_aux_objects_of_each_sample_on_final_choice() {
    for stream in [false, true] {
        let ipc = IpcNamespace::new().expect("create ipc namespace");
        let handshake_address = ipc.handshake_endpoint();
        let mut ready = default_ready_response();
        ready.writes_aux_objects = true;
        let engine_task = MockEngineTask::new(spawn_mock_engine_task_with_ready(
            handshake_address.clone(),
            b"engine-generate-aux-objects".to_vec(),
            ready,
            |dealer, push| {
                boxed_test_future(async move {
                    let mut request_ids = Vec::new();
                    for _ in 0..2 {
                        request_ids.push(
                            decode_add_request(&recv_engine_message(dealer).await).request_id,
                        );
                    }
                    for request_id in request_ids {
                        let mut terminal = request_output(
                            &request_id,
                            vec![b'i' as u32],
                            Some(EngineCoreFinishReason::Length),
                        );
                        terminal.aux_objects = Some(vec![AuxObject {
                            key: format!("job/{request_id}"),
                            start: 0,
                            end: 3,
                        }]);
                        let outputs = vec![
                            request_output(&request_id, vec![b'h' as u32], None),
                            terminal,
                        ];
                        for output in outputs {
                            send_outputs(
                                push,
                                RequestBatchOutputs {
                                    outputs: vec![output],
                                    ..Default::default()
                                }
                                .into(),
                            )
                            .await;
                        }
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
        let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
        let mut app = build_router_with_gates(
            Arc::new(AppState::new(
                vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
                chat,
            )),
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        );

        let (status, json) = post_json(
            &mut app,
            "/inference/v1/generate",
            json!({
                "request_id": "aux",
                "token_ids": [11, 22],
                "stream": stream,
                "sampling_params": {"n": 2, "max_tokens": 2}
            }),
        )
        .await;
        // Checked first: an unexpected error leaves the engine waiting for samples.
        assert_eq!(status, StatusCode::OK, "stream={stream}: {json}");
        engine_task.await.expect("mock engine task");

        let choices: Vec<serde_json::Value> = if stream {
            sse_json_payloads(json["raw"].as_str().expect("SSE body"))
                .into_iter()
                .flat_map(|chunk| chunk["choices"].as_array().cloned().unwrap_or_default())
                .collect()
        } else {
            json["choices"].as_array().cloned().expect("choices")
        };
        for index in 0..2 {
            let choice_aux_objects = choices
                .iter()
                .filter(|choice| choice["index"] == json!(index))
                .map(|choice| choice.get("aux_objects").cloned())
                .collect::<Vec<_>>();
            let listing = json!([[format!("job/{index}_generate-tokens-aux"), 0, 3]]);
            let expected = if stream {
                vec![None, Some(listing)]
            } else {
                vec![Some(listing)]
            };
            assert_eq!(choice_aux_objects, expected, "stream={stream}: {json}");
        }
    }
}

/// Like Python, an engine that writes auxiliary outputs to an object store
/// rejects stop strings, which would finish a request before its terminal
/// output lists the objects; stop token IDs and the OpenAI routes stay
/// accepted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_rejects_stop_strings_on_an_engine_that_writes_aux_objects() {
    let generate = |sampling_params: serde_json::Value| {
        (
            "/inference/v1/generate",
            json!({"token_ids": [11, 22], "sampling_params": sampling_params}),
        )
    };
    for (case, writes_aux_objects, (uri, request), expected) in [
        (
            "stop string",
            true,
            generate(json!({"stop": "!"})),
            StatusCode::BAD_REQUEST,
        ),
        (
            "stop list",
            true,
            generate(json!({"stop": ["!", "?"]})),
            StatusCode::BAD_REQUEST,
        ),
        (
            "empty stop list",
            true,
            generate(json!({"stop": []})),
            StatusCode::OK,
        ),
        (
            "stop token IDs",
            true,
            generate(json!({"stop_token_ids": [33]})),
            StatusCode::OK,
        ),
        (
            "inline outputs",
            false,
            generate(json!({"stop": ["!"]})),
            StatusCode::OK,
        ),
        // Like Python, which checks the model before the engine sees the
        // stop strings.
        (
            "unknown model",
            true,
            (
                "/inference/v1/generate",
                json!({"model": "unknown", "token_ids": [11, 22], "sampling_params": {"stop": ["!"]}}),
            ),
            StatusCode::NOT_FOUND,
        ),
        (
            "completions",
            true,
            (
                "/v1/completions",
                json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "hello", "stop": ["!"]}),
            ),
            StatusCode::OK,
        ),
    ] {
        let mut ready = default_ready_response();
        ready.writes_aux_objects = writes_aux_objects;
        let (chat, engine_task) = test_models_with_ready_engine_outputs_and_backend(
            format!("engine-generate-aux-objects-stop-{case}").into_bytes(),
            ready,
            |request_id| engine_outputs_for_request(request_id, default_stream_output_specs()),
            |_| {},
            Arc::new(FakeChatBackend::new()),
        )
        .await;
        let mut app = build_router_with_gates(
            Arc::new(AppState::new(
                vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
                chat,
            )),
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        );

        let (status, json) = post_json(&mut app, uri, request).await;

        assert_eq!(status, expected, "{case}: {json}");
        if expected == StatusCode::OK {
            engine_task.finish().await;
        } else if expected == StatusCode::BAD_REQUEST {
            assert_eq!(json["error"]["param"], "stop", "{case}");
            assert_eq!(
                json["error"]["message"],
                "An engine with AuxOutputConfig.object_key_prefix set does not support stop strings; use stop_token_ids.",
                "{case}"
            );
        }
    }
}

/// Like Python's `output_mode="text"`, the generate route returns the decoded
/// text next to every generated token ID: the matched stop string is left out
/// of the text, text that may begin it is held back while streaming, and
/// logprobs carry decoded token strings with `bytes`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_text_output_mode_returns_text_cut_at_stop_string() {
    for stream in [false, true] {
        let ipc = IpcNamespace::new().expect("create ipc namespace");
        let handshake_address = ipc.handshake_endpoint();
        let engine_task = MockEngineTask::new(spawn_mock_engine_task(
            handshake_address.clone(),
            b"engine-generate-text-output-mode".to_vec(),
            |dealer, push| {
                boxed_test_future(async move {
                    let add = recv_engine_message(dealer).await;
                    let request = decode_add_request(&add);
                    // The stop string `i!` ends the request inside the last
                    // output, so the trailing `x` is cut.
                    for token_ids in [&b"h"[..], b"i", b"!x"] {
                        let token_ids = bytes_to_token_ids(token_ids);
                        let logprobs = sample_logprobs_for_tokens(&token_ids);
                        send_outputs(
                            push,
                            RequestBatchOutputs {
                                outputs: vec![request_output_with_logprobs(
                                    &request.request_id,
                                    token_ids,
                                    None,
                                    None,
                                    Some(logprobs),
                                    None,
                                )],
                                ..Default::default()
                            }
                            .into(),
                        )
                        .await;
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
        let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
        let mut app = build_router_with_gates(
            Arc::new(AppState::new(
                vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
                chat,
            )),
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        );

        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/inference/v1/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "token_ids": [11, 22],
                            "stream": stream,
                            "output_mode": "text",
                            "sampling_params": {
                                "max_tokens": 8,
                                "stop": ["i!"],
                                "logprobs": 1
                            }
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "stream={stream}");
        let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let body = String::from_utf8(bytes.to_vec()).expect("utf8 body");

        let responses: Vec<serde_json::Value> = if stream {
            sse_json_payloads(&body)
        } else {
            vec![serde_json::from_str(&body).expect("json body")]
        };
        assert!(
            responses.iter().all(|response| response["output_mode"] == "text"),
            "stream={stream}: {body}"
        );
        let choices: Vec<&serde_json::Value> = responses
            .iter()
            .flat_map(|response| response["choices"].as_array().into_iter().flatten())
            .collect();
        let texts: Vec<&str> =
            choices.iter().map(|choice| choice["text"].as_str().expect("text")).collect();
        let token_ids: Vec<u64> = choices
            .iter()
            .flat_map(|choice| choice["token_ids"].as_array().cloned().unwrap_or_default())
            .map(|token_id| token_id.as_u64().expect("token id"))
            .collect();
        let logprob_tokens: Vec<(&str, &serde_json::Value)> = choices
            .iter()
            .flat_map(|choice| choice["logprobs"]["content"].as_array().into_iter().flatten())
            .map(|content| (content["token"].as_str().expect("token"), &content["bytes"]))
            .collect();

        // Streaming holds `h` back until `hi` can no longer begin `i!`.
        let expected_texts: &[&str] = if stream { &["", "h", ""] } else { &["h"] };
        assert_eq!(texts, expected_texts, "stream={stream}: {body}");
        assert_eq!(token_ids, b"hi!".map(u64::from), "stream={stream}");
        assert_eq!(
            logprob_tokens,
            [
                ("h", &json!([b'h'])),
                ("i", &json!([b'i'])),
                ("!", &json!([b'!'])),
            ],
            "stream={stream}"
        );
        let last = choices.last().expect("final choice");
        let last_content = last["logprobs"]["content"].as_array().and_then(|c| c.last());
        // Every candidate the engine returned, with no cut.
        assert_eq!(
            last_content.map(|content| &content["top_logprobs"]),
            Some(&json!([
                {"token": "!", "logprob": widened(-0.1), "bytes": [b'!']},
                {"token": "\"", "logprob": widened(-0.2), "bytes": [b'"']},
            ])),
            "stream={stream}"
        );
        assert_eq!(last["finish_reason"], "stop", "stream={stream}");
        assert_eq!(last["stop_reason"], "i!", "stream={stream}");
    }
}

/// Like Python, `output_mode="text"` needs a tokenizer and detokenized output.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_text_output_mode_rejects_missing_tokenizer_and_detokenize_false() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-generate-text-output-mode-rejects",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::without_tokenizer()),
    )
    .await;
    let mut app = build_router_with_gates(
        Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        )),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );

    let mut errors = Vec::new();
    for sampling_params in [json!({}), json!({"detokenize": false})] {
        let (status, json) = post_json(
            &mut app,
            "/inference/v1/generate",
            json!({
                "token_ids": [11, 22],
                "output_mode": "text",
                "sampling_params": sampling_params,
            }),
        )
        .await;
        errors.push(format!("{status}: {}", json["error"]["message"]));
    }
    expect_test::expect![[r#"
        [
            "400 Bad Request: \"output_mode='text' requires a tokenizer, but this server does not load one (--skip-tokenizer-init). Send the request to a server that loads a tokenizer, or use output_mode='tokens'.\"",
            "400 Bad Request: \"output_mode='text' requires sampling_params.detokenize to be true\"",
        ]
    "#]].assert_debug_eq(&errors);
}

/// Stop strings are matched on decoded text, so a server without a tokenizer
/// must reject them rather than silently never apply them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_rejects_stop_strings_without_tokenizer() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-generate-rejects-stop-without-tokenizer",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::without_tokenizer()),
    )
    .await;
    let mut app = build_router_with_gates(
        Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        )),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );

    let (status, json) = post_json(
        &mut app,
        "/inference/v1/generate",
        json!({
            "token_ids": [11, 22],
            "sampling_params": {"stop": ["never"]},
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(
        json["error"]["message"].as_str().unwrap().contains("stop strings"),
        "unexpected error: {json}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_generation_config_overrides_reach_engine() {
    let backend = FakeChatBackend {
        sampling_hints: vllm_text::SamplingHints {
            default_temperature: Some(0.25),
            default_max_tokens: Some(vllm_text::DefaultMaxTokens::Cap(5)),
            ..Default::default()
        },
        ..FakeChatBackend::new()
    };
    let engine_values = Arc::new(std::sync::Mutex::new(None));
    let (app, engine_task) = test_app_with_backend_and_engine_request_check(Arc::new(backend), {
        let engine_values = Arc::clone(&engine_values);
        move |request| {
            let params = request.sampling_params.as_ref().expect("sampling params");
            *engine_values.lock().unwrap() = Some((params.temperature, params.max_tokens));
        }
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 50
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    // The default fills the omitted temperature; the cap lowers the client's
    // `max_tokens: 50`.
    assert_eq!(*engine_values.lock().unwrap(), Some((0.25, 5)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn skip_special_tokens_defaults_to_generation_config() {
    let model = "Qwen/Qwen1.5-0.5B-Chat";
    let routes = [
        (
            "/v1/chat/completions",
            json!({"model": model, "messages": [{"role": "user", "content": "hello"}]}),
            "",
            "/choices/0/message/content",
        ),
        (
            "/v1/completions",
            json!({"model": model, "prompt": "hello"}),
            "",
            "/choices/0/text",
        ),
        (
            "/v1/responses",
            json!({"model": model, "input": "hello"}),
            "",
            "/output/0/content/0/text",
        ),
        (
            "/inference/v1/generate",
            json!({"token_ids": [11, 22], "output_mode": "text", "sampling_params": {}}),
            "/sampling_params",
            "/choices/0/text",
        ),
    ];
    let mut contents = Vec::new();
    for (route, body, params, text) in &routes {
        for (model_default, request_value) in [
            (None, None),
            (Some(false), None),
            (Some(false), Some(json!(null))),
            (Some(false), Some(json!(true))),
            (Some(true), Some(json!(false))),
        ] {
            let backend = FakeChatBackend {
                sampling_hints: vllm_text::SamplingHints {
                    default_skip_special_tokens: model_default,
                    ..Default::default()
                },
                ..FakeChatBackend::new()
            };
            let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
                b"engine-skip-special-tokens",
                vec![(
                    vec![FAKE_BOS_TOKEN_ID, b'h' as u32, b'i' as u32, b'!' as u32],
                    Some(EngineCoreFinishReason::Stop),
                )],
                Arc::new(backend),
            )
            .await;
            let mut app = build_router_with_gates(
                Arc::new(AppState::new(vec![model.to_string()], chat)),
                RouteGates {
                    scale_out: true,
                    ..RouteGates::default()
                },
            );
            let mut body = body.clone();
            if let Some(value) = &request_value {
                body.pointer_mut(params).expect("params object")["skip_special_tokens"] =
                    value.clone();
            }
            let (status, json) = post_json(&mut app, route, body).await;
            engine_task.await.expect("mock engine task");
            contents.push(format!(
                "{route}: model {model_default:?}, request {} -> {status}: {}",
                request_value.map_or("omitted".to_string(), |value| value.to_string()),
                json.pointer(text).unwrap_or(&json)
            ));
        }
    }
    expect_test::expect![[r#"
        [
            "/v1/chat/completions: model None, request omitted -> 200 OK: \"hi\"",
            "/v1/chat/completions: model Some(false), request omitted -> 200 OK: \"<bos>hi\"",
            "/v1/chat/completions: model Some(false), request null -> 200 OK: \"<bos>hi\"",
            "/v1/chat/completions: model Some(false), request true -> 200 OK: \"hi\"",
            "/v1/chat/completions: model Some(true), request false -> 200 OK: \"<bos>hi\"",
            "/v1/completions: model None, request omitted -> 200 OK: \"hi\"",
            "/v1/completions: model Some(false), request omitted -> 200 OK: \"<bos>hi\"",
            "/v1/completions: model Some(false), request null -> 200 OK: \"<bos>hi\"",
            "/v1/completions: model Some(false), request true -> 200 OK: \"hi\"",
            "/v1/completions: model Some(true), request false -> 200 OK: \"<bos>hi\"",
            "/v1/responses: model None, request omitted -> 200 OK: \"hi\"",
            "/v1/responses: model Some(false), request omitted -> 200 OK: \"<bos>hi\"",
            "/v1/responses: model Some(false), request null -> 200 OK: \"<bos>hi\"",
            "/v1/responses: model Some(false), request true -> 200 OK: \"hi\"",
            "/v1/responses: model Some(true), request false -> 200 OK: \"<bos>hi\"",
            "/inference/v1/generate: model None, request omitted -> 200 OK: \"hi\"",
            "/inference/v1/generate: model Some(false), request omitted -> 200 OK: \"<bos>hi\"",
            "/inference/v1/generate: model Some(false), request null -> 200 OK: \"<bos>hi\"",
            "/inference/v1/generate: model Some(false), request true -> 200 OK: \"hi\"",
            "/inference/v1/generate: model Some(true), request false -> 200 OK: \"<bos>hi\"",
        ]
    "#]]
    .assert_debug_eq(&contents);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_chat_retries_image_url_before_sending_mm_features() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::routing::get;
    use base64::Engine as _;

    let attempts = Arc::new(AtomicUsize::new(0));
    let media = axum::Router::new().route(
        "/image.png",
        get({
            let attempts = Arc::clone(&attempts);
            async move || {
                if attempts.fetch_add(1, Ordering::Relaxed) == 0 {
                    return (StatusCode::SERVICE_UNAVAILABLE, Vec::new());
                }
                let png = base64::engine::general_purpose::STANDARD
                    .decode(TINY_PNG_DATA_URI.split_once(',').unwrap().1)
                    .unwrap();
                (StatusCode::OK, png)
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/image.png", listener.local_addr().unwrap());
    let origin = tokio::spawn(async move { axum::serve(listener, media).await.unwrap() });

    let (app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info_with_options(
                Default::default(),
                Default::default(),
                &vllm_chat::multimodal::MediaAccess {
                    allowed_domains: Some(vec!["127.0.0.1".to_string()]),
                    fetch_max_retries: 1,
                    ..Default::default()
                },
            ),
        )),
        |request| {
            let prompt_token_ids = decode_prompt_token_ids(request).expect("prompt token ids");
            assert!(prompt_token_ids.contains(&151655));

            let features = request.mm_features.as_ref().expect("multimodal features");
            assert_eq!(features.len(), 1);
            assert_eq!(features[0].modality.as_str(), "image");
            assert_eq!(features[0].identifier, "uuid:image-1");
            assert_eq!(features[0].mm_hash.as_deref(), Some("uuid:image-1"));
            assert!(features[0].mm_position.length > 0);
            assert!(features[0].mm_position.is_embed.is_some());

            let data = features[0].data.as_ref().expect("feature data");
            assert!(data.contains_key("pixel_values"));
            assert!(data.contains_key("image_grid_thw"));
        },
    )
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "return_prompt_text": true,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe "},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": url,
                                        "detail": "original"
                                    },
                                    "uuid": "image-1"
                                }
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    origin.abort();
    assert_eq!(attempts.load(Ordering::Relaxed), 2);
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["object"], "chat.completion");
    // The rendered prompt, before the image placeholder is expanded.
    assert_eq!(
        json["prompt_text"],
        json!("user: describe <|image_pad|>\nassistant:")
    );
    assert_eq!(json["choices"][0]["message"]["content"], "hi");
}

const TINY_PNG_DATA_URI: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

fn multimodal_render_app() -> axum::Router {
    multimodal_render_app_with_media_access(&Default::default())
}

fn multimodal_render_app_with_media_access(
    media_access: &vllm_chat::multimodal::MediaAccess,
) -> axum::Router {
    let backend = Arc::new(FakeChatBackend::with_multimodal_model_info(
        qwen_multimodal_model_info_with_options(
            Default::default(),
            Default::default(),
            media_access,
        ),
    ));
    build_render_router(Arc::new(RenderState {
        text: TextRequestProcessor::new(backend.clone(), u32::MAX),
        chat: ChatRequestProcessor::new(backend, Some(ModelDtype::BFloat16), None),
        ..test_render_state(None)
    }))
}

/// Startup options must affect rendered tensors and placeholders.
#[tokio::test]
async fn render_startup_mm_processor_kwargs_control_engine_features() {
    let mut features = Vec::new();
    for pixels in [12544, 3136] {
        let kwargs = serde_json::from_value(json!({
            "min_pixels": 3136,
            "max_pixels": 12544,
            "images_kwargs": {"min_pixels": pixels, "max_pixels": pixels},
        }))
        .unwrap();
        let backend = Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info_with_options(
                Default::default(),
                kwargs,
                &Default::default(),
            ),
        ));
        let mut app = build_render_router(Arc::new(RenderState {
            text: TextRequestProcessor::new(backend.clone(), u32::MAX),
            chat: ChatRequestProcessor::new(backend, Some(ModelDtype::BFloat16), None),
            ..test_render_state(None)
        }));
        let (status, result) = post_json(&mut app, "/v1/chat/completions/render", json!({
            "model": "render-model",
            "messages": [{"role": "user", "content": [{
                "type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}, "uuid": "same-image",
            }]}],
        })).await;
        assert_eq!(status, StatusCode::OK, "{result}");
        features.push(result["features"].clone());
    }
    let lengths: Vec<_> = features
        .iter()
        .map(|feature| feature["mm_placeholders"]["image"][0]["length"].as_u64().unwrap())
        .collect();
    expect_test::expect![[r#"
        [
            16,
            4,
        ]
    "#]]
    .assert_debug_eq(&lengths);
    assert_ne!(features[0]["kwargs_data"], features[1]["kwargs_data"]);
}

/// A chat render request for one image at `url`.
fn render_image_request(url: &str) -> serde_json::Value {
    json!({
        "model": "render-model",
        "messages": [{"role": "user", "content": [{
            "type": "image_url", "image_url": {"url": url}, "uuid": "image",
        }]}],
    })
}

/// A media URL whose host is off `--allowed-media-domains` is refused with
/// Python's 400 before its host is resolved or connected.
#[tokio::test]
async fn render_refuses_media_host_off_allowed_domains() {
    let mut app = multimodal_render_app_with_media_access(&vllm_chat::multimodal::MediaAccess {
        allowed_domains: Some(vec!["media.example".to_string()]),
        ..Default::default()
    });
    let (status, result) = post_json(
        &mut app,
        "/v1/chat/completions/render",
        render_image_request("http://blocked.invalid/a.png"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
    expect_test::expect!["media domain 'blocked.invalid' is not in the allow list"]
        .assert_eq(result["error"]["message"].as_str().unwrap());
}

/// A loopback media host is fetched only when `--allowed-media-domains`
/// lists it: without a list only public addresses are fetched.
#[tokio::test]
async fn render_fetches_loopback_media_host_only_when_listed() {
    use base64::Engine as _;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let png = base64::engine::general_purpose::STANDARD
        .decode(TINY_PNG_DATA_URI.split_once(',').unwrap().1)
        .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/a.png", listener.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let _ = stream.read(&mut [0; 4096]).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: image/png\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                png.len()
            );
            let _ = stream.write_all(head.as_bytes()).await;
            let _ = stream.write_all(&png).await;
        }
    });
    let render = async |app: &mut axum::Router, url: &str| {
        post_json(
            app,
            "/v1/chat/completions/render",
            render_image_request(url),
        )
        .await
    };

    let (status, result) = render(&mut multimodal_render_app(), &url).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");

    let mut app = multimodal_render_app_with_media_access(&vllm_chat::multimodal::MediaAccess {
        allowed_domains: Some(vec!["127.0.0.1".to_string()]),
        ..Default::default()
    });
    let (status, inline) = render(&mut app, TINY_PNG_DATA_URI).await;
    assert_eq!(status, StatusCode::OK, "{inline}");
    let (status, fetched) = render(&mut app, &url).await;
    assert_eq!(status, StatusCode::OK, "{fetched}");
    assert_eq!(fetched["features"], inline["features"]);
}

/// `file:` URLs are read only under `--allowed-local-media-path`: a file under
/// it renders as the same image sent inline, and one outside it is refused
/// with Python's 400.
#[tokio::test]
async fn render_reads_file_urls_only_under_allowed_local_media_path() {
    use base64::Engine as _;

    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().canonicalize().unwrap();
    let root = base.join("media");
    fs::create_dir(&root).unwrap();
    let png = base64::engine::general_purpose::STANDARD
        .decode(TINY_PNG_DATA_URI.split_once(',').unwrap().1)
        .unwrap();
    fs::write(root.join("a.png"), &png).unwrap();
    fs::write(base.join("outside.png"), &png).unwrap();
    let mut app = multimodal_render_app_with_media_access(&vllm_chat::multimodal::MediaAccess {
        allowed_local_media_path: Some(root.clone()),
        ..Default::default()
    });
    let mut render = async |url: &str| {
        post_json(
            &mut app,
            "/v1/chat/completions/render",
            render_image_request(url),
        )
        .await
    };

    let (status, inline) = render(TINY_PNG_DATA_URI).await;
    assert_eq!(status, StatusCode::OK, "{inline}");
    let local_url = format!("file://{}", root.join("a.png").display());
    let (status, local) = render(&local_url).await;
    assert_eq!(status, StatusCode::OK, "{local}");
    assert_eq!(local["features"], inline["features"]);

    let outside = format!("file://{}", base.join("outside.png").display());
    let (status, result) = render(&outside).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
    let message = result["error"]["message"].as_str().unwrap();
    expect_test::expect!["local media path is not allowed: <dir>/outside.png"]
        .assert_eq(&message.replace(&base.display().to_string(), "<dir>"));

    // Without the flag no local file is read.
    let (status, result) = post_json(
        &mut multimodal_render_app(),
        "/v1/chat/completions/render",
        render_image_request(&local_url),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{result}");
}

async fn render_image_chat(mm_payload: Option<&str>, uuid: Option<&str>) -> axum::body::Bytes {
    render_chat(
        json!([
            {"type": "text", "text": "describe "},
            {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}, "uuid": uuid}
        ]),
        mm_payload,
    )
    .await
}

async fn render_chat(content: serde_json::Value, mm_payload: Option<&str>) -> axum::body::Bytes {
    let mut body = json!({
        "model": "render-model",
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": 8
    });
    if let Some(mm_payload) = mm_payload {
        body["mm_payload"] = json!(mm_payload);
    }
    let response = multimodal_render_app()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions/render")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("build render request"),
        )
        .await
        .expect("call render app");
    assert_eq!(response.status(), StatusCode::OK);
    to_bytes(response.into_body(), usize::MAX).await.expect("read render response")
}

/// Render preprocesses images into Python-style `features`, which generate
/// turns back into the same engine features.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn render_chat_multimodal_features_can_be_submitted_to_generate_unchanged() {
    let render_body = render_image_chat(None, Some("image-1")).await;
    let render_json: serde_json::Value =
        serde_json::from_slice(&render_body).expect("decode render response");
    let features = &render_json["features"];
    assert_eq!(features["mm_hashes"], json!({"image": ["uuid:image-1"]}));
    assert!(
        features["kwargs_data"]["image"][0].is_string(),
        "{features}"
    );
    let placeholder = &features["mm_placeholders"]["image"][0];
    let token_ids: Vec<u32> =
        serde_json::from_value(render_json["token_ids"].clone()).expect("decode token IDs");
    let offset = placeholder["offset"].as_u64().unwrap() as usize;
    let length = placeholder["length"].as_u64().unwrap() as usize;
    assert!(length > 1, "placeholder is expanded");
    assert!(token_ids[offset..offset + length].iter().all(|&id| id == 151655));

    let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
        b"engine-render-generate-multimodal",
        |request_id| engine_outputs_for_request(request_id, default_stream_output_specs()),
        move |request| {
            assert_eq!(
                decode_prompt_token_ids(request).as_deref(),
                Some(token_ids.as_slice())
            );
            let features = request.mm_features.as_ref().expect("multimodal features");
            assert_eq!(features.len(), 1);
            assert_eq!(features[0].identifier, "uuid:image-1");
            assert_eq!(features[0].mm_position.offset, offset);
            assert_eq!(features[0].mm_position.length, length);
            assert!(features[0].mm_position.is_embed.is_some());
            let data = features[0].data.as_ref().expect("feature data");
            assert!(data.contains_key("pixel_values"));
            assert!(data.contains_key("image_grid_thw"));
        },
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
    )
    .await;
    let mut generate_app = build_router_with_gates(
        Arc::new(AppState::new(vec!["render-model".to_string()], chat)),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );
    let generate_response = generate_app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(render_body))
                .expect("build generate request"),
        )
        .await
        .expect("call generate app");

    assert_eq!(generate_response.status(), StatusCode::OK);
    engine_task.finish().await;
}

/// Render a chat with two images, `image-1` then `image-2`.
async fn render_two_image_chat() -> serde_json::Value {
    let body = render_chat(
        json!([
            {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}, "uuid": "image-1"},
            {"type": "text", "text": "then "},
            {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}, "uuid": "image-2"}
        ]),
        None,
    )
    .await;
    serde_json::from_slice(&body).expect("decode render response")
}

/// The render `features` of only the image at `index`.
fn render_image_feature(features: &serde_json::Value, index: usize) -> serde_json::Value {
    json!({
        "mm_hashes": {"image": [features["mm_hashes"]["image"][index]]},
        "mm_placeholders": {"image": [features["mm_placeholders"]["image"][index]]},
        "kwargs_data": {"image": [features["kwargs_data"]["image"][index]]},
    })
}

fn multimodal_generate_app(chat: ChatLlm) -> axum::Router {
    build_router_with_gates(
        Arc::new(AppState::new(vec!["render-model".to_string()], chat)),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    )
}

/// An earlier image sent as `features` with a new image in `content_parts`
/// gives the prompt and placeholders of rendering both images at once: only
/// the new image's placeholder, after the features range, is expanded.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_expands_content_parts_after_features() {
    let rendered = render_two_image_chat().await;
    let features = &rendered["features"];
    let expanded: Vec<u32> =
        serde_json::from_value(rendered["token_ids"].clone()).expect("decode token IDs");
    let new_image = &features["mm_placeholders"]["image"][1];
    let offset = new_image["offset"].as_u64().unwrap() as usize;
    let length = new_image["length"].as_u64().unwrap() as usize;
    let mut token_ids = expanded.clone();
    token_ids.splice(offset..offset + length, [151655]);

    let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
        b"engine-generate-features-with-content-parts",
        |request_id| engine_outputs_for_request(request_id, default_stream_output_specs()),
        move |request| {
            assert_eq!(
                decode_prompt_token_ids(request).as_deref(),
                Some(expanded.as_slice())
            );
            let features = request.mm_features.as_ref().expect("multimodal features");
            let identifiers: Vec<_> =
                features.iter().map(|feature| feature.identifier.as_str()).collect();
            assert_eq!(identifiers, ["uuid:image-1", "uuid:image-2"]);
            assert!(features.iter().all(|feature| feature.data.is_some()));
        },
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
    )
    .await;
    let (status, json) = post_json(
        &mut multimodal_generate_app(chat),
        "/inference/v1/generate",
        json!({
            "token_ids": token_ids,
            "features": render_image_feature(features, 0),
            "content_parts": [{"type": "image_url", "url": TINY_PNG_DATA_URI, "uuid": "image-2"}],
            "sampling_params": {},
            "return_token_ids": true,
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["prompt_token_ids"], rendered["token_ids"]);
    assert_eq!(json["mm_placeholders"], features["mm_placeholders"]);
    assert_eq!(json["mm_hashes"], features["mm_hashes"]);
    engine_task.finish().await;
}

/// With the SHM processor cache, an image prepared from raw media carries a
/// cache address instead of `pixel_values`. It still reaches an engine that
/// is no EC or KV consumer: only inline features face the encoder-input gate.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_content_parts_through_shm_cache_reach_a_non_consumer_engine() {
    let rendered: serde_json::Value =
        serde_json::from_slice(&render_image_chat(None, Some("image-1")).await)
            .expect("decode render response");
    let placeholder = &rendered["features"]["mm_placeholders"]["image"][0];
    let offset = placeholder["offset"].as_u64().unwrap() as usize;
    let length = placeholder["length"].as_u64().unwrap() as usize;
    let mut token_ids: Vec<u32> =
        serde_json::from_value(rendered["token_ids"].clone()).expect("decode token IDs");
    token_ids.splice(offset..offset + length, [151655]);

    let cache = Arc::new(
        MmProcessorShmCache::create(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            // Room for the image's 4.8 MB of `pixel_values`.
            data_buffer_size: 1 << 24,
            max_object_size: 1 << 23,
        })
        .expect("create shm cache"),
    );
    cache.set_n_readers(1);
    let (state, engine_task) = test_admin_state_with_mm_cache_and_engine_script(
        default_ready_response(),
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
        Some(cache),
        |state| state,
        |dealer, push| {
            boxed_test_future(async move {
                let request = decode_add_request(&recv_engine_message(dealer).await);
                let features = request.mm_features.as_ref().expect("multimodal features");
                assert_eq!(features.len(), 1);
                let data = features[0].data.as_ref().expect("feature data");
                assert!(data.contains_key("address"), "{:?}", data.keys());
                assert!(!features[0].is_metadata_only);
                let outputs =
                    engine_outputs_for_request(&request.request_id, default_stream_output_specs());
                send_outputs(push, outputs).await;
            })
        },
    )
    .await;

    let (status, json) = post_json(
        &mut build_router_with_gates(
            state,
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        ),
        "/inference/v1/generate",
        json!({
            "token_ids": token_ids,
            "content_parts": [{"type": "image_url", "url": TINY_PNG_DATA_URI, "uuid": "image-1"}],
            "sampling_params": {},
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.finish().await;
}

/// A `content_parts` placeholder before the last `features` range is left
/// unexpanded, so its image finds no placeholder: a 400, as in Python.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_rejects_content_parts_before_features() {
    let rendered = render_two_image_chat().await;
    let features = &rendered["features"];
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-generate-content-parts-before-features",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
    )
    .await;

    let (status, json) = post_json(
        &mut multimodal_generate_app(chat),
        "/inference/v1/generate",
        json!({
            "token_ids": rendered["token_ids"],
            "features": render_image_feature(features, 1),
            "content_parts": [{"type": "image_url", "url": TINY_PNG_DATA_URI}],
            "sampling_params": {},
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert_eq!(json["error"]["param"], "content_parts");
    let new_image = &features["mm_placeholders"]["image"][1];
    let end = new_image["offset"].as_u64().unwrap() + new_image["length"].as_u64().unwrap();
    let message = json["error"]["message"].as_str().unwrap();
    assert!(
        message.contains(&format!(
            "after the last preprocessed feature range, ending at offset {end}"
        )),
        "{message}"
    );
    assert!(message.contains("was not found"), "{message}");
}

/// `--limit-mm-per-prompt` counts the `features` and `content_parts` items of
/// one prompt together.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_limits_features_and_content_parts_together() {
    let rendered = render_two_image_chat().await;
    let features = &rendered["features"];
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-generate-mm-limit-features-content-parts",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info_with_limits(std::collections::HashMap::from([(
                vllm_chat::multimodal::MmModality::Image,
                vllm_chat::multimodal::MmLimitSpec::Count(1),
            )])),
        )),
    )
    .await;

    let (status, json) = post_json(
        &mut multimodal_generate_app(chat),
        "/inference/v1/generate",
        json!({
            "token_ids": rendered["token_ids"],
            "features": render_image_feature(features, 0),
            "content_parts": [{"type": "image_url", "url": TINY_PNG_DATA_URI}],
            "sampling_params": {},
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert_eq!(
        json["error"]["message"],
        "failed to resolve content_parts: At most 1 image(s) may be provided in one prompt."
    );
}

#[tokio::test]
async fn render_chat_mm_payload_none_returns_layout_only() {
    let render_json: serde_json::Value =
        serde_json::from_slice(&render_image_chat(Some("none"), Some("image-1")).await)
            .expect("decode json");

    let features = &render_json["features"];
    assert_eq!(features["mm_hashes"], json!({"image": ["uuid:image-1"]}));
    assert!(features["mm_placeholders"]["image"][0]["length"].as_u64().unwrap() > 1);
    assert_eq!(
        features.get("kwargs_data"),
        Some(&json!(null)),
        "{features}"
    );
    assert_eq!(
        features.get("mm_metadata"),
        Some(&json!(null)),
        "{features}"
    );
}

fn decode_feature_item(item: &serde_json::Value) -> MmKwargsItem {
    let bytes = BASE64.decode(item.as_str().expect("base64 item")).expect("base64");
    crate::mm_wire::decode_kwargs(&bytes).expect("kwargs item")
}

#[tokio::test]
async fn render_chat_mm_payload_metadata_returns_metadata_without_tensors() {
    let decode = |body: axum::body::Bytes| -> serde_json::Value {
        serde_json::from_slice(&body).expect("decode json")
    };
    let metadata = decode(render_image_chat(Some("metadata"), Some("image-1")).await);
    let tensors = decode(render_image_chat(Some("tensors"), Some("image-1")).await);

    let features = &metadata["features"];
    assert_eq!(
        features.get("kwargs_data"),
        Some(&json!(null)),
        "{features}"
    );
    for key in ["mm_hashes", "mm_placeholders", "mm_metadata"] {
        assert_eq!(features[key], tensors["features"][key], "{key}");
    }
    let item = decode_feature_item(&features["mm_metadata"]["image"][0]);
    assert_eq!(item.keys().collect::<Vec<_>>(), ["image_grid_thw"]);
    assert!(item["image_grid_thw"].field.keep_on_cpu());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_rejects_metadata_only_features_without_transfer_params() {
    let rendered: serde_json::Value =
        serde_json::from_slice(&render_image_chat(Some("metadata"), Some("image-1")).await)
            .expect("decode render response");
    // The same CPU-only item sent as `kwargs_data` has no encoder input either.
    let mut as_kwargs = rendered.clone();
    let features = &mut as_kwargs["features"];
    features["kwargs_data"] = features["mm_metadata"].take();
    let mut ready = default_ready_response();
    ready.allow_missing_mm_embeddings = true;
    let (chat, _engine_task) = test_models_with_ready_engine_outputs_and_backend(
        b"engine-generate-metadata-only-without-transfer",
        ready,
        |request_id| engine_outputs_for_request(request_id, default_stream_output_specs()),
        |_| {},
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
    )
    .await;
    let mut app = multimodal_generate_app(chat);

    // Like Python, only a JSON `true` requests remote prefill.
    for (rendered, kv_transfer_params) in [&rendered, &as_kwargs].into_iter().flat_map(|rendered| {
        [
            None,
            Some(json!({"do_remote_prefill": false})),
            Some(json!({"do_remote_prefill": "true"})),
        ]
        .map(|params| (rendered, params))
    }) {
        let mut request = rendered.clone();
        if let Some(kv_transfer_params) = kv_transfer_params {
            request["kv_transfer_params"] = kv_transfer_params;
        }
        let (status, json) = post_json(&mut app, "/inference/v1/generate", request).await;

        assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
        assert_eq!(json["error"]["param"], "ec_transfer_params");
        assert_eq!(
            json["error"]["message"],
            "metadata-only multimodal items require ec_transfer_params or kv_transfer_params with do_remote_prefill=true"
        );
    }
}

/// Remote prefill KV covers metadata-only items only on an engine that both
/// receives KV and accepts missing embeddings. An EC-only consumer accepts
/// missing embeddings but receives no KV; a language-model-only KV consumer
/// receives KV but does not accept missing embeddings.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_rejects_remote_prefill_metadata_only_features_without_a_multimodal_kv_consumer() {
    let mut rendered: serde_json::Value =
        serde_json::from_slice(&render_image_chat(Some("metadata"), Some("image-1")).await)
            .expect("decode render response");
    rendered["kv_transfer_params"] = json!({"do_remote_prefill": true});

    for (engine_id, allow_missing_mm_embeddings, is_kv_consumer) in [
        ("engine-generate-metadata-only-ec-consumer", true, false),
        (
            "engine-generate-metadata-only-text-kv-consumer",
            false,
            true,
        ),
        ("engine-generate-metadata-only-no-consumer", false, false),
    ] {
        let mut ready = default_ready_response();
        ready.allow_missing_mm_embeddings = allow_missing_mm_embeddings;
        ready.is_kv_consumer = is_kv_consumer;
        let (chat, _engine_task) = test_models_with_ready_engine_outputs_and_backend(
            engine_id.as_bytes().to_vec(),
            ready,
            |request_id| engine_outputs_for_request(request_id, default_stream_output_specs()),
            |_| {},
            Arc::new(FakeChatBackend::with_multimodal_model_info(
                qwen_multimodal_model_info(),
            )),
        )
        .await;

        let (status, json) = post_json(
            &mut multimodal_generate_app(chat),
            "/inference/v1/generate",
            rendered.clone(),
        )
        .await;

        let case = format!("{allow_missing_mm_embeddings} {is_kv_consumer}");
        assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: {json}");
        assert_eq!(json["error"]["param"], "kv_transfer_params", "{case}");
        assert_eq!(
            json["error"]["message"],
            "Metadata-only remote prefill requires a multimodal KV consumer.",
            "{case}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_accepts_metadata_only_features_with_remote_prefill_on_a_kv_consumer() {
    let mut rendered: serde_json::Value =
        serde_json::from_slice(&render_image_chat(Some("metadata"), Some("image-1")).await)
            .expect("decode render response");
    let kv_transfer_params = json!({"do_remote_prefill": true, "remote_block_ids": [1, 2]});
    rendered["kv_transfer_params"] = kv_transfer_params.clone();
    let mut ready = default_ready_response();
    ready.allow_missing_mm_embeddings = true;
    ready.is_kv_consumer = true;

    let (chat, engine_task) = test_models_with_ready_engine_outputs_and_backend(
        b"engine-generate-metadata-only-remote-prefill",
        ready,
        |request_id| engine_outputs_for_request(request_id, default_stream_output_specs()),
        move |request| {
            let features = request.mm_features.as_ref().expect("multimodal features");
            assert_eq!(features.len(), 1);
            assert!(features[0].is_metadata_only);
            let data = features[0].data.as_ref().expect("feature data");
            assert_eq!(data.keys().collect::<Vec<_>>(), ["image_grid_thw"]);
            let extra_args = request
                .sampling_params
                .as_ref()
                .and_then(|params| params.extra_args.as_ref())
                .expect("extra args");
            assert_eq!(extra_args["kv_transfer_params"], kv_transfer_params);
            assert!(!extra_args.contains_key("ec_transfer_params"));
        },
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
    )
    .await;

    let (status, json) = post_json(
        &mut multimodal_generate_app(chat),
        "/inference/v1/generate",
        rendered,
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_accepts_metadata_only_features_with_ec_transfer_params() {
    let mut rendered: serde_json::Value =
        serde_json::from_slice(&render_image_chat(Some("metadata"), Some("image-1")).await)
            .expect("decode render response");
    let ec_transfer_params = json!({"do_remote_encode": false});
    rendered["ec_transfer_params"] = ec_transfer_params.clone();
    let placeholder = rendered["features"]["mm_placeholders"]["image"][0].clone();
    // An EC consumer reports that it accepts features without encoder inputs.
    let mut ready = default_ready_response();
    ready.allow_missing_mm_embeddings = true;

    let (chat, engine_task) = test_models_with_ready_engine_outputs_and_backend(
        b"engine-generate-metadata-only-with-ec",
        ready,
        |request_id| engine_outputs_for_request(request_id, default_stream_output_specs()),
        move |request| {
            let features = request.mm_features.as_ref().expect("multimodal features");
            assert_eq!(features.len(), 1);
            assert_eq!(features[0].identifier, "uuid:image-1");
            assert_eq!(
                features[0].mm_position.offset as u64,
                placeholder["offset"].as_u64().unwrap()
            );
            assert!(features[0].is_metadata_only);
            let data = features[0].data.as_ref().expect("feature data");
            assert_eq!(data.keys().collect::<Vec<_>>(), ["image_grid_thw"]);
            let extra_args = request
                .sampling_params
                .as_ref()
                .and_then(|params| params.extra_args.as_ref())
                .expect("extra args");
            assert_eq!(extra_args["ec_transfer_params"], ec_transfer_params);
        },
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
    )
    .await;

    let (status, json) = post_json(
        &mut multimodal_generate_app(chat),
        "/inference/v1/generate",
        rendered,
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.finish().await;
}

/// A language-model-only decode server has no multimodal processor; on a
/// KV consumer it still takes items whose embeddings arrive by transfer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_accepts_remote_prefill_metadata_only_features_without_a_processor() {
    let mut rendered: serde_json::Value =
        serde_json::from_slice(&render_image_chat(Some("metadata"), Some("image-1")).await)
            .expect("decode render response");
    rendered["kv_transfer_params"] = json!({"do_remote_prefill": true});
    let mut ready = default_ready_response();
    ready.allow_missing_mm_embeddings = true;
    ready.is_kv_consumer = true;

    let (chat, engine_task) = test_models_with_ready_engine_outputs_and_backend(
        b"engine-generate-metadata-only-language-model-only",
        ready,
        |request_id| engine_outputs_for_request(request_id, default_stream_output_specs()),
        |request| {
            let features = request.mm_features.as_ref().expect("multimodal features");
            assert_eq!(features.len(), 1);
            assert!(features[0].is_metadata_only);
        },
        Arc::new(FakeChatBackend::new()),
    )
    .await;

    let (status, json) = post_json(
        &mut multimodal_generate_app(chat),
        "/inference/v1/generate",
        rendered,
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.finish().await;
}

/// Without a processor, an engine that does not accept missing embeddings
/// still rejects metadata-only features, even with EC transfer params.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn generate_rejects_metadata_only_features_without_a_processor_or_consumer_role() {
    let mut rendered: serde_json::Value =
        serde_json::from_slice(&render_image_chat(Some("metadata"), Some("image-1")).await)
            .expect("decode render response");
    rendered["ec_transfer_params"] = json!({"do_remote_encode": false});
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-generate-metadata-only-no-processor",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;

    let (status, json) = post_json(
        &mut multimodal_generate_app(chat),
        "/inference/v1/generate",
        rendered,
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert_eq!(json["error"]["param"], "features");
}

/// A client `uuid` spelled like another item's content hash gets a different
/// cache key, so it cannot hit that item's engine cache entries.
#[tokio::test]
async fn render_chat_mm_cache_keys_keep_uuids_apart_from_content_hashes() {
    let image_key = |body: axum::body::Bytes| {
        let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
        json["features"]["mm_hashes"]["image"][0]
            .as_str()
            .expect("image key")
            .to_owned()
    };

    let content_key = image_key(render_image_chat(Some("none"), None).await);
    let digest = content_key.strip_prefix("content:").expect("content-tagged key");
    let uuid_key = image_key(render_image_chat(Some("none"), Some(digest)).await);
    assert_eq!(uuid_key, format!("uuid:{digest}"));

    // A `uuid` that already carries a tag is tagged again, never trusted.
    let uuid_key = image_key(render_image_chat(Some("none"), Some(&content_key)).await);
    assert_eq!(uuid_key, format!("uuid:{content_key}"));
}

async fn test_shm_chat_app<F>(
    script: F,
) -> (
    axum::Router,
    Arc<vllm_chat::multimodal::MmProcessorCache>,
    MockEngineTask,
)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let cache = Arc::new(
        MmProcessorShmCache::create(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            data_buffer_size: 64 << 20,
            max_object_size: 16 << 20,
        })
        .expect("create shm cache"),
    );
    cache.set_n_readers(1);
    let (state, engine_task) = test_admin_state_with_mm_cache_and_engine_script(
        default_ready_response(),
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
        Some(cache.clone()),
        |state| state,
        script,
    )
    .await;
    let app = build_router_with_gates(
        state,
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );
    (app, cache, engine_task)
}

/// Render on the engine-backed server returns tensors even with the shm
/// processor cache: its handles are only readable by the engine's workers,
/// and nothing would consume them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn render_chat_bypasses_shm_processor_cache() {
    use base64::Engine as _;

    let (mut app, cache, engine_task) = test_shm_chat_app(|_, _| boxed_test_future(async {})).await;

    let (status, rendered) = post_json(
        &mut app,
        "/v1/chat/completions/render",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe "},
                {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}, "uuid": "image-1"}
            ]}],
            "max_completion_tokens": 8
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{rendered}");
    let kwargs_data = rendered["features"]["kwargs_data"]["image"][0]
        .as_str()
        .expect("kwargs_data string");
    let item = crate::mm_wire::decode_kwargs(
        &base64::engine::general_purpose::STANDARD.decode(kwargs_data).expect("base64"),
    )
    .expect("decode kwargs");
    assert!(item.contains_key("pixel_values"), "{:?}", item.keys());
    assert_eq!(
        cache.cached_len(),
        0,
        "render must not put into the shm cache"
    );
    engine_task.await.expect("mock engine task");
}

/// With the SHM processor cache enabled, a warm UUID-only `/v1/chat/completions`
/// request reuses the cached SHM address without fetching/decoding, while an
/// uncached UUID-only reference returns 400 without reaching the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_shm_cache_uuid_hit_reuses_address_and_miss_returns_400() {
    let metrics = vllm_metrics::Metrics::new();
    let (mut app, cache, engine_task) = test_shm_chat_app(|dealer, push| {
        boxed_test_future(async move {
            let mut first_data = None;
            for _ in 0..2 {
                let add = recv_engine_message(dealer).await;
                let req = decode_add_request(&add);
                let [feature] = req.mm_features.as_deref().expect("mm_features") else {
                    panic!("expected one mm feature");
                };
                assert_eq!(feature.mm_hash.as_deref(), Some("uuid:image-1"));
                let data = feature.data.as_ref().expect("feature data");
                match &first_data {
                    None => {
                        assert!(data.contains_key("address"));
                        assert!(data.contains_key("monotonic_id"));
                        assert!(data.contains_key("signature"));
                        first_data = Some(data.clone());
                    }
                    Some(prev) => assert_eq!(data, prev, "UUID-only hit must reuse SHM address"),
                }
                send_outputs(
                    push,
                    engine_outputs_for_request(&req.request_id, default_stream_output_specs()),
                )
                .await;
            }
        })
    })
    .await;
    cache.set_metrics(metrics.mm_cache.resolve("model", 0));

    let chat_req = |url: &str, uuid: &str| {
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "stream": false,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe "},
                {"type": "image_url", "image_url": {"url": url}, "uuid": uuid}
            ]}]
        })
    };

    let (status, body) = post_json(
        &mut app,
        "/v1/chat/completions",
        chat_req(TINY_PNG_DATA_URI, "image-1"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(cache.is_cached("uuid:image-1"));

    let (status, body) = post_json(&mut app, "/v1/chat/completions", chat_req("", "image-1")).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body) = post_json(
        &mut app,
        "/v1/chat/completions",
        chat_req("", "missing-uuid"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("Cache miss for image at index 0 but data is not provided."),
        "{body}"
    );
    // One query per prepared image: the probe that lets a UUID-only request
    // skip the fetch is not another one, nor is the rejected reference.
    let rendered = metrics.render().unwrap();
    assert_eq!(
        metric_value(
            &rendered,
            "vllm:mm_cache_queries_total",
            Some("engine=\"0\"")
        ),
        Some(2.0)
    );
    assert_eq!(
        metric_value(&rendered, "vllm:mm_cache_hits_total", Some("engine=\"0\"")),
        Some(1.0)
    );

    engine_task.await.expect("mock engine task");
}

/// A shm cache that holds one preprocessed `TINY_PNG_DATA_URI`, with an engine
/// script that runs `script` while every `Add` it is handed is read once by
/// each worker, as the Python workers do for every scheduled request.
async fn test_one_slot_shm_chat_app<F>(
    script: F,
) -> (
    axum::Router,
    Arc<vllm_chat::multimodal::MmProcessorCache>,
    MockEngineTask,
)
where
    F: for<'a> FnOnce(
            &'a mut DealerSocket,
            &'a mut PushSocket,
            Arc<vllm_chat::multimodal::MmProcessorCache>,
        ) -> TestFuture<'a>
        + Send
        + 'static,
{
    let cache = Arc::new(
        MmProcessorShmCache::create(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            data_buffer_size: 96 << 10,
            max_object_size: 96 << 10,
        })
        .expect("create shm cache"),
    );
    cache.set_n_readers(1);
    let script_cache = cache.clone();
    let (state, engine_task) = test_admin_state_with_mm_cache_and_engine_script(
        default_ready_response(),
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info_with_options(
                Default::default(),
                std::collections::HashMap::from([
                    ("min_pixels".to_string(), json!(3136)),
                    ("max_pixels".to_string(), json!(3136)),
                ]),
                &Default::default(),
            ),
        )),
        Some(cache.clone()),
        |state| state,
        move |dealer, push| script(dealer, push, script_cache),
    )
    .await;
    (build_router(state), cache, engine_task)
}

/// Let every worker read the shm handles an `Add` carries.
fn read_shm_handles(cache: &vllm_chat::multimodal::MmProcessorCache, request: &EngineCoreRequest) {
    for feature in request.mm_features.iter().flatten() {
        if let Some(data) = feature.data.as_ref().filter(|data| data.contains_key("address")) {
            cache.record_reads(data);
        }
    }
}

fn shm_image_request(uuid: &str, extra: serde_json::Value) -> serde_json::Value {
    let mut body = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "stream": false,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}, "uuid": uuid}
        ]}],
        "max_completion_tokens": 4
    });
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

/// The workers read an shm handle once per `Add` that carries it, so an
/// `n = 2` request reads its image twice. A later request that hits the image
/// must keep it until its own `Add` is read: another image arriving meanwhile
/// is sent inline rather than evicting it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn shm_cache_keeps_a_hit_until_its_own_add_is_read() {
    let (queued_tx, queued_rx) = tokio::sync::oneshot::channel();
    let (kept_tx, kept_rx) = tokio::sync::oneshot::channel();
    let (mut app, _cache, engine_task) = test_one_slot_shm_chat_app(|dealer, push, cache| {
        boxed_test_future(async move {
            // `n = 2`: one `Add` per sample, each read by the workers.
            for _ in 0..2 {
                let add = decode_add_request(&recv_engine_message(dealer).await);
                read_shm_handles(&cache, &add);
                send_outputs(
                    push,
                    engine_outputs_for_request(&add.request_id, default_stream_output_specs()),
                )
                .await;
            }
            // `n = 1` hit, still queued in the engine.
            let queued = decode_add_request(&recv_engine_message(dealer).await);
            queued_tx.send(()).unwrap();
            let other = decode_add_request(&recv_engine_message(dealer).await);
            kept_tx.send(cache.is_cached("uuid:a")).unwrap();
            for add in [queued, other] {
                read_shm_handles(&cache, &add);
                send_outputs(
                    push,
                    engine_outputs_for_request(&add.request_id, default_stream_output_specs()),
                )
                .await;
            }
        })
    })
    .await;

    let (status, body) = post_json(
        &mut app,
        "/v1/chat/completions",
        shm_image_request("a", json!({"n": 2, "temperature": 1.0})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let mut queued_app = app.clone();
    let queued = tokio::spawn(async move {
        post_json(
            &mut queued_app,
            "/v1/chat/completions",
            shm_image_request("a", json!({})),
        )
        .await
    });
    queued_rx.await.expect("queued request reached the engine");
    let (status, body) = post_json(
        &mut app,
        "/v1/chat/completions",
        shm_image_request("b", json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = queued.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(
        kept_rx.await.unwrap(),
        "the queued request's image was evicted before its workers read it"
    );

    engine_task.await.expect("mock engine task");
}

/// Chat requests that fail downstream after caching media (`PromptTooLong` or
/// submission-time `GreedyParallelSampling`) must release their SHM entries so
/// subsequent distinct requests can evict them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn failed_chat_requests_release_shm_mm_cache_handles() {
    // Fits one preprocessed TINY_PNG_DATA_URI (~75 KiB in f32) and not two.
    let cache = Arc::new(
        MmProcessorShmCache::create(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            data_buffer_size: 96 << 10,
            max_object_size: 96 << 10,
        })
        .expect("create tight shm cache"),
    );
    cache.set_n_readers(1);
    let mut ready = default_ready_response();
    ready.max_model_len = 32;
    let (state, engine_task) = test_admin_state_with_mm_cache_and_engine_script(
        ready,
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info_with_options(
                Default::default(),
                std::collections::HashMap::from([
                    ("min_pixels".to_string(), json!(3136)),
                    ("max_pixels".to_string(), json!(3136)),
                ]),
                &Default::default(),
            ),
        )),
        Some(cache.clone()),
        |state| state,
        |dealer, push| {
            boxed_test_future(async move {
                let request = decode_add_request(&recv_engine_message(dealer).await);
                let data = request.mm_features.as_ref().expect("mm features")[0]
                    .data
                    .as_ref()
                    .expect("mm data");
                assert!(
                    data.contains_key("address"),
                    "subsequent request must cache in SHM after failed requests released handles"
                );
                send_outputs(
                    push,
                    engine_outputs_for_request(
                        &request.request_id,
                        vec![(vec![10], Some(EngineCoreFinishReason::Stop))],
                    ),
                )
                .await;
            })
        },
    )
    .await;
    let mut app = build_router(state);

    let chat_req = |text: &str, uuid: &str, extra: serde_json::Value| {
        let mut body = json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "stream": false,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}, "uuid": uuid}
            ]}],
            "max_completion_tokens": 4
        });
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        body
    };

    // 1. PromptTooLong releases its SHM handle.
    let (status, _) = post_json(
        &mut app,
        "/v1/chat/completions",
        chat_req(&"word ".repeat(40), "chat-too-long", json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(cache.is_cached("uuid:chat-too-long"));

    // 2. Submission-time GreedyParallelSampling evicts the previous failed entry
    // and releases its own handle on Err.
    let (status, _) = post_json(
        &mut app,
        "/v1/chat/completions",
        chat_req("hi", "chat-greedy-n2", json!({"n": 2, "temperature": 0.0})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(!cache.is_cached("uuid:chat-too-long"));
    assert!(cache.is_cached("uuid:chat-greedy-n2"));

    // 3. Valid request evicts `chat-greedy-n2` and caches `chat-ok` in SHM.
    let (status, body) = post_json(
        &mut app,
        "/v1/chat/completions",
        chat_req("hi", "chat-ok", json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!cache.is_cached("uuid:chat-greedy-n2"));
    assert!(cache.is_cached("uuid:chat-ok"));

    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_chat_rejects_when_image_count_exceeds_limit_mm_per_prompt() {
    // The request is rejected by `--limit-mm-per-prompt` validation before
    // ever reaching the engine, so the mock engine task is never awaited.
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-mm-limit",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info_with_limits(std::collections::HashMap::from([(
                vllm_chat::multimodal::MmModality::Image,
                vllm_chat::multimodal::MmLimitSpec::Count(1),
            )])),
        )),
    )
    .await;
    let app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe "},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                                    }
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                                    }
                                }
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "BadRequestError");
    assert_eq!(
        json["error"]["message"],
        "At most 1 image(s) may be provided in one prompt."
    );
}

/// Media the request got wrong is a 400: a data URL that is not base64 or not
/// an image, and a `file://` URL, which this frontend never reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_chat_rejects_invalid_media_as_bad_request() {
    // Each request fails while its media is fetched, so the mock engine task
    // is never awaited.
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-invalid-media",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            qwen_multimodal_model_info(),
        )),
    )
    .await;
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let mut rendered = Vec::new();
    for url in [
        "data:image/png;base64,not base64!",
        "data:image/png;base64,aGVsbG8=",
        "file:///etc/hosts",
    ] {
        let (status, json) = post_json(
            &mut app,
            "/v1/chat/completions",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe "},
                        {"type": "image_url", "image_url": {"url": url}}
                    ]
                }]
            }),
        )
        .await;
        let error = &json["error"];
        rendered.push(format!(
            "{} {}: {}",
            status.as_u16(),
            error["type"].as_str().unwrap_or_default(),
            error["message"].as_str().unwrap_or_default()
        ));
    }
    expect_test::expect![[r#"
        400 BadRequestError: base64 decode error: Invalid symbol 32, offset 3.
        400 BadRequestError: image decode error: The image format could not be determined
        400 BadRequestError: local media path is not allowed: /etc/hosts"#]]
    .assert_eq(&rendered.join("\n"));
}

/// Renders like [`FakeChatBackend`] but leaves media out, as a chat template
/// that renders only text does.
struct MediaDroppingChatRenderer;

impl ChatRenderer for MediaDroppingChatRenderer {
    fn render(&self, request: &ChatRequest) -> vllm_chat::Result<vllm_chat::RenderedPrompt> {
        let mut prompt = String::new();
        for message in &request.messages {
            prompt.push_str(&render_fake_message_content(message, "")?);
        }
        Ok(vllm_chat::RenderedPrompt {
            prompt: Prompt::Text(prompt),
            media_order: None,
            effective_template_kwargs: request.chat_options.template_kwargs.clone(),
        })
    }
}

/// An image whose placeholder the rendered prompt leaves out is the request's
/// error on chat and render, whichever template rendered it, as in Python
/// (`PromptUpdateMismatchError`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_rejects_media_the_template_renders_no_placeholder_for() {
    let backend = Arc::new(FakeChatBackend {
        chat_renderer: Some(Arc::new(MediaDroppingChatRenderer)),
        multimodal_model_info: Some(qwen_multimodal_model_info()),
        ..FakeChatBackend::new()
    });
    // The request fails before submission, so the mock engine task is never
    // awaited.
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-missing-placeholder",
        default_stream_output_specs(),
        backend.clone(),
    )
    .await;
    let chat_app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));
    let render_app = build_render_router(Arc::new(RenderState {
        text: TextRequestProcessor::new(backend.clone(), u32::MAX),
        chat: ChatRequestProcessor::new(backend, Some(ModelDtype::BFloat16), None),
        ..test_render_state(None)
    }));

    let mut rendered = Vec::new();
    for (mut app, uri, model) in [
        (chat_app, "/v1/chat/completions", "Qwen/Qwen1.5-0.5B-Chat"),
        (render_app, "/v1/chat/completions/render", "render-model"),
    ] {
        let (status, json) = post_json(
            &mut app,
            uri,
            json!({
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe "},
                        {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}}
                    ]
                }]
            }),
        )
        .await;
        rendered.push(format!(
            "{uri} {} {}: {}",
            status.as_u16(),
            json["error"]["type"].as_str().unwrap_or_default(),
            json["error"]["message"].as_str().unwrap_or_default()
        ));
    }
    expect_test::expect![[r#"
        /v1/chat/completions 400 BadRequestError: placeholder token `<|image_pad|>` was not found in tokenized prompt for 1 remaining `image` item(s)
        /v1/chat/completions/render 400 BadRequestError: placeholder token `<|image_pad|>` was not found in tokenized prompt for 1 remaining `image` item(s)"#]].assert_eq(&rendered.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn selected_logprobs_invalid_requests_return_client_errors() {
    let (mut app, engine_task) = test_app_with_engine_handle().await;
    for chat_route in [true, false] {
        let base = if chat_route {
            json!({"messages": [{"role": "user", "content": "hello"}], "logprobs": true})
        } else {
            json!({"prompt": "hello", "logprobs": 0})
        };
        for invalid in [
            json!({"logprob_token_ids": [-1]}),
            json!({
                "logprob_token_ids": vec![1; vllm_text::SamplingLimits::MAX_LOGPROB_TOKEN_IDS + 1]
            }),
            if chat_route {
                json!({"logprob_token_ids": [1], "logprobs": false})
            } else {
                json!({"logprob_token_ids": [1], "logprobs": null})
            },
            json!({"logprob_token_ids": [1], "use_beam_search": true}),
        ] {
            let mut body = base.clone();
            body.as_object_mut().unwrap().extend(invalid.as_object().unwrap().clone());
            let path = if chat_route {
                "/v1/chat/completions"
            } else {
                "/v1/completions"
            };
            let (status, error) = post_json(&mut app, path, body.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {error}");
        }
    }
    let (status, error) = post_json(
        &mut app,
        "/v1/completions",
        json!({"prompt": "hello", "logprobs": 0,
            "logprob_token_ids": [1], "echo": true, "max_tokens": 0}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_chat_image_url_reaches_engine_step5_vl_mm_features() {
    let (app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            step5_vl_multimodal_model_info(),
        )),
        |request| {
            let prompt_token_ids = decode_prompt_token_ids(request).expect("prompt token ids");
            // The 1x1 input image yields no sliding-window patches, so the
            // `<im_patch>` marker expands to the global-view span only:
            // `<im_start>` + 169 `<im_patch>` embed tokens + `<im_end>`.
            assert!(prompt_token_ids.contains(&STEP3_IM_PATCH_ID));
            assert!(prompt_token_ids.contains(&STEP3_IM_START_ID));
            assert!(prompt_token_ids.contains(&STEP3_IM_END_ID));
            assert!(!prompt_token_ids.contains(&STEP3_PATCH_START_ID));
            assert!(!prompt_token_ids.contains(&STEP3_PATCH_END_ID));
            assert!(!prompt_token_ids.contains(&STEP3_PATCH_NEWLINE_ID));
            assert_eq!(
                prompt_token_ids.iter().filter(|&&id| id == STEP3_IM_PATCH_ID).count(),
                169
            );

            let features = request.mm_features.as_ref().expect("multimodal features");
            assert_eq!(features.len(), 1);
            assert_eq!(features[0].modality, MmModality::Image);
            assert_eq!(features[0].identifier, "uuid:image-1");
            assert_eq!(features[0].mm_position.length, 169 + 2);

            let is_embed = features[0].mm_position.is_embed.as_ref().expect("is_embed mask");
            assert_eq!(is_embed.dtype, TensorDtype::Bool);
            assert_eq!(is_embed.shape, vec![169 + 2]);
            let mask = is_embed.data.as_raw_view().expect("inline is_embed mask");
            assert_eq!(mask.first(), Some(&0));
            assert_eq!(mask.last(), Some(&0));
            assert_eq!(mask.iter().filter(|&&bit| bit != 0).count(), 169);

            let data = features[0].data.as_ref().expect("feature data");
            let tensor = |key: &str| match &data
                .get(key)
                .unwrap_or_else(|| panic!("missing `{key}` kwarg"))
                .data
            {
                Some(MmKwargValue::Tensor(tensor)) => tensor,
                other => panic!("`{key}` should be a tensor, got {other:?}"),
            };

            // Global view, resized to the configured 728x728 image size.
            let pixel_values = tensor("pixel_values");
            assert_eq!(pixel_values.dtype, TensorDtype::F32);
            assert_eq!(pixel_values.shape, vec![3, 728, 728]);
            assert!(matches!(data["pixel_values"].field, MmField::Batched(_)));

            // No patches for a 1x1 image: the flat patch tensors are empty
            // but still carry the step3_vl patch_size layout.
            let patch_pixel_values = tensor("patch_pixel_values");
            assert_eq!(patch_pixel_values.dtype, TensorDtype::F32);
            assert_eq!(patch_pixel_values.shape, vec![0, 3, 504, 504]);
            assert!(matches!(data["patch_pixel_values"].field, MmField::Flat(_)));

            let patch_newline_mask = tensor("patch_newline_mask");
            assert_eq!(patch_newline_mask.dtype, TensorDtype::U32);
            assert_eq!(patch_newline_mask.shape, vec![0]);
            assert!(matches!(data["patch_newline_mask"].field, MmField::Flat(_)));

            // Batched fields drop the batch axis, leaving the scalar count.
            let num_patches = tensor("num_patches");
            assert_eq!(num_patches.dtype, TensorDtype::I64);
            assert!(num_patches.shape.is_empty());
            assert_eq!(
                num_patches.data.as_raw_view().expect("inline num_patches").as_ref(),
                0_i64.to_ne_bytes()
            );
            assert!(matches!(data["num_patches"].field, MmField::Batched(_)));
        },
    )
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe "},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                                    },
                                    "uuid": "image-1"
                                }
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["object"], "chat.completion");
    assert_eq!(json["choices"][0]["message"]["content"], "hi");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn selected_logprobs_reach_engine_and_both_openai_response_modes() {
    for chat_route in [true, false] {
        for stream in [true, false] {
            let ipc = IpcNamespace::new().unwrap();
            let address = ipc.handshake_endpoint();
            let engine_task = MockEngineTask::new(spawn_mock_engine_task(
                address.clone(),
                b"selected-logprobs".to_vec(),
                |dealer, push| {
                    boxed_test_future(async move {
                        let add = recv_engine_message(dealer).await;
                        let request = decode_add_request(&add);
                        let params = request.sampling_params.as_ref().unwrap();
                        assert_eq!(params.logprob_token_ids, Some(vec![65, 104, 66]));
                        assert_eq!(params.logprobs, None);
                        send_outputs(
                            push,
                            RequestBatchOutputs {
                                outputs: vec![request_output_with_logprobs(
                                    &request.request_id,
                                    vec![104],
                                    Some(EngineCoreFinishReason::Stop),
                                    None,
                                    Some(Logprobs {
                                        positions: vec![PositionLogprobs {
                                            entries: vec![
                                                TokenLogprob {
                                                    token_id: 104,
                                                    logprob: -0.5,
                                                    rank: 1,
                                                },
                                                TokenLogprob {
                                                    token_id: 65,
                                                    logprob: -4.0,
                                                    rank: 20,
                                                },
                                                TokenLogprob {
                                                    token_id: 104,
                                                    logprob: -0.5,
                                                    rank: 1,
                                                },
                                                TokenLogprob {
                                                    token_id: 66,
                                                    logprob: -5.0,
                                                    rank: 30,
                                                },
                                            ],
                                        }],
                                    }),
                                    None,
                                )],
                                ..Default::default()
                            }
                            .into(),
                        )
                        .await;
                    })
                },
            ));
            let client = EngineCoreClient::connect(
                EngineCoreClientConfig::new_single(address).with_local_input_output_addresses(
                    Some(ipc.input_endpoint()),
                    Some(ipc.output_endpoint()),
                ),
            )
            .await
            .unwrap();
            let chat =
                ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
            let mut app = build_router(Arc::new(AppState::new(vec!["test-model".into()], chat)));
            let mut body = if chat_route {
                json!({"messages": [{"role": "user", "content": "hello"}], "logprobs": true, "top_logprobs": 1})
            } else {
                json!({"prompt": "hello", "logprobs": 0})
            };
            body["stream"] = json!(stream);
            // The sampled token `h` (104) is also requested.
            body["logprob_token_ids"] = json!([65, 104, 66]);
            let response = app
                .call(
                    Request::builder()
                        .method("POST")
                        .uri(if chat_route {
                            "/v1/chat/completions"
                        } else {
                            "/v1/completions"
                        })
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            engine_task.await.unwrap();
            let payloads = if stream {
                sse_json_payloads(std::str::from_utf8(&bytes).unwrap())
            } else {
                vec![serde_json::from_slice(&bytes).unwrap()]
            };
            let logprobs = payloads
                .iter()
                .map(|payload| &payload["choices"][0]["logprobs"])
                .find(|value| value.is_object())
                .unwrap();
            if chat_route {
                let actual = logprobs["content"][0]["top_logprobs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|entry| json!([entry["token"], entry["logprob"]]))
                    .collect::<Vec<_>>();
                assert_eq!(
                    actual,
                    [json!(["h", -0.5]), json!(["A", -4.0]), json!(["B", -5.0])]
                );
            } else {
                assert_eq!(
                    logprobs["top_logprobs"][0],
                    json!({"h": -0.5, "A": -4.0, "B": -5.0})
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_chat_step5_vl_rejects_when_image_limit_is_zero() {
    // The request is rejected by `--limit-mm-per-prompt` validation before
    // ever reaching the engine, so the mock engine task is never awaited.
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-mm-limit-step5-vl",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::with_multimodal_model_info(
            step5_vl_multimodal_model_info_with_limits(std::collections::HashMap::from([(
                vllm_chat::multimodal::MmModality::Image,
                vllm_chat::multimodal::MmLimitSpec::Count(0),
            )])),
        )),
    )
    .await;
    let app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe "},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                                    }
                                }
                            ]
                        }]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "BadRequestError");
    assert_eq!(
        json["error"]["message"],
        "At most 0 image(s) may be provided in one prompt."
    );
}

/// When the engine does not compute prompt logprobs (under
/// `--kv-sharing-fast-prefill`), a request asking for them, directly or through
/// completions `echo` with `logprobs`, is a 400 naming the parameter; other
/// requests still run.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn prompt_logprobs_rejected_when_engine_lacks_them() {
    let (mut app, engine_task) = test_app_with_ready_and_engine_request_check(
        vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse {
            supports_prompt_logprobs: false,
            ..default_ready_response()
        },
        |llm| ChatLlm::from_shared_backend(llm, Arc::new(FakeChatBackend::new())),
        |request| {
            let params = request.sampling_params.as_ref().expect("sampling params");
            assert_eq!(params.prompt_logprobs, None);
        },
    )
    .await;

    let model = "Qwen/Qwen1.5-0.5B-Chat";
    let chat = json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
    });
    let mut chat_with_prompt_logprobs = chat.clone();
    chat_with_prompt_logprobs["prompt_logprobs"] = json!(1);
    let completions_echo = json!({
        "model": model,
        "prompt": "hi",
        "max_tokens": 2,
        "echo": true,
        "logprobs": 1,
    });
    for (uri, body) in [
        ("/v1/chat/completions", chat_with_prompt_logprobs),
        ("/v1/completions", completions_echo),
    ] {
        let (status, json) = post_json(&mut app, uri, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {json}");
        assert_eq!(json["error"]["param"], "prompt_logprobs", "{uri} {json}");
        let message = json["error"]["message"].as_str().expect("error message");
        assert!(
            message.contains("--kv-sharing-fast-prefill"),
            "{uri} {json}"
        );
    }

    let (status, json) = post_json(&mut app, "/v1/chat/completions", chat).await;
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_chat_includes_logprobs_and_prompt_logprobs() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-chat-logprobs".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                let prompt_token_ids = decode_prompt_token_ids(&request).expect("prompt token ids");

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output_with_logprobs(
                            &request.request_id,
                            bytes_to_token_ids(b"hi"),
                            Some(EngineCoreFinishReason::Stop),
                            None,
                            Some(sample_logprobs_for_tokens(&bytes_to_token_ids(b"hi"))),
                            Some(prompt_logprobs_for_tokens(&prompt_token_ids)),
                        )],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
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
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "logprobs": true,
                        "prompt_logprobs": 1,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(
        json["choices"][0]["logprobs"]["content"][0]["token"],
        json!("h")
    );
    assert_eq!(
        json["choices"][0]["logprobs"]["content"][1]["token"],
        json!("i")
    );
    assert_eq!(
        json["choices"][0]["logprobs"]["content"][0]["top_logprobs"],
        json!([])
    );
    assert_eq!(
        json["choices"][0]["logprobs"]["content"][1]["top_logprobs"],
        json!([])
    );
    assert_eq!(json["prompt_logprobs"][0], serde_json::Value::Null);
    assert!(json["prompt_logprobs"][1].is_object());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn happy_path_returns_sse_stream() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let before = METRICS.render().unwrap();
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers().get("content-type").and_then(|value| value.to_str().ok()),
        Some("text/event-stream; charset=utf-8")
    );

    let after_headers = METRICS.render().unwrap();
    assert_eq!(
        metric_delta(
            &before,
            &after_headers,
            "http_requests_total",
            Some("method=\"POST\",status=\"2xx\",handler=\"/v1/chat/completions\""),
        ),
        0.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after_headers,
            "http_request_duration_seconds_count",
            Some("method=\"POST\",handler=\"/v1/chat/completions\""),
        ),
        0.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after_headers,
            "http_request_duration_highr_seconds_count",
            None,
        ),
        0.0
    );

    // The recorded duration must cover the time the body is still being read.
    let body_gap = Duration::from_millis(50);
    tokio::time::sleep(body_gap).await;
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let after = METRICS.render().unwrap();

    let payloads = sse_json_payloads(&text);
    assert_shared_openai_stream_envelope(
        &payloads,
        "chat.completion.chunk",
        "Qwen/Qwen1.5-0.5B-Chat",
    );
    assert!(text.contains("\"role\":\"assistant\""), "{text}");
    assert!(text.starts_with("data: "), "{text}");
    // Like Python, the first chunk carries the prompt fields as explicit
    // `null` when unset, and later chunks omit them.
    let (first, rest) = payloads.split_first().expect("first chunk");
    for key in ["prompt_token_ids", "prompt_text"] {
        assert!(
            first.as_object().expect("first chunk object").contains_key(key)
                && first[key].is_null(),
            "expected explicit null `{key}` on the first chunk: {text}"
        );
        assert!(
            rest.iter().all(|chunk| chunk.get(key).is_none()),
            "expected no `{key}` after the first chunk: {text}"
        );
    }
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"POST\",status=\"2xx\",handler=\"/v1/chat/completions\""),
        ),
        1.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_seconds_count",
            Some("method=\"POST\",handler=\"/v1/chat/completions\""),
        ),
        1.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_highr_seconds_count",
            None,
        ),
        1.0
    );
    assert!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_highr_seconds_sum",
            None,
        ) >= body_gap.as_secs_f64()
    );
}

#[tokio::test]
#[serial]
async fn http_metrics_record_request_cancelled_before_response() {
    async fn pending_handler(
        axum::extract::State(started): axum::extract::State<Arc<tokio::sync::Notify>>,
    ) -> StatusCode {
        started.notify_one();
        std::future::pending::<StatusCode>().await
    }

    let started = Arc::new(tokio::sync::Notify::new());
    let mut app = axum::Router::new()
        .route("/pending", axum::routing::get(pending_handler))
        .with_state(started.clone())
        .layer(axum::middleware::from_fn(
            crate::middleware::track_http_metrics,
        ));
    let before = METRICS.render().unwrap();

    let request_task = tokio::spawn(async move {
        app.call(
            Request::builder()
                .method("GET")
                .uri("/pending")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
    });
    started.notified().await;
    request_task.abort();
    assert!(request_task.await.expect_err("request should be cancelled").is_cancelled());

    let after = METRICS.render().unwrap();
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"GET\",status=\"2xx\",handler=\"/pending\""),
        ),
        1.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_seconds_count",
            Some("method=\"GET\",handler=\"/pending\""),
        ),
        1.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_highr_seconds_count",
            None,
        ),
        1.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn http_metrics_exclude_metrics_route() {
    let (mut app, _engine_task) = test_app().await;
    let before = METRICS.render().unwrap();

    let response = app
        .call(
            Request::builder()
                .method("GET")
                .uri("/metrics")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let after = METRICS.render().unwrap();
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_highr_seconds_count",
            None,
        ),
        0.0
    );
    assert_eq!(
        metric_value(
            &after,
            "http_requests_total",
            Some("method=\"GET\",status=\"2xx\",handler=\"/metrics\""),
        ),
        None
    );
    assert_eq!(
        metric_value(
            &after,
            "http_request_duration_seconds_count",
            Some("method=\"GET\",handler=\"/metrics\""),
        ),
        None
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn http_metrics_group_error_statuses() {
    let (mut app, _engine_task) = test_app().await;
    let before = METRICS.render().unwrap();

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "stream_options": {"include_usage": true},
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    to_bytes(response.into_body(), usize::MAX).await.expect("read body");

    let after = METRICS.render().unwrap();
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"POST\",status=\"4xx\",handler=\"/v1/chat/completions\""),
        ),
        1.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn http_metrics_collapse_unknown_methods() {
    let (mut app, _engine_task) = test_app().await;
    let before = METRICS.render().unwrap();

    for (method, path) in [
        ("XVULNCARD000001", "/tokenize"),
        ("XVULNCARD000002", "/tokenize"),
        ("XVULNCARD000003", "/detokenize"),
    ] {
        let response = app
            .call(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
    }

    let after = METRICS.render().unwrap();
    assert!(
        !after.contains("XVULNCARD"),
        "raw method tokens must not appear in metrics: {after}"
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"other\",status=\"4xx\",handler=\"/tokenize\""),
        ),
        2.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"other\",status=\"4xx\",handler=\"/detokenize\""),
        ),
        1.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_seconds_count",
            Some("method=\"other\",handler=\"/tokenize\""),
        ),
        2.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn load_endpoint_tracks_chat_stream_lifecycle() {
    let (app, engine_task) = test_app_with_engine_handle().await;

    assert_eq!(server_load(&app).await, 0);

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(server_load(&app).await, 1);

    let _body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");

    assert_eq!(server_load(&app).await, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn health_endpoint_returns_ok_with_empty_body_when_client_is_healthy() {
    let (app, _state, engine_task) =
        test_health_app_with_engine_script(|_push| boxed_test_future(async move {})).await;

    let (status, body) = health_status(&app).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.is_empty(), "expected empty body, got {:?}", body);

    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn health_endpoint_returns_503_after_engine_core_dead_sentinel() {
    let (app, state, engine_task) = test_health_app_with_engine_script(|push| {
        boxed_test_future(async move {
            push.send(ZmqMessage::from(ENGINE_CORE_DEAD_SENTINEL.to_vec()))
                .await
                .expect("send sentinel");
        })
    })
    .await;

    tokio::time::timeout(Duration::from_secs(2), async {
        while state.engine_core_client().is_healthy() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("wait for unhealthy client");

    let (status, body) = health_status(&app).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.is_empty(), "expected empty body, got {:?}", body);
    assert!(matches!(
        state.engine_core_client().health_error().as_deref(),
        Some(vllm_engine_core_client::Error::EngineCoreDead)
    ));

    engine_task.await.expect("mock engine task");
}

/// The status and JSON body of a `/health_generate` call; `None` for an empty
/// body.
async fn health_generate(
    app: &axum::Router,
    query: &str,
) -> (StatusCode, Option<serde_json::Value>) {
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("GET")
                .uri(format!("/health_generate{query}"))
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let body = (!body.is_empty()).then(|| serde_json::from_slice(&body).expect("json body"));
    (status, body)
}

/// Receive one `check_health_generate` utility call and return its call ID.
async fn recv_health_generate_call(dealer: &mut DealerSocket) -> u64 {
    let utility = recv_engine_message(dealer).await;
    let payload = decode_value(&utility[1]).expect("decode utility payload");
    let array = payload.as_array().expect("utility payload array");
    assert_eq!(array[2], Value::from("check_health_generate"));
    assert_eq!(array[3], Value::Array(vec![]));
    array[1].as_u64().expect("call id")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn health_generate_returns_ok_when_the_engine_can_run_the_model() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            for state in ["ok", "busy"] {
                let call_id = recv_health_generate_call(dealer).await;
                send_outputs(push, utility_outputs(call_id, utility_result_value(state))).await;
            }
        })
    })
    .await;

    for _ in 0..2 {
        assert_eq!(health_generate(&app, "").await, (StatusCode::OK, None));
    }
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn health_generate_reports_a_sleeping_engine() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let call_id = recv_health_generate_call(dealer).await;
            send_outputs(
                push,
                utility_outputs(call_id, utility_result_value("sleeping")),
            )
            .await;
        })
    })
    .await;

    assert_eq!(
        health_generate(&app, "").await,
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Some(json!({
                "status": "not_ready",
                "reason": "sleeping",
                "message": "Engine is sleeping or paused (engine ranks: [0])",
                "engine_ranks": [0],
            }))
        )
    );
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn health_generate_reports_a_failed_probe() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let call_id = recv_health_generate_call(dealer).await;
            let output = UtilityCallOutput {
                output: UtilityOutput {
                    call_id: call_id.into(),
                    failure_message: Some("Forward probe failed on worker 0".to_owned()),
                    result: None,
                },
                ..Default::default()
            };
            send_outputs(push, output.into()).await;
        })
    })
    .await;

    let (status, body) = health_generate(&app, "").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let body = body.expect("json body");
    assert_eq!(body["reason"], "probe_failed");
    assert_eq!(body["message"], "Health check failed (engine ranks: [0])");
    assert_eq!(body["engine_ranks"], json!([0]));
    let error = body["error"].as_str().expect("error string");
    assert!(
        error.contains("Forward probe failed on worker 0"),
        "{error}"
    );
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn health_generate_reports_a_probe_timeout() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, _push| {
        boxed_test_future(async move {
            // Never answered.
            recv_health_generate_call(dealer).await;
        })
    })
    .await;

    assert_eq!(
        health_generate(&app, "?timeout_s=0.05").await,
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Some(json!({
                "status": "not_ready",
                "reason": "probe_timeout",
                "message": "Health check timed out after 0.05s (engine ranks: [0])",
                "engine_ranks": [0],
                "timeout_s": 0.05,
            }))
        )
    );
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn health_generate_rejects_a_non_positive_timeout() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    for timeout in ["0", "-1", "nan"] {
        let (status, body) = health_generate(&app, &format!("?timeout_s={timeout}")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{timeout}");
        assert_eq!(
            body.expect("json body")["error"]["param"],
            "query.timeout_s",
            "{timeout}"
        );
    }
    engine_task.await.expect("mock engine task");
}

#[tokio::test]
async fn render_server_health_generate_is_ready_and_validates_its_query() {
    let app = test_render_app();
    assert_eq!(
        health_generate(&app, "?timeout_s=1").await,
        (StatusCode::OK, None)
    );
    let (status, body) = health_generate(&app, "?timeout_s=0").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        body.expect("json body")["error"]["param"],
        "query.timeout_s"
    );
}

#[tokio::test]
#[serial]
async fn render_server_metrics_count_render_requests_by_status() {
    async fn scrape(app: &mut axum::Router) -> String {
        let response = app
            .call(Request::builder().uri("/metrics").body(Body::empty()).expect("build request"))
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        String::from_utf8(body.to_vec()).expect("utf8 body")
    }

    let mut app = test_render_app();
    let uri = "/v1/chat/completions/render";
    let before = scrape(&mut app).await;
    let message = json!([{"role": "user", "content": "hello"}]);
    let (status, json) = post_json(
        &mut app,
        uri,
        json!({"model": "render-model", "messages": message}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let (status, json) = post_json(
        &mut app,
        uri,
        json!({"model": "unknown-model", "messages": message}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{json}");
    let after = scrape(&mut app).await;

    let delta = |metric: &str, labels: &str| metric_delta(&before, &after, metric, Some(labels));
    for (status, expected) in [("2xx", 1.0), ("4xx", 1.0), ("5xx", 0.0)] {
        let labels = format!("method=\"POST\",status=\"{status}\",handler=\"{uri}\"");
        assert_eq!(delta("http_requests_total", &labels), expected, "{status}");
    }
    assert_eq!(
        delta(
            "http_request_duration_seconds_count",
            &format!("method=\"POST\",handler=\"{uri}\"")
        ),
        2.0
    );
    // Like Python, scrapes are not counted.
    assert_eq!(delta("http_requests_total", "handler=\"/metrics\""), 0.0);
}

/// Like Python's `OnlineRenderer`, every successful chat, Messages and
/// completions render records `vllm:request_render_duration_seconds` once, on
/// the render server and on the engine-backed server alike; a batched
/// completions render counts once, and a Responses render or a failed render,
/// including a prompt over the context window, records nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn render_routes_record_render_duration() {
    let render_app = build_render_router(Arc::new(RenderState {
        served_model_names: ServedModelNames::new(vec!["render-duration-model".to_string()]),
        ..test_render_state(Some(128))
    }));
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-render-duration",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let serve_app = build_router_with_gates(
        Arc::new(AppState::new(
            vec!["render-duration-serve".to_string()],
            chat.with_served_model_name("render-duration-serve"),
        )),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );

    let messages = json!([{"role": "user", "content": "hello"}]);
    // Over both context windows: 128 on the render server, the mock engine's
    // on the engine-backed server.
    let too_long = json!([{
        "role": "user",
        "content": "x".repeat(DEFAULT_MOCK_MAX_MODEL_LEN as usize),
    }]);
    for (mut app, model) in [
        (render_app, "render-duration-model"),
        (serve_app, "render-duration-serve"),
    ] {
        for (uri, body, expected_status, expected) in [
            (
                "/v1/chat/completions/render",
                json!({"model": model, "messages": messages}),
                StatusCode::OK,
                [1.0, 0.0],
            ),
            (
                "/v1/messages/render",
                json!({"model": model, "messages": messages, "max_tokens": 8}),
                StatusCode::OK,
                [1.0, 0.0],
            ),
            (
                "/v1/completions/render",
                json!({"model": model, "prompt": ["hello", "world"]}),
                StatusCode::OK,
                [0.0, 1.0],
            ),
            (
                "/v1/responses/render",
                json!({"model": model, "input": "hello"}),
                StatusCode::OK,
                [0.0, 0.0],
            ),
            // The fake renderer cannot render a request chat template.
            (
                "/v1/chat/completions/render",
                json!({"model": model, "messages": messages, "chat_template": "{{ messages }}"}),
                StatusCode::BAD_REQUEST,
                [0.0, 0.0],
            ),
            (
                "/v1/chat/completions/render",
                json!({"model": model, "messages": too_long}),
                StatusCode::BAD_REQUEST,
                [0.0, 0.0],
            ),
            (
                "/v1/messages/render",
                json!({"model": model, "messages": too_long, "max_tokens": 8}),
                StatusCode::BAD_REQUEST,
                [0.0, 0.0],
            ),
        ] {
            let before = METRICS.render().unwrap();
            let (status, json) = post_json(&mut app, uri, body).await;
            assert_eq!(status, expected_status, "{model} {uri}: {json}");
            let after = METRICS.render().unwrap();
            let recorded = ["chat", "completion"].map(|request_type| {
                metric_delta(
                    &before,
                    &after,
                    "vllm:request_render_duration_seconds_count",
                    Some(&format!(
                        "model_name=\"{model}\",request_type=\"{request_type}\""
                    )),
                )
            });
            assert_eq!(recorded, expected, "{model} {uri} {expected_status}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn health_generate_reports_a_dead_engine() {
    let (app, state, engine_task) = test_health_app_with_engine_script(|push| {
        boxed_test_future(async move {
            push.send(ZmqMessage::from(ENGINE_CORE_DEAD_SENTINEL.to_vec()))
                .await
                .expect("send sentinel");
        })
    })
    .await;

    tokio::time::timeout(Duration::from_secs(2), async {
        while state.engine_core_client().is_healthy() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("wait for unhealthy client");

    assert_eq!(
        health_generate(&app, "").await,
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Some(json!({"status": "not_ready", "reason": "engine_dead"}))
        )
    );
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn load_endpoint_resets_when_stream_response_is_dropped() {
    let (app, engine_task) = test_app_with_engine_handle().await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": true
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(server_load(&app).await, 1);

    drop(response);
    tokio::task::yield_now().await;
    engine_task.await.expect("mock engine task");

    assert_eq!(server_load(&app).await, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_error_is_returned_as_openai_error_sse() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::new()),
        vec![(vec![UNKNOWN_DECODE_TOKEN_ID], None)],
    )
    .await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "stream_options": {"include_usage": true},
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");

    assert!(text.contains("\"role\":\"assistant\""), "{text}");
    assert!(text.contains("\"type\":\"InternalServerError\""), "{text}");
    assert!(
        text.contains(&format!(
            "test tokenizer cannot decode unknown token id {UNKNOWN_DECODE_TOKEN_ID}"
        )),
        "{text}"
    );
    assert!(!text.contains("\"usage\":"), "{text}");
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn invalid_terminal_finish_reason_is_returned_as_openai_error_sse() {
    let (app, engine_task) =
        test_app_with_stream_output_specs(vec![(vec![], Some(EngineCoreFinishReason::Error))])
            .await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "stream_options": {"include_usage": true},
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");

    assert!(text.contains("\"role\":\"assistant\""), "{text}");
    assert!(text.contains("\"type\":\"InternalServerError\""), "{text}");
    assert!(text.contains("Internal server error"), "{text}");
    assert!(!text.contains("\"usage\":"), "{text}");
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn engine_request_errors_map_to_http_status() {
    // A retryable engine error (e.g. a paused engine's rejection) is a 503 and
    // a validation error (e.g. a constraint the structured-output backend
    // cannot compile) a 400 on every route when it arrives before the response
    // starts, an SSE error after.
    let model = "Qwen/Qwen1.5-0.5B-Chat";
    let messages = json!([{"role": "user", "content": "hello"}]);
    let raw = |stream: bool| {
        json!({"model": model, "token_ids": [11, 22], "stream": stream,
               "sampling_params": {"max_tokens": 2}})
    };
    let paused = RequestError {
        code: "engine_paused".to_string(),
        message: "Generation is paused.".to_string(),
        retryable: true,
    };
    let invalid = RequestError {
        code: RequestError::VALIDATION_ERROR.to_string(),
        message: "Invalid structured outputs: Grammar error: bad".to_string(),
        retryable: false,
    };
    for (error, status, openai_error_type, anthropic_error_type) in [
        (
            paused,
            StatusCode::SERVICE_UNAVAILABLE,
            "ServiceUnavailableError",
            "overloaded_error",
        ),
        (
            invalid,
            StatusCode::BAD_REQUEST,
            "BadRequestError",
            "invalid_request_error",
        ),
    ] {
        let cases = [
            (
                "/v1/messages",
                json!({"model": model, "messages": messages, "max_tokens": 10}),
                status,
            ),
            (
                "/v1/completions",
                json!({"model": model, "prompt": "hello"}),
                status,
            ),
            (
                "/v1/chat/completions",
                json!({"model": model, "messages": messages}),
                status,
            ),
            ("/inference/v1/generate", raw(false), status),
            (
                "/generative_scoring",
                json!({"model": model, "query": "hello", "items": ["!"], "label_token_ids": [1]}),
                status,
            ),
            (
                "/v1/responses",
                json!({"model": model, "input": "hello"}),
                status,
            ),
            ("/inference/v1/generate", raw(true), StatusCode::OK),
            // Plain, echoed and prompt only completion streams that request
            // logprobs report the engine's error.
            (
                "/v1/completions",
                json!({"model": model, "prompt": "hello", "logprobs": 1, "stream": true}),
                StatusCode::OK,
            ),
            (
                "/v1/completions",
                json!({"model": model, "prompt": "hello", "echo": true, "logprobs": 1,
                       "stream": true}),
                StatusCode::OK,
            ),
            (
                "/v1/completions",
                json!({"model": model, "prompt": "hello", "echo": true, "max_tokens": 0,
                       "logprobs": 1, "stream": true}),
                StatusCode::OK,
            ),
            (
                "/v1/completions",
                json!({"model": model, "prompt": "hello", "echo": true, "stream": true}),
                StatusCode::OK,
            ),
            // Building the echoed prompt's logprobs fails (no tokenizer piece
            // for token 10000; `return_token_ids` skips decoding the echoed
            // text), but the engine's error comes first.
            (
                "/v1/completions",
                json!({"model": model, "prompt": [10000, 65], "echo": true, "logprobs": 0,
                       "return_token_ids": true, "stream": true}),
                StatusCode::OK,
            ),
        ];
        for (uri, request, expected_status) in cases {
            let engine_error = error.clone();
            let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
                b"engine-openai",
                move |request_id| {
                    RequestBatchOutputs {
                        outputs: vec![EngineCoreOutput {
                            request_id: request_id.to_string(),
                            finish_reason: Some(EngineCoreFinishReason::Error),
                            error: Some(Box::new(engine_error.clone())),
                            ..Default::default()
                        }],
                        ..Default::default()
                    }
                    .into()
                },
                |_| {},
                Arc::new(FakeChatBackend::new()),
            )
            .await;
            let mut app = build_router_with_gates(
                Arc::new(AppState::new(vec![model.to_string()], chat)),
                RouteGates {
                    scale_out: true,
                    ..RouteGates::default()
                },
            );
            let response = app
                .call(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(request.to_string()))
                        .expect("build request"),
                )
                .await
                .expect("call app");

            assert_eq!(response.status(), expected_status, "{uri} {request}");
            let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
            engine_task.await.expect("mock engine task");
            let text = String::from_utf8(body.to_vec()).expect("utf8 body");
            if uri == "/v1/messages" {
                let body: serde_json::Value = serde_json::from_str(&text).unwrap();
                assert_eq!(
                    body,
                    json!({"type": "error", "error": {"type": anthropic_error_type, "message": error.message}})
                );
            } else {
                assert!(
                    text.contains(&format!("\"type\":\"{openai_error_type}\""))
                        && text.contains(&format!("\"code\":{}", status.as_u16()))
                        && text.contains(&error.message),
                    "{uri} {request}: {text}"
                );
            }
            // Like Python, an echoed prompt does not precede the error of the
            // update it belongs to.
            if uri == "/v1/completions" && request["stream"] == true {
                let first_frame = text.split("\n\n").next().unwrap_or_default();
                assert!(first_frame.contains("\"error\""), "{request}: {text}");
            }
        }
    }
}

/// A request the engine finishes during prefill, such as an abort, gets no
/// prompt logprobs. Like Python, the echoed prompt still has one `logprobs`
/// entry per token, each `null`, and `prompt_logprobs` is the first token's
/// `[null]`.
#[tokio::test]
async fn completions_echo_logprobs_of_request_aborted_during_prefill() {
    let model = "Qwen/Qwen1.5-0.5B-Chat";
    for stream in [false, true] {
        let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
            b"engine-openai",
            |request_id| {
                RequestBatchOutputs {
                    outputs: vec![EngineCoreOutput {
                        request_id: request_id.to_string(),
                        finish_reason: Some(EngineCoreFinishReason::Abort),
                        ..Default::default()
                    }],
                    ..Default::default()
                }
                .into()
            },
            |_| {},
            Arc::new(FakeChatBackend::new()),
        )
        .await;
        let mut app = build_router(Arc::new(AppState::new(vec![model.to_string()], chat)));
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": model, "prompt": "Hi!", "echo": true, "logprobs": 0,
                               "add_special_tokens": false, "stream": stream})
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let text = String::from_utf8(body.to_vec()).expect("utf8 body");

        let choices: Vec<serde_json::Value> = if stream {
            assert!(!text.contains("\"error\""), "{text}");
            sse_json_payloads(&text)
                .into_iter()
                .flat_map(|event| event["choices"].as_array().cloned().unwrap_or_default())
                .collect()
        } else {
            let response: serde_json::Value = serde_json::from_str(&text).expect("json response");
            assert_eq!(response["choices"][0]["prompt_logprobs"], json!([null]));
            response["choices"].as_array().cloned().unwrap_or_default()
        };
        let tokens: Vec<_> = choices
            .iter()
            .filter_map(|choice| choice["logprobs"]["tokens"].as_array())
            .flatten()
            .collect();
        let token_logprobs: Vec<_> = choices
            .iter()
            .filter_map(|choice| choice["logprobs"]["token_logprobs"].as_array())
            .flatten()
            .collect();
        assert_eq!(tokens, [&json!("H"), &json!("i"), &json!("!")], "{text}");
        assert_eq!(token_logprobs, [&serde_json::Value::Null; 3], "{text}");
        assert_eq!(
            choices.last().expect("a choice")["finish_reason"],
            json!("abort"),
            "{text}"
        );
    }
}

/// Like Python, a chat or generate request the engine finishes during prefill,
/// such as an abort, gets empty output `logprobs`, and its `prompt_logprobs`
/// hold only the unscored positions: the first token and any before
/// `prompt_logprob_start`.
#[tokio::test]
async fn chat_and_generate_logprobs_of_request_aborted_during_prefill() {
    let model = "Qwen/Qwen1.5-0.5B-Chat";
    let cases = [
        (
            "/v1/chat/completions",
            json!({"model": model, "messages": [{"role": "user", "content": "Hi!"}],
                   "logprobs": true, "top_logprobs": 1, "prompt_logprobs": 0}),
            json!([null]),
        ),
        (
            "/inference/v1/generate",
            json!({"token_ids": [9707, 11, 1879, 0],
                   "sampling_params": {"logprobs": 0, "prompt_logprobs": 0,
                                       "prompt_logprob_start": 1}}),
            json!([null, null]),
        ),
        (
            "/inference/v1/generate",
            json!({"token_ids": [9707, 11, 1879, 0], "output_mode": "text",
                   "sampling_params": {"logprobs": 0, "prompt_logprobs": 0}}),
            json!([null]),
        ),
    ];
    for (uri, request, expected_prompt_logprobs) in cases {
        let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
            b"engine-openai",
            |request_id| {
                RequestBatchOutputs {
                    outputs: vec![EngineCoreOutput {
                        request_id: request_id.to_string(),
                        finish_reason: Some(EngineCoreFinishReason::Abort),
                        ..Default::default()
                    }],
                    ..Default::default()
                }
                .into()
            },
            |_| {},
            Arc::new(FakeChatBackend::new()),
        )
        .await;
        let mut app = build_router_with_gates(
            Arc::new(AppState::new(vec![model.to_string()], chat)),
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        );
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(request.to_string()))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let response: serde_json::Value = serde_json::from_slice(&body).expect("json response");

        assert_eq!(status, StatusCode::OK, "{uri} {request}: {response}");
        let choice = &response["choices"][0];
        assert_eq!(choice["finish_reason"], json!("abort"), "{uri}: {response}");
        assert_eq!(
            choice["logprobs"],
            json!({"content": []}),
            "{uri}: {response}"
        );
        assert_eq!(
            response["prompt_logprobs"], expected_prompt_logprobs,
            "{uri} {request}: {response}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn include_usage_adds_final_usage_chunk_before_done() {
    let (app, engine_task) = test_app_with_stream_output_specs(default_stream_output_specs()).await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "stream_options": {"include_usage": true},
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");

    let payloads = sse_data_payloads(&text);
    let finish_index = payloads
        .iter()
        .position(|payload| payload.contains("\"finish_reason\":\"stop\""))
        .expect("finish chunk");
    let usage_index = payloads
        .iter()
        .position(|payload| payload.contains("\"usage\":"))
        .expect("usage chunk");
    let done_index =
        payloads.iter().position(|payload| *payload == "[DONE]").expect("done sentinel");

    assert!(finish_index < usage_index, "{text}");
    assert!(usage_index < done_index, "{text}");

    let usage_chunk: serde_json::Value =
        serde_json::from_str(payloads[usage_index]).expect("usage chunk json");
    assert_eq!(usage_chunk["choices"], json!([]));
    assert_eq!(usage_chunk["usage"]["prompt_tokens"], 22);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 3);
    assert_eq!(usage_chunk["usage"]["total_tokens"], 25);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_continuous_usage_stats_adds_usage_to_chat_chunks() {
    let (app, engine_task) = test_app_with_stream_output_specs(default_stream_output_specs()).await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "stream_options": {
                            "include_usage": true,
                            "continuous_usage_stats": true
                        },
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_json_payloads(&text);

    assert!(
        payloads.iter().all(|payload| payload.get("usage").is_some()),
        "{text}"
    );
    assert!(
        payloads.iter().any(|payload| {
            payload["choices"].as_array().is_some_and(|choices| !choices.is_empty())
                && payload["usage"]["completion_tokens"] == json!(1)
        }),
        "{text}"
    );
    let usage_chunk = payloads
        .iter()
        .find(|payload| payload["choices"] == json!([]))
        .expect("final usage chunk");
    assert_eq!(usage_chunk["usage"]["prompt_tokens"], 22);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn force_include_usage_streams_continuous_usage_regardless_of_stream_options() {
    let mut lines = Vec::new();
    for uri in [
        "/v1/chat/completions",
        "/v1/completions",
        "/inference/v1/generate",
    ] {
        for stream_options in [None, Some(json!({"include_usage": false}))] {
            let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
                b"engine-openai-force-include-usage",
                default_stream_output_specs(),
                Arc::new(FakeChatBackend::new()),
            )
            .await;
            let mut app = build_router_with_gates(
                Arc::new(
                    AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
                        .with_api_server_options(ApiServerOptions {
                            force_include_usage: true,
                            ..Default::default()
                        }),
                ),
                RouteGates {
                    scale_out: true,
                    ..RouteGates::default()
                },
            );
            let mut body = json!({"stream": true});
            if let Some(stream_options) = &stream_options {
                body["stream_options"] = stream_options.clone();
            }
            match uri {
                "/v1/chat/completions" => {
                    body["messages"] = json!([{"role": "user", "content": "hello"}]);
                }
                "/v1/completions" => body["prompt"] = json!("hello"),
                _ => {
                    body["token_ids"] = json!([11, 22]);
                    body["sampling_params"] = json!({});
                }
            }
            let response = app
                .call(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .expect("build request"),
                )
                .await
                .expect("call app");
            assert_eq!(response.status(), StatusCode::OK);
            let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
            engine_task.await.expect("mock engine task");

            // One entry per chunk: its kind and the completion tokens of its
            // usage, if any.
            let summary = sse_json_payloads(std::str::from_utf8(&body).expect("utf8 body"))
                .iter()
                .map(|chunk| {
                    let kind = if chunk["choices"].as_array().is_some_and(Vec::is_empty) {
                        "usage"
                    } else if chunk["choices"][0]["finish_reason"].is_string() {
                        "finish"
                    } else {
                        "delta"
                    };
                    match chunk.get("usage") {
                        Some(usage) => format!("{kind}={}", usage["completion_tokens"]),
                        None => kind.to_string(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            let stream_options =
                stream_options.map_or_else(|| "absent".to_string(), |options| options.to_string());
            lines.push(format!("{uri} stream_options={stream_options}: {summary}"));
        }
    }
    expect_test::expect![[r#"
        /v1/chat/completions stream_options=absent: delta=0 delta=1 delta=2 finish=3 usage=3
        /v1/chat/completions stream_options={"include_usage":false}: delta=0 delta=1 delta=2 finish=3 usage=3
        /v1/completions stream_options=absent: delta=1 delta=2 delta=3 finish=3 usage=3
        /v1/completions stream_options={"include_usage":false}: delta=1 delta=2 delta=3 finish=3 usage=3
        /inference/v1/generate stream_options=absent: delta=1 delta=2 finish=3 usage=3
        /inference/v1/generate stream_options={"include_usage":false}: delta=1 delta=2 finish=3 usage=3"#]].assert_eq(&lines.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_without_include_usage_keeps_existing_shape() {
    let (app, engine_task) = test_app_with_stream_output_specs(default_stream_output_specs()).await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");

    let chunks = sse_json_payloads(&text);
    let (final_chunk, non_final_chunks) = chunks.split_last().expect("stream must contain chunks");

    assert!(!non_final_chunks.is_empty());

    for chunk in non_final_chunks {
        let choice = &chunk["choices"][0];
        assert_eq!(
            choice.get("finish_reason"),
            Some(&serde_json::Value::Null),
            "non-final choice must include finish_reason: null: {choice}",
        );
    }

    assert_eq!(final_chunk["choices"][0]["finish_reason"], "stop");
    assert!(!text.contains("\"usage\":"), "{text}");
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_invalid_request_returns_openai_error() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false,
                        "stream_options": {"include_usage": true}
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "BadRequestError");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_empty_allowed_token_ids_returns_openai_error() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false,
                        "allowed_token_ids": []
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "BadRequestError");
    assert!(
        json["error"]["message"]
            .as_str()
            .expect("message string")
            .contains("allowed_token_ids should not be empty")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_return_json_response() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.starts_with("application/json"))
    );

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["object"], "text_completion");
    assert_eq!(json["choices"][0]["text"], "hi");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["usage"]["completion_tokens"], 3);

    // Unset optional fields are serialized as explicit `null` on
    // non-streaming responses.
    let response_object = json.as_object().expect("response object");
    let choice = json["choices"][0].as_object().expect("choice object");
    let usage = json["usage"].as_object().expect("usage object");
    for (object, key) in [
        (response_object, "service_tier"),
        (response_object, "system_fingerprint"),
        (response_object, "kv_transfer_params"),
        (choice, "logprobs"),
        (choice, "stop_reason"),
        (choice, "prompt_logprobs"),
        (choice, "token_ids"),
        (choice, "prompt_token_ids"),
        (choice, "routed_experts"),
        (choice, "weight_versions"),
        // Completions never count reasoning tokens.
        (usage, "completion_tokens_details"),
    ] {
        assert!(
            object.contains_key(key) && object[key].is_null(),
            "expected explicit null `{key}`: {json}"
        );
    }
    // The OpenAI spec types prompt token details as an object, not nullable.
    assert!(!usage.contains_key("prompt_tokens_details"), "{json}");
}

/// With `--enable-prompt-tokens-details`, chat and completions report the
/// prompt tokens newly written to the prefix cache next to the cached ones.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn prompt_tokens_details_report_created_cache_tokens() {
    let cases = [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hello"}]}),
        ),
        ("/v1/completions", json!({"prompt": "hello"})),
    ];
    for (uri, mut request) in cases {
        let (chat, engine_task) = test_models_with_engine_outputs_and_backend_inner(
            b"engine-openai",
            |request_id| {
                RequestBatchOutputs {
                    // Prefill stats ride only on the first output; the counts
                    // must survive the later decode output.
                    outputs: vec![
                        EngineCoreOutput {
                            prefill_stats: Some(Box::new(PrefillStats {
                                num_prompt_tokens: 5,
                                num_cached_tokens: 2,
                                num_local_cached_tokens: 2,
                                num_cache_creation_tokens: 3,
                                ..Default::default()
                            })),
                            ..request_output(request_id, vec![b'h' as u32], None)
                        },
                        request_output(
                            request_id,
                            vec![b'i' as u32],
                            Some(EngineCoreFinishReason::Stop),
                        ),
                    ],
                    ..Default::default()
                }
                .into()
            },
            |_| {},
            Arc::new(FakeChatBackend::new()),
        )
        .await;
        let mut app = build_router(Arc::new(
            AppState::new(vec!["model".to_string()], chat).with_api_server_options(
                ApiServerOptions {
                    enable_prompt_tokens_details: true,
                    ..Default::default()
                },
            ),
        ));
        request["model"] = json!("model");
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(request.to_string()))
                    .expect("build request"),
            )
            .await
            .expect("call app");

        assert_eq!(response.status(), StatusCode::OK, "{uri}");
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
        assert_eq!(
            json["usage"]["prompt_tokens_details"],
            json!({"cached_tokens": 2, "created_cache_tokens": 3}),
            "{uri}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_echo_prepends_prompt_text() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "echo": true,
                        "stream": false,
                        "add_special_tokens": false
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["choices"][0]["text"], "hellohi");
    assert_eq!(json["usage"]["prompt_tokens"], 5);
    assert_eq!(json["usage"]["completion_tokens"], 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_echo_decodes_token_id_prompt_text() {
    let prompt_token_ids = bytes_to_token_ids(b"hello");
    let expected_prompt_token_ids = prompt_token_ids.clone();
    let (app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::new()),
        move |request| {
            assert_eq!(
                decode_prompt_token_ids(request).as_deref(),
                Some(expected_prompt_token_ids.as_slice())
            );
        },
    )
    .await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": prompt_token_ids,
                        "echo": true,
                        "stream": false
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["choices"][0]["text"], "hellohi");
    assert_eq!(json["usage"]["prompt_tokens"], 5);
    assert_eq!(json["usage"]["completion_tokens"], 3);
}

/// A token-ID prompt can end inside a character, for example when a client
/// resumes a generation that hit `max_tokens` mid-character. The output holds
/// only the generated text, not the prompt.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_token_id_prompt_ending_mid_character_omits_prompt_text() {
    // "你" is 0xE4 0xBD 0xA0; the prompt carries its first two bytes.
    let mut prompt = bytes_to_token_ids(b"Say hi in Chinese: ");
    prompt.extend([0xe4, 0xbd]);
    let (mut app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::new()),
        vec![
            (vec![0xa0], None),
            (vec![b'!' as u32], None),
            // Stands in for EOS, which is not part of the text.
            (vec![b'.' as u32], Some(EngineCoreFinishReason::Stop)),
        ],
    )
    .await;

    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": prompt}),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["choices"][0]["text"], "你!");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_token_id_echo_return_token_ids_keeps_prompt_ids_separate() {
    let prompt_token_ids = bytes_to_token_ids(b"hello");
    let expected_prompt_token_ids = prompt_token_ids.clone();
    let (app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::new()),
        move |request| {
            assert_eq!(
                decode_prompt_token_ids(request).as_deref(),
                Some(expected_prompt_token_ids.as_slice())
            );
        },
    )
    .await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": prompt_token_ids,
                        "echo": true,
                        "return_token_ids": true,
                        "stream": false
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["choices"][0]["text"], "hi");
    assert_eq!(
        json["choices"][0]["prompt_token_ids"],
        json!(bytes_to_token_ids(b"hello"))
    );
    assert_eq!(
        json["choices"][0]["token_ids"],
        json!(bytes_to_token_ids(b"hi!"))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_include_logprobs() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-completion-logprobs".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output_with_logprobs(
                                &request.request_id,
                                vec![b'h' as u32],
                                None,
                                None,
                                Some(sample_logprobs_for_token(b'h' as u32, b'H' as u32)),
                                None,
                            ),
                            request_output_with_logprobs(
                                &request.request_id,
                                vec![b'i' as u32],
                                Some(EngineCoreFinishReason::Stop),
                                None,
                                Some(sample_logprobs_for_token(b'i' as u32, b'I' as u32)),
                                None,
                            ),
                        ],
                        finished_requests: Some(BTreeSet::from([request.request_id.clone()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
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
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false,
                        "logprobs": 1
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["choices"][0]["logprobs"]["tokens"], json!(["h", "i"]));
    assert_eq!(
        json["choices"][0]["logprobs"]["token_logprobs"],
        json!([widened(-0.1), widened(-0.1)])
    );
    assert_eq!(json["choices"][0]["logprobs"]["text_offset"], json!([0, 1]));
    assert_eq!(
        json["choices"][0]["logprobs"]["top_logprobs"][0],
        json!({"h": widened(-0.1), "H": widened(-0.2)})
    );
}

/// A mock engine's fp32 logprob as the server writes it: its float64 widening,
/// as Python does.
fn widened(logprob: f32) -> f64 {
    f64::from(logprob)
}

/// Send one request with output logprobs to an app whose server-wide
/// `--return-tokens-as-token-ids` is `server_flag`, and return every logprob
/// token string it carries, sampled tokens and top candidates alike. Streaming
/// responses are flattened across chunks.
async fn logprob_tokens_with_server_flag(
    server_flag: bool,
    uri: &str,
    body: serde_json::Value,
) -> BTreeSet<String> {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-return-tokens-as-token-ids".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output_with_logprobs(
                            &request.request_id,
                            vec![b'h' as u32],
                            Some(EngineCoreFinishReason::Stop),
                            None,
                            Some(sample_logprobs_for_token(b'h' as u32, b'H' as u32)),
                            None,
                        )],
                        finished_requests: Some(BTreeSet::from([request.request_id.clone()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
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
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let mut app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                default_return_tokens_as_token_ids: server_flag,
                ..Default::default()
            },
        ),
    ));

    let stream = body["stream"].as_bool().unwrap_or(false);
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let payloads = if stream {
        sse_json_payloads(std::str::from_utf8(&body).expect("utf-8 body"))
    } else {
        vec![serde_json::from_slice(&body).expect("decode json")]
    };

    let mut tokens = BTreeSet::new();
    for payload in &payloads {
        let Some(logprobs) = payload["choices"][0].get("logprobs").filter(|v| !v.is_null()) else {
            continue;
        };
        match logprobs.get("content") {
            Some(content) => {
                for entry in content.as_array().expect("chat logprob content") {
                    tokens.insert(entry["token"].as_str().unwrap().to_string());
                    for top in entry["top_logprobs"].as_array().expect("chat top logprobs") {
                        tokens.insert(top["token"].as_str().unwrap().to_string());
                    }
                }
            }
            None => {
                for token in logprobs["tokens"].as_array().expect("completion tokens") {
                    tokens.insert(token.as_str().unwrap().to_string());
                }
                for top in logprobs["top_logprobs"].as_array().expect("completion top logprobs") {
                    tokens.extend(top.as_object().expect("top logprob map").keys().cloned());
                }
            }
        }
    }
    tokens
}

/// Chat logprob `bytes` are each token's raw bytes, as OpenAI reports them:
/// with the real Qwen3 tokenizer, `ធ` (E1 9E 92) is split into tokens 20879
/// and 240, whose bytes join back into it, while token 5691 is a literal
/// U+FFFD. The bytes follow the token ID, not the label its history gives it,
/// in JSON and SSE alike, and `return_tokens_as_token_ids` changes only the
/// label.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_logprob_bytes_are_raw_token_bytes_with_real_qwen3_tokenizer() {
    let model_id = "Qwen/Qwen3-0.6B";
    let backends = vllm_chat::load_model_backends(
        model_id,
        vllm_chat::LoadModelBackendsOptions {
            language_model_only: true,
            ..Default::default()
        },
        &crate::builtin_registry(),
    )
    .await
    .expect("load qwen backends");

    // Sampled `ធ` (as 20879 and 240), U+FFFD and `Hi`, each with candidates:
    // whole `ធ`, `Ĵáŀ` (92 E1 9E) and the special `<|im_end|>`.
    let positions: [&[u32]; 4] = [
        &[20879, 149314, 72496],
        &[240, 20879, 72496],
        &[5691, 13048, 0],
        &[13048, 151645, 1879],
    ];
    let mut rendered = Vec::new();
    for return_tokens_as_token_ids in [false, true] {
        for stream in [false, true] {
            let ipc = IpcNamespace::new().expect("create ipc namespace");
            let handshake_address = ipc.handshake_endpoint();
            let engine_task = MockEngineTask::new(spawn_mock_engine_task(
                handshake_address.clone(),
                b"engine-openai-chat-raw-token-bytes".to_vec(),
                move |dealer, push| {
                    boxed_test_future(async move {
                        let add = recv_engine_message(dealer).await;
                        let request = decode_add_request(&add);
                        let logprobs = Logprobs {
                            positions: positions
                                .iter()
                                .map(|ids| PositionLogprobs {
                                    entries: ids
                                        .iter()
                                        .enumerate()
                                        .map(|(rank, &token_id)| TokenLogprob {
                                            token_id,
                                            logprob: -(rank as f32),
                                            rank: rank as u32 + 1,
                                        })
                                        .collect(),
                                })
                                .collect(),
                        };
                        send_outputs(
                            push,
                            RequestBatchOutputs {
                                outputs: vec![request_output_with_logprobs(
                                    &request.request_id,
                                    positions.iter().map(|ids| ids[0]).collect(),
                                    Some(EngineCoreFinishReason::Length),
                                    None,
                                    Some(logprobs),
                                    None,
                                )],
                                finished_requests: Some(BTreeSet::from([request
                                    .request_id
                                    .clone()])),
                                ..Default::default()
                            }
                            .into(),
                        )
                        .await;
                    })
                },
            ));
            let client = EngineCoreClient::connect(
                EngineCoreClientConfig::new_single(handshake_address)
                    .with_model_name(model_id)
                    .with_local_input_output_addresses(
                        Some(ipc.input_endpoint()),
                        Some(ipc.output_endpoint()),
                    ),
            )
            .await
            .expect("connect client");
            let chat = ChatLlm::new(
                TextLlm::new(test_llm(client), backends.text_backend.clone()),
                backends.chat_backend.clone(),
            );
            let mut app = build_router(Arc::new(AppState::new(vec![model_id.to_string()], chat)));
            let response = app
                .call(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({
                                "messages": [{"role": "user", "content": "hello"}],
                                "chat_template_kwargs": {"enable_thinking": false},
                                "stream": stream,
                                "logprobs": true,
                                "top_logprobs": 3,
                                "return_tokens_as_token_ids": return_tokens_as_token_ids,
                            })
                            .to_string(),
                        ))
                        .expect("build request"),
                )
                .await
                .expect("call app");
            assert_eq!(response.status(), StatusCode::OK);
            let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
            engine_task.await.expect("mock engine task");
            let payloads = if stream {
                sse_json_payloads(std::str::from_utf8(&body).expect("utf-8 body"))
            } else {
                vec![serde_json::from_slice(&body).expect("decode json")]
            };

            let mut text = String::new();
            let mut lines = Vec::new();
            for choice in payloads.iter().map(|payload| &payload["choices"][0]) {
                let message = if stream {
                    &choice["delta"]
                } else {
                    &choice["message"]
                };
                text.push_str(message["content"].as_str().unwrap_or_default());
                let Some(content) = choice["logprobs"]["content"].as_array() else {
                    continue;
                };
                for entry in content {
                    let candidates = std::iter::once(entry)
                        .chain(entry["top_logprobs"].as_array().unwrap())
                        .map(|entry| format!("{} {}", entry["token"], entry["bytes"]));
                    lines.push(candidates.collect::<Vec<_>>().join(", "));
                }
            }
            assert_eq!(text, "ធ\u{FFFD}Hi");
            rendered.push(format!(
                "as_token_ids={return_tokens_as_token_ids} stream={stream}\n{}",
                lines.join("\n")
            ));
        }
    }
    // Streaming reports the same entries as the whole response.
    assert_eq!(
        rendered[0].split_once('\n').unwrap().1,
        rendered[1].split_once('\n').unwrap().1
    );
    assert_eq!(
        rendered[2].split_once('\n').unwrap().1,
        rendered[3].split_once('\n').unwrap().1
    );
    expect_test::expect![[r#"
        as_token_ids=false stream=false
        "" [225,158], "" [225,158], "ធ" [225,158,146], "�" [146,225,158]
        "ធ" [146], "ធ" [146], "�" [225,158], "ធ" [146,225,158]
        "�" [239,191,189], "�" [239,191,189], "Hi" [72,105], "!" [33]
        "Hi" [72,105], "Hi" [72,105], "<|im_end|>" [60,124,105,109,95,101,110,100,124,62], " world" [32,119,111,114,108,100]
        as_token_ids=true stream=false
        "token_id:20879" [225,158], "token_id:20879" [225,158], "token_id:149314" [225,158,146], "token_id:72496" [146,225,158]
        "token_id:240" [146], "token_id:240" [146], "token_id:20879" [225,158], "token_id:72496" [146,225,158]
        "token_id:5691" [239,191,189], "token_id:5691" [239,191,189], "token_id:13048" [72,105], "token_id:0" [33]
        "token_id:13048" [72,105], "token_id:13048" [72,105], "token_id:151645" [60,124,105,109,95,101,110,100,124,62], "token_id:1879" [32,119,111,114,108,100]
    "#]].assert_eq(&format!("{}\n{}\n", rendered[0], rendered[2]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn server_return_tokens_as_token_ids_is_the_request_default() {
    let decoded = BTreeSet::from(["h".to_string(), "H".to_string()]);
    let placeholder = BTreeSet::from([format!("token_id:{}", b'h'), format!("token_id:{}", b'H')]);
    let chat = |extra: serde_json::Value, stream: bool| {
        let mut body = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "stream": stream,
            "logprobs": true,
            "top_logprobs": 2,
        });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };
    let completion = |extra: serde_json::Value, stream: bool| {
        let mut body = json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": stream,
            "logprobs": 1,
        });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };

    // (server flag, request field, expected tokens): an omitted or `null`
    // request field takes the server flag; an explicit value overrides it.
    let cases = [
        (true, json!({}), &placeholder),
        (
            true,
            json!({"return_tokens_as_token_ids": null}),
            &placeholder,
        ),
        (true, json!({"return_tokens_as_token_ids": false}), &decoded),
        (false, json!({}), &decoded),
        (
            false,
            json!({"return_tokens_as_token_ids": true}),
            &placeholder,
        ),
    ];
    for (server_flag, extra, expected) in cases {
        for stream in [false, true] {
            for (uri, body) in [
                ("/v1/chat/completions", chat(extra.clone(), stream)),
                ("/v1/completions", completion(extra.clone(), stream)),
            ] {
                assert_eq!(
                    &logprob_tokens_with_server_flag(server_flag, uri, body).await,
                    expected,
                    "{uri} stream={stream} server_flag={server_flag} request={extra}",
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_include_prompt_logprobs() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-completion-prompt-logprobs".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output_with_logprobs(
                            &request.request_id,
                            vec![b'h' as u32, b'i' as u32, b'!' as u32],
                            Some(EngineCoreFinishReason::Stop),
                            None,
                            Some(Logprobs {
                                positions: vec![
                                    sample_logprobs_for_token(b'h' as u32, b'H' as u32).positions
                                        [0]
                                    .clone(),
                                    sample_logprobs_for_token(b'i' as u32, b'I' as u32).positions
                                        [0]
                                    .clone(),
                                    sample_logprobs_for_token(b'!' as u32, b'?' as u32).positions
                                        [0]
                                    .clone(),
                                ],
                            }),
                            Some(prompt_logprobs_for_hello()),
                        )],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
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
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false,
                        "echo": true,
                        "logprobs": 1,
                        "add_special_tokens": false
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["choices"][0]["text"], "hellohi");
    assert_eq!(
        json["choices"][0]["logprobs"]["tokens"],
        json!(["h", "e", "l", "l", "o", "h", "i", "!"])
    );
    assert_eq!(
        json["choices"][0]["logprobs"]["text_offset"],
        json!([0, 1, 2, 3, 4, 5, 6, 7])
    );
    assert_eq!(
        json["choices"][0]["logprobs"]["token_logprobs"],
        json!([
            null,
            widened(-0.3),
            widened(-0.4),
            widened(-0.45),
            widened(-0.5),
            widened(-0.1),
            widened(-0.1),
            widened(-0.1)
        ])
    );
    assert_eq!(
        json["choices"][0]["prompt_logprobs"][0],
        serde_json::Value::Null
    );
    assert_eq!(
        json["choices"][0]["prompt_logprobs"][1],
        json!({
            "97": {"logprob": widened(-0.5), "rank": 1, "decoded_token": "a"},
            "101": {"logprob": widened(-0.3), "rank": 1, "decoded_token": "e"},
        })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_chat_completions_still_succeed() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-chat-non-stream".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                send_outputs(
                    push,
                    engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
                )
                .await;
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
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_accepts_request_body_larger_than_axum_default() {
    let (chat, engine_task) = test_chat_with_engine_outputs(
        b"engine-openai-chat-large-body",
        default_stream_output_specs(),
    )
    .await;
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let large_template_arg = "a".repeat(2 * 1024 * 1024);
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hello"}],
                        "chat_template_kwargs": {"large": large_template_arg}
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_reject_request_body_above_configured_limit() {
    let (chat, _engine_task) = test_chat_with_engine_outputs(
        b"engine-openai-chat-body-limit",
        default_stream_output_specs(),
    )
    .await;
    let mut app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                request_body_limit_bytes: Some(1024),
                ..Default::default()
            },
        ),
    ));

    let large_template_arg = "a".repeat(2 * 1024);
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hello"}],
                        "chat_template_kwargs": {"large": large_template_arg}
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains("length limit exceeded"), "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_accept_request_body_above_default_limit_when_unlimited() {
    let (chat, engine_task) = test_chat_with_engine_outputs(
        b"engine-openai-chat-unlimited-body",
        default_stream_output_specs(),
    )
    .await;
    let mut app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                request_body_limit_bytes: None,
                ..Default::default()
            },
        ),
    ));

    let large_template_arg = "a".repeat(DEFAULT_REQUEST_BODY_LIMIT_BYTES + 1);
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "messages": [{"role": "user", "content": "hello"}],
                        "chat_template_kwargs": {"large": large_template_arg}
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    engine_task.await.expect("mock engine task");
}

/// Compress `body` with the `Content-Encoding` coding `encoding`.
async fn encode_request_body(encoding: &str, body: &[u8]) -> Vec<u8> {
    use async_compression::tokio::bufread::{BrotliEncoder, GzipEncoder, ZlibEncoder, ZstdEncoder};
    use tokio::io::AsyncReadExt as _;

    let mut encoded = Vec::new();
    let read = match encoding {
        "gzip" => GzipEncoder::new(body).read_to_end(&mut encoded).await,
        // HTTP `deflate` is the zlib format (RFC 9110).
        "deflate" => ZlibEncoder::new(body).read_to_end(&mut encoded).await,
        "br" => BrotliEncoder::new(body).read_to_end(&mut encoded).await,
        "zstd" => ZstdEncoder::new(body).read_to_end(&mut encoded).await,
        _ => panic!("unknown encoding {encoding}"),
    };
    read.expect("encode request body");
    encoded
}

async fn post_encoded(
    app: &mut axum::Router,
    uri: &str,
    encoding: &str,
    body: Vec<u8>,
) -> (StatusCode, axum::http::HeaderMap, serde_json::Value) {
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .header("content-encoding", encoding)
                .body(Body::from(body))
                .expect("build request"),
        )
        .await
        .expect("call app");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes) }));
    (status, headers, json)
}

/// A compressed body reaches the handler as the same JSON as a plain one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_decodes_compressed_request_bodies() {
    let (mut app, _engine_task) = test_app().await;
    let request = json!({ "model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "Hello world" });
    let (status, plain) = post_json(&mut app, "/tokenize", request.clone()).await;
    assert_eq!(status, StatusCode::OK, "{plain}");

    for encoding in ["gzip", "deflate", "br", "zstd", "identity"] {
        let body = request.to_string().into_bytes();
        let body = match encoding {
            "identity" => body,
            _ => encode_request_body(encoding, &body).await,
        };
        let (status, _, decoded) = post_encoded(&mut app, "/tokenize", encoding, body).await;
        assert_eq!((status, &decoded), (StatusCode::OK, &plain), "{encoding}");
    }
}

/// The request body limit caps both the decoded body and the encoded bytes,
/// including encoded bytes that decode to nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn request_body_limit_caps_encoded_and_decoded_bytes() {
    const LIMIT: usize = 1024;
    let (chat, _engine_task) = test_chat_with_engine_outputs(
        b"engine-openai-encoded-body-limit",
        default_stream_output_specs(),
    )
    .await;
    let mut app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                request_body_limit_bytes: Some(LIMIT),
                ..Default::default()
            },
        ),
    ));
    let tokenize = |prompt: String| {
        json!({ "model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": prompt })
            .to_string()
            .into_bytes()
    };

    let small = encode_request_body("zstd", &tokenize("hello".to_string())).await;
    let (status, _, body) = post_encoded(&mut app, "/tokenize", "zstd", small.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let decoded_over = encode_request_body("zstd", &tokenize("a".repeat(LIMIT))).await;
    assert!(decoded_over.len() < LIMIT);
    let (status, _, body) = post_encoded(&mut app, "/tokenize", "zstd", decoded_over).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");

    // A zstd skippable frame (magic 0x184D2A5?, little-endian length, payload)
    // decodes to no output, so only the encoded cap rejects it.
    let mut encoded_over = small;
    encoded_over.extend_from_slice(&0x184D_2A50_u32.to_le_bytes());
    encoded_over.extend_from_slice(&(LIMIT as u32).to_le_bytes());
    encoded_over.extend(std::iter::repeat_n(0, LIMIT));
    let (status, _, body) = post_encoded(&mut app, "/tokenize", "zstd", encoded_over).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
    expect_test::expect![[r#"{"error":{"message":"Failed to buffer the request body: length limit exceeded","type":"Payload Too Large","param":null,"code":413}}"#]].assert_eq(&body.to_string());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn request_body_with_malformed_encoding_is_rejected() {
    let (mut app, _engine_task) = test_app().await;
    let request = json!({ "model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "hi" }).to_string();

    let (status, _, body) = post_encoded(&mut app, "/tokenize", "gzip", request.into_bytes()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    expect_test::expect![[r#"{"error":{"message":"Failed to buffer the request body: Invalid gzip header","type":"Bad Request","param":null,"code":400}}"#]].assert_eq(&body.to_string());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_still_succeed() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-completion-non-stream".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                send_outputs(
                    push,
                    engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
                )
                .await;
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
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    engine_task.await.expect("mock engine task");
}

/// A non-streaming chat or completions response carries an ORCA
/// `endpoint-load-metrics` header in the format the request names, built from
/// the engine's latest scheduler stats; it is left out when there are none.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn openai_non_stream_responses_report_orca_load_metrics() {
    struct Case {
        format: Option<&'static str>,
        stream: bool,
        send_stats: bool,
        engine_core_client: bool,
        status: StatusCode,
        header: Option<&'static str>,
    }
    let ok = |format, header| Case {
        format,
        stream: false,
        send_stats: true,
        engine_core_client: true,
        status: StatusCode::OK,
        header,
    };
    let cases = [
        ok(None, None),
        ok(
            Some("TEXT"),
            Some(
                "TEXT named_metrics.num_requests_running=4, \
                 named_metrics.num_requests_waiting=3, \
                 named_metrics.kv_cache_usage_perc=0.25, named_metrics.step_latency_ms=12.5, \
                 named_metrics.prefill_tokens_queued=300",
            ),
        ),
        ok(
            Some("json"),
            Some(
                r#"JSON {"named_metrics":{"num_requests_running":4,"num_requests_waiting":3,"kv_cache_usage_perc":0.25,"step_latency_ms":12.5,"prefill_tokens_queued":300}}"#,
            ),
        ),
        Case {
            stream: true,
            ..ok(Some("TEXT"), None)
        },
        Case {
            send_stats: false,
            ..ok(Some("TEXT"), None)
        },
        // A provided `Llm`, whose engines the server does not see.
        Case {
            engine_core_client: false,
            ..ok(Some("TEXT"), None)
        },
        Case {
            status: StatusCode::BAD_REQUEST,
            ..ok(Some("xml"), None)
        },
    ];
    for endpoint in ["/v1/chat/completions", "/v1/completions"] {
        for case in &cases {
            let ipc = IpcNamespace::new().expect("create ipc namespace");
            let handshake_address = ipc.handshake_endpoint();
            let submits = case.status == StatusCode::OK;
            let send_stats = case.send_stats;
            let engine_task = MockEngineTask::new(spawn_mock_engine_task(
                handshake_address.clone(),
                // Engine index 0, so the client records this engine's stats.
                0u16.to_le_bytes().to_vec(),
                move |dealer, push| {
                    boxed_test_future(async move {
                        if !submits {
                            return;
                        }
                        let add = recv_engine_message(dealer).await;
                        let request = decode_add_request(&add);
                        if send_stats {
                            let stats = SchedulerStats {
                                num_running_reqs: 4,
                                num_waiting_reqs: 2,
                                num_skipped_waiting_reqs: 1,
                                kv_cache_usage: 0.25,
                                iteration_records: vec![SchedulerIterationDetails {
                                    elapsed_ms: Some(12.5),
                                    ..Default::default()
                                }],
                                queued_workload: Some(QueuedWorkload {
                                    sum_prefill_tokens: 300,
                                }),
                                ..Default::default()
                            };
                            let outputs = RequestBatchOutputs {
                                scheduler_stats: Some(Box::new(stats)),
                                ..Default::default()
                            };
                            send_outputs(push, outputs.into()).await;
                        }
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
            let chat =
                ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
            let mut state = AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat);
            if case.engine_core_client {
                state = state.with_engine_core_client();
            }
            let mut app = build_router(Arc::new(state));

            let mut body = json!({"stream": case.stream});
            if endpoint == "/v1/chat/completions" {
                body["messages"] = json!([{"role": "user", "content": "hi"}]);
            } else {
                body["prompt"] = json!("hi");
            }
            let mut request = Request::builder()
                .method("POST")
                .uri(endpoint)
                .header("content-type", "application/json");
            if let Some(format) = case.format {
                request = request.header("endpoint-load-metrics-format", format);
            }
            let response = app
                .call(request.body(Body::from(body.to_string())).expect("build request"))
                .await
                .expect("call app");
            let status = response.status();
            let header = response
                .headers()
                .get("endpoint-load-metrics")
                .map(|value| value.to_str().expect("ascii header").to_string());
            to_bytes(response.into_body(), usize::MAX).await.expect("drain response");
            engine_task.await.expect("mock engine task");
            let context = format!(
                "{endpoint} format={:?} stream={} stats={} engine_core_client={}",
                case.format, case.stream, case.send_stats, case.engine_core_client
            );
            assert_eq!(status, case.status, "{context}");
            assert_eq!(header.as_deref(), case.header, "{context}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_header_request_id_takes_precedence() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-request-id-precedence".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                assert_eq!(
                    request.external_req_id.as_deref(),
                    Some("chatcmpl-header-req")
                );
                assert!(request.request_id.starts_with("chatcmpl-header-req-"));
                assert_ne!(request.request_id, "chatcmpl-header-req");

                send_outputs(
                    push,
                    engine_outputs_for_request(&request.request_id, default_stream_output_specs()),
                )
                .await;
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
    let chat =
        ChatLlm::from_shared_backend(EngineCoreLlm::new(client), Arc::new(FakeChatBackend::new()));
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("X-Request-Id", "header-req")
                .body(Body::from(
                    json!({
                        "request_id": "body-req",
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["id"], "chatcmpl-header-req");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_raw_generate_returns_token_output_envelope() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-raw-generate-non-stream".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                assert_eq!(
                    decode_prompt_token_ids(&request).as_deref(),
                    Some(&[11, 22][..])
                );
                assert_eq!(
                    request.external_req_id.as_deref(),
                    Some("generate-tokens-raw-req")
                );
                assert!(request.request_id.starts_with("generate-tokens-raw-req-"));
                assert_ne!(request.request_id, "generate-tokens-raw-req");

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output_with_logprobs(
                                &request.request_id,
                                vec![33],
                                None,
                                None,
                                Some(sample_logprobs_for_token(33, 34)),
                                Some(prompt_logprobs_for_tokens(&[11, 22])),
                            ),
                            request_output_with_logprobs_and_kv(
                                &request.request_id,
                                vec![44],
                                Some(EngineCoreFinishReason::Stop),
                                None,
                                Some(sample_logprobs_for_token(44, 45)),
                                None,
                                Some(json!({"connector": "x"})),
                                None,
                            ),
                        ],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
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
    let chat =
        ChatLlm::from_shared_backend(EngineCoreLlm::new(client), Arc::new(FakeChatBackend::new()));
    let mut app = build_router_with_gates(
        Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        )),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );
    let metrics_before = METRICS.render().unwrap();

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "request_id": "raw-req",
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "token_ids": [11, 22],
                        "stream": false,
                        "sampling_params": {
                            "max_tokens": 2,
                            "logprobs": 1,
                            "prompt_logprobs": 1
                        }
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["request_id"], "generate-tokens-raw-req");
    // Like Python's `model_dump()`, the envelope always carries the response
    // level, the served model name, the creation time and usage.
    assert_eq!(json["output_mode"], "tokens");
    assert_eq!(json["model"], "Qwen/Qwen1.5-0.5B-Chat");
    assert!(json["created"].as_u64().is_some_and(|created| created > 0));
    assert_eq!(json["usage"]["prompt_tokens"], 2);
    assert_eq!(json["usage"]["completion_tokens"], 2);
    assert_eq!(json["usage"]["total_tokens"], 4);
    assert_eq!(json["choices"][0]["index"], 0);
    assert!(json["choices"][0].get("text").is_none());
    assert_eq!(json["choices"][0]["token_ids"], json!([33, 44]));
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    // Output logprobs carry integer token ids and rank, not the OpenAI
    // "token_id:N" placeholder string; `bytes` is gone.
    assert_eq!(json["choices"][0]["logprobs"]["content"][0]["token_id"], 33);
    assert_eq!(json["choices"][0]["logprobs"]["content"][0]["rank"], 1);
    assert!(json["choices"][0]["logprobs"]["content"][0]["token"].is_null());
    assert!(json["choices"][0]["logprobs"]["content"][0]["bytes"].is_null());
    assert_eq!(
        json["choices"][0]["logprobs"]["content"][1]["top_logprobs"][0]["token_id"],
        44
    );
    assert_eq!(json["prompt_logprobs"][0], serde_json::Value::Null);
    assert_eq!(
        json["prompt_logprobs"][1]["22"]["decoded_token"],
        "token_id:22"
    );
    assert_eq!(json["kv_transfer_params"], json!({"connector": "x"}));

    // Like Python's token-in-token-out route, generate records no render.
    assert_eq!(
        metric_delta(
            &metrics_before,
            &METRICS.render().unwrap(),
            "vllm:request_render_duration_seconds_count",
            Some("model_name=\"test-model\",request_type=\"completion\""),
        ),
        0.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_raw_generate_returns_sse_chunks_and_usage() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-raw-generate-stream".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                assert_eq!(
                    decode_prompt_token_ids(&request).as_deref(),
                    Some(&[11, 22][..])
                );
                assert_eq!(
                    request.external_req_id.as_deref(),
                    Some("generate-tokens-raw-stream")
                );

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output_with_logprobs(
                                &request.request_id,
                                vec![33],
                                None,
                                None,
                                Some(sample_logprobs_for_token(33, 34)),
                                None,
                            ),
                            request_output_with_logprobs(
                                &request.request_id,
                                vec![44],
                                Some(EngineCoreFinishReason::Stop),
                                None,
                                Some(sample_logprobs_for_token(44, 45)),
                                None,
                            ),
                        ],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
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
    let chat =
        ChatLlm::from_shared_backend(EngineCoreLlm::new(client), Arc::new(FakeChatBackend::new()));
    let mut app = build_router_with_gates(
        Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        )),
        RouteGates {
            scale_out: true,
            ..RouteGates::default()
        },
    );

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "request_id": "raw-stream",
                        "token_ids": [11, 22],
                        "stream": true,
                        "stream_options": {
                            "include_usage": true,
                            "continuous_usage_stats": true
                        },
                        "sampling_params": {
                            "max_tokens": 2,
                            "logprobs": 1
                        }
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers().get("content-type").and_then(|value| value.to_str().ok()),
        Some("text/event-stream; charset=utf-8")
    );

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_data_payloads(&text);
    assert_eq!(payloads.len(), 4, "{text}");

    let first: serde_json::Value = serde_json::from_str(payloads[0]).expect("first chunk json");
    assert_eq!(first["request_id"], "generate-tokens-raw-stream");
    assert_eq!(first["choices"][0]["index"], 0);
    assert_eq!(first["choices"][0]["token_ids"], json!([33]));
    assert_eq!(
        first["choices"][0]["logprobs"]["content"][0]["token_id"],
        33
    );
    assert_eq!(first["choices"][0]["logprobs"]["content"][0]["rank"], 1);
    assert!(first["choices"][0]["logprobs"]["content"][0]["token"].is_null());
    assert_eq!(first["usage"]["prompt_tokens"], 2);
    assert_eq!(first["usage"]["completion_tokens"], 1);

    let second: serde_json::Value = serde_json::from_str(payloads[1]).expect("second chunk json");
    assert_eq!(second["choices"][0]["token_ids"], json!([44]));
    assert_eq!(second["choices"][0]["finish_reason"], "stop");
    assert_eq!(second["usage"]["completion_tokens"], 2);

    let usage: serde_json::Value = serde_json::from_str(payloads[2]).expect("usage chunk json");
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], 2);
    assert_eq!(usage["usage"]["completion_tokens"], 2);
    assert_eq!(usage["usage"]["total_tokens"], 4);
    assert_eq!(payloads[3], "[DONE]");

    // Like Python, every chunk names its response level; the non-streaming
    // `model` and `created` stay off the chunks.
    for chunk in [&first, &second, &usage] {
        assert_eq!(chunk["output_mode"], "tokens", "{chunk}");
        assert!(chunk.get("model").is_none(), "{chunk}");
        assert!(chunk.get("created").is_none(), "{chunk}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_raw_generate_emits_final_usage_without_continuous_usage() {
    let (mut app, engine_task) = test_app_with_stream_output_specs(vec![
        (vec![33], None),
        (vec![44], Some(EngineCoreFinishReason::Stop)),
    ])
    .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "request_id": "raw-stream-final-usage",
                        "token_ids": [11, 22],
                        "stream": true,
                        "stream_options": {
                            "include_usage": true
                        },
                        "sampling_params": {
                            "max_tokens": 2
                        }
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_data_payloads(&text);
    assert_eq!(payloads.len(), 4, "{text}");

    let first: serde_json::Value = serde_json::from_str(payloads[0]).expect("first chunk json");
    assert_eq!(first["choices"][0]["token_ids"], json!([33]));
    assert!(first.get("usage").is_none());

    let second: serde_json::Value = serde_json::from_str(payloads[1]).expect("second chunk json");
    assert_eq!(second["choices"][0]["token_ids"], json!([44]));
    assert_eq!(second["choices"][0]["finish_reason"], "stop");
    assert!(second.get("usage").is_none());

    let usage: serde_json::Value = serde_json::from_str(payloads[2]).expect("usage chunk json");
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], 2);
    assert_eq!(usage["usage"]["completion_tokens"], 2);
    assert_eq!(usage["usage"]["total_tokens"], 4);
    assert_eq!(payloads[3], "[DONE]");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_raw_generate_emits_empty_finish_chunk() {
    let (mut app, engine_task) = test_app_with_stream_output_specs(vec![
        (vec![33], None),
        (vec![], Some(EngineCoreFinishReason::Stop)),
    ])
    .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "request_id": "raw-stream-empty-finish",
                        "token_ids": [11, 22],
                        "stream": true,
                        "sampling_params": {
                            "max_tokens": 2
                        }
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_data_payloads(&text);
    assert_eq!(payloads.len(), 3, "{text}");

    let first: serde_json::Value = serde_json::from_str(payloads[0]).expect("first chunk json");
    assert_eq!(first["choices"][0]["token_ids"], json!([33]));
    assert!(first["choices"][0].get("finish_reason").is_none());

    let second: serde_json::Value = serde_json::from_str(payloads[1]).expect("second chunk json");
    assert_eq!(second["choices"][0]["token_ids"], json!([]));
    assert_eq!(second["choices"][0]["finish_reason"], "stop");
    assert_eq!(payloads[2], "[DONE]");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_raw_generate_error_finish_returns_sse_error() {
    let (mut app, engine_task) =
        test_app_with_stream_output_specs(vec![(vec![], Some(EngineCoreFinishReason::Error))])
            .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "request_id": "raw-stream-error",
                        "token_ids": [11, 22],
                        "stream": true,
                        "stream_options": {
                            "include_usage": true
                        },
                        "sampling_params": {
                            "max_tokens": 2
                        }
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");

    assert!(text.contains("\"type\":\"InternalServerError\""), "{text}");
    assert!(text.contains("Internal server error"), "{text}");
    assert!(!text.contains("\"finish_reason\":\"error\""), "{text}");
    assert!(!text.contains("\"usage\":"), "{text}");
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_raw_generate_error_finish_returns_internal_server_error() {
    let (mut app, engine_task) =
        test_app_with_stream_output_specs(vec![(vec![], Some(EngineCoreFinishReason::Error))])
            .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "token_ids": [11, 22],
                        "sampling_params": {"max_tokens": 2}
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let error: serde_json::Value = serde_json::from_slice(&body).expect("error json");
    assert_eq!(error["error"]["type"], "InternalServerError");
    assert_eq!(error["error"]["message"], "Internal server error");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn raw_generate_rejects_empty_token_ids() {
    let (mut app, _engine_task) = test_app().await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "token_ids": [],
                        "sampling_params": {}
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["param"], "token_ids");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn raw_generate_rejects_invalid_parallel_sampling() {
    let (mut app, _engine_task) = test_app().await;

    for (sampling_params, message) in [
        (json!({"n": 0}), "n must be at least 1"),
        (
            json!({"n": 2, "temperature": 0.0}),
            "n must be 1 when using greedy sampling",
        ),
    ] {
        let (status, json) = post_json(
            &mut app,
            "/inference/v1/generate",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "token_ids": [11, 22],
                "sampling_params": sampling_params
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
        assert!(
            json["error"]["message"].as_str().is_some_and(|text| text.contains(message)),
            "{json}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn raw_generate_n_returns_one_choice_per_sample() {
    let (mut app, engine_task, requests) =
        test_app_with_parallel_samples(two_sample_outputs()).await;
    let (status, json) = post_json(
        &mut app,
        "/inference/v1/generate",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "request_id": "raw-n",
            "token_ids": [11, 22],
            "sampling_params": {"n": 2, "seed": 7}
        }),
    )
    .await;
    // Checked first: an unexpected error leaves the engine waiting for samples.
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");

    let requests = requests.await.expect("engine requests");
    let mut children = requests
        .iter()
        .map(|request| {
            (
                request.request_id.clone(),
                request.external_req_id.clone(),
                request.sampling_params.as_ref().and_then(|params| params.seed),
            )
        })
        .collect::<Vec<_>>();
    children.sort();
    assert_eq!(
        children,
        [
            (
                "0_generate-tokens-raw-n".to_string(),
                Some("generate-tokens-raw-n".to_string()),
                Some(7)
            ),
            (
                "1_generate-tokens-raw-n".to_string(),
                Some("generate-tokens-raw-n".to_string()),
                Some(8)
            ),
        ]
    );

    assert_eq!(json["request_id"], "generate-tokens-raw-n");
    let choices = json["choices"]
        .as_array()
        .expect("choices")
        .iter()
        .map(|choice| {
            (
                choice["index"].clone(),
                choice["token_ids"].clone(),
                choice["finish_reason"].clone(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        choices,
        [
            (json!(0), json!([104, 105, 33]), json!("stop")),
            (json!(1), json!([121, 111]), json!("length")),
        ]
    );
    // The prompt counts once; completion tokens add up over the samples.
    assert_eq!(json["usage"]["prompt_tokens"], 2);
    assert_eq!(json["usage"]["completion_tokens"], 5);
    assert_eq!(json["usage"]["total_tokens"], 7);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_raw_generate_n_sends_prompt_once_and_one_usage_chunk() {
    let (mut app, engine_task, _requests) =
        test_app_with_parallel_samples(two_sample_outputs()).await;
    let (status, json) = post_json(
        &mut app,
        "/inference/v1/generate",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "stream": true,
            "stream_options": {"include_usage": true},
            "return_token_ids": true,
            "sampling_params": {"n": 2}
        }),
    )
    .await;
    // Checked first: an unexpected error leaves the engine waiting for samples.
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");
    let text = json["raw"].as_str().expect("SSE body");
    let payloads = sse_json_payloads(text);

    for (index, token_ids, finish_reason) in [
        (0, vec![104, 105, 33], "stop"),
        (1, vec![121, 111], "length"),
    ] {
        let choice_chunks = payloads
            .iter()
            .filter_map(|payload| payload["choices"].as_array()?.first())
            .filter(|choice| choice["index"] == json!(index))
            .collect::<Vec<_>>();
        let streamed = choice_chunks
            .iter()
            .flat_map(|choice| choice["token_ids"].as_array().cloned().unwrap_or_default())
            .collect::<Vec<_>>();
        assert_eq!(json!(streamed), json!(token_ids), "{text}");
        let finish_reasons = choice_chunks
            .iter()
            .filter_map(|choice| choice["finish_reason"].as_str())
            .collect::<Vec<_>>();
        assert_eq!(finish_reasons, [finish_reason], "{text}");
    }

    let prompt_chunks = payloads
        .iter()
        .filter(|payload| !payload["prompt_token_ids"].is_null())
        .collect::<Vec<_>>();
    assert_eq!(prompt_chunks.len(), 1, "{text}");
    assert_eq!(prompt_chunks[0]["prompt_token_ids"], json!([11, 22]));

    let usage_chunks = payloads
        .iter()
        .filter(|payload| payload["choices"] == json!([]))
        .collect::<Vec<_>>();
    assert_eq!(usage_chunks.len(), 1, "{text}");
    assert_eq!(usage_chunks[0]["usage"]["prompt_tokens"], 2);
    assert_eq!(usage_chunks[0]["usage"]["completion_tokens"], 5);
    assert_eq!(usage_chunks[0]["usage"]["total_tokens"], 7);
    assert_eq!(payloads.last(), Some(usage_chunks[0]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn raw_generate_rejects_streaming_prompt_logprobs() {
    let (mut app, _engine_task) = test_app().await;

    for prompt_logprobs in [0, 1] {
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/inference/v1/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "Qwen/Qwen1.5-0.5B-Chat",
                            "token_ids": [11, 22],
                            "stream": true,
                            "sampling_params": {
                                "prompt_logprobs": prompt_logprobs
                            }
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
        assert_eq!(json["error"]["param"], "sampling_params");
        assert_eq!(
            json["error"]["message"],
            "`prompt_logprobs` are not available when `stream=true`."
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn raw_generate_rejects_wrong_model() {
    let (mut app, _engine_task) = test_app().await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/inference/v1/generate")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "wrong-model",
                        "token_ids": [11, 22],
                        "sampling_params": {}
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_happy_path_returns_sse_stream() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": true,
                        "stream_options": {"include_usage": true}
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers().get("content-type").and_then(|value| value.to_str().ok()),
        Some("text/event-stream; charset=utf-8")
    );

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_data_payloads(&text);
    assert_shared_openai_stream_envelope(
        &sse_json_payloads(&text),
        "text_completion",
        "Qwen/Qwen1.5-0.5B-Chat",
    );
    let usage_index = payloads
        .iter()
        .position(|payload| payload.contains("\"usage\":"))
        .expect("usage chunk");
    let done_index =
        payloads.iter().position(|payload| *payload == "[DONE]").expect("done sentinel");

    assert!(
        payloads.iter().any(|payload| payload.contains("\"text\":\"h\"")),
        "{text}"
    );
    assert!(usage_index < done_index, "{text}");

    let chunks = sse_json_payloads(&text);
    let choice_chunks: Vec<_> =
        chunks.iter().filter(|chunk| chunk["choices"] != json!([])).collect();
    let (final_chunk, non_final_chunks) =
        choice_chunks.split_last().expect("stream must contain choice chunks");
    assert!(!non_final_chunks.is_empty(), "{text}");
    for chunk in non_final_chunks {
        let choice = &chunk["choices"][0];
        assert_eq!(
            choice.get("finish_reason"),
            Some(&serde_json::Value::Null),
            "non-final choice must include finish_reason: null: {choice}",
        );
    }
    assert_eq!(final_chunk["choices"][0]["finish_reason"], "stop");

    let usage_chunk: serde_json::Value =
        serde_json::from_str(payloads[usage_index]).expect("usage chunk json");
    assert_eq!(usage_chunk["choices"], json!([]));
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_stream_continuous_usage_stats_adds_usage_to_chunks() {
    let (app, engine_task) = test_app_with_stream_output_specs(default_stream_output_specs()).await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": true,
                        "stream_options": {
                            "include_usage": true,
                            "continuous_usage_stats": true
                        }
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_json_payloads(&text);

    assert!(
        payloads.iter().all(|payload| payload.get("usage").is_some()),
        "{text}"
    );
    assert!(
        payloads.iter().any(|payload| {
            payload["choices"].as_array().is_some_and(|choices| !choices.is_empty())
                && payload["usage"]["completion_tokens"] == json!(1)
        }),
        "{text}"
    );
    let usage_chunk = payloads
        .iter()
        .find(|payload| payload["choices"] == json!([]))
        .expect("final usage chunk");
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_echo_stream_emits_separate_prompt_chunk() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "echo": true,
                        "stream": true,
                        "stream_options": {"include_usage": true},
                        "add_special_tokens": false
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_data_payloads(&text);
    let hello_index = payloads
        .iter()
        .position(|payload| payload.contains("\"text\":\"hello\""))
        .expect("prompt echo chunk");
    let h_index = payloads
        .iter()
        .position(|payload| payload.contains("\"text\":\"h\""))
        .expect("first generation chunk");

    assert!(hello_index < h_index, "{text}");
    assert!(
        payloads.iter().any(|payload| payload.contains("\"text\":\"i\"")),
        "{text}"
    );

    let usage_chunk: serde_json::Value = serde_json::from_str(
        payloads
            .iter()
            .find(|payload| payload.contains("\"usage\":"))
            .expect("usage chunk"),
    )
    .expect("usage chunk json");
    assert_eq!(usage_chunk["usage"]["prompt_tokens"], 5);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 3);
}

/// Under `--skip-tokenizer-init`, token-ID completions run and return no text,
/// and everything that needs the tokenizer is a 400. Chat requests are covered
/// by `vllm-chat`'s tokenizer-less backend.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn skip_tokenizer_init_serves_token_id_completions_only() {
    let (mut app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::without_tokenizer()),
        default_stream_output_specs(),
    )
    .await;
    let completion = |extra: serde_json::Value| {
        let mut body = json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": [104, 105]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        body
    };

    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        completion(json!({"return_token_ids": true})),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(status, StatusCode::OK, "{json}");
    let choice = &json["choices"][0];
    assert_eq!(choice["text"], "");
    assert_eq!(choice["prompt_token_ids"], json!([104, 105]));
    assert_eq!(choice["token_ids"].as_array().map(Vec::len), Some(3));

    let mut errors = Vec::new();
    for (uri, body) in [
        ("/v1/completions", completion(json!({"prompt": "hi"}))),
        ("/v1/completions", completion(json!({"echo": true}))),
        (
            "/v1/completions",
            completion(json!({"stop": ["x"], "request_id": "stop"})),
        ),
        ("/v1/completions", completion(json!({"logprobs": 2}))),
        (
            "/v1/completions",
            completion(json!({"structured_outputs": {"choice": ["a", "b"]}})),
        ),
        ("/tokenize", json!({"prompt": "hi"})),
        ("/detokenize", json!({"tokens": [104]})),
        (
            "/generative_scoring",
            json!({"query": "hi", "items": [[104]], "label_token_ids": [1]}),
        ),
    ] {
        let (status, json) = post_json(&mut app, uri, body).await;
        errors.push(format!("{uri} {status}: {}", json["error"]["message"]));
    }
    expect_test::expect![[r#"
        [
            "/v1/completions 400 Bad Request: \"this request needs a tokenizer, which is not loaded when `--skip-tokenizer-init` is set\"",
            "/v1/completions 400 Bad Request: \"Failed to decode token-ID prompt for echo: this request needs a tokenizer, which is not loaded when `--skip-tokenizer-init` is set\"",
            "/v1/completions 400 Bad Request: \"text request `cmpl-stop` stop strings require detokenization; enable it or use stop token IDs\"",
            "/v1/completions 400 Bad Request: \"this request needs a tokenizer, which is not loaded when `--skip-tokenizer-init` is set\"",
            "/v1/completions 400 Bad Request: \"this request needs a tokenizer, which is not loaded when `--skip-tokenizer-init` is set\"",
            "/tokenize 400 Bad Request: \"this request needs a tokenizer, which is not loaded when `--skip-tokenizer-init` is set\"",
            "/detokenize 400 Bad Request: \"this request needs a tokenizer, which is not loaded when `--skip-tokenizer-init` is set\"",
            "/generative_scoring 400 Bad Request: \"this request needs a tokenizer, which is not loaded when `--skip-tokenizer-init` is set\"",
        ]
    "#]].assert_debug_eq(&errors);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_echo_stream_decodes_token_id_prompt_chunk() {
    let prompt_token_ids = bytes_to_token_ids(b"hello");
    let expected_prompt_token_ids = prompt_token_ids.clone();
    let (app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::new()),
        move |request| {
            assert_eq!(
                decode_prompt_token_ids(request).as_deref(),
                Some(expected_prompt_token_ids.as_slice())
            );
        },
    )
    .await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": prompt_token_ids,
                        "echo": true,
                        "stream": true,
                        "stream_options": {"include_usage": true}
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_data_payloads(&text);
    let hello_index = payloads
        .iter()
        .position(|payload| payload.contains("\"text\":\"hello\""))
        .expect("prompt echo chunk");
    let h_index = payloads
        .iter()
        .position(|payload| payload.contains("\"text\":\"h\""))
        .expect("first generation chunk");

    assert!(hello_index < h_index, "{text}");

    let usage_chunk: serde_json::Value = serde_json::from_str(
        payloads
            .iter()
            .find(|payload| payload.contains("\"usage\":"))
            .expect("usage chunk"),
    )
    .expect("usage chunk json");
    assert_eq!(usage_chunk["usage"]["prompt_tokens"], 5);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 3);
}

/// With prompt truncation, a token-ID prompt echoes the text of the tokens
/// the engine receives, like Python's renderer (vllm-project/vllm#61876).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_echo_reports_the_truncated_prompt() {
    let (app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::new()),
        |request| {
            assert_eq!(
                decode_prompt_token_ids(request).as_deref(),
                Some(bytes_to_token_ids(b"world").as_slice())
            );
        },
    )
    .await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": bytes_to_token_ids(b"hello world"),
                        "echo": true,
                        "truncate_prompt_tokens": 5,
                        "stream": false
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["choices"][0]["text"], "worldhi");
    assert_eq!(json["usage"]["prompt_tokens"], 5);
}

/// A truncated token-ID prompt streams the decoded tokens that remain; a
/// text prompt echoes its text as sent, like Python.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_echo_stream_reports_the_truncated_prompt() {
    let cases = [
        (json!(bytes_to_token_ids(b"hello world")), "hello"),
        (json!("hello world"), "hello world"),
    ];
    for (prompt, echoed) in cases {
        let (app, engine_task) = test_app_with_engine_handle().await;
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "Qwen/Qwen1.5-0.5B-Chat",
                            "prompt": prompt,
                            "echo": true,
                            "truncate_prompt_tokens": 5,
                            "truncation_side": "right",
                            "stream": true
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");

        assert_eq!(response.status(), StatusCode::OK);

        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let text = String::from_utf8(body.to_vec()).expect("utf8 body");
        let first_chunk: serde_json::Value =
            serde_json::from_str(sse_data_payloads(&text)[0]).expect("first chunk json");
        assert_eq!(first_chunk["choices"][0]["text"], echoed, "{text}");
    }
}

/// Chat echoes the last assistant message, which prompt truncation does not
/// change, so the two combine like in Python.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_echo_stream_with_prompt_truncation() {
    let (app, engine_task) = test_app_with_backend_and_engine_request_check(
        Arc::new(FakeChatBackend::new()),
        |request| {
            assert_eq!(
                decode_prompt_token_ids(request).as_ref().map(Vec::len),
                Some(4)
            );
        },
    )
    .await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "messages": [
                            {"role": "user", "content": "hello"},
                            {"role": "assistant", "content": "Sure, "}
                        ],
                        "add_generation_prompt": false,
                        "continue_final_message": true,
                        "echo": true,
                        "truncate_prompt_tokens": 4,
                        "stream": true
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let contents: Vec<_> = sse_data_payloads(&text)
        .into_iter()
        .filter_map(|payload| serde_json::from_str::<serde_json::Value>(payload).ok())
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(contents.concat(), "Sure, hi", "{text}");
}

/// Like Python, a streamed echo with `logprobs` reports the prompt tokens'
/// logprobs with the echoed prompt, and the generated tokens' offsets continue
/// after the reported prompt tokens rather than after the prompt text.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_echo_stream_reports_prompt_logprobs() {
    for return_tokens_as_token_ids in [false, true] {
        let ipc = IpcNamespace::new().expect("create ipc namespace");
        let handshake_address = ipc.handshake_endpoint();
        let engine_task = MockEngineTask::new(spawn_mock_engine_task(
            handshake_address.clone(),
            b"engine-openai-completion-echo-stream-logprobs".to_vec(),
            |dealer, push| {
                boxed_test_future(async move {
                    let add = recv_engine_message(dealer).await;
                    let request: EngineCoreRequest =
                        rmp_serde::from_slice(&add[1]).expect("decode request");
                    let params = request.sampling_params.as_ref().expect("sampling params");
                    assert_eq!(params.prompt_logprobs, Some(1));
                    for (token_id, alternate_token_id, prompt_logprobs, finish_reason) in [
                        (b'h', b'H', Some(prompt_logprobs_for_hello()), None),
                        (b'i', b'I', None, Some(EngineCoreFinishReason::Length)),
                    ] {
                        send_outputs(
                            push,
                            RequestBatchOutputs {
                                outputs: vec![request_output_with_logprobs(
                                    &request.request_id,
                                    vec![token_id as u32],
                                    finish_reason,
                                    None,
                                    Some(sample_logprobs_for_token(
                                        token_id as u32,
                                        alternate_token_id as u32,
                                    )),
                                    prompt_logprobs,
                                )],
                                ..Default::default()
                            }
                            .into(),
                        )
                        .await;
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
        let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
        let mut app = build_router(Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        )));

        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "Qwen/Qwen1.5-0.5B-Chat",
                            "prompt": "hello",
                            "stream": true,
                            "echo": true,
                            "logprobs": 1,
                            "return_tokens_as_token_ids": return_tokens_as_token_ids,
                            "add_special_tokens": false
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let text = String::from_utf8(body.to_vec()).expect("utf8 body");

        let choices: Vec<_> = sse_json_payloads(&text)
            .into_iter()
            .map(|chunk| chunk["choices"][0].clone())
            .filter(|choice| choice["logprobs"].is_object())
            .map(|choice| {
                let logprobs = &choice["logprobs"];
                json!([
                    choice["text"],
                    logprobs["tokens"],
                    logprobs["token_logprobs"],
                    logprobs["top_logprobs"][0],
                    logprobs["text_offset"],
                ])
            })
            .collect();
        // As token IDs, each `token_id:NNN` string is 12 characters, so the
        // generated offsets start after 60 characters, not after `hello`.
        let expected = if return_tokens_as_token_ids {
            [
                json!([
                    "hello",
                    [
                        "token_id:104",
                        "token_id:101",
                        "token_id:108",
                        "token_id:108",
                        "token_id:111"
                    ],
                    [
                        null,
                        widened(-0.3),
                        widened(-0.4),
                        widened(-0.45),
                        widened(-0.5)
                    ],
                    null,
                    [0, 12, 24, 36, 48],
                ]),
                json!(["h", ["token_id:104"], [widened(-0.1)], {"token_id:104": widened(-0.1), "token_id:72": widened(-0.2)}, [60]]),
                json!(["i", ["token_id:105"], [widened(-0.1)], {"token_id:105": widened(-0.1), "token_id:73": widened(-0.2)}, [72]]),
            ]
        } else {
            [
                json!([
                    "hello",
                    ["h", "e", "l", "l", "o"],
                    [
                        null,
                        widened(-0.3),
                        widened(-0.4),
                        widened(-0.45),
                        widened(-0.5)
                    ],
                    null,
                    [0, 1, 2, 3, 4],
                ]),
                json!(["h", ["h"], [widened(-0.1)], {"h": widened(-0.1), "H": widened(-0.2)}, [5]]),
                json!(["i", ["i"], [widened(-0.1)], {"i": widened(-0.1), "I": widened(-0.2)}, [6]]),
            ]
        };
        assert_eq!(choices, expected, "{text}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn reasoning_blocks_are_mapped_to_reasoning_sse_chunks() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        vec![
            (token_ids("<think>"), None),
            (bytes_to_token_ids(b"think "), None),
            (token_ids("more</think>"), None),
            (
                bytes_to_token_ids(b"answer"),
                Some(EngineCoreFinishReason::Length),
            ),
        ],
    )
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");

    assert!(text.contains("\"reasoning\":\"think \""), "{text}");
    assert!(text.contains("\"reasoning\":\"more\""), "{text}");
    assert!(text.contains("\"content\":\"answer\""), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn include_reasoning_false_suppresses_reasoning_in_non_stream_chat() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        vec![
            (token_ids("<think>think</think>"), None),
            (
                bytes_to_token_ids(b"answer"),
                Some(EngineCoreFinishReason::Length),
            ),
        ],
    )
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "include_reasoning": false,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let json: serde_json::Value = serde_json::from_str(&text).expect("decode json");

    assert_eq!(json["choices"][0]["message"]["content"], "answer");
    // Suppressed fields are serialized as explicit `null` on non-streaming
    // responses.
    assert!(
        json["choices"][0]["message"]["reasoning"].is_null(),
        "{text}"
    ); // The auto-selected reasoning parser still counts the hidden reasoning.
    assert_eq!(
        json["usage"]["completion_tokens_details"],
        json!({"reasoning_tokens": 5}),
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn include_reasoning_false_suppresses_non_stream_output_metadata() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-hidden-reasoning-logprobs".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            boxed_test_future(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);
                let reasoning_token_ids = token_ids("<think>think</think>");
                let answer_token_ids = bytes_to_token_ids(b"answer");

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output_with_logprobs(
                                &request.request_id,
                                reasoning_token_ids.clone(),
                                None,
                                None,
                                Some(sample_logprobs_for_tokens(&reasoning_token_ids)),
                                None,
                            ),
                            request_output_with_logprobs(
                                &request.request_id,
                                answer_token_ids.clone(),
                                Some(EngineCoreFinishReason::Length),
                                None,
                                Some(sample_logprobs_for_tokens(&answer_token_ids)),
                                None,
                            ),
                        ],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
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
        test_llm(client),
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
    );
    let mut app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": false,
                        "include_reasoning": false,
                        "logprobs": true,
                        "return_token_ids": true,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let json: serde_json::Value = serde_json::from_str(&text).expect("decode json");
    let choice = json["choices"][0].as_object().expect("choice object");

    assert_eq!(json["choices"][0]["message"]["content"], "answer");
    // Suppressed fields are serialized as explicit `null` on non-streaming
    // responses.
    assert!(
        json["choices"][0]["message"]["reasoning"].is_null(),
        "{text}"
    );
    assert!(choice["logprobs"].is_null(), "{text}");
    assert!(choice["token_ids"].is_null(), "{text}");
    assert!(json["prompt_token_ids"].is_array(), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tool_calls_are_mapped_to_tool_call_sse_chunks() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        weather_tool_call_output_specs(),
    )
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "messages": [{"role": "user", "content": "hello"}],
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get weather",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}}
                                }
                            }
                        }]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");

    assert!(text.contains("\"tool_calls\":"), "{text}");
    assert!(text.contains("\"name\":\"get_weather\""), "{text}");
    assert!(
        text.contains("\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\""),
        "{text}"
    );
    assert!(text.contains("\"finish_reason\":\"tool_calls\""), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn named_tool_choice_uses_stop_finish_reason() {
    for stream in [false, true] {
        let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
            Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
            weather_tool_call_output_specs(),
        )
        .await;

        let response = app
            .clone()
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "Qwen/Qwen1.5-0.5B-Chat",
                            "stream": stream,
                            "messages": [{"role": "user", "content": "hello"}],
                            "tools": [{
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "description": "Get weather",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {"city": {"type": "string"}}
                                    }
                                }
                            }],
                            "tool_choice": {
                                "type": "function",
                                "function": {"name": "get_weather"}
                            }
                        })
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        engine_task.await.expect("mock engine task");
        let text = String::from_utf8(body.to_vec()).expect("utf8 body");

        assert!(text.contains("\"tool_calls\":"), "{text}");
        assert!(text.contains("\"name\":\"get_weather\""), "{text}");
        assert!(text.contains("\"finish_reason\":\"stop\""), "{text}");
        assert!(!text.contains("\"finish_reason\":\"tool_calls\""), "{text}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tool_call_sse_chunks_can_carry_logprobs() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-chat-tools-logprobs".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                let request = decode_add_request(&add);

                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output_with_logprobs(
                            &request.request_id,
                            token_ids("<think>Need tool.</think>"),
                            None,
                            None,
                            Some(sample_logprobs_for_tokens(&token_ids(
                                "<think>Need tool.</think>",
                            ))),
                            None,
                        )],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output_with_logprobs(
                            &request.request_id,
                            bytes_to_token_ids(b"<tool_call>\n{\"name\":\"get_weather\", "),
                            None,
                            None,
                            Some(sample_logprobs_for_tokens(&bytes_to_token_ids(
                                b"<tool_call>\n{\"name\":\"get_weather\", ",
                            ))),
                            None,
                        )],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output_with_logprobs(
                            &request.request_id,
                            bytes_to_token_ids(
                                b"\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>",
                            ),
                            Some(EngineCoreFinishReason::Stop),
                            None,
                            Some(sample_logprobs_for_tokens(&bytes_to_token_ids(
                                b"\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>",
                            ))),
                            None,
                        )],
                        finished_requests: Some(BTreeSet::from([request.request_id.clone()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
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
        test_llm(client),
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
    );
    let app = build_router(Arc::new(AppState::new(
        vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
        chat,
    )));

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "logprobs": true,
                        "messages": [{"role": "user", "content": "hello"}],
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get weather",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}}
                                }
                            }
                        }]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.finish().await;
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");

    assert!(text.contains("\"tool_calls\":"), "{text}");
    assert!(text.contains("\"logprobs\":{\"content\":"), "{text}");
}

/// Like Python, omitted and empty `tools` render the same: `auto` falls back to
/// `none`, while `required` and a named choice have no tool to call.
#[tokio::test]
async fn chat_render_treats_empty_tools_as_omitted() {
    let mut app = test_render_app();
    let base = json!({
        "model": "render-model",
        "messages": [{"role": "user", "content": "hello"}],
    });
    let (status, mut without_tools) =
        post_json(&mut app, "/v1/chat/completions/render", base.clone()).await;
    assert_eq!(status, StatusCode::OK, "{without_tools}");
    without_tools["request_id"].take();

    for tools in [json!(null), json!([])] {
        for tool_choice in [json!(null), json!("none"), json!("auto")] {
            let mut body = base.clone();
            body["tools"] = tools.clone();
            body["tool_choice"] = tool_choice;
            let (status, mut rendered) =
                post_json(&mut app, "/v1/chat/completions/render", body.clone()).await;
            assert_eq!(status, StatusCode::OK, "{body}: {rendered}");
            rendered["request_id"].take();
            assert_eq!(rendered, without_tools, "{body}");
        }

        let mut body = base.clone();
        body["tools"] = tools;
        body["tool_choice"] = json!("required");
        let (status, error) =
            post_json(&mut app, "/v1/chat/completions/render", body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        expect_test::expect![[r#"
            {
              "error": {
                "message": "tool_choice requires at least one available tool",
                "type": "BadRequestError",
                "param": "tool_choice",
                "code": 400
              }
            }"#]]
        .assert_eq(&serde_json::to_string_pretty(&error).unwrap());
    }

    let mut body = base;
    body["tools"] = json!([]);
    body["tool_choice"] = json!({"type": "function", "function": {"name": "f"}});
    let (status, error) = post_json(&mut app, "/v1/chat/completions/render", body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    expect_test::expect![[r#"
        {
          "error": {
            "message": "tool_choice function `f` was not found in the available tools",
            "type": "BadRequestError",
            "param": "tool_choice",
            "code": 400
          }
        }"#]]
    .assert_eq(&serde_json::to_string_pretty(&error).unwrap());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn streaming_chat_prompt_logprobs_are_rejected() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "stream": true,
                        "prompt_logprobs": 1,
                        "messages": [{"role": "user", "content": "hello"}]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    engine_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn reset_prefix_cache_route_sends_expected_utility_call() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("reset_prefix_cache"));
            assert_eq!(
                array[3],
                Value::Array(vec![Value::from(true), Value::from(true)])
            );

            send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/reset_prefix_cache?reset_running_requests=true&reset_external=true")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("json body"),
        json!({"success": true})
    );
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn reset_prefix_cache_route_accepts_python_spelled_bool_query_values() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("reset_prefix_cache"));
            assert_eq!(
                array[3],
                Value::Array(vec![Value::from(true), Value::from(false)])
            );

            send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/reset_prefix_cache?reset_running_requests=True&reset_external=0")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn reset_mm_cache_route_sends_expected_utility_call() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("reset_mm_cache"));
            assert_eq!(array[3], Value::Array(Vec::new()));

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/reset_mm_cache")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(body.is_empty());
    engine_task.await.expect("mock engine task");
}

/// `/reset_mm_cache` must also clear the frontend-side (P0) shm cache, so
/// both sides of the cache stay in sync.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn reset_mm_cache_route_clears_shm_processor_cache() {
    use llm_multimodal::{Modality, PromptReplacement};

    let cache = Arc::new(
        MmProcessorShmCache::create(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            data_buffer_size: 1 << 20,
            max_object_size: 1 << 17,
        })
        .expect("create shm cache"),
    );
    cache.set_n_readers(1);
    let metrics = vllm_metrics::Metrics::new();
    cache.set_metrics(metrics.mm_cache.resolve("model", 0));
    let logged_hit_rate = || {
        let recent = metrics.mm_cache.recent.get_or_create_owned(&vllm_metrics::EngineLabels {
            model_name: "model".to_string(),
            engine: 0,
        });
        vllm_metrics::CachingMetrics::hit_rate_percent([&recent])
    };
    let item: MmKwargsItem = [(
        "image_grid_thw".to_string(),
        MmFieldElem {
            data: Some(MmKwargValue::List(vec![
                MmKwargValue::Int(1),
                MmKwargValue::Int(2),
                MmKwargValue::Int(3),
            ])),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
        },
    )]
    .into_iter()
    .collect();
    let replacement = Arc::new(PromptReplacement::sequence(
        Modality::Image,
        "<image>",
        vec![1; 2],
    ));
    let cached_replacement = Arc::downgrade(&replacement);
    let stored = cache
        .pins()
        .put_or_inline(
            "mm-hash-0",
            vllm_chat::multimodal::MmCacheItem {
                data: item,
                replacement,
            },
        )
        .data;
    assert!(
        stored.contains_key("address"),
        "item should be stored in shm"
    );
    assert!(cache.is_cached("mm-hash-0"));
    cache.pins().record_lookups(2, 1);
    assert_eq!(logged_hit_rate(), Some(50.0));

    let (state, engine_task) = test_admin_state_with_mm_cache_and_engine_script(
        default_ready_response(),
        Arc::new(FakeChatBackend::new()),
        Some(cache.clone()),
        |state| state,
        |dealer, push| {
            boxed_test_future(async move {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);

                let payload = decode_value(&utility[1]).expect("decode utility payload");
                let array = payload.as_array().expect("utility payload array");
                let call_id = array[1].as_u64().expect("call id");

                assert_eq!(array[2], Value::from("reset_mm_cache"));
                assert_eq!(array[3], Value::Array(Vec::new()));

                send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
            })
        },
    )
    .await;
    let mut app = build_router_with_gates(
        state,
        RouteGates {
            dev_mode: true,
            ..RouteGates::default()
        },
    );

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/reset_mm_cache")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(!cache.is_cached("mm-hash-0"), "shm cache should be cleared");
    assert!(cached_replacement.upgrade().is_none());
    assert_eq!(logged_hit_rate(), None);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn reset_encoder_cache_route_sends_expected_utility_call() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("reset_encoder_cache"));
            assert_eq!(array[3], Value::Array(Vec::new()));

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/reset_encoder_cache")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(body.is_empty());
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn collective_rpc_route_sends_expected_utility_call_and_returns_results() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("collective_rpc"));
            assert_eq!(
                array[3],
                Value::Array(vec![
                    Value::from("echo_args_kwargs"),
                    Value::from(1.5_f64),
                    Value::Array(vec![Value::from("arg1"), Value::from("arg2")]),
                    Value::Map(vec![
                        (Value::from("key1"), Value::from("value1")),
                        (Value::from("key2"), Value::from("value2")),
                    ]),
                ])
            );

            send_outputs(
                push,
                utility_outputs(
                    call_id,
                    UtilityResultEnvelope::without_type_info(Value::Array(vec![Value::Map(vec![
                        (
                            Value::from("args"),
                            Value::Array(vec![Value::from("arg1"), Value::from("arg2")]),
                        ),
                        (
                            Value::from("kwargs"),
                            Value::Map(vec![
                                (Value::from("key1"), Value::from("value1")),
                                (Value::from("key2"), Value::from("value2")),
                            ]),
                        ),
                        (Value::from("total_items"), Value::from(4_u64)),
                    ])])),
                ),
            )
            .await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/collective_rpc")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"method":"echo_args_kwargs","args":["arg1","arg2"],"kwargs":{"key1":"value1","key2":"value2"},"timeout":1.5}"#,
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");

    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({
            "results": [{
                "args": ["arg1", "arg2"],
                "kwargs": {
                    "key1": "value1",
                    "key2": "value2"
                },
                "total_items": 4
            }]
        })
    );
}

async fn admin_app_with_utility_replies(
    calls: Vec<(serde_json::Value, serde_json::Value)>,
) -> (axum::Router, MockEngineTask) {
    test_admin_app_with_engine_script(move |dealer, push| {
        boxed_test_future(async move {
            for (args, reply) in calls {
                let frames = recv_engine_message(dealer).await;
                let request: EngineCoreUtilityRequest =
                    rmp_serde::from_slice(&frames[1]).expect("decode utility request");
                assert_eq!(request.method_name, "collective_rpc");
                assert_eq!(request.args, rmpv::ext::to_value(args).unwrap());
                let call_id = request.call_id.as_u64().expect("call id");
                send_outputs(push, utility_outputs(call_id, utility_result_value(reply))).await;
            }
        })
    })
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_checker_route_merges_worker_checksums_and_compares() {
    let conflict = "Weight checker requires a resident speculative draft model.";
    let (mut app, engine_task) = admin_app_with_utility_replies(vec![
        (
            json!(["compute_weight_checksums", null, ["target"], {}]),
            json!([{"tp0:a": "1"}, {"tp1:a": "2"}]),
        ),
        (
            json!(["weight_checker_conflict", null, ["both", false], {}]),
            json!([null, null]),
        ),
        (
            json!(["compute_weight_checksums", null, ["both"], {}]),
            json!([{"tp0:a": "1", "draft:tp0:a": "2"}]),
        ),
        (
            json!(["reset_weights", null, ["target"], {}]),
            json!([null]),
        ),
        (
            json!(["weight_checker_conflict", null, ["draft", true], {}]),
            json!([null]),
        ),
        (json!(["reset_weights", null, ["draft"], {}]), json!([null])),
        (
            json!(["weight_checker_conflict", null, ["both", true], {}]),
            json!([null, conflict]),
        ),
    ])
    .await;

    let (status, body) =
        post_json(&mut app, "/weight_checker", json!({"action": "checksum"})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"checksums": {"tp0:a": "1", "tp1:a": "2"}}));

    let baseline = json!({"tp0:a": "1", "draft:tp0:a": "9", "draft:tp2:a": "3"});
    let (status, body) = post_json(
        &mut app,
        "/weight_checker",
        json!({"action": "compare", "model": "both", "baseline": baseline}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({"match": false, "mismatches": ["draft:tp0:a", "draft:tp2:a"]})
    );

    for model in ["target", "draft"] {
        let request = json!({"action": "reset", "model": model});
        let (status, body) = post_json(&mut app, "/weight_checker", request).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, json!({"status": "reset"}));
    }

    let request = json!({"action": "reset", "model": "both"});
    let (status, body) = post_json(&mut app, "/weight_checker", request).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["error"]["message"], conflict);
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn finish_weight_update_compares_weights_against_baseline() {
    let (mut app, engine_task) = admin_app_with_utility_replies(vec![
        (json!(["finish_weight_update", null, [], {}]), json!([null])),
        (
            json!(["compute_weight_checksums", null, ["target"], {}]),
            json!([{"tp0:a": "1"}]),
        ),
    ])
    .await;

    let (status, body) = post_json(
        &mut app,
        "/finish_weight_update",
        json!({"baseline": {"tp0:a": "9"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body,
        json!({"message": "Weight update finished", "match": false, "mismatches": ["tp0:a"]})
    );
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_checker_route_rejects_invalid_requests_before_engine_calls() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, _push| {
        boxed_test_future(async move {
            let message = recv_engine_message(dealer).await;
            panic!("invalid request reached engine: {message:?}");
        })
    })
    .await;
    for body in [
        json!({}),
        json!({"action": "frobnicate"}),
        json!({"action": "compare"}),
        json!({"action": "compare", "baseline": {"k": 1}}),
        json!({"action": "checksum", "model": "invalid"}),
    ] {
        let (status, _) = post_json(&mut app, "/weight_checker", body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn sleep_route_uses_python_compatible_default_query_values() {
    let before = METRICS.render().expect("render metrics");
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("sleep"));
            assert_eq!(
                array[3],
                Value::Array(vec![
                    Value::from(1_u64),
                    Value::from("abort"),
                    Value::from(true),
                ])
            );

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/sleep")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "status": "sleeping", "level": 1 })
    );
    engine_task.await.expect("mock engine task");
    let after = METRICS.render().expect("render metrics");
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"POST\",status=\"2xx\",handler=\"/sleep\""),
        ),
        1.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "vllm:sleep_mode_operation_duration_seconds_count",
            Some("operation=\"sleep\""),
        ),
        1.0
    );
    assert_eq!(
        metric_value(
            &after,
            "vllm:sleep_mode_operations_in_flight",
            Some("operation=\"sleep\""),
        ),
        Some(0.0)
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_request_duration_seconds_count",
            Some("method=\"POST\",handler=\"/sleep\""),
        ),
        1.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn sleep_route_rejects_invalid_query_before_engine_dispatch() {
    let before = METRICS.render().expect("render metrics");
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;
    for query in [
        "level=invalid",
        "level=-1",
        "level=3",
        "mode=invalid",
        "reset_connector=maybe",
    ] {
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method("POST")
                    .uri(format!("/sleep?{query}"))
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{query}");
    }
    engine_task.abort_and_join().await;
    let after = METRICS.render().expect("render metrics");
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"POST\",status=\"4xx\",handler=\"/sleep\""),
        ),
        5.0
    );
    for metric in [
        "vllm:sleep_mode_operation_duration_seconds_count",
        "vllm:sleep_mode_operations_in_flight",
    ] {
        assert_eq!(
            metric_delta(&before, &after, metric, Some("operation=\"sleep\"")),
            0.0
        );
    }
}

async fn assert_route_sends_utility_args(
    uri: &'static str,
    method: &'static str,
    args: Vec<Value>,
) {
    let (app, engine_task) = test_admin_app_with_engine_script(move |dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from(method));
            assert_eq!(array[3], Value::Array(args));

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri(uri)
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn sleep_route_forwards_reset_connector_opt_out() {
    assert_route_sends_utility_args(
        "/sleep?reset_connector=False",
        "sleep",
        vec![Value::from(1_u64), Value::from("abort"), Value::from(false)],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn release_kv_cache_memory_route_forwards_reset_connector_opt_out() {
    assert_route_sends_utility_args(
        "/release_kv_cache_memory?reset_connector=0",
        "release_kv_cache_memory",
        vec![Value::from(false)],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn release_kv_cache_memory_route_sends_expected_utility_call() {
    let before = METRICS.render().expect("render metrics");
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("release_kv_cache_memory"));
            assert_eq!(array[3], Value::Array(vec![Value::from(true)]));

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/release_kv_cache_memory")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "status": "kv_cache_released" })
    );
    engine_task.await.expect("mock engine task");
    let after = METRICS.render().expect("render metrics");
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"POST\",status=\"2xx\",handler=\"/release_kv_cache_memory\""),
        ),
        1.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn release_kv_cache_memory_error_records_http_status_and_operation_duration() {
    let before = METRICS.render().expect("render metrics");
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let call_id =
                payload.as_array().expect("utility payload array")[1].as_u64().expect("call id");
            send_outputs(
                push,
                UtilityCallOutput {
                    output: UtilityOutput {
                        call_id: call_id.into(),
                        failure_message: Some("requires a completed pause first".to_owned()),
                        result: None,
                    },
                    ..Default::default()
                }
                .into(),
            )
            .await;
        })
    })
    .await;
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/release_kv_cache_memory")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let after = METRICS.render().expect("render metrics");
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"POST\",status=\"5xx\",handler=\"/release_kv_cache_memory\""),
        ),
        1.0
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "vllm:sleep_mode_operation_duration_seconds_count",
            Some("operation=\"release_kv_cache_memory\""),
        ),
        1.0
    );
    assert_eq!(
        metric_value(
            &after,
            "vllm:sleep_mode_operations_in_flight",
            Some("operation=\"release_kv_cache_memory\""),
        ),
        Some(0.0)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn cancelled_wake_operation_clears_in_flight_and_is_scraped() {
    let before = METRICS.render().expect("render metrics");
    let (dispatched_tx, dispatched_rx) = tokio::sync::oneshot::channel();
    let (app, engine_task) = test_admin_app_with_engine_script(move |dealer, _push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility payload");
            assert_eq!(
                payload.as_array().expect("utility payload array")[2],
                Value::from("wake_up")
            );
            dispatched_tx.send(()).expect("notify dispatch");
            std::future::pending::<()>().await;
        })
    })
    .await;
    let mut request_app = app.clone();
    let request_task = tokio::spawn(async move {
        request_app
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/wake_up")
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(2), dispatched_rx)
        .await
        .expect("wake dispatch timeout")
        .expect("wake dispatched");
    let active = METRICS.render().expect("render metrics");
    assert_eq!(
        metric_delta(
            &before,
            &active,
            "vllm:sleep_mode_operations_in_flight",
            Some("operation=\"wake\""),
        ),
        1.0
    );
    request_task.abort();
    assert!(request_task.await.expect_err("request cancelled").is_cancelled());
    engine_task.abort_and_join().await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .expect("build scrape request"),
        )
        .await
        .expect("scrape metrics");
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read metrics");
    let after = String::from_utf8(body.to_vec()).expect("utf8 metrics");
    assert_eq!(
        metric_value(
            &after,
            "vllm:sleep_mode_operations_in_flight",
            Some("operation=\"wake\""),
        ),
        Some(0.0)
    );
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "vllm:sleep_mode_operation_duration_seconds_count",
            Some("operation=\"wake\""),
        ),
        1.0
    );
    assert!(!after.contains("rl_sleep_mode"));
    assert!(!after.contains("sleep_mode_operations_total"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn wake_up_route_without_tags_accepts_bool_result() {
    let before = METRICS.render().expect("render metrics");
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("wake_up"));
            assert_eq!(array[3], Value::Array(vec![Value::Nil]));

            send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/wake_up")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "status": "awake", "tags": null })
    );
    engine_task.await.expect("mock engine task");
    let after = METRICS.render().expect("render metrics");
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"POST\",status=\"2xx\",handler=\"/wake_up\""),
        ),
        1.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn wake_up_route_accepts_repeated_tags() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("wake_up"));
            assert_eq!(
                array[3],
                Value::Array(vec![Value::Array(vec![
                    Value::from("weights"),
                    Value::from("kv_cache"),
                ])])
            );

            send_outputs(push, utility_outputs(call_id, utility_result_value(false))).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/wake_up?tags=weights&tags%5B%5D=ignored&tags=kv_cache")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "status": "sleeping", "tags": ["weights", "kv_cache"] })
    );
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn is_sleeping_route_returns_json_payload() {
    let before = METRICS.render().expect("render metrics");
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("is_sleeping"));
            assert_eq!(array[3], Value::Array(Vec::new()));

            send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("GET")
                .uri("/is_sleeping")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");

    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "is_sleeping": true })
    );
    let after = METRICS.render().expect("render metrics");
    assert_eq!(
        metric_delta(
            &before,
            &after,
            "http_requests_total",
            Some("method=\"GET\",status=\"2xx\",handler=\"/is_sleeping\""),
        ),
        1.0
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn pause_route_uses_python_compatible_default_query_values() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("pause_generation"));
            assert_eq!(
                array[3],
                Value::Array(vec![Value::from("abort"), Value::from(true)])
            );

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/pause")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");

    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "status": "paused" })
    );
}

/// `requests` encodes Python's `False` as `False`; the RL test helpers send it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn pause_route_accepts_python_spelled_bool_query_value() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("pause_generation"));
            assert_eq!(
                array[3],
                Value::Array(vec![Value::from("abort"), Value::from(false)])
            );

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/pause?mode=abort&clear_cache=False")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn pause_route_rejects_invalid_mode() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/pause?mode=banana")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "Bad Request");
    assert_eq!(json["error"]["param"], "query.mode");
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn resume_route_sends_no_args() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("resume_scheduler"));
            assert_eq!(array[3], Value::Array(Vec::new()));

            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/resume")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");

    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "status": "resumed" })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn is_paused_route_returns_json_payload() {
    let (app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            assert_eq!(utility[0].as_ref(), &[0x03]);

            let payload = decode_value(&utility[1]).expect("decode utility payload");
            let array = payload.as_array().expect("utility payload array");
            let call_id = array[1].as_u64().expect("call id");

            assert_eq!(array[2], Value::from("is_scheduler_paused"));
            assert_eq!(array[3], Value::Array(Vec::new()));

            send_outputs(push, utility_outputs(call_id, utility_result_value(true))).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("GET")
                .uri("/is_paused")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");

    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "is_paused": true })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn abort_requests_route_returns_ok_for_well_formed_body() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/abort_requests")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"request_ids":["req-1","req-2"]}"#))
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(body.is_empty());
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn abort_requests_route_aborts_all_when_request_ids_missing() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    // Missing `request_ids` means "abort all in-flight requests"; with no
    // in-flight requests this is a no-op that still succeeds.
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/abort_requests")
                .header("content-type", "application/json")
                .body(Body::from(r#"{}"#))
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(body.is_empty());
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn abort_requests_route_rejects_malformed_json() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/abort_requests")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"request_ids": "#))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert_eq!(json["error"]["type"], "Bad Request");
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn abort_requests_route_accepts_empty_id_list() {
    let (app, engine_task) =
        test_admin_app_with_engine_script(|_dealer, _push| boxed_test_future(async move {})).await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/abort_requests")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"request_ids":[]}"#))
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(body.is_empty());
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn admin_routes_are_hidden_when_dev_mode_is_disabled() {
    let (chat, engine_task) = test_chat_with_engine_handle().await;
    let app = build_router_with_gates(
        Arc::new(AppState::new(
            vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
            chat,
        )),
        RouteGates::default(),
    );

    for (method, uri) in [
        ("GET", "/is_sleeping"),
        ("POST", "/sleep"),
        ("POST", "/release_kv_cache_memory"),
        ("POST", "/wake_up"),
        ("GET", "/is_paused"),
        ("POST", "/pause"),
        ("POST", "/resume"),
        ("POST", "/collective_rpc"),
        ("POST", "/abort_requests"),
        ("POST", "/reset_prefix_cache"),
        ("POST", "/reset_mm_cache"),
        ("POST", "/reset_encoder_cache"),
        ("POST", "/init_weight_transfer_engine"),
        ("POST", "/shutdown_weight_transfer_engine"),
        ("POST", "/start_weight_update"),
        ("POST", "/start_draft_weight_update"),
        ("POST", "/update_weights"),
        ("POST", "/finish_weight_update"),
        ("POST", "/update_weight_version"),
        ("GET", "/weight_info"),
    ] {
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");

        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{method} {uri}");
    }

    engine_task.abort_and_join().await;
}

/// An `Llm` without an engine-core client, standing in for a remote engine
/// that cannot take requests right now.
struct UnavailableLlm {
    info: LlmInfo,
    health: Arc<tokio::sync::watch::Sender<bool>>,
    readiness: tokio::sync::watch::Sender<bool>,
}

impl UnavailableLlm {
    fn new() -> Self {
        Self {
            info: test_llm_info(),
            health: Arc::new(tokio::sync::watch::channel(true).0),
            readiness: tokio::sync::watch::channel(false).0,
        }
    }

    /// The sender of the health this `Llm` reports.
    fn health(&self) -> Arc<tokio::sync::watch::Sender<bool>> {
        self.health.clone()
    }
}

#[async_trait::async_trait]
impl Llm for UnavailableLlm {
    fn info(&self) -> &LlmInfo {
        &self.info
    }

    fn subscribe_health(&self) -> tokio::sync::watch::Receiver<bool> {
        self.health.subscribe()
    }

    fn subscribe_readiness(&self) -> tokio::sync::watch::Receiver<bool> {
        self.readiness.subscribe()
    }

    async fn check_health_generate(
        &self,
        _timeout: std::time::Duration,
    ) -> Result<(), vllm_llm::NotReady> {
        Err(vllm_llm::NotReady::ProbeFailed {
            engine_ranks: vec![0],
            error: "no engine can take the request".to_string(),
        })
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

    async fn abort(&self, _external_ids: &[String]) -> vllm_llm::Result<()> {
        Ok(())
    }

    async fn shutdown(self: Box<Self>) -> vllm_llm::Result<()> {
        Ok(())
    }
}

/// The facts of a test `Llm` without an engine-core client.
fn test_llm_info() -> LlmInfo {
    LlmInfo {
        max_model_len: 4096,
        model_dtype: None,
        supports_lora: true,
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
    }
}

/// Builds the error a [`StreamErrorLlm`] fails each output stream with.
type MakeLlmError = fn() -> vllm_llm::Error;

/// An `Llm` that takes every request and then fails its output stream with
/// `error`, standing in for a remote engine lost or rejecting mid-request.
struct StreamErrorLlm {
    info: LlmInfo,
    health: tokio::sync::watch::Sender<bool>,
    error: MakeLlmError,
}

impl StreamErrorLlm {
    fn new(error: MakeLlmError) -> Self {
        Self {
            info: test_llm_info(),
            health: tokio::sync::watch::channel(true).0,
            error,
        }
    }
}

#[async_trait::async_trait]
impl Llm for StreamErrorLlm {
    fn info(&self) -> &LlmInfo {
        &self.info
    }

    fn subscribe_health(&self) -> tokio::sync::watch::Receiver<bool> {
        self.health.subscribe()
    }

    fn subscribe_readiness(&self) -> tokio::sync::watch::Receiver<bool> {
        self.health.subscribe()
    }

    async fn check_health_generate(
        &self,
        _timeout: std::time::Duration,
    ) -> Result<(), vllm_llm::NotReady> {
        Ok(())
    }

    async fn generate_n(
        &self,
        _request: GenerateRequest,
        n: NonZeroU32,
    ) -> vllm_llm::Result<Vec<BoxGenerateOutputStream>> {
        Ok((0..n.get())
            .map(|_| {
                futures::StreamExt::boxed(futures::stream::once(std::future::ready(Err((self
                    .error)(
                )))))
            })
            .collect())
    }

    async fn abort(&self, _external_ids: &[String]) -> vllm_llm::Result<()> {
        Ok(())
    }

    async fn shutdown(self: Box<Self>) -> vllm_llm::Result<()> {
        Ok(())
    }
}

/// An output stream that fails after submission is classified like a failed
/// submission, on every generation route: a lost remote engine is a
/// retryable 503, a late rejection of the request a 400, anything else a 500.
/// Streaming responses already sent their 200, so the error object carries
/// the classification.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn output_stream_errors_are_classified_like_submit_errors() {
    let errors: [(&str, MakeLlmError); 3] = [
        ("unavailable", || vllm_llm::Error::Unavailable {
            message: "the remote engine went away".to_string(),
        }),
        ("remote invalid request", || {
            vllm_llm::Error::RemoteInvalidRequest {
                message: "the remote engine rejected the request".to_string(),
            }
        }),
        ("remote", || vllm_llm::Error::Remote {
            message: "the remote engine failed".to_string(),
        }),
    ];
    let routes = [
        (
            "/v1/completions",
            json!({ "model": "test-model", "prompt": "hello" }),
        ),
        (
            "/v1/chat/completions",
            json!({ "model": "test-model", "messages": [{ "role": "user", "content": "hello" }] }),
        ),
        (
            "/v1/responses",
            json!({ "model": "test-model", "input": "hello" }),
        ),
        (
            "/inference/v1/generate",
            json!({ "token_ids": [11, 22], "output_mode": "text", "sampling_params": {} }),
        ),
        (
            "/generative_scoring",
            json!({ "model": "test-model", "query": [1, 2], "items": [[3]], "label_token_ids": [1] }),
        ),
    ];
    let mut lines = Vec::new();
    for (name, error) in errors {
        let chat = ChatLlm::from_shared_backend(
            StreamErrorLlm::new(error),
            Arc::new(FakeChatBackend::new()),
        );
        let mut app = build_router_with_gates(
            Arc::new(AppState::new(vec!["test-model".to_string()], chat)),
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        );
        for (uri, body) in &routes {
            let (status, response) = post_json(&mut app, uri, body.clone()).await;
            lines.push(format!(
                "{name} {uri}: {status} {} {}",
                response["error"]["type"], response["error"]["message"]
            ));
        }
        for (uri, body) in [&routes[0], &routes[1], &routes[3]] {
            let mut body = body.clone();
            body["stream"] = json!(true);
            let (status, response) = post_json(&mut app, uri, body).await;
            let raw = response["raw"].as_str().expect("SSE body");
            let error = (raw.lines())
                .filter_map(|line| line.strip_prefix("data: "))
                .find_map(|data| {
                    serde_json::from_str::<serde_json::Value>(data).ok()?.get("error").cloned()
                })
                .expect("an error event");
            lines.push(format!(
                "{name} {uri} (stream): {status} {} {}",
                error["type"], error["message"]
            ));
        }
    }
    expect_test::expect![[r#"
        unavailable /v1/completions: 503 Service Unavailable "ServiceUnavailableError" "unavailable: the remote engine went away"
        unavailable /v1/chat/completions: 503 Service Unavailable "ServiceUnavailableError" "unavailable: the remote engine went away"
        unavailable /v1/responses: 503 Service Unavailable "ServiceUnavailableError" "unavailable: the remote engine went away"
        unavailable /inference/v1/generate: 503 Service Unavailable "ServiceUnavailableError" "unavailable: the remote engine went away"
        unavailable /generative_scoring: 503 Service Unavailable "ServiceUnavailableError" "unavailable: the remote engine went away"
        unavailable /v1/completions (stream): 200 OK "ServiceUnavailableError" "unavailable: the remote engine went away"
        unavailable /v1/chat/completions (stream): 200 OK "ServiceUnavailableError" "unavailable: the remote engine went away"
        unavailable /inference/v1/generate (stream): 200 OK "ServiceUnavailableError" "unavailable: the remote engine went away"
        remote invalid request /v1/completions: 400 Bad Request "BadRequestError" "the remote engine rejected the request"
        remote invalid request /v1/chat/completions: 400 Bad Request "BadRequestError" "the remote engine rejected the request"
        remote invalid request /v1/responses: 400 Bad Request "BadRequestError" "the remote engine rejected the request"
        remote invalid request /inference/v1/generate: 400 Bad Request "BadRequestError" "the remote engine rejected the request"
        remote invalid request /generative_scoring: 400 Bad Request "BadRequestError" "the remote engine rejected the request"
        remote invalid request /v1/completions (stream): 200 OK "BadRequestError" "the remote engine rejected the request"
        remote invalid request /v1/chat/completions (stream): 200 OK "BadRequestError" "the remote engine rejected the request"
        remote invalid request /inference/v1/generate (stream): 200 OK "BadRequestError" "the remote engine rejected the request"
        remote /v1/completions: 500 Internal Server Error "InternalServerError" "completion stream failed: remote error: the remote engine failed"
        remote /v1/chat/completions: 500 Internal Server Error "InternalServerError" "failed to collect chat completion response: remote error: the remote engine failed"
        remote /v1/responses: 500 Internal Server Error "InternalServerError" "failed to collect responses result: remote error: the remote engine failed"
        remote /inference/v1/generate: 500 Internal Server Error "InternalServerError" "failed to collect raw generate response: remote error: the remote engine failed"
        remote /generative_scoring: 500 Internal Server Error "InternalServerError" "failed to collect generative scoring response: remote error: the remote engine failed"
        remote /v1/completions (stream): 200 OK "InternalServerError" "completion stream failed: remote error: the remote engine failed"
        remote /v1/chat/completions (stream): 200 OK "InternalServerError" "chat stream failed: remote error: the remote engine failed"
        remote /inference/v1/generate (stream): 200 OK "InternalServerError" "raw generate stream failed: remote error: the remote engine failed""#]].assert_eq(&lines.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn llm_without_engine_core_serves_generation_routes_only() {
    let llm = UnavailableLlm::new();
    let health = llm.health();
    let chat = ChatLlm::from_shared_backend(llm, Arc::new(FakeChatBackend::new()));
    let mut app = build_router_with_gates(
        Arc::new(AppState::new(vec!["test-model".to_string()], chat)),
        RouteGates {
            dev_mode: true,
            runtime_lora_updating: true,
            ..RouteGates::default()
        },
    );

    // Routes that drive the engine-core client are not registered, even with
    // dev mode and runtime LoRA updating enabled.
    for (method, uri) in [
        ("POST", "/sleep"),
        ("POST", "/reset_prefix_cache"),
        ("POST", "/v1/load_lora_adapter"),
        ("GET", "/kv_event_sources"),
    ] {
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{method} {uri}");
    }

    let response = app
        .clone()
        .call(Request::builder().uri("/health").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);

    // Generation readiness is the `Llm`'s to answer.
    let (status, body) = health_generate(&app, "").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let body = body.expect("json body");
    assert_eq!(body["reason"], "probe_failed");

    // Generation goes through the `Llm`, and its unavailability maps to 503.
    let (status, body) = post_json(
        &mut app,
        "/v1/completions",
        json!({ "model": "test-model", "prompt": "hello" }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    let (status, body) = post_json(
        &mut app,
        "/v1/chat/completions",
        json!({
            "model": "test-model",
            "messages": [{ "role": "user", "content": "hello" }],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");

    // `/health` follows the `Llm`.
    health.send_replace(false);
    let response = app
        .clone()
        .call(Request::builder().uri("/health").body(Body::empty()).expect("build request"))
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn provided_engine_core_llm_is_opaque() {
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-provided",
        |_dealer, _push| boxed_test_future(async {}),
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

    // Only an `EngineCoreLlm` the server connected itself drives the
    // engine-core routes; one passed in as `LlmSource::Provided` does not.
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let app = build_router_with_gates(
        Arc::new(AppState::new(vec!["test-model".to_string()], chat)),
        RouteGates {
            dev_mode: true,
            fault_tolerance: true,
            ..RouteGates::default()
        },
    );
    for (method, uri) in [
        ("POST", "/reset_prefix_cache"),
        ("GET", "/v1/fault_tolerance/status"),
        ("POST", "/v1/fault_tolerance/apply"),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{method} {uri}");
    }

    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_transfer_routes_support_the_http_training_lifecycle() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let mut calls = Vec::new();
            for _ in 0..11 {
                let utility = recv_engine_message(dealer).await;
                assert_eq!(utility[0].as_ref(), &[0x03]);
                let payload = decode_value(&utility[1]).expect("decode utility");
                let array = payload.as_array().expect("utility array");
                let call_id = array[1].as_u64().expect("call id");
                let args: serde_json::Value =
                    rmpv::ext::from_value(array[3].clone()).expect("decode args");
                calls.push(format!("{} {args}", array[2].as_str().expect("method")));
                let result = if array[2] == Value::from("get_weight_version") {
                    utility_result_value("step-2")
                } else if array[2] == Value::from("collective_rpc") {
                    utility_result_value(vec![(), ()])
                } else {
                    utility_none_result()
                };
                send_outputs(push, utility_outputs(call_id, result)).await;
            }
            expect_test::expect![[r#"
                [
                    "collective_rpc [\"init_weight_transfer_engine\",null,[],{\"init_info\":{\"master_address\":\"127.0.0.1\",\"master_port\":29500,\"rank_offset\":1,\"world_size\":3}}]",
                    "collective_rpc [\"start_weight_update\",null,[],{}]",
                    "collective_rpc [\"update_weights\",null,[],{\"update_info\":{\"names\":[\"model.embed_tokens.weight\"],\"dtype_names\":[\"bfloat16\"],\"shapes\":[[32,16]],\"is_checkpoint_format\":true}}]",
                    "collective_rpc [\"update_weights\",null,[],{\"update_info\":[{\"rank\":0,\"ipc_handles_pickled\":\"opaque-handle-0\"},{\"rank\":1,\"ipc_handles_pickled\":\"opaque-handle-1\"}]}]",
                    "collective_rpc [\"finish_weight_update\",null,[],{}]",
                    "set_weight_version [\"step-1\"]",
                    "collective_rpc [\"start_draft_weight_update\",null,[],{}]",
                    "collective_rpc [\"finish_weight_update\",null,[],{}]",
                    "set_weight_version [\"step-2\"]",
                    "get_weight_version []",
                    "collective_rpc [\"shutdown_weight_transfer_engine\",null,[],{}]",
                ]
            "#]].assert_debug_eq(&calls);
        })
    })
    .await;
    let metrics_before = METRICS.render().unwrap();

    let mut responses = Vec::new();
    for (method, path, body) in [
        (
            "POST",
            "/init_weight_transfer_engine",
            Some(json!({
                "init_info": {"master_address": "127.0.0.1", "master_port": 29500,
                    "rank_offset": 1, "world_size": 3}
            })),
        ),
        ("POST", "/start_weight_update", None),
        (
            "POST",
            "/update_weights",
            Some(json!({
                "update_info": {"names": ["model.embed_tokens.weight"],
                    "dtype_names": ["bfloat16"], "shapes": [[32, 16]],
                    "is_checkpoint_format": true}
            })),
        ),
        (
            "POST",
            "/update_weights",
            Some(json!({
                "update_info": [{"rank": 0, "ipc_handles_pickled": "opaque-handle-0"},
                    {"rank": 1, "ipc_handles_pickled": "opaque-handle-1"}]
            })),
        ),
        (
            "POST",
            "/finish_weight_update",
            Some(json!({"weight_version": "step-1"})),
        ),
        ("POST", "/start_draft_weight_update", None),
        ("POST", "/finish_weight_update", None),
        (
            "POST",
            "/update_weight_version",
            Some(json!({"new_version": "step-2"})),
        ),
        ("GET", "/weight_info", None),
        ("POST", "/shutdown_weight_transfer_engine", None),
    ] {
        let mut request = Request::builder().method(method).uri(path);
        let body = match body {
            Some(body) => {
                request = request.header("content-type", "application/json");
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        let response =
            app.call(request.body(body).expect("build request")).await.expect("call app");
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        responses.push(
            serde_json::from_slice::<serde_json::Value>(&body)
                .expect("decode json")
                .to_string(),
        );
    }
    engine_task.await.expect("mock engine task");
    let metrics_after = METRICS.render().unwrap();
    for (operation, count) in [("update", 2.0), ("finish", 2.0), ("shutdown", 1.0)] {
        assert_eq!(
            metric_delta(
                &metrics_before,
                &metrics_after,
                "vllm:rl_weight_update_operation_duration_seconds_count",
                Some(&format!("operation=\"{operation}\"")),
            ),
            count
        );
        assert_eq!(
            metric_value(
                &metrics_after,
                "vllm:rl_weight_update_operations_in_flight",
                Some(&format!("operation=\"{operation}\"")),
            ),
            Some(0.0)
        );
    }
    expect_test::expect![[r#"
        [
            "{\"message\":\"Weight transfer initialized\"}",
            "{\"message\":\"Weight update started\"}",
            "{\"message\":\"Weights updated\"}",
            "{\"message\":\"Weights updated\"}",
            "{\"message\":\"Weight update finished\"}",
            "{\"message\":\"Draft weight update started\"}",
            "{\"message\":\"Weight update finished\"}",
            "{\"success\":true,\"new_version\":\"step-2\"}",
            "{\"weight_version\":\"step-2\"}",
            "{\"message\":\"Weight transfer shut down\"}",
        ]
    "#]]
    .assert_debug_eq(&responses);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_transfer_routes_reject_invalid_payloads_before_engine_calls() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, _push| {
        boxed_test_future(async move {
            let message = recv_engine_message(dealer).await;
            panic!("invalid payload reached engine: {message:?}");
        })
    })
    .await;
    let metrics_before = METRICS.render().unwrap();

    for (path, body) in [
        ("/init_weight_transfer_engine", "{"),
        ("/init_weight_transfer_engine", "{}"),
        ("/init_weight_transfer_engine", r#"{"init_info":null}"#),
        ("/init_weight_transfer_engine", r#"{"init_info":[]}"#),
        ("/update_weights", "{"),
        ("/update_weights", "{}"),
        ("/update_weights", r#"{"update_info":null}"#),
        ("/update_weights", r#"{"update_info":1}"#),
        ("/update_weights", r#"{"update_info":[{},null]}"#),
        ("/finish_weight_update", "{"),
        ("/finish_weight_update", r#"{"weight_version":1}"#),
        ("/update_weight_version", "{}"),
        ("/update_weight_version", r#"{"new_version":null}"#),
    ] {
        let response = app
            .call(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}: {body}");
    }
    let metrics_after = METRICS.render().unwrap();
    for operation in ["init", "update", "finish"] {
        assert_eq!(
            metric_delta(
                &metrics_before,
                &metrics_after,
                "vllm:rl_weight_update_operation_duration_seconds_count",
                Some(&format!("operation=\"{operation}\"")),
            ),
            0.0
        );
    }
    engine_task.abort_and_join().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn weight_transfer_routes_do_not_commit_version_when_finish_fails() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility");
            let array = payload.as_array().expect("utility array");
            assert_eq!(array[2], Value::from("collective_rpc"));
            assert_eq!(
                array[3].as_array().expect("args")[0],
                Value::from("finish_weight_update")
            );
            send_outputs(
                push,
                UtilityCallOutput {
                    output: UtilityOutput {
                        call_id: array[1].as_u64().expect("call id").into(),
                        failure_message: Some("weight reload failed".to_string()),
                        result: None,
                    },
                    ..Default::default()
                }
                .into(),
            )
            .await;
            let utility = recv_engine_message(dealer).await;
            let payload = decode_value(&utility[1]).expect("decode utility");
            let array = payload.as_array().expect("utility array");
            assert_eq!(array[2], Value::from("get_weight_version"));
            send_outputs(
                push,
                utility_outputs(
                    array[1].as_u64().expect("call id"),
                    utility_result_value("step-0"),
                ),
            )
            .await;
        })
    })
    .await;

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri("/finish_weight_update")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"weight_version":"step-1"}"#))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let error: serde_json::Value = serde_json::from_slice(&body).expect("decode json");
    assert!(
        error["error"]["message"]
            .as_str()
            .expect("error message")
            .contains("weight reload failed")
    );

    let response = app
        .call(
            Request::builder()
                .uri("/weight_info")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({"weight_version": "step-0"})
    );
    engine_task.await.expect("mock engine task");
}

// ========================= Stop string tests =========================

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_stop_string_excluded_from_output() {
    // Engine generates "say world" but stop string "wor" truncates output to "say
    // ".
    let output_specs = vec![
        (bytes_to_token_ids(b"say"), None),
        (
            bytes_to_token_ids(b" world"),
            Some(EngineCoreFinishReason::Length),
        ),
    ];
    let (app, engine_task) = test_app_with_stream_output_specs(output_specs).await;

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false,
                        "stop": ["wor"]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["choices"][0]["text"], "say ");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["choices"][0]["stop_reason"], "wor");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_stop_string_included_in_output() {
    // Same tokens but include_stop_str_in_output=true includes the stop string in
    // the output.
    let output_specs = vec![
        (bytes_to_token_ids(b"say"), None),
        (
            bytes_to_token_ids(b" world"),
            Some(EngineCoreFinishReason::Length),
        ),
    ];
    let (app, engine_task) = test_app_with_stream_output_specs(output_specs).await;

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false,
                        "stop": ["wor"],
                        "include_stop_str_in_output": true
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    assert_eq!(json["choices"][0]["text"], "say wor");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["choices"][0]["stop_reason"], "wor");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_completions_stop_string_excluded_from_output() {
    let output_specs = vec![
        (bytes_to_token_ids(b"say"), None),
        (
            bytes_to_token_ids(b" world"),
            Some(EngineCoreFinishReason::Length),
        ),
    ];
    let (app, engine_task) = test_app_with_stream_output_specs(output_specs).await;

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": true,
                        "stop": ["wor"]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_data_payloads(&text);

    // Collect all text deltas from the SSE chunks.
    let mut full_text = String::new();
    for payload in &payloads {
        if *payload == "[DONE]" {
            continue;
        }
        let chunk: serde_json::Value = serde_json::from_str(payload).expect("json chunk");
        if let Some(text) = chunk["choices"][0]["text"].as_str() {
            full_text.push_str(text);
        }
    }

    // The concatenated text deltas should equal "say " (stop string excluded).
    assert_eq!(full_text, "say ", "full streamed text: {text}");

    // The final chunk should have finish_reason "stop".
    assert!(
        payloads.iter().any(|p| p.contains("\"finish_reason\":\"stop\"")),
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stream_completions_stop_string_included_in_output() {
    let output_specs = vec![
        (bytes_to_token_ids(b"say"), None),
        (
            bytes_to_token_ids(b" world"),
            Some(EngineCoreFinishReason::Length),
        ),
    ];
    let (app, engine_task) = test_app_with_stream_output_specs(output_specs).await;

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": true,
                        "stop": ["wor"],
                        "include_stop_str_in_output": true
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let text = String::from_utf8(body.to_vec()).expect("utf8 body");
    let payloads = sse_data_payloads(&text);

    let mut full_text = String::new();
    for payload in &payloads {
        if *payload == "[DONE]" {
            continue;
        }
        let chunk: serde_json::Value = serde_json::from_str(payload).expect("json chunk");
        if let Some(text) = chunk["choices"][0]["text"].as_str() {
            full_text.push_str(text);
        }
    }

    // With include_stop_str_in_output, the stop string "wor" should be included.
    assert_eq!(full_text, "say wor", "full streamed text: {text}");

    assert!(
        payloads.iter().any(|p| p.contains("\"finish_reason\":\"stop\"")),
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_no_stop_string_match_preserves_original_finish_reason() {
    // Stop string "xyz" does not appear in "hi!" so the original finish reason is
    // preserved.
    let (app, engine_task) = test_app_with_engine_handle().await;

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false,
                        "stop": ["xyz"]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    // Default output is "hi" (stop token '!' suppressed), finish_reason remains
    // "stop" from EOS.
    assert_eq!(json["choices"][0]["text"], "hi");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    // No text stop string matched — stop_reason should be absent.
    assert!(json["choices"][0]["stop_reason"].is_null());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn non_stream_completions_stop_string_array_matches_first_occurrence() {
    // Multiple stop strings: "rl" appears in "world" but " wo" appears earlier.
    let output_specs = vec![(
        bytes_to_token_ids(b"say world"),
        Some(EngineCoreFinishReason::Length),
    )];
    let (app, engine_task) = test_app_with_stream_output_specs(output_specs).await;

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false,
                        "stop": [" wo", "rl"]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);

    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("decode json");

    // " wo" is detected first (at byte 3), so output is truncated to "say".
    assert_eq!(json["choices"][0]["text"], "say");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["choices"][0]["stop_reason"], " wo");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_empty_stop_string_returns_validation_error() {
    let (app, _engine_task) = test_app_with_engine_handle().await;

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen1.5-0.5B-Chat",
                        "prompt": "hello",
                        "stream": false,
                        "stop": [""]
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

async fn post_json(
    app: &mut axum::Router,
    uri: &str,
    body: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    post_json_text(app, uri, body.to_string()).await
}

/// Like [`post_json`], for a body a `serde_json::Value` cannot hold, such as
/// one with a duplicate key.
async fn post_json_text(
    app: &mut axum::Router,
    uri: &str,
    body: String,
) -> (StatusCode, serde_json::Value) {
    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .expect("build request"),
        )
        .await
        .expect("call app");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    let json: serde_json::Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes) }));
    (status, json)
}

/// A body whose `messages` is a list is a chat tokenize request even when it
/// also carries `prompt`: a malformed chat part is reported, not replaced by the
/// tokens of `prompt`. Without a `messages` list, `prompt` is tokenized.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_selects_chat_by_a_messages_list() {
    let (mut app, _engine_task) = test_app().await;
    let request = |messages: serde_json::Value| json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "hello", "messages": messages});

    let (status, json) = post_json(
        &mut app,
        "/tokenize",
        request(json!([{
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": "dGVzdA==", "format": "WAV"}}],
        }])),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    let message = json["error"]["message"].as_str().expect("error message");
    assert!(message.contains("expected `wav` or `mp3`"), "{message}");

    for messages in [serde_json::Value::Null, json!(17)] {
        let (status, json) = post_json(&mut app, "/tokenize", request(messages)).await;
        assert_eq!(status, StatusCode::OK, "{json}");
        assert_eq!(json["count"], 6, "{json}");
    }
}

/// A malformed chat content part reports its own error rather than serde's
/// generic untagged-enum message.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_malformed_content_part_names_its_error() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/v1/chat/completions",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {}}],
            }],
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    let message = json["error"]["message"].as_str().expect("error message");
    assert!(message.contains("missing field `url`"), "{message}");
}

/// A Responses `input_audio` part without `format` names the missing field.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn responses_input_audio_without_format_names_the_field() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/v1/responses",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "input": [{
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": "dGVzdA=="}}],
            }],
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    let message = json["error"]["message"].as_str().expect("error message");
    assert!(message.contains("missing field `format`"), "{message}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_accepts_loaded_lora_models() {
    let mut ready = default_ready_response();
    ready.supports_lora = true;
    ready.max_loras = 4;
    let (state, _engine_task) =
        test_admin_state_with_ready_and_engine_script(ready, add_lora_script(true, |_| {})).await;
    let adapter = LoraModulePath {
        name: "alice".to_string(),
        path: "/adapters/alice".to_string(),
        base_model_name: None,
        is_3d_lora_weight: false,
    };
    state.load_static_lora(&adapter).await.expect("load static lora");
    let mut app = build_router(state);

    // Python checks the adapter name and still tokenizes with the base
    // model's tokenizer, so each response equals the base-model one.
    let requests = [
        ("/tokenize", json!({ "prompt": "hello" })),
        (
            "/tokenize",
            json!({ "messages": [{ "role": "user", "content": "hello" }] }),
        ),
        ("/detokenize", json!({ "tokens": [72] })),
    ];
    for (uri, body) in requests {
        let (base_status, base_json) = post_json(&mut app, uri, body.clone()).await;
        let mut lora_body = body;
        lora_body["model"] = json!("alice");
        let (lora_status, lora_json) = post_json(&mut app, uri, lora_body).await;
        assert_eq!(
            (base_status, lora_status),
            (StatusCode::OK, StatusCode::OK),
            "{uri}"
        );
        assert_eq!(lora_json, base_json, "{uri}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_completion_round_trips_through_detokenize() {
    let (mut app, _engine_task) = test_app().await;
    let prompt = "Hello world";

    let (_, tokenize_json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": prompt,
            "add_special_tokens": false,
        }),
    )
    .await;
    let tokens = tokenize_json["tokens"]
        .as_array()
        .expect("tokens array")
        .iter()
        .map(|v| v.as_u64().expect("token id") as u32)
        .collect::<Vec<_>>();

    let (status, detokenize_json) = post_json(
        &mut app,
        "/detokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "tokens": tokens,
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(detokenize_json["prompt"], prompt);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_completion_add_special_tokens_changes_ids() {
    let (mut app, _engine_task) = test_app().await;

    let (_, with_special) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hi",
            "add_special_tokens": true,
        }),
    )
    .await;
    let (_, without_special) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hi",
            "add_special_tokens": false,
        }),
    )
    .await;

    let with_ids: Vec<u32> = with_special["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let without_ids: Vec<u32> = without_special["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();

    assert_ne!(with_ids, without_ids);
    assert_eq!(with_ids.first().copied(), Some(FAKE_BOS_TOKEN_ID));
    assert_eq!(without_ids.first().copied(), Some(b'h' as u32));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_completion_return_token_strs_matches_tokens() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hi",
            "add_special_tokens": false,
            "return_token_strs": true,
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    let tokens = json["tokens"].as_array().expect("tokens");
    let token_strs = json["token_strs"].as_array().expect("token_strs");
    assert_eq!(tokens.len(), token_strs.len());
    assert_eq!(token_strs.len(), json["count"].as_u64().unwrap() as usize);
    assert!(!token_strs[0].as_str().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_completion_count_and_max_model_len() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "add_special_tokens": false,
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json["count"].as_u64().unwrap() as usize,
        json["tokens"].as_array().unwrap().len()
    );
    assert!(json["max_model_len"].as_u64().unwrap() > 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_chat_includes_generation_prompt_in_token_count() {
    let (mut app, _engine_task) = test_app().await;
    let messages = json!([{"role": "user", "content": "hi"}]);

    let (_, with_prompt) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": messages,
            "add_generation_prompt": true,
            "add_special_tokens": false,
        }),
    )
    .await;
    let (_, without_prompt) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": messages,
            "add_generation_prompt": false,
            "add_special_tokens": false,
        }),
    )
    .await;

    let with_len = with_prompt["tokens"].as_array().unwrap().len();
    let without_len = without_prompt["tokens"].as_array().unwrap().len();
    assert!(with_len > without_len);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_chat_with_tools_does_not_require_output_parser() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }],
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert!(!json["tokens"].as_array().expect("tokens").is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_allows_prompts_at_or_above_max_model_len() {
    let ready = vllm_engine_core_client::protocol::handshake::EngineCoreReadyResponse {
        max_model_len: 4,
        ..default_ready_response()
    };
    let (mut app, _engine_task) = test_dev_mode_app_with_ready(ready).await;

    let (completion_status, completion_json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "add_special_tokens": false,
        }),
    )
    .await;
    assert_eq!(completion_status, StatusCode::OK);
    assert_eq!(completion_json["count"], 5);
    assert_eq!(completion_json["max_model_len"], 4);

    let (chat_status, chat_json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "add_generation_prompt": false,
            "add_special_tokens": false,
        }),
    )
    .await;
    assert_eq!(chat_status, StatusCode::OK);
    assert!(chat_json["count"].as_u64().expect("count") > 4);
    assert_eq!(chat_json["max_model_len"], 4);
}

/// Like Python's `TokenizeParams` check, chat, completions and responses
/// reject a requested output budget above the context window before
/// submitting. The mock engine answers the first request, so a submitted one
/// returns 200.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn openai_routes_reject_max_tokens_above_max_model_len() {
    let (mut app, _engine_task) = test_app_with_engine_handle().await;
    let max_tokens = DEFAULT_MOCK_MAX_MODEL_LEN + 1;

    let mut errors = Vec::new();
    for (uri, body) in [
        (
            "/v1/chat/completions",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": max_tokens,
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{"role": "user", "content": "hello"}],
                "max_completion_tokens": max_tokens,
            }),
        ),
        (
            "/v1/completions",
            json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "hello", "max_tokens": max_tokens}),
        ),
        (
            "/v1/responses",
            json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "input": "hello", "max_output_tokens": max_tokens}),
        ),
    ] {
        let (status, json) = post_json(&mut app, uri, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {json}");
        errors.push(json.to_string());
    }
    expect_test::expect![[r#"
        {"error":{"message":"max_completion_tokens=1048577 cannot be greater than max_model_len=1048576. Please request fewer output tokens.","type":"BadRequestError","param":"max_completion_tokens","code":400}}
        {"error":{"message":"max_completion_tokens=1048577 cannot be greater than max_model_len=1048576. Please request fewer output tokens.","type":"BadRequestError","param":"max_completion_tokens","code":400}}
        {"error":{"message":"max_tokens=1048577 cannot be greater than max_model_len=1048576. Please request fewer output tokens.","type":"BadRequestError","param":"max_tokens","code":400}}
        {"error":{"message":"max_output_tokens=1048577 cannot be greater than max_model_len=1048576. Please request fewer output tokens.","type":"BadRequestError","param":"max_output_tokens","code":400}}"#]].assert_eq(&errors.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_chat_conflicting_generation_flags_returns_400() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hi"}],
            "add_generation_prompt": true,
            "continue_final_message": true,
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["type"], "BadRequestError");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_chat_empty_messages_returns_400() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [],
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["type"], "BadRequestError");
}

/// Python renders an empty user turn, so empty content is accepted here too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_chat_accepts_empty_message_content() {
    let (mut app, _engine_task) = test_app().await;

    for content in [json!(""), json!([])] {
        let (status, json) = post_json(
            &mut app,
            "/tokenize",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{"role": "user", "content": content}],
            }),
        )
        .await;

        assert_eq!(status, StatusCode::OK, "{json}");
        assert!(!json["tokens"].as_array().expect("tokens").is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_unknown_model_returns_404() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "does-not-exist",
            "prompt": "hello",
        }),
    )
    .await;

    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json["error"]["type"], "NotFoundError");
    assert_eq!(json["error"]["code"], 404);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn detokenize_unknown_model_returns_404() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/detokenize",
        json!({
            "model": "does-not-exist",
            "tokens": [72, 101, 108, 108, 111],
        }),
    )
    .await;

    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json["error"]["type"], "NotFoundError");
    assert_eq!(json["error"]["code"], 404);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn detokenize_empty_tokens_returns_empty_prompt() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/detokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "tokens": [],
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["prompt"], "");
}

/// Decode an explicit token sequence — pins `/detokenize` independently of
/// `/tokenize` (the round-trip test alone would pass even if encode and decode
/// were both wrong in mirrored ways).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn detokenize_decodes_known_token_ids() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/detokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "tokens": [72, 101, 108, 108, 111],
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["prompt"], "Hello");
}

/// `continue_final_message` without a trailing assistant message must 400.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_chat_continue_without_assistant_returns_400() {
    let (mut app, _engine_task) = test_app().await;

    let (status, json) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hi"}],
            "add_generation_prompt": false,
            "continue_final_message": true,
        }),
    )
    .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["type"], "BadRequestError");
}

/// `continue_final_message` must not append a new generation suffix vs `add_generation_prompt`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_chat_continue_final_vs_new_assistant_differs() {
    let (mut app, _engine_task) = test_app().await;
    let messages = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "partial,"}
    ]);

    let (_, continue_final) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": messages,
            "add_generation_prompt": false,
            "continue_final_message": true,
            "add_special_tokens": false,
        }),
    )
    .await;
    let (_, new_assistant) = post_json(
        &mut app,
        "/tokenize",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": messages,
            "add_generation_prompt": true,
            "continue_final_message": false,
            "add_special_tokens": false,
        }),
    )
    .await;

    let continue_len = continue_final["tokens"].as_array().unwrap().len();
    let new_len = new_assistant["tokens"].as_array().unwrap().len();
    assert!(new_len > continue_len);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn tokenize_chat_replays_assistant_refusal_as_its_text() {
    let (mut app, _engine_task) = test_app().await;
    let mut tokenize = async |assistant: serde_json::Value| {
        post_json(
            &mut app,
            "/tokenize",
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [
                    {"role": "user", "content": "Can you share private details?"},
                    assistant,
                    {"role": "user", "content": "What alternative did you suggest?"},
                ],
            }),
        )
        .await
    };
    let refusal = "I cannot provide private details, but can suggest public sources.";
    let (status, as_text) = tokenize(json!({"role": "assistant", "content": refusal})).await;
    assert_eq!(status, StatusCode::OK);
    let (_, without_refusal) = tokenize(json!({"role": "assistant", "content": null})).await;

    for (assistant, expected) in [
        (json!({"role": "assistant", "refusal": refusal}), &as_text),
        (
            json!({"role": "assistant", "content": null, "refusal": refusal}),
            &as_text,
        ),
        (
            json!({"role": "assistant", "content": [], "refusal": refusal}),
            &as_text,
        ),
        (
            json!({"role": "assistant", "content": null, "refusal": ""}),
            &without_refusal,
        ),
        (
            json!({"role": "assistant", "content": null, "refusal": null}),
            &without_refusal,
        ),
    ] {
        let (status, body) = tokenize(assistant.clone()).await;
        assert_eq!(status, StatusCode::OK, "{assistant}");
        assert_eq!(&body, expected, "{assistant}");
    }

    // A non-string refusal is a 400 even beside non-empty content, which Python
    // accepts and ignores: the field's type is a string.
    for content in [json!(null), json!("answer")] {
        let (status, _) =
            tokenize(json!({"role": "assistant", "content": content, "refusal": 1})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "content: {content}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn world_size_endpoint_is_dev_mode_only() {
    let (mut app, _engine_task) = test_app().await;
    let response = app
        .call(
            Request::builder()
                .uri("/get_world_size")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn world_size_route_accepts_python_spelled_bool_query_value() {
    let ready = EngineCoreReadyResponse {
        world_size: 6,
        ..default_ready_response()
    };
    let (mut app, _engine_task) = test_dev_mode_app_with_ready(ready).await;
    let response = app
        .call(
            Request::builder()
                .uri("/get_world_size?include_dp=False")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).expect("decode json"),
        json!({ "world_size": 6 })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn dev_routes_reject_invalid_query_with_json_error() {
    let ready = EngineCoreReadyResponse {
        enable_sleep_mode: true,
        ..default_ready_response()
    };
    let (app, _engine_task) = test_dev_mode_app_with_ready(ready).await;
    let cases = [
        ("GET", "/get_world_size?include_dp=maybe"),
        ("GET", "/server_info?config_format=yaml"),
        ("POST", "/reset_prefix_cache?reset_external=maybe"),
        ("POST", "/sleep?level=3"),
        ("POST", "/pause?mode=abort&clear_cache=maybe"),
        ("POST", "/checkpoint/prepare?mode=banana"),
    ];
    let mut bodies = Vec::new();
    for (method, uri) in cases {
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{uri}");
        assert_eq!(
            response.headers()[axum::http::header::CONTENT_TYPE],
            "application/json",
            "{uri}"
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("decode json error");
        bodies.push(format!("{uri}: {body}"));
    }
    expect_test::expect![[r#"
        /get_world_size?include_dp=maybe: {"error":{"message":"Failed to deserialize query string: include_dp: invalid boolean value `maybe`","type":"Bad Request","param":"query.include_dp","code":400}}
        /server_info?config_format=yaml: {"error":{"message":"Failed to deserialize query string: config_format: unknown variant `yaml`, expected `text` or `json`","type":"Bad Request","param":"query.config_format","code":400}}
        /reset_prefix_cache?reset_external=maybe: {"error":{"message":"Failed to deserialize query string: reset_external: invalid boolean value `maybe`","type":"Bad Request","param":"query.reset_external","code":400}}
        /sleep?level=3: {"error":{"message":"Failed to deserialize query string: level: invalid sleep level `3`; expected one of: 0, 1, 2","type":"Bad Request","param":"query.level","code":400}}
        /pause?mode=abort&clear_cache=maybe: {"error":{"message":"Failed to deserialize query string: clear_cache: invalid boolean value `maybe`","type":"Bad Request","param":"query.clear_cache","code":400}}
        /checkpoint/prepare?mode=banana: {"error":{"message":"Failed to deserialize query string: mode: invalid pause mode `banana`; expected one of: abort, wait, keep","type":"Bad Request","param":"query.mode","code":400}}"#]].assert_eq(&bodies.join("\n"));
}

// ========================= Profiler route tests =========================

async fn test_profiling_app_with_engine_script<F>(script: F) -> (axum::Router, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-openai-profiler".to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        move |dealer, push| script(dealer, push),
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

    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    (
        build_router(Arc::new(
            AppState::new(vec!["test-model".to_string()], chat)
                .with_profiler(Some("torch".to_string())),
        )),
        engine_task,
    )
}

/// An empty body starts profiling without overrides, with or without a JSON
/// content type.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn start_profile_route_sends_expected_utility_call() {
    for content_type in [None, Some("application/json")] {
        let (app, engine_task) = test_profiling_app_with_engine_script(|dealer, push| {
            boxed_test_future(async move {
                let start = profile_start_without_overrides();
                let call_id = recv_profile_call(dealer, start).await;
                send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
            })
        })
        .await;

        let mut request = Request::builder().method("POST").uri("/start_profile");
        if let Some(content_type) = content_type {
            request = request.header("content-type", content_type);
        }
        let response = app
            .clone()
            .call(request.body(Body::empty()).expect("build request"))
            .await
            .expect("call app");

        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        assert_eq!(
            status,
            StatusCode::OK,
            "{content_type:?}: {}",
            String::from_utf8_lossy(&body)
        );
        assert!(body.is_empty());
        engine_task.await.expect("mock engine task");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn start_profile_route_forwards_session_overrides() {
    let (app, engine_task) = test_profiling_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let start = vec![
                Value::from(true),
                Value::from("sharegpt_run-1"),
                Value::from(5000),
                Value::from(20),
                Value::Map(vec![
                    (Value::from("record_shapes"), Value::from(true)),
                    (Value::from("with_stack"), Value::from(false)),
                ]),
            ];
            let call_id = recv_profile_call(dealer, start).await;
            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/start_profile")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "profile_prefix": "sharegpt_run-1",
                        "delay_iterations": 5000,
                        "max_iterations": 20,
                        "profiler_kwargs": {"record_shapes": true, "with_stack": false},
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn start_profile_route_ignores_completion_payload() {
    let (app, engine_task) = test_profiling_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let start = profile_start_without_overrides();
            let call_id = recv_profile_call(dealer, start).await;
            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/start_profile")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "Qwen/Qwen3-0.6B",
                        "prompt": "profile this request",
                        "max_tokens": 16,
                        "stream": false,
                    })
                    .to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::OK);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn duplicate_start_profile_returns_conflict() {
    let (app, engine_task) = test_profiling_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let start = profile_start_without_overrides();
            let call_id = recv_profile_call(dealer, start).await;
            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let first = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/start_profile")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");
    let second = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/start_profile")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(first.status(), StatusCode::OK);
    assert_eq!(second.status(), StatusCode::CONFLICT);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn start_profile_succeeds_again_after_stop() {
    let (app, engine_task) = test_profiling_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let expected_args = [
                profile_start_without_overrides(),
                vec![Value::from(false), Value::Nil],
                profile_start_without_overrides(),
                vec![Value::from(false), Value::Nil],
            ];
            for expected in expected_args {
                let call_id = recv_profile_call(dealer, expected).await;
                send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
            }
        })
    })
    .await;

    for uri in [
        "/start_profile",
        "/stop_profile",
        "/start_profile",
        "/stop_profile",
    ] {
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");

        assert_eq!(response.status(), StatusCode::OK, "{uri}");
    }
    engine_task.await.expect("mock engine task");
}

/// `profile` utility arguments for a start without session overrides: Python's
/// `profile_async(True, None, None, None, None)`.
fn profile_start_without_overrides() -> Vec<Value> {
    vec![
        Value::from(true),
        Value::Nil,
        Value::Nil,
        Value::Nil,
        Value::Nil,
    ]
}

/// Receive a `profile` utility call with the expected args and return its call id.
async fn recv_profile_call(dealer: &mut DealerSocket, expected_args: Vec<Value>) -> u64 {
    let utility = recv_engine_message(dealer).await;
    assert_eq!(utility[0].as_ref(), &[0x03]);
    let payload = decode_value(&utility[1]).expect("decode utility payload");
    let array = payload.as_array().expect("utility payload array");
    assert_eq!(array[2], Value::from("profile"));
    assert_eq!(array[3], Value::Array(expected_args));
    array[1].as_u64().expect("call id")
}

/// A start issued while a stop is in flight waits for that stop instead of
/// racing it, so a stale stop reply cannot clear the new session.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn start_profile_waits_for_inflight_stop() {
    let (stop_received_tx, stop_received_rx) = tokio::sync::oneshot::channel();
    let (release_stop_tx, release_stop_rx) = tokio::sync::oneshot::channel::<()>();
    let (app, engine_task) = test_profiling_app_with_engine_script(move |dealer, push| {
        boxed_test_future(async move {
            let start = profile_start_without_overrides;

            let call_id = recv_profile_call(dealer, start()).await;
            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;

            let call_id = recv_profile_call(dealer, vec![Value::from(false), Value::Nil]).await;
            stop_received_tx.send(()).expect("notify stop received");
            release_stop_rx.await.expect("release stop");
            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;

            let call_id = recv_profile_call(dealer, start()).await;
            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let post = |uri: &'static str| {
        let mut app = app.clone();
        async move {
            app.call(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app")
            .status()
        }
    };

    let timeout = Duration::from_secs(2);
    assert_eq!(post("/start_profile").await, StatusCode::OK);
    let stop = tokio::spawn(post("/stop_profile"));
    tokio::time::timeout(timeout, stop_received_rx)
        .await
        .expect("stop dispatch timeout")
        .expect("stop received");

    // Nothing before the profile lock awaits, so one poll reaches it; an
    // unserialized client would instead reject against the stale session.
    let mut restart = std::pin::pin!(post("/start_profile"));
    assert!(futures::poll!(restart.as_mut()).is_pending());

    release_stop_tx.send(()).expect("release stop");
    let stop = tokio::time::timeout(timeout, stop).await.expect("stop timeout");
    assert_eq!(stop.expect("stop task"), StatusCode::OK);
    let restart = tokio::time::timeout(timeout, restart).await.expect("restart timeout");
    assert_eq!(restart, StatusCode::OK);
    tokio::time::timeout(timeout, engine_task)
        .await
        .expect("mock engine timeout")
        .expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn start_profile_route_rejects_invalid_prefix() {
    let (app, engine_task) =
        test_profiling_app_with_engine_script(|_, _| boxed_test_future(async move {})).await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/start_profile")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"profile_prefix": "../trace"}).to_string(),
                ))
                .expect("build request"),
        )
        .await
        .expect("call app");

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn stop_profile_route_sends_expected_utility_call() {
    let (app, engine_task) = test_profiling_app_with_engine_script(|dealer, push| {
        boxed_test_future(async move {
            let stop = vec![Value::from(false), Value::Nil];
            let call_id = recv_profile_call(dealer, stop).await;
            send_outputs(push, utility_outputs(call_id, utility_none_result())).await;
        })
    })
    .await;

    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri("/stop_profile")
                .body(Body::empty())
                .expect("build request"),
        )
        .await
        .expect("call app");

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    assert!(body.is_empty());
    engine_task.await.expect("mock engine task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn profile_routes_are_hidden_when_profiling_is_disabled() {
    let (chat, engine_task) = test_chat_with_engine_handle().await;
    let app = build_router(Arc::new(AppState::new(
        vec!["test-model".to_string()],
        chat,
    )));

    for (method, uri) in [("POST", "/start_profile"), ("POST", "/stop_profile")] {
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .body(Body::empty())
                    .expect("build request"),
            )
            .await
            .expect("call app");

        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{method} {uri}");
    }

    engine_task.abort_and_join().await;
}

/// Captures the access-log events as `LEVEL field=value ...`, with the
/// nondeterministic `latency` shown only as present.
#[derive(Clone, Default)]
struct AccessLogCapture(Arc<std::sync::Mutex<Vec<String>>>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for AccessLogCapture {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if event.metadata().target() != "vllm_server::middleware::access_log" {
            return;
        }
        let mut line = event.metadata().level().to_string();
        event.record(
            &mut |field: &tracing::field::Field, value: &dyn fmt::Debug| match field.name() {
                "latency" => line.push_str(" latency=<elapsed>"),
                name => line.push_str(&format!(" {name}={value:?}")),
            },
        );
        self.0.lock().expect("access log lock").push(line);
    }
}

/// Send each request to an app with an API key and `access_log`, and return
/// the access-log lines. The middleware runs on the test's own task, so a
/// thread-local subscriber sees its events.
async fn access_log_lines(
    access_log: AccessLogConfig,
    requests: Vec<Request<Body>>,
) -> Vec<String> {
    use tracing_subscriber::layer::SubscriberExt as _;

    let (chat, engine_task) = test_chat_with_engine_handle().await;
    let app = build_router(Arc::new(
        AppState::new(vec!["test-model".to_string()], chat)
            .with_api_keys(vec!["secret".to_string()])
            .expect("hash configured API keys")
            .with_access_log(access_log),
    ));
    let capture = AccessLogCapture::default();
    let _guard =
        tracing::subscriber::set_default(tracing_subscriber::registry().with(capture.clone()));

    for request in requests {
        let response = app.clone().oneshot(request).await.expect("call app");
        to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    }

    engine_task.abort_and_join().await;
    capture.0.lock().expect("access log lock").clone()
}

/// One INFO event per response, like Python's uvicorn access log, with the
/// client address (absent without one), request target including the query
/// string, status and latency, including rejected and unrouted requests;
/// excluded paths match without the query string.
#[tokio::test]
#[serial]
async fn access_log_records_each_response() {
    let get = |uri: &str, authorized: bool| {
        let mut request = Request::builder().method("GET").uri(uri);
        if authorized {
            request = request.header("authorization", "Bearer secret");
        }
        request.body(Body::empty()).expect("build request")
    };
    let mut with_client = get("/v1/models?limit=1", true);
    with_client
        .extensions_mut()
        .insert(axum::extract::ConnectInfo(std::net::SocketAddr::from((
            [127, 0, 0, 1],
            52344,
        ))));
    let access_log = AccessLogConfig {
        enabled: true,
        excluded_paths: vec!["/version".to_string()],
    };

    let lines = access_log_lines(
        access_log,
        vec![
            with_client,
            get("/v1/models", false),
            get("/missing", true),
            get("/version?verbose=1", false),
        ],
    )
    .await;

    expect_test::expect![[r#"
        [
            "INFO message=HTTP response client=127.0.0.1:52344 method=GET uri=\"/v1/models?limit=1\" version=HTTP/1.1 status=200 latency=<elapsed>",
            "INFO message=HTTP response method=GET uri=\"/v1/models\" version=HTTP/1.1 status=401 latency=<elapsed>",
            "INFO message=HTTP response method=GET uri=\"/missing\" version=HTTP/1.1 status=404 latency=<elapsed>",
        ]
    "#]].assert_debug_eq(&lines);
}

/// `--disable-access-log` removes the access log.
#[tokio::test]
#[serial]
async fn access_log_disabled_logs_nothing() {
    let lines = access_log_lines(
        AccessLogConfig {
            enabled: false,
            excluded_paths: Vec::new(),
        },
        vec![
            Request::builder()
                .method("GET")
                .uri("/version")
                .body(Body::empty())
                .expect("build request"),
        ],
    )
    .await;

    assert_eq!(lines, Vec::<String>::new());
}

/// Captures the `--log-error-stack` events as `LEVEL field=value ...`.
#[derive(Clone, Default)]
struct ErrorLogCapture(Arc<std::sync::Mutex<Vec<String>>>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for ErrorLogCapture {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if event.metadata().target() != "vllm_server::middleware::error_log" {
            return;
        }
        let mut line = event.metadata().level().to_string();
        event.record(
            &mut |field: &tracing::field::Field, value: &dyn fmt::Debug| {
                line.push_str(&format!(" {}={value:?}", field.name()));
            },
        );
        self.0.lock().expect("error log lock").push(line);
    }
}

/// Send successful and failed requests and return what got logged.
async fn error_log_lines(log_error_stack: bool) -> Vec<String> {
    use tracing_subscriber::layer::SubscriberExt as _;

    let (chat, engine_task) = test_chat_with_engine_handle().await;
    let app = build_router(Arc::new(
        AppState::new(vec!["test-model".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                log_error_stack,
                ..Default::default()
            },
        ),
    ));
    let capture = ErrorLogCapture::default();
    let _guard =
        tracing::subscriber::set_default(tracing_subscriber::registry().with(capture.clone()));

    let chat = |body: &str| {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_owned()))
            .expect("build request")
    };
    let requests = [
        Request::builder()
            .method("GET")
            .uri("/v1/models")
            .body(Body::empty())
            .expect("build request"),
        chat(r#"{"model":"missing","messages":[{"role":"user","content":"hi"}]}"#),
        chat("{not json"),
        Request::post("/v1/messages")
            .header("content-type", "application/json")
            .body(Body::from("{not json"))
            .expect("build request"),
    ];
    for request in requests {
        let response = app.clone().oneshot(request).await.expect("call app");
        to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    }

    engine_task.abort_and_join().await;
    capture.0.lock().expect("error log lock").clone()
}

/// Only the failed requests are logged.
#[tokio::test]
#[serial]
async fn log_error_stack_logs_error_responses() {
    expect_test::expect![[r#"
        [
            "ERROR message=Error response method=POST path=\"/v1/chat/completions\" status=404 error_type=\"NotFoundError\" error=\"The model `missing` does not exist. Valid aliases: test-model.\"",
            "ERROR message=Error response method=POST path=\"/v1/chat/completions\" status=400 error_type=\"Bad Request\" error=\"Failed to parse the request body as JSON: key must be a string at line 1 column 2\"",
            "ERROR message=Error response method=POST path=\"/v1/messages\" status=400 error_type=\"Bad Request\" error=\"Failed to parse the request body as JSON: key must be a string at line 1 column 2\"",
        ]
    "#]].assert_debug_eq(&error_log_lines(true).await);
}

/// Without `--log-error-stack`, error responses are not logged.
#[tokio::test]
#[serial]
async fn log_error_stack_disabled_logs_nothing() {
    assert_eq!(error_log_lines(false).await, Vec::<String>::new());
}

/// Captures the events `--enable-log-outputs` logs, one `LEVEL field=value ...`
/// line per event.
#[derive(Clone, Default)]
struct OutputLogCapture(Arc<std::sync::Mutex<Vec<String>>>);

impl OutputLogCapture {
    /// Start capturing from an empty log. The capture is the global subscriber
    /// because offloaded handlers run on the request runtime's threads; the
    /// tests using it are `#[serial]`.
    fn start() -> Self {
        static CAPTURE: std::sync::OnceLock<OutputLogCapture> = std::sync::OnceLock::new();
        let capture = CAPTURE
            .get_or_init(|| {
                use tracing_subscriber::layer::SubscriberExt as _;
                let capture = OutputLogCapture::default();
                tracing::subscriber::set_global_default(
                    tracing_subscriber::registry().with(capture.clone()),
                )
                .expect("install output log capture");
                capture
            })
            .clone();
        capture.0.lock().expect("output log lock").clear();
        capture
    }

    fn lines(&self) -> String {
        self.0.lock().expect("output log lock").join("\n")
    }
}

/// Marks a span that carries a `request_id` field, so captured events can show
/// whether they are attributed to a request. The IDs themselves are random.
struct CapturedRequestId;

impl<S> tracing_subscriber::Layer<S> for OutputLogCapture
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    fn on_new_span(
        &self,
        attrs: &tracing::span::Attributes<'_>,
        id: &tracing::span::Id,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if attrs.metadata().fields().field("request_id").is_some()
            && let Some(span) = ctx.span(id)
        {
            span.extensions_mut().insert(CapturedRequestId);
        }
    }

    fn on_event(&self, event: &tracing::Event<'_>, ctx: tracing_subscriber::layer::Context<'_, S>) {
        if event.metadata().target() != "vllm_server::routes::output_log" {
            return;
        }
        let mut line = event.metadata().level().to_string();
        let in_request = ctx.event_scope(event).is_some_and(|mut scope| {
            scope.any(|span| span.extensions().get::<CapturedRequestId>().is_some())
        });
        if !in_request {
            line.push_str(" <outside request span>");
        }
        event.record(
            &mut |field: &tracing::field::Field, value: &dyn fmt::Debug| {
                line.push_str(&format!(" {}={value:?}", field.name()));
            },
        );
        self.0.lock().expect("output log lock").push(line);
    }
}

/// Send one request to a fresh app whose engine replies with `output_specs`,
/// and return the successful response with the output log capture started
/// before it. The app is returned too: dropping it can end the response
/// stream early.
async fn output_log_response(
    api_server_options: ApiServerOptions,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
    uri: &str,
    body: serde_json::Value,
) -> (
    axum::Router,
    axum::response::Response,
    MockEngineTask,
    OutputLogCapture,
) {
    let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-log-outputs",
        output_specs,
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
    )
    .await;
    let mut app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                enable_scale_out: true,
                ..api_server_options
            },
        ),
    ));
    let capture = OutputLogCapture::start();

    let response = app
        .call(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app");
    assert_eq!(response.status(), StatusCode::OK);
    (app, response, engine_task, capture)
}

/// Send one request to a fresh app whose engine replies with `output_specs`,
/// and return the logged outputs.
async fn output_logs_for_request(
    api_server_options: ApiServerOptions,
    output_specs: Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>,
    uri: &str,
    body: serde_json::Value,
) -> String {
    let (_app, response, engine_task, capture) =
        output_log_response(api_server_options, output_specs, uri, body).await;
    to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    engine_task.await.expect("mock engine task");
    capture.lines()
}

fn log_outputs(outputs: crate::config::OutputLogging) -> ApiServerOptions {
    ApiServerOptions {
        log_outputs: crate::config::OutputLogConfig {
            outputs,
            max_log_len: None,
        },
        ..Default::default()
    }
}

fn chat_body(stream: bool) -> serde_json::Value {
    json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "stream": stream,
        "messages": [{"role": "user", "content": "hello"}]
    })
}

/// Reasoning, then content split over two updates, the last one cut off by
/// the length limit (so its text stays visible, unlike an EOS token).
fn reasoning_then_content_output_specs() -> Vec<(Vec<u32>, Option<EngineCoreFinishReason>)> {
    vec![
        (token_ids("<think>Greet.</think>"), None),
        (token_ids("Hi"), None),
        (token_ids("!"), Some(EngineCoreFinishReason::Length)),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_chat_stream_deltas_and_complete_output() {
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        reasoning_then_content_output_specs(),
        "/v1/chat/completions",
        chat_body(true),
    )
    .await;

    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[61441, 71, 114, 101, 101, 116, 46, 61442]
        INFO message=generated response stream="delta" output="[reasoning: Greet.]"
        DEBUG message=generated response details stream="delta" token_ids=[72, 105]
        INFO message=generated response stream="delta" output="Hi"
        DEBUG message=generated response details stream="delta" token_ids=[33]
        INFO message=generated response stream="delta" output="!" finish_reason="length"
        INFO message=generated response stream="complete" output="Hi!" finish_reason="length""#]].assert_eq(&logs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_chat_text_released_at_finish_with_its_update() {
    // With tools, the parser holds back a possible `<tool_call>` opener and
    // releases it only when the stream finishes, after the update ended.
    let mut body = chat_body(true);
    body["tools"] = json!([{
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object"}}
    }]);
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        vec![(
            token_ids("Hello<tool_ca"),
            Some(EngineCoreFinishReason::Length),
        )],
        "/v1/chat/completions",
        body,
    )
    .await;

    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[72, 101, 108, 108, 111, 60, 116, 111, 111, 108, 95, 99, 97]
        INFO message=generated response stream="delta" output="Hello<tool_ca" finish_reason="length"
        INFO message=generated response stream="complete" output="Hello<tool_ca" finish_reason="length""#]].assert_eq(&logs);
}

/// Output a parser releases when the last update finishes belongs to that
/// update, also when the engine fails the request instead of finishing it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_chat_text_released_at_a_stream_error_with_its_update() {
    let mut body = chat_body(true);
    body["tools"] = json!([{
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object"}}
    }]);
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        vec![(
            token_ids("Hello<tool_ca"),
            Some(EngineCoreFinishReason::Error),
        )],
        "/v1/chat/completions",
        body,
    )
    .await;

    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[72, 101, 108, 108, 111, 60, 116, 111, 111, 108, 95, 99, 97]
        INFO message=generated response stream="delta" output="Hello<tool_ca""#]].assert_eq(&logs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_chat_deltas_sent_before_a_stream_error() {
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        vec![
            (token_ids("Hello"), None),
            (token_ids("!"), Some(EngineCoreFinishReason::Error)),
        ],
        "/v1/chat/completions",
        chat_body(true),
    )
    .await;

    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[72, 101, 108, 108, 111]
        INFO message=generated response stream="delta" output="Hello"
        DEBUG message=generated response details stream="delta" token_ids=[33]
        INFO message=generated response stream="delta" output="!""#]]
    .assert_eq(&logs);
}

/// A client that disconnects mid-stream drops the stream outside the request
/// span. Each update already sent is still logged on its own, under the
/// request: the ended one with its token IDs, the one in progress without.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_stream_deltas_sent_before_a_client_disconnect() {
    use http_body_util::BodyExt as _;

    let mut messages_body = chat_body(true);
    messages_body["max_tokens"] = json!(128);
    let mut logs = Vec::new();
    for (uri, body) in [
        ("/v1/chat/completions", chat_body(true)),
        ("/v1/messages", messages_body),
        ("/v1/responses", json!({"input": "hello", "stream": true})),
    ] {
        let (_app, response, engine_task, capture) = output_log_response(
            log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
            vec![
                (token_ids("Hello"), None),
                (token_ids(" world"), None),
                (token_ids("."), Some(EngineCoreFinishReason::Length)),
            ],
            uri,
            body,
        )
        .await;
        // Read until the second update's text is sent, then disconnect.
        let mut body = response.into_body();
        loop {
            let frame = body.frame().await.expect("stream frame").expect("frame");
            if frame
                .data_ref()
                .is_some_and(|data| String::from_utf8_lossy(data).contains("world"))
            {
                break;
            }
        }
        drop(body);
        engine_task.await.expect("mock engine task");
        logs.push(format!("{uri}\n{}", capture.lines()));
    }

    expect_test::expect![[r#"
        /v1/chat/completions
        DEBUG message=generated response details stream="delta" token_ids=[72, 101, 108, 108, 111]
        INFO message=generated response stream="delta" output="Hello"
        INFO message=generated response stream="delta" output=" world"
        /v1/messages
        DEBUG message=generated response details stream="delta" token_ids=[72, 101, 108, 108, 111]
        INFO message=generated response stream="delta" output="Hello"
        INFO message=generated response stream="delta" output=" world"
        /v1/responses
        DEBUG message=generated response details stream="delta" token_ids=[72, 101, 108, 108, 111]
        INFO message=generated response stream="delta" output="Hello"
        INFO message=generated response stream="delta" output=" world""#]]
    .assert_eq(&logs.join("\n"));
}

/// One chat update can become several Responses frames: opening the message
/// item comes before its first text delta. A client that disconnects after
/// the opening frames never received that text, so it is not logged; the
/// reasoning it did receive is.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_no_responses_text_whose_frame_was_not_sent() {
    use http_body_util::BodyExt as _;

    let (_app, response, engine_task, capture) = output_log_response(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        reasoning_then_content_output_specs(),
        "/v1/responses",
        json!({"input": "hello", "stream": true}),
    )
    .await;
    // Read until the message item is added, then disconnect before its text.
    let mut body = response.into_body();
    let mut items_added = 0;
    while items_added < 2 {
        let frame = body.frame().await.expect("stream frame").expect("frame");
        if frame.data_ref().is_some_and(|data| {
            String::from_utf8_lossy(data).contains("event: response.output_item.added")
        }) {
            items_added += 1;
        }
    }
    drop(body);
    engine_task.await.expect("mock engine task");

    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[61441, 71, 114, 101, 101, 116, 46, 61442]
        INFO message=generated response stream="delta" output="[reasoning: Greet.]""#]].assert_eq(&capture.lines());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_non_stream_chat_content() {
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        reasoning_then_content_output_specs(),
        "/v1/chat/completions",
        chat_body(false),
    )
    .await;

    expect_test::expect![[r#"
        DEBUG message=generated response details token_ids=[61441, 71, 114, 101, 101, 116, 46, 61442, 72, 105, 33]
        INFO message=generated response output="Hi!" finish_reason="length""#]].assert_eq(&logs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_completion_stream_deltas_and_complete_output() {
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        default_stream_output_specs(),
        "/v1/completions",
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "hello", "stream": true}),
    )
    .await;

    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[104]
        INFO message=generated response stream="delta" output="h"
        DEBUG message=generated response details stream="delta" token_ids=[105]
        INFO message=generated response stream="delta" output="i"
        INFO message=generated response stream="complete" output="hi" finish_reason="stop""#]]
    .assert_eq(&logs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_without_deltas_logs_only_complete_completion_stream() {
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::Complete),
        default_stream_output_specs(),
        "/v1/completions",
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "hello", "stream": true}),
    )
    .await;

    expect_test::expect![[
        r#"INFO message=generated response stream="complete" output="hi" finish_reason="stop""#
    ]]
    .assert_eq(&logs);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_logs_non_stream_completion_and_generate_token_ids() {
    let completion = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        default_stream_output_specs(),
        "/v1/completions",
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "hello"}),
    )
    .await;
    let generate = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::CompleteAndDeltas),
        default_stream_output_specs(),
        "/inference/v1/generate",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "sampling_params": {"max_tokens": 3}
        }),
    )
    .await;

    expect_test::expect![[r#"
        DEBUG message=generated response details token_ids=[104, 105, 33]
        INFO message=generated response output="hi" finish_reason="stop"
        ---
        DEBUG message=generated response details token_ids=[104, 105, 33]
        INFO message=generated response output="" finish_reason="stop""#]]
    .assert_eq(&format!("{completion}\n---\n{generate}"));
}

/// Like Python's `RequestLogger`, `--max-log-len` bounds the logged output
/// characters and output token IDs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn max_log_len_truncates_logged_outputs_and_token_ids() {
    let logs = output_logs_for_request(
        ApiServerOptions {
            log_outputs: crate::config::OutputLogConfig {
                outputs: crate::config::OutputLogging::CompleteAndDeltas,
                max_log_len: Some(1),
            },
            ..Default::default()
        },
        reasoning_then_content_output_specs(),
        "/v1/chat/completions",
        chat_body(true),
    )
    .await;

    expect_test::expect![[r#"
        DEBUG message=generated response details stream="delta" token_ids=[61441]
        INFO message=generated response stream="delta" output="["
        DEBUG message=generated response details stream="delta" token_ids=[72]
        INFO message=generated response stream="delta" output="H"
        DEBUG message=generated response details stream="delta" token_ids=[33]
        INFO message=generated response stream="delta" output="!" finish_reason="length"
        INFO message=generated response stream="complete" output="H" finish_reason="length""#]]
    .assert_eq(&logs);
}

/// `--max-log-len` counts characters, not bytes, like Python's `str`
/// slicing, and 0 logs empty values.
#[test]
#[serial]
fn max_log_len_counts_characters() {
    use super::output_log::LoggedOutput;

    let capture = OutputLogCapture::start();
    tracing::info_span!("request", request_id = "test").in_scope(|| {
        for max_log_len in [Some(2), Some(0), Some(100)] {
            let log_outputs = crate::config::OutputLogConfig {
                outputs: crate::config::OutputLogging::Complete,
                max_log_len,
            };
            log_outputs.log(
                LoggedOutput::Response,
                "中😀a",
                Some(&[1, 2, 3]),
                Some("stop"),
            );
        }
    });

    expect_test::expect![[r#"
        DEBUG message=generated response details token_ids=[1, 2]
        INFO message=generated response output="中😀" finish_reason="stop"
        DEBUG message=generated response details token_ids=[]
        INFO message=generated response output="" finish_reason="stop"
        DEBUG message=generated response details token_ids=[1, 2, 3]
        INFO message=generated response output="中😀a" finish_reason="stop""#]]
    .assert_eq(&capture.lines());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn log_outputs_disabled_logs_nothing() {
    let logs = output_logs_for_request(
        log_outputs(crate::config::OutputLogging::Disabled),
        default_stream_output_specs(),
        "/v1/completions",
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": "hello", "stream": true}),
    )
    .await;

    assert_eq!(logs, "");
}

/// Serve the OpenAI routes against a mock engine that expects the engine
/// requests of one request's choices, one per entry of `outputs`, and
/// finishes choice `i` with `outputs[i]`, counting choices by prompt (external
/// request ID), then by sample. The receiver yields the engine requests the
/// engine received, in arrival order.
async fn test_app_with_parallel_samples(
    outputs: Vec<Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>>,
) -> (
    axum::Router,
    MockEngineTask,
    tokio::sync::oneshot::Receiver<Vec<EngineCoreRequest>>,
) {
    let (requests_tx, requests_rx) = tokio::sync::oneshot::channel();
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-openai-parallel-samples".to_vec(),
        move |dealer, push| {
            boxed_test_future(async move {
                let mut requests = Vec::new();
                for _ in 0..outputs.len() {
                    let add = recv_engine_message(dealer).await;
                    let request: EngineCoreRequest =
                        rmp_serde::from_slice(&add[1]).expect("decode request");
                    requests.push(request);
                }
                let mut choices = requests.iter().collect::<Vec<_>>();
                choices.sort_by_key(|request| (&request.external_req_id, &request.request_id));
                for (request, output) in choices.into_iter().zip(outputs) {
                    send_outputs(
                        push,
                        engine_outputs_for_request(&request.request_id, output),
                    )
                    .await;
                }
                requests_tx.send(requests).expect("send requests");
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
    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    (
        build_router_with_gates(
            Arc::new(AppState::new(
                vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
                chat,
            )),
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        ),
        engine_task,
        requests_rx,
    )
}

/// Two samples: "hi" stopped by `!`, and "yo" cut by the length limit.
fn two_sample_outputs() -> Vec<Vec<(Vec<u32>, Option<EngineCoreFinishReason>)>> {
    vec![
        default_stream_output_specs(),
        vec![
            (vec![b'y' as u32], None),
            (vec![b'o' as u32], Some(EngineCoreFinishReason::Length)),
        ],
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_n_returns_one_choice_per_seeded_sample() {
    let (mut app, engine_task, requests) =
        test_app_with_parallel_samples(two_sample_outputs()).await;
    let metrics_before = METRICS.render().unwrap();
    let (status, json) = post_json(
        &mut app,
        "/v1/chat/completions",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "n": 2,
            "seed": 7
        }),
    )
    .await;
    // Checked first: an unexpected error leaves the engine waiting for samples.
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");
    let metrics_after = METRICS.render().unwrap();

    // Like Python's `ParentRequest`: one engine request per sample, with the
    // index prefixed to the request ID and added to the seed, under the same
    // external request ID.
    let requests = requests.await.expect("engine requests");
    let id = json["id"].as_str().expect("response id");
    let mut children = requests
        .iter()
        .map(|request| {
            (
                request.request_id.clone(),
                request.external_req_id.clone(),
                request.sampling_params.as_ref().and_then(|params| params.seed),
            )
        })
        .collect::<Vec<_>>();
    children.sort();
    assert_eq!(
        children,
        [
            (format!("0_{id}"), Some(id.to_string()), Some(7)),
            (format!("1_{id}"), Some(id.to_string()), Some(8)),
        ]
    );

    let choices = json["choices"].as_array().expect("choices");
    assert_eq!(choices.len(), 2);
    assert_eq!(
        (
            &choices[0]["index"],
            &choices[0]["message"]["content"],
            &choices[0]["finish_reason"]
        ),
        (&json!(0), &json!("hi"), &json!("stop"))
    );
    assert_eq!(
        (
            &choices[1]["index"],
            &choices[1]["message"]["content"],
            &choices[1]["finish_reason"]
        ),
        (&json!(1), &json!("yo"), &json!("length"))
    );
    // The prompt counts once; completion tokens add up over the samples.
    assert_eq!(json["usage"]["prompt_tokens"], 22);
    assert_eq!(json["usage"]["completion_tokens"], 5);
    assert_eq!(json["usage"]["total_tokens"], 27);

    // Request-level histograms observe the request once, with its `n` and the
    // longest sample; per-request histograms observe every sample.
    let delta = |metric| {
        metric_delta(
            &metrics_before,
            &metrics_after,
            metric,
            Some("model_name=\"test-model\""),
        )
    };
    assert_eq!(delta("vllm:request_params_n_count"), 1.0);
    assert_eq!(delta("vllm:request_params_n_sum"), 2.0);
    assert_eq!(delta("vllm:request_max_num_generation_tokens_count"), 1.0);
    assert_eq!(delta("vllm:request_max_num_generation_tokens_sum"), 3.0);
    assert_eq!(delta("vllm:request_generation_tokens_count"), 2.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_stream_n_indexes_chunks_and_sends_one_usage_chunk() {
    let (mut app, engine_task, requests) =
        test_app_with_parallel_samples(two_sample_outputs()).await;
    let (status, json) = post_json(
        &mut app,
        "/v1/chat/completions",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "n": 2,
            // Not greedy: Python raises it to 0.01.
            "temperature": 0.000001,
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await;
    // Checked first: an unexpected error leaves the engine waiting for samples.
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");
    let text = json["raw"].as_str().expect("SSE body");
    let payloads = sse_json_payloads(text);

    // Unseeded samples keep the unset seed.
    let requests = requests.await.expect("engine requests");
    assert!(
        requests
            .iter()
            .all(|request| request.sampling_params.as_ref().unwrap().seed.is_none())
    );

    for (index, content, finish_reason) in [(0, "hi", "stop"), (1, "yo", "length")] {
        let choice_chunks = payloads
            .iter()
            .filter_map(|payload| payload["choices"].as_array()?.first())
            .filter(|choice| choice["index"] == json!(index))
            .collect::<Vec<_>>();
        assert_eq!(choice_chunks[0]["delta"]["role"], "assistant", "{text}");
        let streamed = choice_chunks
            .iter()
            .filter_map(|choice| choice["delta"]["content"].as_str())
            .collect::<String>();
        assert_eq!(streamed, content, "{text}");
        let finish_reasons = choice_chunks
            .iter()
            .filter_map(|choice| choice["finish_reason"].as_str())
            .collect::<Vec<_>>();
        assert_eq!(finish_reasons, [finish_reason], "{text}");
    }

    let usage_chunks = payloads
        .iter()
        .filter(|payload| payload["choices"] == json!([]))
        .collect::<Vec<_>>();
    assert_eq!(usage_chunks.len(), 1, "{text}");
    assert_eq!(usage_chunks[0]["usage"]["prompt_tokens"], 22);
    assert_eq!(usage_chunks[0]["usage"]["completion_tokens"], 5);
    assert_eq!(usage_chunks[0]["usage"]["total_tokens"], 27);
    assert_eq!(payloads.last(), Some(usage_chunks[0]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_n_returns_one_choice_per_sample() {
    let (mut app, engine_task, requests) =
        test_app_with_parallel_samples(two_sample_outputs()).await;
    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "n": 2,
            // Not greedy: Python raises it to 0.01.
            "temperature": 0.000001,
            "seed": -1
        }),
    )
    .await;
    // Checked first: an unexpected error leaves the engine waiting for samples.
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");

    // `-1` means unseeded, so no sample gets `seed + index`.
    let requests = requests.await.expect("engine requests");
    let seeds = requests
        .iter()
        .map(|request| request.sampling_params.as_ref().unwrap().seed)
        .collect::<Vec<_>>();
    assert_eq!(seeds, [Some(-1), Some(-1)]);

    let choices = json["choices"].as_array().expect("choices");
    let choices = choices
        .iter()
        .map(|choice| (&choice["index"], &choice["text"], &choice["finish_reason"]))
        .collect::<Vec<_>>();
    assert_eq!(
        choices,
        [
            (&json!(0), &json!("hi"), &json!("stop")),
            (&json!(1), &json!("yo"), &json!("length")),
        ]
    );
    let prompt_tokens = json["usage"]["prompt_tokens"].as_u64().expect("prompt tokens");
    assert_eq!(json["usage"]["completion_tokens"], 5);
    assert_eq!(json["usage"]["total_tokens"], prompt_tokens + 5);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_stream_n_indexes_chunks_and_sends_one_usage_chunk() {
    let (mut app, engine_task, _requests) =
        test_app_with_parallel_samples(two_sample_outputs()).await;
    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "n": 2,
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await;
    // Checked first: an unexpected error leaves the engine waiting for samples.
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");
    let text = json["raw"].as_str().expect("SSE body");
    let payloads = sse_json_payloads(text);

    for (index, content, finish_reason) in [(0, "hi", "stop"), (1, "yo", "length")] {
        let choice_chunks = payloads
            .iter()
            .filter_map(|payload| payload["choices"].as_array()?.first())
            .filter(|choice| choice["index"] == json!(index))
            .collect::<Vec<_>>();
        let streamed = choice_chunks
            .iter()
            .filter_map(|choice| choice["text"].as_str())
            .collect::<String>();
        assert_eq!(streamed, content, "{text}");
        let finish_reasons = choice_chunks
            .iter()
            .filter_map(|choice| choice["finish_reason"].as_str())
            .collect::<Vec<_>>();
        assert_eq!(finish_reasons, [finish_reason], "{text}");
    }

    let usage_chunks = payloads
        .iter()
        .filter(|payload| payload["choices"] == json!([]))
        .collect::<Vec<_>>();
    assert_eq!(usage_chunks.len(), 1, "{text}");
    let prompt_tokens = usage_chunks[0]["usage"]["prompt_tokens"].as_u64().expect("prompt");
    assert_eq!(usage_chunks[0]["usage"]["completion_tokens"], 5);
    assert_eq!(usage_chunks[0]["usage"]["total_tokens"], prompt_tokens + 5);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_batched_prompts_return_n_choices_per_prompt() {
    let (mut app, engine_task, requests) =
        test_app_with_parallel_samples([two_sample_outputs(), two_sample_outputs()].concat()).await;
    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": ["ab", "cde"],
            "n": 2,
            "echo": true,
            "seed": 7
        }),
    )
    .await;
    // Checked first: an unexpected error leaves the engine waiting for samples.
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");

    // Like Python, each prompt is its own engine request, with the prompt
    // index appended to the request ID, sampled `n` times.
    let requests = requests.await.expect("engine requests");
    let id = json["id"].as_str().expect("response id");
    let mut engine_requests = requests
        .iter()
        .map(|request| {
            (
                request.external_req_id.clone(),
                request.sampling_params.as_ref().and_then(|params| params.seed),
            )
        })
        .collect::<Vec<_>>();
    engine_requests.sort();
    assert_eq!(
        engine_requests,
        [
            (Some(format!("{id}-0")), Some(7)),
            (Some(format!("{id}-0")), Some(8)),
            (Some(format!("{id}-1")), Some(7)),
            (Some(format!("{id}-1")), Some(8)),
        ]
    );

    // Choices are prompt-major, each echoing its own prompt.
    let choices = json["choices"].as_array().expect("choices");
    let choices = choices
        .iter()
        .map(|choice| (&choice["index"], &choice["text"], &choice["finish_reason"]))
        .collect::<Vec<_>>();
    assert_eq!(
        choices,
        [
            (&json!(0), &json!("abhi"), &json!("stop")),
            (&json!(1), &json!("abyo"), &json!("length")),
            (&json!(2), &json!("cdehi"), &json!("stop")),
            (&json!(3), &json!("cdeyo"), &json!("length")),
        ]
    );
    // Each prompt (with BOS) counts once; completion tokens add up over all
    // choices.
    assert_eq!(json["usage"]["prompt_tokens"], 7);
    assert_eq!(json["usage"]["completion_tokens"], 10);
    assert_eq!(json["usage"]["total_tokens"], 17);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_stream_batched_prompts_index_chunks_and_send_one_usage_chunk() {
    let (mut app, engine_task, _requests) =
        test_app_with_parallel_samples(two_sample_outputs()).await;
    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": [[97, 98], [99, 100, 101]],
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await;
    // Checked first: an unexpected error leaves the engine waiting for samples.
    assert_eq!(status, StatusCode::OK, "{json}");
    engine_task.await.expect("mock engine task");
    let text = json["raw"].as_str().expect("SSE body");
    let payloads = sse_json_payloads(text);

    for (index, content, finish_reason) in [(0, "hi", "stop"), (1, "yo", "length")] {
        let choice_chunks = payloads
            .iter()
            .filter_map(|payload| payload["choices"].as_array()?.first())
            .filter(|choice| choice["index"] == json!(index))
            .collect::<Vec<_>>();
        let streamed = choice_chunks
            .iter()
            .filter_map(|choice| choice["text"].as_str())
            .collect::<String>();
        assert_eq!(streamed, content, "{text}");
        let finish_reasons = choice_chunks
            .iter()
            .filter_map(|choice| choice["finish_reason"].as_str())
            .collect::<Vec<_>>();
        assert_eq!(finish_reasons, [finish_reason], "{text}");
    }

    // Like Python, the prompts add up in the one final usage chunk, and the
    // per-request metrics of a single sample are left out.
    let usage_chunks = payloads
        .iter()
        .filter(|payload| payload["choices"] == json!([]))
        .collect::<Vec<_>>();
    assert_eq!(usage_chunks.len(), 1, "{text}");
    assert_eq!(usage_chunks[0]["usage"]["prompt_tokens"], 5);
    assert_eq!(usage_chunks[0]["usage"]["completion_tokens"], 5);
    assert_eq!(usage_chunks[0]["usage"]["total_tokens"], 10);
    assert_eq!(payloads.last(), Some(usage_chunks[0]));
}

/// A prompt of a batch that fails to submit drops the requests of the prompts
/// submitted before it, which aborts them in the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_batched_prompts_abort_earlier_prompts_when_a_later_prompt_fails() {
    let (mut app, engine_task) = test_admin_app_with_engine_script(|dealer, _push| {
        boxed_test_future(async move {
            let request_id = decode_add_request(&recv_engine_message(dealer).await).request_id;
            let abort = recv_engine_message(dealer).await;
            assert_eq!(abort[0].as_ref(), b"\x01");
            assert_eq!(
                decode_value(&abort[1]).expect("decode abort payload"),
                Value::Array(vec![Value::from(request_id)])
            );
        })
    })
    .await;

    // The empty token-ID prompt fails to submit after the first prompt is.
    let (status, json) = post_json(
        &mut app,
        "/v1/completions",
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": [[97, 98], []]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    tokio::time::timeout(Duration::from_secs(5), engine_task.finish())
        .await
        .expect("the first prompt is aborted");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn n_is_checked_like_python_sampling_params() {
    let (mut app, _engine_task) = test_app().await;
    for (uri, body, expected_message) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hello"}], "n": 0}),
            "n must be at least 1, got 0.",
        ),
        (
            "/v1/completions",
            json!({"prompt": "hello", "n": 0}),
            "n must be at least 1, got 0.",
        ),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hello"}], "n": 16385}),
            "n must be at most 16384, got 16385. To increase this limit, set the \
             VLLM_MAX_N_SEQUENCES environment variable.",
        ),
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "n": 2,
                "temperature": 0
            }),
            "n must be 1 when using greedy sampling, got 2.",
        ),
        (
            "/v1/completions",
            json!({"prompt": "hello", "n": 2, "temperature": 0}),
            "n must be 1 when using greedy sampling, got 2.",
        ),
    ] {
        let mut body = body;
        body["model"] = json!("Qwen/Qwen1.5-0.5B-Chat");
        let (status, json) = post_json(&mut app, uri, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body}");
        assert_eq!(json["error"]["message"], expected_message, "{uri} {body}");
    }
}

/// Like Python's `VLLM_MAX_COMPLETION_PROMPTS` check, a completions batch of more
/// prompts than the server allows is a 400 before anything is submitted. A
/// single prompt, a flat token-ID list included, is never counted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn completions_prompt_batch_follows_max_completion_prompts_option() {
    // Each mock engine answers one request; a bounded wait turns a batch that
    // reaches it by mistake into a failure instead of a hang.
    async fn post(
        app: &mut axum::Router,
        uri: &str,
        prompt: serde_json::Value,
    ) -> (StatusCode, serde_json::Value) {
        let body = json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "prompt": prompt});
        tokio::time::timeout(Duration::from_secs(10), post_json(app, uri, body))
            .await
            .expect("the request completes")
    }
    async fn app_with_limit(max_completion_prompts: i64) -> (axum::Router, MockEngineTask) {
        let (chat, engine_task) = test_models_with_engine_outputs_and_backend(
            format!("engine-openai-max-completion-prompts-{max_completion_prompts}").into_bytes(),
            default_stream_output_specs(),
            Arc::new(FakeChatBackend::new()),
        )
        .await;
        let app = build_router(Arc::new(
            AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat)
                .with_api_server_options(ApiServerOptions {
                    max_completion_prompts,
                    enable_scale_out: true,
                    ..Default::default()
                }),
        ));
        (app, engine_task)
    }

    let (mut app, _engine_task) = test_app().await;
    let (status, json) = post(&mut app, "/v1/completions", json!(vec!["hi"; 1025])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    expect_test::expect![[r#"{"error":{"message":"prompt list length 1025 exceeds the maximum allowed count of 1024. To increase this limit, set the VLLM_MAX_COMPLETION_PROMPTS environment variable.","type":"BadRequestError","param":"prompt","code":400}}"#]].assert_eq(&json.to_string());

    let (mut app, _engine_task) = app_with_limit(1).await;
    for prompt in [json!(["hello", "world"]), json!([[104, 105], [33]])] {
        let (status, json) = post(&mut app, "/v1/completions", prompt.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{prompt}");
        assert_eq!(json["error"]["param"], "prompt", "{prompt}");
        assert_eq!(
            json["error"]["message"],
            "prompt list length 2 exceeds the maximum allowed count of 1. To increase this \
             limit, set the VLLM_MAX_COMPLETION_PROMPTS environment variable.",
            "{prompt}"
        );
    }
    // Render leaves the bound to `/v1/completions`, which fans the prompts out
    // to the engine; each rendered request carries one prompt.
    let (status, json) = post(
        &mut app,
        "/v1/completions/render",
        json!(["hello", "world"]),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json.as_array().map(Vec::len), Some(2), "{json}");
    // A batch at the limit is served.
    let (status, json) = post(&mut app, "/v1/completions", json!(["hello"])).await;
    assert_eq!(status, StatusCode::OK, "{json}");

    // Like Python, a limit of 0 rejects every batch but no single prompt.
    let (mut app, _engine_task) = app_with_limit(0).await;
    let (status, json) = post(&mut app, "/v1/completions", json!(["hello"])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    let (status, json) = post(&mut app, "/v1/completions", json!([104, 105, 33])).await;
    assert_eq!(status, StatusCode::OK, "{json}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn n_limit_follows_max_n_sequences_option() {
    let expected_message = "n must be at most 2, got 3. To increase this limit, set the \
                            VLLM_MAX_N_SEQUENCES environment variable.";
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-max-n-sequences",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let mut app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                max_n_sequences: 2,
                enable_scale_out: true,
                ..Default::default()
            },
        ),
    ));
    for (uri, body) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hello"}], "n": 3}),
        ),
        ("/v1/completions", json!({"prompt": "hello", "n": 3})),
    ] {
        let mut body = body;
        body["model"] = json!("Qwen/Qwen1.5-0.5B-Chat");
        let (status, json) = post_json(&mut app, uri, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body}");
        assert_eq!(json["error"]["message"], expected_message, "{uri} {body}");
        assert_eq!(json["error"]["param"], "n", "{uri} {body}");
    }

    // Render leaves the limit to `/inference/v1/generate`, which fans out the
    // samples: the rendered request carries `n` as asked and generate rejects it.
    for (uri, body) in [
        (
            "/v1/chat/completions/render",
            json!({"messages": [{"role": "user", "content": "hello"}], "n": 3}),
        ),
        ("/v1/completions/render", json!({"prompt": "hello", "n": 3})),
    ] {
        let (status, json) = post_json(&mut app, uri, body).await;
        assert_eq!(status, StatusCode::OK, "{uri} {json}");
        // Completions render answers with a list of requests.
        let rendered = json.as_array().map_or(&json, |requests| &requests[0]).clone();
        assert_eq!(rendered["sampling_params"]["n"], 3, "{uri} {json}");
        let (status, json) = post_json(&mut app, "/inference/v1/generate", rendered).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {json}");
        assert_eq!(json["error"]["message"], expected_message, "{uri} {json}");
        assert_eq!(json["error"]["param"], "n", "{uri} {json}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn render_forwards_n_to_the_generate_request() {
    let mut app = test_render_app();
    let (status, json) = post_json(
        &mut app,
        "/v1/chat/completions/render",
        json!({
            "model": "render-model",
            "messages": [{"role": "user", "content": "hello"}],
            "n": 2
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["sampling_params"]["n"], 2, "{json}");
}

fn ft_status_outputs(engine_index: u32, payload: serde_json::Value) -> EngineCoreOutputs {
    use vllm_engine_core_client::protocol::fault_tolerance::FT_STATUS_CALL_ID;
    use vllm_engine_core_client::protocol::output::UtilityCallOutput;
    use vllm_engine_core_client::protocol::utility::UtilityOutput;

    UtilityCallOutput {
        engine_index,
        timestamp: 0.0,
        output: UtilityOutput {
            call_id: FT_STATUS_CALL_ID.into(),
            failure_message: None,
            result: Some(utility_result_value(payload)),
        },
    }
    .into()
}

async fn test_fault_tolerance_app<F>(
    enable_fault_tolerance: bool,
    script: F,
) -> (axum::Router, Arc<AppState>, MockEngineTask)
where
    F: for<'a> FnOnce(&'a mut DealerSocket, &'a mut PushSocket) -> TestFuture<'a> + Send + 'static,
{
    let ipc = IpcNamespace::new().expect("create ipc namespace");
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = vllm_engine_core_client::EngineId::from_engine_index(0).to_vec();

    let engine_task = MockEngineTask::new(spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id,
        move |dealer, push| script(dealer, push),
    ));

    let client = EngineCoreClient::connect(
        EngineCoreClientConfig::new_single(handshake_address)
            .with_model_name("test-model")
            .with_fault_tolerance(enable_fault_tolerance)
            .with_local_input_output_addresses(
                Some(ipc.input_endpoint()),
                Some(ipc.output_endpoint()),
            ),
    )
    .await
    .expect("connect client");

    let chat = ChatLlm::from_shared_backend(test_llm(client), Arc::new(FakeChatBackend::new()));
    let state = Arc::new(
        AppState::new(vec!["test-model".to_string()], chat)
            .with_engine_core_client()
            .with_api_server_options(ApiServerOptions {
                enable_fault_tolerance,
                ..Default::default()
            }),
    );
    (build_router(state.clone()), state, engine_task)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn fault_tolerance_routes_return_404_when_disabled() {
    let (app, _state, _engine_task) =
        test_fault_tolerance_app(false, |_dealer, _push| boxed_test_future(async {})).await;

    let status_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/fault_tolerance/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(status_resp.status(), StatusCode::NOT_FOUND);

    let apply_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/fault_tolerance/apply")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"instruction": "retry", "request_id": "req-1"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(apply_resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn fault_tolerance_apply_validates_payloads() {
    let (mut app, _state, _engine_task) =
        test_fault_tolerance_app(true, |_dealer, _push| boxed_test_future(async {})).await;

    let cases = [
        (json!([]), "Request body must be a JSON object."),
        (json!({}), "'instruction' is required."),
        (
            json!({"instruction": "", "request_id": "r1"}),
            "'instruction' is required.",
        ),
        (
            json!({"instruction": null, "request_id": "r1"}),
            "'instruction' is required.",
        ),
        (
            json!({"instruction": "restart", "request_id": "r1"}),
            "Invalid instruction: 'restart'.",
        ),
        (
            json!({"instruction": "retry", "params": null, "request_id": "r1"}),
            "'params' must be an object.",
        ),
        (
            json!({"instruction": "retry", "params": [], "request_id": "r1"}),
            "'params' must be an object.",
        ),
        (
            json!({"instruction": "scale_down", "params": {"abort": "yes"}, "request_id": "r1"}),
            "'abort' must be a boolean.",
        ),
        (
            json!({"instruction": "retry"}),
            "'request_id' must be a non-empty string.",
        ),
        (
            json!({"instruction": "retry", "request_id": ""}),
            "'request_id' must be a non-empty string.",
        ),
        (
            json!({"instruction": "retry", "request_id": 123}),
            "'request_id' must be a non-empty string.",
        ),
    ];

    for (payload, expected_message) in cases {
        let (status, body) =
            post_json(&mut app, "/v1/fault_tolerance/apply", payload.clone()).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "payload={payload} body={body}"
        );
        assert_eq!(
            body["error"]["message"], expected_message,
            "payload={payload} body={body}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn fault_tolerance_rejects_requests_with_503_and_recovers_via_http_routes() {
    use tokio::sync::oneshot;
    use vllm_engine_core_client::protocol::fault_tolerance::{
        FT_UTILITY_METHOD, FaultToleranceRequest, FaultToleranceResult,
    };

    let (push_unhealthy_tx, push_unhealthy_rx) = oneshot::channel::<()>();
    let (utility_seen_tx, utility_seen_rx) = oneshot::channel::<FaultToleranceRequest>();
    let (finish_recovery_tx, finish_recovery_rx) = oneshot::channel::<()>();
    let (finish_fail_tx, finish_fail_rx) = oneshot::channel::<()>();

    let (mut app, state, engine_task) = test_fault_tolerance_app(true, move |dealer, push| {
        boxed_test_future(async move {
            // 1. Handle initial healthy completion request.
            let add1_frames = recv_engine_message(dealer).await;
            let add1 = decode_add_request(&add1_frames);
            send_outputs(
                push,
                engine_outputs_for_request(
                    &add1.request_id,
                    vec![(vec![101], Some(EngineCoreFinishReason::Stop))],
                ),
            )
            .await;

            // 2. Push unhealthy status with fault_info and mask.
            push_unhealthy_rx.await.unwrap();
            send_outputs(
                push,
                ft_status_outputs(
                    0,
                    json!({
                        "id": 0,
                        "status": "unhealthy",
                        "fault_info": "NCCL error",
                        "mask": [1, 0],
                    }),
                ),
            )
            .await;

            // 3. Receive first recovery utility call (`scale_down`).
            let frames = recv_engine_message(dealer).await;
            assert_eq!(frames[0].as_ref(), &[0x03]);
            let payload = vllm_engine_core_client::protocol::decode_value(&frames[1])
                .expect("decode msgpack");
            let array = payload.as_array().expect("utility payload array");
            assert_eq!(array[2], rmpv::Value::from(FT_UTILITY_METHOD));
            let call_id = array[1].as_u64().expect("call_id");
            let args = array[3].as_array().expect("utility args array");
            assert_eq!(args.len(), 1);
            let ft_req: FaultToleranceRequest =
                rmpv::ext::from_value(args[0].clone()).expect("decode FaultToleranceRequest");
            utility_seen_tx.send(ft_req.clone()).unwrap();

            // Hold recovery until test observes `recovering` & sends concurrent request.
            finish_recovery_rx.await.unwrap();
            send_outputs(
                push,
                ft_status_outputs(0, json!({"id": 0, "status": "healthy"})),
            )
            .await;
            send_outputs(
                push,
                utility_outputs(
                    call_id,
                    utility_result_value(FaultToleranceResult {
                        request_id: ft_req.request_id,
                        success: true,
                        reason: None,
                    }),
                ),
            )
            .await;

            // 4. Serve another completion after recovery.
            let add2_frames = recv_engine_message(dealer).await;
            let add2 = decode_add_request(&add2_frames);
            send_outputs(
                push,
                engine_outputs_for_request(
                    &add2.request_id,
                    vec![(vec![102], Some(EngineCoreFinishReason::Stop))],
                ),
            )
            .await;

            // 5. Receive second recovery (`retry`), push `dead` and reply failure.
            let frames = recv_engine_message(dealer).await;
            assert_eq!(frames[0].as_ref(), &[0x03]);
            let payload = vllm_engine_core_client::protocol::decode_value(&frames[1])
                .expect("decode msgpack");
            let array = payload.as_array().expect("utility payload array");
            assert_eq!(array[2], rmpv::Value::from(FT_UTILITY_METHOD));
            let call_id2 = array[1].as_u64().expect("call_id");
            finish_fail_rx.await.unwrap();
            send_outputs(
                push,
                ft_status_outputs(0, json!({"id": 0, "status": "dead"})),
            )
            .await;
            send_outputs(
                push,
                utility_outputs(
                    call_id2,
                    utility_result_value(FaultToleranceResult {
                        request_id: "ft-round-fail".to_string(),
                        success: false,
                        reason: Some("recovery timed out".to_string()),
                    }),
                ),
            )
            .await;
        })
    })
    .await;

    let mut status_rx = state.engine_core_client().subscribe_fault_tolerance_status();

    // Initial status is healthy.
    let status_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/fault_tolerance/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(status_resp.status(), StatusCode::OK);
    let status_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(status_resp.into_body(), usize::MAX).await.unwrap(),
    )
    .unwrap();
    assert_eq!(
        status_json,
        json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{"id": 0, "status": "healthy"}],
        })
    );

    // Completions work while healthy.
    let (code, body) = post_json(
        &mut app,
        "/v1/completions",
        json!({"model": "test-model", "prompt": "hello", "max_tokens": 1}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{body}");

    // Transition engine to unhealthy.
    push_unhealthy_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(2), status_rx.changed())
        .await
        .unwrap()
        .unwrap();

    // `/health` stays 200 OK while faulted (engine process is still alive).
    let health_resp = app
        .clone()
        .oneshot(Request::builder().method("GET").uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);

    // Inference endpoints reject with HTTP 503 and exact Python message.
    let expected_503 = "The engine has faulted and cannot accept new requests. \
                        Please try again later or on a different instance.";
    for (uri, payload) in [
        (
            "/v1/completions",
            json!({"model": "test-model", "prompt": "hello", "max_tokens": 1}),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 1,
            }),
        ),
    ] {
        let (code, body) = post_json(&mut app, uri, payload).await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{uri} {body}");
        assert_eq!(body["error"]["type"], "ServiceUnavailableError");
        assert_eq!(body["error"]["message"], expected_503);
    }

    // Dispatch recovery via POST /v1/fault_tolerance/apply -> 202 Accepted.
    let (code, apply_body) = post_json(
        &mut app,
        "/v1/fault_tolerance/apply",
        json!({
            "instruction": "scale_down",
            "params": {"abort": true},
            "request_id": "ft-round-1",
        }),
    )
    .await;
    assert_eq!(code, StatusCode::ACCEPTED, "{apply_body}");
    assert_eq!(
        apply_body,
        json!({
            "message": "Request accepted; poll /v1/fault_tolerance/status for updates.",
            "request_id": "ft-round-1",
        })
    );

    // Immediate status poll deterministically observes `recovering`.
    let status_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/fault_tolerance/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let recovering_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(status_resp.into_body(), usize::MAX).await.unwrap(),
    )
    .unwrap();
    assert_eq!(recovering_json["engines"][0]["ft_state"], "recovering");
    assert_eq!(
        recovering_json["engines"][0]["last_ft_request_id"],
        "ft-round-1"
    );

    // Concurrent second apply returns 202 but does not overwrite `last_ft_request_id`.
    let (code2, apply_body2) = post_json(
        &mut app,
        "/v1/fault_tolerance/apply",
        json!({"instruction": "retry", "request_id": "ft-round-concurrent"}),
    )
    .await;
    assert_eq!(code2, StatusCode::ACCEPTED, "{apply_body2}");
    assert_eq!(
        state.engine_core_client().fault_tolerance_status().engines[0]["last_ft_request_id"],
        "ft-round-1"
    );

    let seen_req = tokio::time::timeout(Duration::from_secs(2), utility_seen_rx)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(seen_req.instruction, "scale_down");
    assert_eq!(seen_req.request_id, "ft-round-1");
    assert_eq!(seen_req.params.get("abort"), Some(&json!(true)));

    // Complete recovery -> engine pushes healthy and replies success.
    // Mark current status as seen before waking engine.
    let _ = status_rx.borrow_and_update();
    finish_recovery_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(2), status_rx.changed())
        .await
        .unwrap()
        .unwrap();

    let recovered_status =
        serde_json::to_value(state.engine_core_client().fault_tolerance_status()).unwrap();
    assert_eq!(
        recovered_status,
        json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{"id": 0, "status": "healthy"}],
        })
    );

    // Inference succeeds again after healthy status push.
    let (code, body) = post_json(
        &mut app,
        "/v1/completions",
        json!({"model": "test-model", "prompt": "after recovery", "max_tokens": 1}),
    )
    .await;
    assert_eq!(code, StatusCode::OK, "{body}");

    // Dispatch a failing recovery and verify `dead` + `ft_state: failed` + `ft_error`.
    let (code, _) = post_json(
        &mut app,
        "/v1/fault_tolerance/apply",
        json!({"instruction": "retry", "request_id": "ft-round-fail"}),
    )
    .await;
    assert_eq!(code, StatusCode::ACCEPTED);
    let _ = status_rx.borrow_and_update();
    finish_fail_tx.send(()).unwrap();

    // Wait until `ft_state == "failed"` is published (after `dead` push).
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            status_rx.changed().await.unwrap();
            let snapshot = status_rx.borrow().clone();
            if snapshot.engines[0].get("ft_state").and_then(|v| v.as_str()) == Some("failed") {
                break;
            }
        }
    })
    .await
    .unwrap();

    let failed_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/fault_tolerance/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let failed_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(failed_resp.into_body(), usize::MAX).await.unwrap(),
    )
    .unwrap();
    assert_eq!(
        failed_json,
        json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{
                "id": 0,
                "status": "dead",
                "ft_state": "failed",
                "last_ft_request_id": "ft-round-fail",
                "ft_error": "recovery timed out",
            }],
        })
    );

    // Ensure AppState can be dropped & shut down cleanly (no dangling Arc<AppState> in background FT task).
    drop(app);
    drop(status_rx);
    AppState::shutdown(state, tokio::time::Instant::now() + Duration::from_secs(2))
        .await
        .unwrap();
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn fault_tolerance_pause_route_accepts_healthy_and_preserves_failed_status() {
    use tokio::sync::oneshot;
    use vllm_engine_core_client::protocol::fault_tolerance::{
        FT_UTILITY_METHOD, FaultToleranceRequest, FaultToleranceResult,
    };

    let (pause_seen_tx, pause_seen_rx) = oneshot::channel::<FaultToleranceRequest>();
    let (finish_pause_tx, finish_pause_rx) = oneshot::channel::<()>();

    let (mut app, state, engine_task) = test_fault_tolerance_app(true, move |dealer, push| {
        boxed_test_future(async move {
            // 1. Receive pause RPC, push unhealthy, reply success.
            let frames = recv_engine_message(dealer).await;
            assert_eq!(frames[0].as_ref(), &[0x03]);
            let payload = vllm_engine_core_client::protocol::decode_value(&frames[1])
                .expect("decode msgpack");
            let array = payload.as_array().expect("utility payload array");
            assert_eq!(array[2], rmpv::Value::from(FT_UTILITY_METHOD));
            let call_id = array[1].as_u64().expect("call_id");
            let args = array[3].as_array().expect("utility args array");
            assert_eq!(args.len(), 1);
            let ft_req: FaultToleranceRequest =
                rmpv::ext::from_value(args[0].clone()).expect("decode FaultToleranceRequest");
            let _ = pause_seen_tx.send(ft_req);
            let _ = finish_pause_rx.await;
            send_outputs(
                push,
                ft_status_outputs(
                    0,
                    json!({
                        "id": 0,
                        "status": "unhealthy",
                        "fault_info": "FaultTolerancePause",
                    }),
                ),
            )
            .await;
            send_outputs(
                push,
                utility_outputs(
                    call_id,
                    utility_result_value(FaultToleranceResult {
                        request_id: "ft-pause-1".to_string(),
                        success: true,
                        reason: None,
                    }),
                ),
            )
            .await;

            // 2. Receive failing scale_down RPC and reply failure.
            let frames = recv_engine_message(dealer).await;
            assert_eq!(frames[0].as_ref(), &[0x03]);
            let payload = vllm_engine_core_client::protocol::decode_value(&frames[1])
                .expect("decode msgpack");
            let array = payload.as_array().expect("utility payload array");
            assert_eq!(array[2], rmpv::Value::from(FT_UTILITY_METHOD));
            let call_id2 = array[1].as_u64().expect("call_id");
            send_outputs(
                push,
                utility_outputs(
                    call_id2,
                    utility_result_value(FaultToleranceResult {
                        request_id: "ft-sd-fail".to_string(),
                        success: false,
                        reason: Some("removed_dp_ranks must be non-empty".to_string()),
                    }),
                ),
            )
            .await;
        })
    })
    .await;

    let mut status_rx = state.engine_core_client().subscribe_fault_tolerance_status();

    // POST /v1/fault_tolerance/apply with "pause" returns 202 and does not set ft_state="recovering".
    let (code, body) = post_json(
        &mut app,
        "/v1/fault_tolerance/apply",
        json!({"instruction": "pause", "request_id": "ft-pause-1"}),
    )
    .await;
    assert_eq!(code, StatusCode::ACCEPTED, "{body}");

    let seen_req = tokio::time::timeout(Duration::from_secs(2), pause_seen_rx)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(seen_req.instruction, "pause");
    assert_eq!(seen_req.request_id, "ft-pause-1");
    assert_eq!(
        serde_json::to_value(state.engine_core_client().fault_tolerance_status()).unwrap(),
        json!({
            "schema_version": 1,
            "total_engines": 1,
            "engines": [{"id": 0, "status": "healthy"}],
        })
    );

    let _ = status_rx.borrow_and_update();
    finish_pause_tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(2), status_rx.changed())
        .await
        .unwrap()
        .unwrap();

    // Failing recovery sets ft_state="failed" + ft_error.
    let (code, _) = post_json(
        &mut app,
        "/v1/fault_tolerance/apply",
        json!({
            "instruction": "scale_down",
            "params": {"removed_dp_ranks": []},
            "request_id": "ft-sd-fail",
        }),
    )
    .await;
    assert_eq!(code, StatusCode::ACCEPTED);
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let snapshot = status_rx.borrow().clone();
            if snapshot.engines[0].get("ft_state").and_then(|v| v.as_str()) == Some("failed") {
                break;
            }
            status_rx.changed().await.unwrap();
        }
    })
    .await
    .unwrap();
    let failed_snapshot =
        serde_json::to_value(state.engine_core_client().fault_tolerance_status()).unwrap();

    // Rejected pause while unhealthy preserves the failed recovery details verbatim.
    let (code, body) = post_json(
        &mut app,
        "/v1/fault_tolerance/apply",
        json!({"instruction": "pause", "request_id": "ft-pause-2"}),
    )
    .await;
    assert_eq!(code, StatusCode::ACCEPTED, "{body}");
    assert_eq!(
        serde_json::to_value(state.engine_core_client().fault_tolerance_status()).unwrap(),
        failed_snapshot
    );

    drop(app);
    drop(status_rx);
    AppState::shutdown(state, tokio::time::Instant::now() + Duration::from_secs(2))
        .await
        .unwrap();
    engine_task.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn request_validation_reports_canonical_param_across_routes() {
    let (chat, _engine_task) = test_models_with_engine_outputs_and_backend(
        b"engine-openai-validation-params",
        default_stream_output_specs(),
        Arc::new(FakeChatBackend::new()),
    )
    .await;
    let mut app = build_router(Arc::new(
        AppState::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()], chat).with_api_server_options(
            ApiServerOptions {
                enable_scale_out: true,
                ..Default::default()
            },
        ),
    ));

    let chat_base = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "messages": [{"role": "user", "content": "hello"}],
    });
    let completion_base = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "prompt": "hello",
    });
    let responses_base = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "input": "hello",
    });
    let generate_base = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "token_ids": [1, 2],
        "sampling_params": {},
    });

    let with_patch = |mut base: serde_json::Value, patch: serde_json::Value| {
        base.as_object_mut().unwrap().extend(patch.as_object().unwrap().clone());
        base
    };

    for (uri, body, expected_param) in [
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"temperature": -1.0})),
            Some("temperature"),
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"top_p": 0.0})),
            Some("top_p"),
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"min_p": 1.5})),
            Some("min_p"),
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"repetition_penalty": 0.0})),
            Some("repetition_penalty"),
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"max_completion_tokens": 0})),
            Some("max_tokens"),
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"max_tokens": 0})),
            Some("max_tokens"),
        ),
        (
            "/v1/chat/completions",
            with_patch(
                chat_base.clone(),
                json!({"min_tokens": 10, "max_completion_tokens": 5}),
            ),
            None,
        ),
        (
            "/v1/chat/completions",
            with_patch(
                chat_base.clone(),
                json!({"min_tokens": 2, "max_tokens": 8, "max_completion_tokens": 1}),
            ),
            None,
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"cache_salt": ""})),
            Some("cache_salt"),
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"stop": [""]})),
            Some("stop"),
        ),
        (
            "/v1/chat/completions",
            with_patch(
                chat_base.clone(),
                json!({"stop": ["a", "b", "c", "d", "e"]}),
            ),
            Some("stop"),
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"top_logprobs": 1})),
            Some("top_logprobs"),
        ),
        (
            "/v1/chat/completions",
            with_patch(
                chat_base.clone(),
                json!({"logprobs": true, "top_logprobs": -2}),
            ),
            Some("logprobs"),
        ),
        (
            "/v1/chat/completions",
            with_patch(
                chat_base.clone(),
                json!({"stream": false, "stream_options": {"include_usage": true}}),
            ),
            Some("stream_options"),
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"messages": []})),
            Some("messages"),
        ),
        (
            "/v1/chat/completions",
            with_patch(chat_base.clone(), json!({"continue_final_message": true})),
            Some("continue_final_message"),
        ),
        (
            "/v1/completions",
            with_patch(completion_base.clone(), json!({"temperature": -0.5})),
            Some("temperature"),
        ),
        (
            "/v1/completions",
            with_patch(completion_base.clone(), json!({"max_tokens": 0})),
            Some("max_tokens"),
        ),
        (
            "/v1/completions",
            with_patch(completion_base.clone(), json!({"cache_salt": ""})),
            Some("cache_salt"),
        ),
        (
            "/v1/completions",
            with_patch(
                completion_base.clone(),
                json!({"stop": ["a", "b", "c", "d", "e"]}),
            ),
            Some("stop"),
        ),
        (
            "/v1/responses",
            with_patch(responses_base.clone(), json!({"max_output_tokens": 0})),
            Some("max_tokens"),
        ),
        (
            "/v1/responses",
            with_patch(responses_base.clone(), json!({"top_p": 0.0})),
            Some("top_p"),
        ),
        (
            "/v1/responses",
            with_patch(responses_base.clone(), json!({"cache_salt": ""})),
            Some("cache_salt"),
        ),
        (
            "/v1/responses",
            with_patch(
                responses_base.clone(),
                json!({"stop": ["a", "b", "c", "d", "e"]}),
            ),
            Some("stop"),
        ),
        (
            "/inference/v1/generate",
            with_patch(
                generate_base.clone(),
                json!({"sampling_params": {"max_tokens": 0}}),
            ),
            Some("max_tokens"),
        ),
        (
            "/inference/v1/generate",
            with_patch(
                generate_base.clone(),
                json!({"sampling_params": {"top_p": 0.0}}),
            ),
            Some("top_p"),
        ),
        (
            "/inference/v1/generate",
            with_patch(
                generate_base.clone(),
                json!({"sampling_params": {"bad_words_token_ids": [[999_999]]}}),
            ),
            Some("bad_words_token_ids"),
        ),
        (
            "/inference/v1/generate",
            with_patch(generate_base.clone(), json!({"cache_salt": ""})),
            Some("cache_salt"),
        ),
        (
            "/inference/v1/generate",
            with_patch(
                generate_base.clone(),
                json!({"sampling_params": {"stop": ["a", "b", "c", "d", "e"]}}),
            ),
            Some("stop"),
        ),
        (
            "/v1/chat/completions",
            with_patch(
                chat_base.clone(),
                json!({"repetition_detection": {"max_pattern_size": 4}}),
            ),
            Some("repetition_detection"),
        ),
        (
            "/v1/completions",
            with_patch(
                completion_base.clone(),
                json!({"repetition_detection": {"max_pattern_size": 4}}),
            ),
            Some("repetition_detection"),
        ),
        (
            "/inference/v1/generate",
            with_patch(
                generate_base.clone(),
                json!({"sampling_params": {"repetition_detection": {"max_pattern_size": 4}}}),
            ),
            Some("repetition_detection"),
        ),
    ] {
        let (status, json) = post_json(&mut app, uri, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri} {body} -> {json}");
        let expected_value = match expected_param {
            Some(param) => serde_json::Value::String(param.to_string()),
            None => serde_json::Value::Null,
        };
        assert_eq!(
            json["error"].as_object().and_then(|obj| obj.get("param")),
            Some(&expected_value),
            "{uri} {body} -> {json}"
        );
        if expected_param == Some("repetition_detection") {
            let message = json["error"]["message"].as_str().unwrap_or("");
            assert!(
                message.contains("`min_count` must be at least 2"),
                "{uri} {body} -> {json}"
            );
        }
    }

    // Valid values previously rejected by `validator`'s artificial bounds are
    // now accepted, matching Python's `SamplingParams` and `JsonSchemaFormat`;
    // `min_tokens` is checked against the effective `max_completion_tokens`.
    let body = with_patch(
        chat_base,
        json!({
            "min_tokens": 2,
            "max_tokens": 1,
            "max_completion_tokens": 8,
            "repetition_penalty": 2.5,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "", "schema": {"type": "object"}},
            }
        }),
    );
    let (status, json) = post_json(&mut app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body} -> {json}");
}

/// Like Python, omitted `repetition_detection` fields default to 0, so these
/// disabled forms are accepted and never reach the engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn chat_completions_accept_disabled_repetition_detection() {
    for repetition_detection in [
        json!({}),
        json!({"max_pattern_size": 0}),
        json!({"min_count": 3}),
    ] {
        let (mut app, engine_task) = test_app_with_backend_and_engine_request_check(
            Arc::new(FakeChatBackend::new()),
            |request| {
                let sampling_params = request.sampling_params.as_ref().expect("sampling params");
                assert_eq!(sampling_params.repetition_detection, None);
            },
        )
        .await;
        let body = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "repetition_detection": repetition_detection,
        });
        let (status, json) = post_json(&mut app, "/v1/chat/completions", body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{body} -> {json}");
        engine_task.await.expect("mock engine task");
    }
}

mod beam_search {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::sync::{Notify, mpsc};

    use super::*;

    /// A visible byte, so a leaked EOS shows up in the text.
    const EOS: u32 = b'.' as u32;

    /// The engine's answer to one single-token beam-search step.
    enum Step {
        /// Candidates `(token, logprob)`, the sampled token first.
        Candidates(&'static [(u8, f32)]),
        Error,
        /// Never answer.
        Hang,
    }

    enum EngineEvent {
        Add(Box<EngineCoreRequest>),
        Abort(Vec<String>),
    }

    /// Answers the first step, then never the second.
    fn hang_after_first_step(generated: &str) -> Step {
        match generated {
            "" => two_step_script(generated),
            _ => Step::Hang,
        }
    }

    /// Greedy decoding takes "a" then "x"; beam search keeps "b".
    fn two_step_script(generated: &str) -> Step {
        match generated {
            "" => Step::Candidates(&[(b'a', -0.4), (b'a', -0.4), (b'b', -0.6), (b'c', -3.0)]),
            "a" => Step::Candidates(&[(b'x', -1.5), (b'x', -1.5), (b'y', -1.6), (b'.', -2.0)]),
            "b" => Step::Candidates(&[(b'z', -0.1), (b'z', -0.1), (b'.', -0.2), (b'w', -2.5)]),
            _ => unreachable!("unexpected beam {generated:?}"),
        }
    }

    fn step_logprobs(candidates: &[(u8, f32)]) -> Logprobs {
        Logprobs {
            positions: vec![PositionLogprobs {
                entries: (0..)
                    .zip(candidates)
                    .map(|(index, &(token, logprob))| TokenLogprob {
                        token_id: token.into(),
                        logprob,
                        rank: u32::max(index, 1),
                    })
                    .collect(),
            }],
        }
    }

    /// Serve requests from an engine that answers each step with `script`.
    async fn beam_test_app(
        script: fn(&str) -> Step,
    ) -> (
        axum::Router,
        MockEngineTask,
        mpsc::UnboundedReceiver<EngineEvent>,
    ) {
        beam_test_app_with_backend(FakeChatBackend::new(), None, script, |llm| llm).await
    }

    async fn beam_test_app_with_backend<L: Llm>(
        mut backend: FakeChatBackend,
        mm_processor_cache: Option<Arc<vllm_chat::multimodal::MmProcessorCache>>,
        script: fn(&str) -> Step,
        wrap_llm: impl FnOnce(EngineCoreLlm) -> L,
    ) -> (
        axum::Router,
        MockEngineTask,
        mpsc::UnboundedReceiver<EngineEvent>,
    ) {
        let ipc = IpcNamespace::new().expect("create ipc namespace");
        let handshake_address = ipc.handshake_endpoint();
        let (events_tx, events_rx) = mpsc::unbounded_channel();

        let engine_task = MockEngineTask::new(spawn_mock_engine_task(
            handshake_address.clone(),
            b"engine-openai-beam-search".to_vec(),
            move |dealer, push| {
                boxed_test_future(async move {
                    // The first step extends the bare prompt.
                    let mut prompt_len = None;
                    loop {
                        let message = recv_engine_message(dealer).await;
                        if message[0].as_ref() == [0x01] {
                            let ids = rmp_serde::from_slice(&message[1]).expect("decode abort");
                            let _ = events_tx.send(EngineEvent::Abort(ids));
                            continue;
                        }
                        // Media tensors travel in auxiliary frames.
                        let request = decode_add_request(&message);
                        let prompt = decode_prompt_token_ids(&request).expect("prompt token ids");
                        let prompt_len = *prompt_len.get_or_insert(prompt.len());
                        let generated = String::from_utf8(
                            prompt[prompt_len..].iter().map(|&id| id as u8).collect(),
                        )
                        .expect("ascii beam");
                        let request_id = request.request_id.clone();
                        let _ = events_tx.send(EngineEvent::Add(Box::new(request)));
                        let output = match script(&generated) {
                            Step::Candidates(candidates) => request_output_with_logprobs(
                                &request_id,
                                vec![candidates[0].0.into()],
                                Some(EngineCoreFinishReason::Length),
                                None,
                                Some(step_logprobs(candidates)),
                                None,
                            ),
                            Step::Error => request_output(
                                &request_id,
                                vec![],
                                Some(EngineCoreFinishReason::Error),
                            ),
                            Step::Hang => continue,
                        };
                        let outputs = RequestBatchOutputs {
                            outputs: vec![output],
                            ..Default::default()
                        };
                        send_outputs(push, outputs.into()).await;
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
        backend.sampling_hints.primary_eos_token_id = Some(EOS);
        let chat = ChatLlm::from_shared_backend(wrap_llm(test_llm(client)), Arc::new(backend))
            .with_mm_processor_cache(mm_processor_cache);
        // Scale-out serves `/inference/v1/abort_requests`.
        let app = build_router_with_gates(
            Arc::new(AppState::new(
                vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()],
                chat,
            )),
            RouteGates {
                scale_out: true,
                ..RouteGates::default()
            },
        );
        (app, engine_task, events_rx)
    }

    /// The step requests the engine received, as `(prompt suffix, max_tokens,
    /// logprobs, beam index in the internal request ID)`, by step and then by
    /// suffix, since the requests of a step race to the engine.
    fn step_requests(
        events: &mut mpsc::UnboundedReceiver<EngineEvent>,
        prompt_len: usize,
    ) -> Vec<(String, u32, Option<i32>, String)> {
        let mut requests: Vec<_> = std::iter::from_fn(|| events.try_recv().ok())
            .filter_map(|event| match event {
                EngineEvent::Add(request) => Some(request),
                EngineEvent::Abort(_) => None,
            })
            .map(|request| {
                let prompt = decode_prompt_token_ids(&request).expect("prompt token ids");
                let params = request.sampling_params.expect("sampling params");
                (
                    prompt[prompt_len..].iter().map(|&id| id as u8 as char).collect::<String>(),
                    params.max_tokens,
                    params.logprobs,
                    (request.request_id.rsplit_once("-beam-").expect("beam request ID").1)
                        .to_string(),
                )
            })
            .collect();
        requests.sort_by(|a, b| (a.0.len(), &a.0).cmp(&(b.0.len(), &b.0)));
        requests
    }

    /// Beams come back best first: length-capped "bz", then "b" stopped at EOS.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn completions_beam_search_returns_beams_in_score_order() {
        let (mut app, engine_task, mut events) = beam_test_app(two_step_script).await;
        let (status, body) = post_json(
            &mut app,
            "/v1/completions",
            json!({"prompt": "hi", "max_tokens": 2, "n": 2, "use_beam_search": true,
                "temperature": 0, "add_special_tokens": false}),
        )
        .await;

        assert_eq!(status, StatusCode::OK, "{body}");
        expect_test::expect![[r#"
            [
                Object {
                    "index": Number(0),
                    "text": String("bz"),
                    "logprobs": Null,
                    "finish_reason": String("length"),
                    "stop_reason": Null,
                    "prompt_logprobs": Null,
                    "token_ids": Null,
                    "prompt_token_ids": Null,
                    "routed_experts": Null,
                    "weight_versions": Null,
                },
                Object {
                    "index": Number(1),
                    "text": String("b"),
                    "logprobs": Null,
                    "finish_reason": String("stop"),
                    "stop_reason": Number(46),
                    "prompt_logprobs": Null,
                    "token_ids": Null,
                    "prompt_token_ids": Null,
                    "routed_experts": Null,
                    "weight_versions": Null,
                },
            ]
        "#]]
        .assert_debug_eq(body["choices"].as_array().unwrap());
        // The prompt counts once.
        expect_test::expect![[r#"{"prompt_tokens":2,"total_tokens":5,"completion_tokens":3,"completion_tokens_details":null}"#]]
            .assert_eq(&body["usage"].to_string());

        // One request for the first step, then one per live beam.
        expect_test::expect![[r#"
            [
                (
                    "",
                    1,
                    Some(
                        4,
                    ),
                    "0",
                ),
                (
                    "a",
                    1,
                    Some(
                        4,
                    ),
                    "0",
                ),
                (
                    "b",
                    1,
                    Some(
                        4,
                    ),
                    "1",
                ),
            ]
        "#]]
        .assert_debug_eq(&step_requests(&mut events, 2));
        engine_task.abort_and_join().await;
    }

    /// Like Python, each prompt of a batch runs its own search: its beams take
    /// the next choice indices and its prompt counts once in usage.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn completions_beam_search_searches_each_batched_prompt() {
        let (mut app, engine_task, _events) = beam_test_app(two_step_script).await;
        let (status, body) = post_json(
            &mut app,
            "/v1/completions",
            json!({"prompt": ["hi", "yo"], "max_tokens": 2, "n": 2, "use_beam_search": true,
                "echo": true, "add_special_tokens": false}),
        )
        .await;

        assert_eq!(status, StatusCode::OK, "{body}");
        let choices = (body["choices"].as_array().unwrap().iter())
            .map(|choice| json!([choice["index"], choice["text"], choice["finish_reason"]]))
            .collect::<Vec<_>>();
        expect_test::expect![[
            r#"[[0,"hibz","length"],[1,"hib","stop"],[2,"yobz","length"],[3,"yob","stop"]]"#
        ]]
        .assert_eq(&json!(choices).to_string());
        expect_test::expect![[r#"{"prompt_tokens":4,"total_tokens":10,"completion_tokens":6,"completion_tokens_details":null}"#]].assert_eq(&body["usage"].to_string());
        engine_task.abort_and_join().await;
    }

    /// Logprobs lead with the token each beam took.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn chat_beam_search_returns_one_message_per_beam() {
        let (mut app, engine_task, _events) = beam_test_app(two_step_script).await;
        let (status, body) = post_json(
            &mut app,
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "n": 2,
                "use_beam_search": true, "logprobs": true, "top_logprobs": 1}),
        )
        .await;

        assert_eq!(status, StatusCode::OK, "{body}");
        let choices = body["choices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|choice| {
                let tokens = choice["logprobs"]["content"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|content| {
                        let top = content["top_logprobs"].as_array().unwrap();
                        format!("{}{:?}", content["token"], top.len())
                    })
                    .collect::<Vec<_>>();
                json!([
                    choice["index"],
                    choice["message"]["content"],
                    choice["finish_reason"],
                    tokens
                ])
            })
            .collect::<Vec<_>>();
        expect_test::expect![[
            r#"[[0,"bz","length",["\"b\"1","\"z\"1"]],[1,"b","stop",["\"b\"1"]]]"#
        ]]
        .assert_eq(&json!(choices).to_string());
        engine_task.abort_and_join().await;
    }

    /// A chat search rejects unsupported values before it fetches or
    /// processes the media.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn chat_beam_search_rejects_before_preparing_media() {
        let backend = FakeChatBackend::with_multimodal_model_info(qwen_multimodal_model_info());
        let (mut app, engine_task, mut events) =
            beam_test_app_with_backend(backend, None, two_step_script, |llm| llm).await;
        let (status, body) = post_json(
            &mut app,
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": [
                    {"type": "text", "text": "describe "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]}],
                "n": 2, "use_beam_search": true, "top_p": 0.5}),
        )
        .await;

        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["param"], "top_p", "{body}");
        assert!(events.try_recv().is_err(), "no step reached the engine");
        engine_task.abort_and_join().await;
    }

    /// Every step resubmits the prompt's media, which one shm handle cannot
    /// cover, so a search sends the image's tensors and leaves the cache alone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn chat_beam_search_bypasses_shm_processor_cache() {
        let cache = Arc::new(
            MmProcessorShmCache::create(MmCacheConfig {
                shm_name: MmCacheConfig::unique_shm_name(),
                data_buffer_size: 64 << 20,
                max_object_size: 16 << 20,
            })
            .expect("create shm cache"),
        );
        cache.set_n_readers(1);
        let backend = FakeChatBackend::with_multimodal_model_info(qwen_multimodal_model_info());
        let (mut app, engine_task, mut events) =
            beam_test_app_with_backend(backend, Some(cache.clone()), two_step_script, |llm| llm)
                .await;
        let (status, body) = post_json(
            &mut app,
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": [
                    {"type": "text", "text": "describe "},
                    {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URI}}
                ]}],
                "max_tokens": 2, "n": 2, "use_beam_search": true}),
        )
        .await;

        assert_eq!(status, StatusCode::OK, "{body}");
        let steps = std::iter::from_fn(|| events.try_recv().ok())
            .filter_map(|event| match event {
                EngineEvent::Add(request) => Some(request),
                EngineEvent::Abort(_) => None,
            })
            .map(|request| {
                let features = request.mm_features.expect("multimodal features");
                assert_eq!(features.len(), 1);
                let data = features[0].data.as_ref().expect("feature data");
                assert!(data.contains_key("pixel_values"), "{:?}", data.keys());
            })
            .count();
        assert_eq!(steps, 3, "one first step, then one step per beam");
        assert_eq!(
            cache.cached_len(),
            0,
            "beam search must not use the shm cache"
        );
        engine_task.abort_and_join().await;
    }

    /// Like Python, a streamed search sends each beam whole once it finishes.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn chat_beam_search_streams_each_beam_whole() {
        let (app, engine_task, _events) = beam_test_app(two_step_script).await;
        let response = app
            .clone()
            .call(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2,
                            "n": 2, "use_beam_search": true, "stream": true,
                            "stream_options": {"include_usage": true}})
                        .to_string(),
                    ))
                    .expect("build request"),
            )
            .await
            .expect("call app");
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
        let text = std::str::from_utf8(&body).unwrap();
        assert_eq!(sse_data_payloads(text).last(), Some(&"[DONE]"));

        let mut choices = std::collections::BTreeMap::<u64, (String, String)>::new();
        let mut usage = serde_json::Value::Null;
        for chunk in sse_json_payloads(text) {
            for choice in chunk["choices"].as_array().unwrap() {
                let entry = choices.entry(choice["index"].as_u64().unwrap()).or_default();
                entry.0 += choice["delta"]["content"].as_str().unwrap_or_default();
                if let Some(reason) = choice["finish_reason"].as_str() {
                    entry.1 = reason.to_string();
                }
            }
            if !chunk["usage"].is_null() {
                usage = chunk["usage"].clone();
                assert!(chunk.get("metrics").is_none_or(serde_json::Value::is_null));
            }
        }
        expect_test::expect![[r#"{"0":["bz","length"],"1":["b","stop"]}"#]]
            .assert_eq(&json!(choices).to_string());
        assert_eq!(usage["completion_tokens"], 3, "{usage}");
        engine_task.abort_and_join().await;
    }

    /// Like Python, echo prepends the final assistant message to every beam
    /// without asking for prompt logprobs, which beam search does not compute.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn chat_beam_search_echoes_the_final_message() {
        let (mut app, engine_task, _events) = beam_test_app(two_step_script).await;
        let (status, body) = post_json(
            &mut app,
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok "}],
                "add_generation_prompt": false, "continue_final_message": true,
                "echo": true, "max_tokens": 2, "n": 2, "use_beam_search": true,
                "response_format": {"type": "text"}}),
        )
        .await;

        assert_eq!(status, StatusCode::OK, "{body}");
        let contents = (body["choices"].as_array().unwrap().iter())
            .map(|choice| choice["message"]["content"].clone())
            .collect::<Vec<_>>();
        expect_test::expect![[r#"["ok bz","ok b"]"#]].assert_eq(&json!(contents).to_string());
        assert!(body["prompt_logprobs"].is_null(), "{body}");
        engine_task.abort_and_join().await;
    }

    /// Steps ask for the requested logprobs when more than the `2 * n` that rank
    /// candidates, so every position reports as many as a non-beam request.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn beam_search_steps_request_the_larger_logprobs() {
        let mut results = Vec::new();
        for logprobs in [1, 5] {
            let (mut app, engine_task, mut events) = beam_test_app(two_step_script).await;
            let (status, body) = post_json(
                &mut app,
                "/v1/completions",
                json!({"prompt": "hi", "max_tokens": 1, "n": 1, "use_beam_search": true,
                    "logprobs": logprobs, "add_special_tokens": false}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let steps = step_requests(&mut events, 2);
            results.push(format!(
                "logprobs={logprobs}: step logprobs {:?}",
                steps[0].2
            ));
            engine_task.abort_and_join().await;
        }
        expect_test::expect![[r#"
            logprobs=1: step logprobs Some(2)
            logprobs=5: step logprobs Some(5)"#]]
        .assert_eq(&results.join("\n"));
    }

    /// A beam that stops at EOS on its first token reports empty logprobs.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn beam_search_eos_only_beam_has_empty_logprobs() {
        fn script(generated: &str) -> Step {
            match generated {
                "" => Step::Candidates(&[(b'.', -0.1), (b'.', -0.1), (b'a', -2.0)]),
                "a" => Step::Candidates(&[(b'x', -1.0), (b'x', -1.0), (b'y', -2.0)]),
                _ => unreachable!("unexpected beam {generated:?}"),
            }
        }
        let beam = json!({"max_tokens": 2, "n": 1, "use_beam_search": true});
        let mut chat = json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": true});
        let mut completion = json!({"prompt": "hi", "logprobs": 1});
        for request in [&mut chat, &mut completion] {
            request.as_object_mut().unwrap().extend(beam.as_object().unwrap().clone());
        }

        let mut results = Vec::new();
        for (path, request) in [
            ("/v1/chat/completions", chat),
            ("/v1/completions", completion),
        ] {
            // The scripted engine reads beams relative to its first prompt.
            let (mut app, engine_task, _events) = beam_test_app(script).await;
            let (status, body) = post_json(&mut app, path, request).await;
            let choice = &body["choices"][0];
            results.push(format!(
                "{path}: {status} {} {}",
                choice["finish_reason"], choice["logprobs"]
            ));
            engine_task.abort_and_join().await;
        }
        expect_test::expect![[r#"
            /v1/chat/completions: 200 OK "stop" {"content":[]}
            /v1/completions: 200 OK "stop" {"tokens":[],"token_logprobs":[],"top_logprobs":[],"text_offset":[]}"#]].assert_eq(&results.join("\n"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn beam_search_step_error_fails_the_request() {
        fn script(generated: &str) -> Step {
            match generated {
                "a" => Step::Error,
                generated => two_step_script(generated),
            }
        }
        let (mut app, engine_task, _events) = beam_test_app(script).await;
        let (status, body) = post_json(
            &mut app,
            "/v1/completions",
            json!({"prompt": "hi", "max_tokens": 2, "n": 2, "use_beam_search": true}),
        )
        .await;

        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
        engine_task.abort_and_join().await;
    }

    /// A client that goes away mid-search aborts the step requests in flight.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn dropped_beam_search_aborts_in_flight_steps() {
        let (app, engine_task, mut events) = beam_test_app(hang_after_first_step).await;
        // The router outlives the request, as in a server.
        let mut request_app = app.clone();
        let request = tokio::spawn(async move {
            post_json(
                &mut request_app,
                "/v1/completions",
                json!({"prompt": "hi", "max_tokens": 2, "n": 2, "use_beam_search": true}),
            )
            .await
        });

        let mut in_flight = BTreeSet::new();
        while in_flight.len() < 3 {
            match events.recv().await.expect("engine event") {
                EngineEvent::Add(request) => in_flight.insert(request.request_id),
                EngineEvent::Abort(_) => panic!("aborted before the client went away"),
            };
        }
        request.abort();
        let mut aborted = BTreeSet::new();
        while aborted.len() < 2 {
            match tokio::time::timeout(Duration::from_secs(5), events.recv())
                .await
                .expect("abort timeout")
                .expect("engine event")
            {
                EngineEvent::Abort(ids) => aborted.extend(ids),
                EngineEvent::Add(request) => panic!("unexpected step {}", request.request_id),
            }
        }
        // The first step finished; both second-step requests are aborted.
        assert!(aborted.iter().all(|id| id.ends_with("-beam-0") || id.ends_with("-beam-1")));
        assert!(
            aborted.is_subset(&in_flight),
            "{aborted:?} not in {in_flight:?}"
        );
        engine_task.abort_and_join().await;
    }

    /// `/inference/v1/abort_requests` by the request ID cancels the search,
    /// which aborts each in-flight step.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn abort_by_request_id_cancels_in_flight_beam_steps() {
        let (app, engine_task, mut events) = beam_test_app(hang_after_first_step).await;
        let mut request_app = app.clone();
        let request = tokio::spawn(async move {
            post_json(
                &mut request_app,
                "/v1/completions",
                json!({"prompt": "hi", "max_tokens": 2, "n": 2, "use_beam_search": true,
                    "request_id": "beam-1"}),
            )
            .await
        });

        let mut in_flight = BTreeSet::new();
        while in_flight.len() < 3 {
            match events.recv().await.expect("engine event") {
                EngineEvent::Add(request) => in_flight.insert(request.request_id),
                EngineEvent::Abort(_) => panic!("aborted before the abort request"),
            };
        }
        let request_id = "cmpl-beam-1";
        let (status, body) = post_json(
            &mut app.clone(),
            "/inference/v1/abort_requests",
            json!({"request_ids": [request_id]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");

        let mut aborted = BTreeSet::new();
        while aborted.len() < 2 {
            match tokio::time::timeout(Duration::from_secs(5), events.recv())
                .await
                .expect("abort timeout")
                .expect("engine event")
            {
                EngineEvent::Abort(ids) => aborted.extend(ids),
                EngineEvent::Add(request) => panic!("unexpected step {}", request.request_id),
            }
        }
        // The first step finished; both second-step requests are aborted.
        assert!(
            aborted.is_subset(&in_flight),
            "{aborted:?} not in {in_flight:?}"
        );
        assert!(aborted.iter().all(|id| id.starts_with(&format!("{request_id}-"))));
        let (status, body) = request.await.expect("request task");
        assert_eq!(status, StatusCode::OK, "{body}");
        let finish_reasons = (body["choices"].as_array().unwrap().iter())
            .map(|choice| choice["finish_reason"].clone())
            .collect::<Vec<_>>();
        assert_eq!(finish_reasons, [json!("abort"), json!("abort")], "{body}");
        engine_task.abort_and_join().await;
    }

    /// Holds the requests after the first, the second step's, for good before
    /// they submit, when no step request is in flight, so only the abort can
    /// end the search.
    ///
    /// The gate signals from inside the search's poll, which may still be
    /// running on a request runtime worker when the test aborts; a release
    /// after the abort could let that same poll submit the held step.
    struct SecondStepGate {
        llm: EngineCoreLlm,
        requests: AtomicUsize,
        entered: Arc<Notify>,
        /// Fail every engine abort.
        fail_abort: bool,
    }

    #[async_trait::async_trait]
    impl Llm for SecondStepGate {
        fn info(&self) -> &LlmInfo {
            Llm::info(&self.llm)
        }

        fn subscribe_health(&self) -> tokio::sync::watch::Receiver<bool> {
            self.llm.subscribe_health()
        }

        fn subscribe_readiness(&self) -> tokio::sync::watch::Receiver<bool> {
            self.llm.subscribe_readiness()
        }

        async fn check_health_generate(&self, timeout: Duration) -> Result<(), vllm_llm::NotReady> {
            self.llm.check_health_generate(timeout).await
        }

        async fn generate_n(
            &self,
            request: GenerateRequest,
            n: NonZeroU32,
        ) -> vllm_llm::Result<Vec<BoxGenerateOutputStream>> {
            if self.requests.fetch_add(1, Ordering::SeqCst) >= 1 {
                self.entered.notify_one();
                std::future::pending::<()>().await;
            }
            Llm::generate_n(&self.llm, request, n).await
        }

        async fn abort(&self, external_ids: &[String]) -> vllm_llm::Result<()> {
            if self.fail_abort {
                return Err(vllm_llm::Error::Unavailable {
                    message: "engine abort failed".to_string(),
                });
            }
            self.llm.abort(external_ids).await
        }

        async fn shutdown(self: Box<Self>) -> vllm_llm::Result<()> {
            self.llm.shutdown().await
        }
    }

    /// An abort by the request ID that arrives between two steps, when no step
    /// request is in flight, still ends the search, even when the engine abort
    /// fails.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn abort_by_request_id_between_beam_steps_ends_the_search() {
        for fail_abort in [false, true] {
            abort_between_beam_steps(fail_abort).await;
        }
    }

    async fn abort_between_beam_steps(fail_abort: bool) {
        let entered = Arc::new(Notify::new());
        let gate = |llm| SecondStepGate {
            llm,
            requests: AtomicUsize::new(0),
            entered: entered.clone(),
            fail_abort,
        };
        let (app, engine_task, _events) =
            beam_test_app_with_backend(FakeChatBackend::new(), None, two_step_script, gate).await;
        let mut request_app = app.clone();
        let request = tokio::spawn(async move {
            post_json(
                &mut request_app,
                "/v1/completions",
                json!({"prompt": "hi", "max_tokens": 2, "n": 2, "use_beam_search": true,
                    "request_id": "beam-1"}),
            )
            .await
        });

        entered.notified().await;
        let (status, body) = post_json(
            &mut app.clone(),
            "/inference/v1/abort_requests",
            json!({"request_ids": ["cmpl-beam-1"]}),
        )
        .await;
        assert_eq!(status.is_success(), !fail_abort, "{body}");

        let (status, body) = request.await.expect("request task");
        assert_eq!(status, StatusCode::OK, "{body}");
        let finish_reasons = (body["choices"].as_array().unwrap().iter())
            .map(|choice| choice["finish_reason"].clone())
            .collect::<Vec<_>>();
        assert_eq!(finish_reasons, [json!("abort"), json!("abort")], "{body}");
        engine_task.abort_and_join().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn beam_search_rejects_unsupported_requests() {
        let (mut app, engine_task) = test_app_with_engine_handle().await;
        let completion = json!({"prompt": "hi", "use_beam_search": true});
        let chat = json!({"messages": [{"role": "user", "content": "hi"}],
            "use_beam_search": true});
        let mut errors = Vec::new();
        for (path, base, extra) in [
            ("/v1/completions", &completion, json!({"stream": true})),
            (
                "/v1/completions",
                &completion,
                json!({"echo": true, "logprobs": 1}),
            ),
            (
                "/v1/completions",
                &completion,
                json!({"echo": true, "max_tokens": 0}),
            ),
            ("/v1/completions", &completion, json!({"n": 0})),
            ("/v1/completions", &completion, json!({"top_p": 0.5})),
            ("/v1/completions", &completion, json!({"stop": ["x"]})),
            (
                "/v1/completions",
                &completion,
                json!({"allowed_token_ids": [1]}),
            ),
            ("/v1/completions", &completion, json!({"n": 100})),
            ("/v1/completions", &completion, json!({"logprobs": 21})),
            (
                "/v1/completions",
                &completion,
                json!({"logprobs": 1, "logprob_token_ids": [1]}),
            ),
            (
                "/v1/completions",
                &completion,
                json!({"kv_transfer_params": {"do_remote_decode": true}}),
            ),
            (
                "/v1/chat/completions",
                &chat,
                json!({"ec_transfer_params": {"do_remote_encode": true}}),
            ),
            ("/v1/chat/completions", &chat, json!({"seed": 1})),
            (
                "/v1/chat/completions",
                &chat,
                json!({"response_format": {"type": "json_object"}}),
            ),
            (
                "/v1/completions",
                &completion,
                json!({"response_format": {"type": "json_object"}}),
            ),
            (
                "/v1/completions",
                &json!({"prompt": "hi"}),
                json!({"length_penalty": 2.0}),
            ),
        ] {
            let mut body = base.clone();
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let (status, error) = post_json(&mut app, path, body.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {error}");
            errors.push(format!(
                "{extra} -> {} {}",
                error["error"]["param"], error["error"]["message"]
            ));
        }
        expect_test::expect![[r#"
            {"stream":true} -> null "Streaming is not currently supported with beam search"
            {"echo":true,"logprobs":1} -> "echo" "`echo` with `logprobs` is not supported with beam search because beam search does not compute prompt logprobs."
            {"echo":true,"max_tokens":0} -> "max_tokens" "max_tokens=0 is not supported with beam search."
            {"n":0} -> "n" "n must be at least 1, got 0."
            {"top_p":0.5} -> "top_p" "`top_p` is not supported with beam search."
            {"stop":["x"]} -> "stop" "`stop` is not supported with beam search."
            {"allowed_token_ids":[1]} -> "allowed_token_ids" "`allowed_token_ids` is not supported with beam search."
            {"n":100} -> "logprobs" "requested logprobs of 200, which is greater than max allowed: 20"
            {"logprobs":21} -> "logprobs" "requested logprobs of 21, which is greater than max allowed: 20"
            {"logprobs":1,"logprob_token_ids":[1]} -> "logprob_token_ids" "`logprob_token_ids` is not supported with beam search."
            {"kv_transfer_params":{"do_remote_decode":true}} -> "kv_transfer_params" "`kv_transfer_params` is not supported with beam search."
            {"ec_transfer_params":{"do_remote_encode":true}} -> "ec_transfer_params" "`ec_transfer_params` is not supported with beam search."
            {"seed":1} -> "seed" "`seed` is not supported with beam search."
            {"response_format":{"type":"json_object"}} -> "response_format" "`response_format` is not supported with beam search."
            {"response_format":{"type":"json_object"}} -> "response_format" "`response_format` is not supported with beam search."
            {"length_penalty":2.0} -> "length_penalty" "length_penalty is only supported with use_beam_search.""#]].assert_eq(&errors.join("\n"));
        engine_task.abort_and_join().await;
    }

    /// Tools work unless `tool_choice` or a strict tool implies a grammar.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn chat_beam_search_accepts_tools_without_a_grammar() {
        let mut statuses = Vec::new();
        for (tool_choice, strict) in [
            ("auto", false),
            ("none", false),
            ("required", false),
            ("auto", true),
        ] {
            let tools = json!([{"type": "function", "function": {"name": "search",
                "strict": strict, "parameters": {"type": "object", "properties": {}}}}]);
            let (mut app, engine_task, _events) = beam_test_app_with_backend(
                FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B"),
                None,
                two_step_script,
                |llm| llm,
            )
            .await;
            let (status, body) = post_json(
                &mut app,
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2,
                    "n": 2, "use_beam_search": true, "tools": tools,
                    "tool_choice": tool_choice}),
            )
            .await;
            statuses.push(format!(
                "{tool_choice}, strict={strict}: {status} {} {}",
                body["error"]["param"], body["error"]["message"]
            ));
            engine_task.abort_and_join().await;
        }
        expect_test::expect![[r#"
            auto, strict=false: 200 OK null null
            none, strict=false: 200 OK null null
            required, strict=false: 400 Bad Request "tool_choice" "Tool calling that constrains output is not supported with beam search: `tool_choice` `required` or a named function, strict tools or `--tool-strict-level`, or a tool parser that always constrains output."
            auto, strict=true: 400 Bad Request "tools" "Tool calling that constrains output is not supported with beam search: `tool_choice` `required` or a named function, strict tools or `--tool-strict-level`, or a tool parser that always constrains output.""#]]
        .assert_eq(&statuses.join("\n"));
    }

    /// Like Python, default beam fields are accepted without beam search.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial]
    async fn default_beam_fields_are_accepted_without_beam_search() {
        let (mut app, engine_task) = test_app_with_engine_handle().await;
        let (status, body) = post_json(
            &mut app,
            "/v1/completions",
            json!({"prompt": "hi", "n": 1, "length_penalty": 1.0, "use_beam_search": false}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["choices"].as_array().unwrap().len(), 1);
        engine_task.abort_and_join().await;
    }
}
