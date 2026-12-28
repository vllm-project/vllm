// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt as _;
use tokio::time::timeout;
use vllm_chat::{
    AssistantBlockKind, AssistantContentBlock, AssistantMessageExt as _, ChatBackend, ChatEvent,
    ChatLlm, ChatMessage, ChatRenderer, ChatRequest, ChatRequestProcessor, ChatRole,
    ChatTextBackend, ChatTool, ChatToolChoice, DefaultChatOutputProcessor, DynChatOutputProcessor,
    DynChatRenderer, FinishReason, GenerationPromptMode, ModelRegistry,
    NewChatOutputProcessorOptions, OperatorRole, ParserSelection, RenderedPrompt, ResolvedParsers,
    ResolvedToolContext, SamplingParams, register_builtin_models,
};
use vllm_engine_core_client::protocol::logprobs::{
    Logprobs, MaybeWireLogprobs, PositionLogprobs, TokenLogprob,
};
use vllm_engine_core_client::protocol::output::{
    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs, StopReason,
};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::test_utils::{
    IpcNamespace, decode_prompt_token_ids, spawn_mock_engine_task,
};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig};
use vllm_llm::EngineCoreLlm;
use vllm_text::tokenizer::DynTokenizer;
use vllm_text::{
    DecodedLogprobs, DecodedPositionLogprobs, DecodedPromptLogprobs, DecodedTokenLogprob, Prompt,
    TextBackend,
};
use vllm_tokenizer::Tokenizer as _;
use vllm_tokenizer::test_utils::TestTokenizer;
use zeromq::prelude::{SocketRecv, SocketSend};
use zeromq::{DealerSocket, PushSocket, ZmqMessage};

const SPECIAL_STOP_TOKEN_ID: u32 = 256;
const UNKNOWN_DECODE_TOKEN_ID: u32 = 10_000;
const FIRST_TOKEN_ID: u32 = 1000;
const TOOLBOX_TOKEN_ID: u32 = 1001;

/// The registry with the model families built into `vllm-chat`.
fn builtin_registry() -> ModelRegistry {
    let mut registry = ModelRegistry::new();
    registry.register(register_builtin_models);
    registry
}

fn request_output(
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
                    rank: 2,
                },
            ],
        }],
    }
}

fn prompt_logprobs_for_hi() -> Logprobs {
    Logprobs {
        positions: vec![PositionLogprobs {
            entries: vec![
                TokenLogprob {
                    token_id: b'i' as u32,
                    logprob: -0.3,
                    rank: 1,
                },
                TokenLogprob {
                    token_id: b'!' as u32,
                    logprob: -0.4,
                    rank: 2,
                },
            ],
        }],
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

fn bytes_with_special_stop_token(bytes: &[u8]) -> Vec<u32> {
    let mut token_ids = bytes_to_token_ids(bytes);
    token_ids.push(SPECIAL_STOP_TOKEN_ID);
    token_ids
}

async fn send_outputs(push: &mut PushSocket, outputs: EngineCoreOutputs) {
    push.send(ZmqMessage::from(rmp_serde::to_vec_named(&outputs).unwrap()))
        .await
        .unwrap();
}

async fn recv_engine_message(dealer: &mut DealerSocket) -> Vec<bytes::Bytes> {
    dealer.recv().await.unwrap().into_vec()
}

async fn connect_chat_llm_with_ipc(
    config: EngineCoreClientConfig,
    ipc: &IpcNamespace,
    backend: Arc<dyn ChatTextBackend>,
) -> ChatLlm {
    let client = EngineCoreClient::connect(config.with_local_input_output_addresses(
        Some(ipc.input_endpoint()),
        Some(ipc.output_endpoint()),
    ))
    .await
    .unwrap();
    ChatLlm::from_shared_backend(
        EngineCoreLlm::new(client).with_request_id_randomization(false),
        backend,
    )
}

#[derive(Clone)]
struct FakeChatBackend {
    has_template: bool,
    model_id: String,
    tokenizer: DynTokenizer,
    parsers: ResolvedParsers,
}

fn fake_chat_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_special_token("<stop>", SPECIAL_STOP_TOKEN_ID)
        .with_regular_token("<think>", 0xF001)
        .with_regular_token("</think>", 0xF002)
        .with_regular_token("<|START_THINKING|>", 0xF003)
        .with_regular_token("<|END_THINKING|>", 0xF004)
        .with_regular_token("◁think▷", 0xF005)
        .with_regular_token("◁/think▷", 0xF006)
}

impl fmt::Debug for FakeChatBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FakeChatBackend").finish_non_exhaustive()
    }
}

impl FakeChatBackend {
    fn new() -> Self {
        Self::with_model_id("test-model")
    }

    fn without_template() -> Self {
        Self {
            has_template: false,
            ..Self::new()
        }
    }

    fn with_model_id(model_id: impl Into<String>) -> Self {
        let model_id = model_id.into();
        let tokenizer: DynTokenizer = Arc::new(fake_chat_tokenizer());
        let parsers = resolve_parsers(
            &model_id,
            &tokenizer,
            ParserSelection::Auto,
            ParserSelection::Auto,
        );
        Self {
            has_template: true,
            model_id,
            tokenizer,
            parsers,
        }
    }

    /// Use `tokenizer`, resolving `auto` parser selections against it.
    fn with_tokenizer(mut self, tokenizer: DynTokenizer) -> Self {
        self.parsers = resolve_parsers(
            &self.model_id,
            &tokenizer,
            ParserSelection::Auto,
            ParserSelection::Auto,
        );
        self.tokenizer = tokenizer;
        self
    }

    fn with_parser_selections(
        mut self,
        tool_call_parser: ParserSelection,
        reasoning_parser: ParserSelection,
    ) -> Self {
        self.parsers = resolve_parsers(
            &self.model_id,
            &self.tokenizer,
            tool_call_parser,
            reasoning_parser,
        );
        self
    }
}

fn resolve_parsers(
    model_id: &str,
    tokenizer: &DynTokenizer,
    tool_call_parser: ParserSelection,
    reasoning_parser: ParserSelection,
) -> ResolvedParsers {
    ResolvedParsers::new(
        model_id,
        Arc::clone(tokenizer),
        &tool_call_parser,
        &reasoning_parser,
        &builtin_registry(),
    )
    .unwrap()
}

impl TextBackend for FakeChatBackend {
    fn tokenizer(&self) -> DynTokenizer {
        Arc::clone(&self.tokenizer)
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }
}

impl ChatBackend for FakeChatBackend {
    fn chat_renderer(&self) -> DynChatRenderer {
        Arc::new(self.clone())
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
    fn render(&self, request: &ChatRequest) -> vllm_chat::Result<RenderedPrompt> {
        if !self.has_template {
            return Err(vllm_chat::Error::MissingChatTemplate);
        }

        let mut prompt = String::new();
        if !request.listed_tools().is_empty() {
            let names = request.listed_tools().iter().map(|tool| tool.name.as_str());
            prompt.push_str(&format!("tools: {}\n", names.collect::<Vec<_>>().join(",")));
        }
        for message in &request.messages {
            prompt.push_str(message.role().as_str());
            prompt.push_str(": ");
            prompt.push_str(&message.text_content()?);
            prompt.push('\n');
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

/// Skip `LogprobsDelta` events that carry only token_ids (no logprobs),
/// returning the next semantically interesting event.
async fn next_semantic<S>(stream: &mut S) -> Option<Result<ChatEvent, vllm_chat::Error>>
where
    S: futures::Stream<Item = Result<ChatEvent, vllm_chat::Error>> + Unpin,
{
    loop {
        match stream.next().await {
            Some(Ok(ChatEvent::LogprobsDelta { logprobs: None, .. })) => continue,
            other => return other,
        }
    }
}

fn sample_request(request_id: &str) -> ChatRequest {
    ChatRequest {
        messages: vec![
            ChatMessage::text(ChatRole::System, "You are terse."),
            ChatMessage::text(ChatRole::User, "Say hi"),
        ],
        sampling_params: SamplingParams {
            max_tokens: Some(8),
            ..Default::default()
        },
        request_id: request_id.to_string(),
        ..ChatRequest::for_test()
    }
}

fn sample_tool_request(request_id: &str) -> ChatRequest {
    let mut request = sample_request(request_id);
    let tools = vec![ChatTool {
        name: "get_weather".to_string(),
        description: Some("Get weather".to_string()),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }),
        strict: None,
        defer_loading: None,
    }];
    request.tool_context = vllm_chat::ResolvedToolContext::new(
        &request.messages,
        tools,
        Some(ChatToolChoice::Auto),
        true,
    )
    .expect("tool context should resolve");
    request
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_streams_text_events() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let add = recv_engine_message(dealer).await;
                assert_eq!(add[0].as_ref(), &[0x00]);
                let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                assert_eq!(request.request_id, "chat-1");
                // more fields here in the future
                assert_eq!(
                    String::from_utf8(
                        decode_prompt_token_ids(&request)
                            .unwrap()
                            .into_iter()
                            .map(|id| id as u8)
                            .collect()
                    )
                    .unwrap(),
                    "system: You are terse.\nuser: Say hi\nassistant:"
                );
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output("chat-1", vec![b'H' as u32], None, None),
                            request_output(
                                "chat-1",
                                vec![b'i' as u32, b'!' as u32],
                                Some(EngineCoreFinishReason::Stop),
                                Some(StopReason::TokenId(b'!' as u32)),
                            ),
                        ],
                        finished_requests: Some(BTreeSet::from(["chat-1".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> = Arc::new(FakeChatBackend::new());
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address).with_model_name("test-model"),
        &ipc,
        backend,
    )
    .await;

    let mut stream = chat.chat(sample_request("chat-1")).await.unwrap();

    match next_semantic(&mut stream).await.unwrap().unwrap() {
        ChatEvent::Start {
            prompt_token_ids,
            prompt_logprobs: None,
            ..
        } => {
            assert_eq!(
                prompt_token_ids.len(),
                "system: You are terse.\nuser: Say hi\nassistant:".len()
            );
            assert!(!prompt_token_ids.is_empty());
        }
        other => panic!("expected Start, got {other:?}"),
    }
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockStart {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockDelta {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
            delta: "H".to_string(),
            token_count: 1,
            logprobs: Vec::new(),
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockDelta {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
            delta: "i".to_string(),
            token_count: 1,
            logprobs: Vec::new(),
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockEnd {
            index: 0,
            block: AssistantContentBlock::Text {
                text: "Hi".to_string(),
                phase: None,
            },
        }
    );

    match next_semantic(&mut stream).await {
        Some(Ok(ChatEvent::Done {
            message,
            usage,
            finish_reason,
            ..
        })) => {
            assert_eq!(message.text(), "Hi");
            assert_eq!(usage.output_token_count, 3);
            assert_eq!(
                finish_reason,
                FinishReason::Stop(Some(StopReason::TokenId(b'!' as u32)))
            );
        }
        other => panic!("unexpected final event: {other:?}"),
    }
    assert!(next_semantic(&mut stream).await.is_none());

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_stream_waits_for_complete_utf8_before_emitting() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-utf8".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output("chat-utf8", bytes_to_token_ids(&[0xe4]), None, None),
                            request_output(
                                "chat-utf8",
                                bytes_to_token_ids(&[0xbd, 0xa0, b'!']),
                                Some(EngineCoreFinishReason::Stop),
                                Some(StopReason::TokenId(b'!' as u32)),
                            ),
                        ],
                        finished_requests: Some(BTreeSet::from(["chat-utf8".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> = Arc::new(FakeChatBackend::new());
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        backend,
    )
    .await;

    let mut stream = chat.chat(sample_request("chat-utf8")).await.unwrap();

    assert!(matches!(
        next_semantic(&mut stream).await,
        Some(Ok(ChatEvent::Start {
            prompt_logprobs: None,
            ..
        }))
    ));
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockStart {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockDelta {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
            delta: "你".to_string(),
            token_count: 3,
            logprobs: Vec::new(),
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockEnd {
            index: 0,
            block: AssistantContentBlock::Text {
                text: "你".to_string(),
                phase: None,
            },
        }
    );

    match next_semantic(&mut stream).await {
        Some(Ok(ChatEvent::Done { message, usage, .. })) => {
            assert_eq!(message.text(), "你");
            assert_eq!(usage.output_token_count, 4);
        }
        other => panic!("unexpected final event: {other:?}"),
    }

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_stream_flushes_held_text_on_finish() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-final-flush".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            "chat-final-flush",
                            bytes_to_token_ids(b"ok st"),
                            Some(EngineCoreFinishReason::Length),
                            None,
                        )],
                        finished_requests: Some(BTreeSet::from(["chat-final-flush".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> = Arc::new(FakeChatBackend::new());
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        backend,
    )
    .await;

    let mut stream = chat.chat(sample_request("chat-final-flush")).await.unwrap();

    assert!(matches!(
        next_semantic(&mut stream).await,
        Some(Ok(ChatEvent::Start {
            prompt_logprobs: None,
            ..
        }))
    ));
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockStart {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockDelta {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
            delta: "ok st".to_string(),
            token_count: 5,
            logprobs: Vec::new(),
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockEnd {
            index: 0,
            block: AssistantContentBlock::Text {
                text: "ok st".to_string(),
                phase: None,
            },
        }
    );

    match next_semantic(&mut stream).await {
        Some(Ok(ChatEvent::Done {
            message,
            usage,
            finish_reason,
            ..
        })) => {
            assert_eq!(message.text(), "ok st");
            assert_eq!(usage.output_token_count, 5);
            assert_eq!(finish_reason, FinishReason::Length);
        }
        other => panic!("unexpected final event: {other:?}"),
    }

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[test]
fn chat_request_rejects_conflicting_generation_modes() {
    let mut request = sample_request("chat-2");
    request.chat_options.generation_prompt_mode = GenerationPromptMode::ContinueFinalAssistant;
    let error = request.validate().unwrap_err();

    assert!(matches!(
        error,
        vllm_chat::Error::InvalidContinueFinalMessage { .. }
    ));
}

#[test]
fn chat_request_accepts_continue_final_assistant_mode_with_final_assistant() {
    let mut request = sample_request("chat-2b");
    request.messages = vec![ChatMessage::assistant_text("hello")];
    request.chat_options.generation_prompt_mode = GenerationPromptMode::ContinueFinalAssistant;

    request.validate().unwrap();
}

#[test]
fn backend_requires_a_template() {
    let request = sample_request("chat-3");
    let backend = FakeChatBackend::without_template();
    let error = backend.chat_renderer().render(&request).unwrap_err();
    assert!(matches!(error, vllm_chat::Error::MissingChatTemplate));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_stream_reports_decode_failure_as_error_event() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-decode-fail".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            "chat-4",
                            vec![UNKNOWN_DECODE_TOKEN_ID],
                            None,
                            None,
                        )],
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> =
        Arc::new(FakeChatBackend::new().with_tokenizer(Arc::new(TestTokenizer::new())));
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        backend,
    )
    .await;

    let mut stream = chat.chat(sample_request("chat-4")).await.unwrap();
    assert_eq!(stream.request_id(), "chat-4");
    assert!(matches!(
        next_semantic(&mut stream).await,
        Some(Ok(ChatEvent::Start {
            prompt_logprobs: None,
            ..
        }))
    ));

    match timeout(Duration::from_secs(2), stream.next()).await.unwrap() {
        Some(Err(vllm_chat::Error::Text(vllm_text::Error::Tokenizer(message)))) => {
            assert_eq!(
                message,
                format!("test tokenizer cannot decode unknown token id {UNKNOWN_DECODE_TOKEN_ID}")
            );
        }
        other => panic!("unexpected event after close: {other:?}"),
    }

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_stream_preserves_terminal_stop_token_when_requested() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-include-stop".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            "chat-include-stop",
                            vec![b'H' as u32, b'i' as u32, b'!' as u32],
                            Some(EngineCoreFinishReason::Stop),
                            Some(StopReason::TokenId(b'!' as u32)),
                        )],
                        finished_requests: Some(BTreeSet::from(["chat-include-stop".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> = Arc::new(FakeChatBackend::new());
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        backend,
    )
    .await;

    let mut request = sample_request("chat-include-stop");
    request.decode_options.include_stop_str_in_output = true;
    let mut stream = chat.chat(request).await.unwrap();

    assert!(matches!(
        next_semantic(&mut stream).await,
        Some(Ok(ChatEvent::Start {
            prompt_logprobs: None,
            ..
        }))
    ));
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockStart {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockDelta {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
            delta: "Hi!".to_string(),
            token_count: 3,
            logprobs: Vec::new(),
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockEnd {
            index: 0,
            block: AssistantContentBlock::Text {
                text: "Hi!".to_string(),
                phase: None,
            },
        }
    );

    match next_semantic(&mut stream).await {
        Some(Ok(ChatEvent::Done { message, usage, .. })) => {
            assert_eq!(message.text(), "Hi!");
            assert_eq!(usage.output_token_count, 3);
        }
        other => panic!("unexpected final event: {other:?}"),
    }

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_stream_separates_reasoning_blocks_automatically() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-reasoning".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output("chat-reasoning", token_ids("<think>"), None, None),
                            request_output(
                                "chat-reasoning",
                                bytes_to_token_ids(b"reason "),
                                None,
                                None,
                            ),
                            request_output("chat-reasoning", token_ids("more</think>"), None, None),
                            request_output(
                                "chat-reasoning",
                                bytes_to_token_ids(b"answer"),
                                Some(EngineCoreFinishReason::Length),
                                None,
                            ),
                        ],
                        finished_requests: Some(BTreeSet::from(["chat-reasoning".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> =
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B"));
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        backend,
    )
    .await;

    let mut stream = chat.chat(sample_request("chat-reasoning")).await.unwrap();

    assert!(matches!(
        next_semantic(&mut stream).await,
        Some(Ok(ChatEvent::Start {
            prompt_logprobs: None,
            ..
        }))
    ));
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockStart {
            index: 0,
            kind: AssistantBlockKind::Reasoning,
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockDelta {
            index: 0,
            kind: AssistantBlockKind::Reasoning,
            delta: "reason ".to_string(),
            token_count: 7,
            logprobs: Vec::new(),
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockDelta {
            index: 0,
            kind: AssistantBlockKind::Reasoning,
            delta: "more".to_string(),
            token_count: 4,
            logprobs: Vec::new(),
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockEnd {
            index: 0,
            block: AssistantContentBlock::Reasoning {
                text: "reason more".to_string(),
            },
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockStart {
            index: 1,
            kind: AssistantBlockKind::Text { phase: None },
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockDelta {
            index: 1,
            kind: AssistantBlockKind::Text { phase: None },
            delta: "answer".to_string(),
            token_count: 6,
            logprobs: Vec::new(),
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockEnd {
            index: 1,
            block: AssistantContentBlock::Text {
                text: "answer".to_string(),
                phase: None,
            },
        }
    );

    match next_semantic(&mut stream).await {
        Some(Ok(ChatEvent::Done {
            message,
            usage,
            finish_reason,
            ..
        })) => {
            assert_eq!(message.reasoning().unwrap(), "reason more");
            assert_eq!(message.text(), "answer");
            assert_eq!(finish_reason, FinishReason::Length);
            // 7 tokens for "reason " plus 4 for "more"; markers are excluded.
            assert_eq!(usage.reasoning_tokens, 11);
        }
        other => panic!("unexpected final event: {other:?}"),
    }

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_collectors_return_structured_message_and_visible_text() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-collect".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![request_output(
                            "chat-collect",
                            token_ids("<think>inner</think>outer"),
                            Some(EngineCoreFinishReason::Length),
                            None,
                        )],
                        finished_requests: Some(BTreeSet::from(["chat-collect".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> =
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B"));
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address.clone()),
        &ipc,
        backend.clone(),
    )
    .await;

    let message = chat
        .chat(sample_request("chat-collect"))
        .await
        .unwrap()
        .collect_message()
        .await
        .unwrap();
    assert_eq!(message.message.reasoning().unwrap(), "inner");
    assert_eq!(message.message.text(), "outer");
    assert_eq!(message.finish_reason, FinishReason::Length);
    assert_eq!(
        message.usage.prompt_token_count,
        "system: You are terse.\nuser: Say hi\nassistant:".len()
    );
    assert_eq!(
        message.usage.output_token_count,
        token_ids("<think>inner</think>outer").len()
    );
    // 5 tokens for "inner"; markers are excluded.
    assert_eq!(message.usage.reasoning_tokens, 5);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_explicitly_disables_reasoning_parser() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-reasoning-disabled".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output(
                                "chat-reasoning-disabled",
                                token_ids("<think>"),
                                None,
                                None,
                            ),
                            request_output(
                                "chat-reasoning-disabled",
                                bytes_to_token_ids(b"reason "),
                                None,
                                None,
                            ),
                            request_output(
                                "chat-reasoning-disabled",
                                token_ids("more</think>"),
                                None,
                                None,
                            ),
                            request_output(
                                "chat-reasoning-disabled",
                                bytes_to_token_ids(b"answer"),
                                Some(EngineCoreFinishReason::Length),
                                None,
                            ),
                        ],
                        finished_requests: Some(BTreeSet::from([
                            "chat-reasoning-disabled".to_string()
                        ])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> = Arc::new(
        FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")
            .with_parser_selections(ParserSelection::Auto, ParserSelection::None),
    );
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        backend,
    )
    .await;

    let message = chat
        .chat(sample_request("chat-reasoning-disabled"))
        .await
        .unwrap()
        .collect_message()
        .await
        .unwrap();
    assert_eq!(message.message.reasoning(), None);
    assert_eq!(message.message.text(), "<think>reason more</think>answer");
    assert_eq!(message.finish_reason, FinishReason::Length);
    assert_eq!(message.usage.reasoning_tokens, 0);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_stream_parses_tool_calls_automatically() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-tool".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output(
                                "chat-tool",
                                token_ids("<think>Need tool.</think>"),
                                None,
                                None,
                            ),
                            request_output(
                                "chat-tool",
                                bytes_to_token_ids(b"<tool_call>\n{\"name\":\"get_weather\", "),
                                None,
                                None,
                            ),
                            request_output(
                                "chat-tool",
                                bytes_with_special_stop_token(
                                    b"\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>",
                                ),
                                Some(EngineCoreFinishReason::Stop),
                                Some(StopReason::TokenId(SPECIAL_STOP_TOKEN_ID)),
                            ),
                        ],
                        finished_requests: Some(BTreeSet::from(["chat-tool".to_string()])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> =
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B"));
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        backend,
    )
    .await;
    let mut stream = chat.chat(sample_tool_request("chat-tool")).await.unwrap();

    let mut saw_tool_start = false;
    let mut saw_tool_args = false;
    let mut saw_tool_end = false;

    while let Some(event) = stream.next().await {
        match event.unwrap() {
            ChatEvent::Start { .. } => {}
            ChatEvent::LogprobsDelta { .. } => {}
            ChatEvent::ToolCallStart { name, .. } => {
                saw_tool_start = true;
                assert_eq!(name, "get_weather");
            }
            ChatEvent::ToolCallArgumentsDelta { delta, .. } => {
                saw_tool_args = true;
                assert!(delta.contains("Paris"), "{delta}");
            }
            ChatEvent::ToolCallEnd { call, .. } => {
                saw_tool_end = true;
                assert_eq!(call.name, "get_weather");
                assert_eq!(call.arguments, r#"{"city":"Paris"}"#);
            }
            ChatEvent::Done {
                message,
                finish_reason,
                ..
            } => {
                assert_eq!(
                    finish_reason,
                    FinishReason::Stop(Some(StopReason::TokenId(SPECIAL_STOP_TOKEN_ID)))
                );
                assert_eq!(message.text(), "");
                let tool_calls = message.tool_calls().collect::<Vec<_>>();
                assert_eq!(tool_calls.len(), 1);
                assert_eq!(tool_calls[0].name, "get_weather");
                assert_eq!(tool_calls[0].arguments, r#"{"city":"Paris"}"#);
                break;
            }
            ChatEvent::BlockStart { .. }
            | ChatEvent::BlockDelta { .. }
            | ChatEvent::BlockEnd { .. } => {}
        }
    }

    assert!(saw_tool_start);
    assert!(saw_tool_args);
    assert!(saw_tool_end);

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_collect_message_preserves_tool_call_arguments_in_final_only_mode() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-final-only-tool".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                send_outputs(
                    push,
                    RequestBatchOutputs {
                        outputs: vec![
                            request_output(
                                "chat-final-only-tool",
                                token_ids("<think>Need tool.</think>"),
                                None,
                                None,
                            ),
                            request_output(
                                "chat-final-only-tool",
                                bytes_to_token_ids(b"<tool_call>\n{\"name\":\"get_weather\", "),
                                None,
                                None,
                            ),
                            request_output(
                                "chat-final-only-tool",
                                bytes_with_special_stop_token(
                                    b"\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>",
                                ),
                                Some(EngineCoreFinishReason::Stop),
                                Some(StopReason::TokenId(SPECIAL_STOP_TOKEN_ID)),
                            ),
                        ],
                        finished_requests: Some(BTreeSet::from([
                            "chat-final-only-tool".to_string()
                        ])),
                        ..Default::default()
                    }
                    .into(),
                )
                .await;
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> =
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B"));
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        backend,
    )
    .await;
    let mut request = sample_tool_request("chat-final-only-tool");
    request.intermediate = false;

    let message = chat.chat(request).await.unwrap().collect_message().await.unwrap();

    assert_eq!(
        message.finish_reason,
        FinishReason::Stop(Some(StopReason::TokenId(SPECIAL_STOP_TOKEN_ID)))
    );
    assert_eq!(message.message.tool_calls().count(), 1);
    assert_eq!(
        message.message.tool_calls().next().unwrap().arguments,
        r#"{"city":"Paris"}"#
    );

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_stream_and_collect_preserve_prompt_and_sample_logprobs() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-logprobs".to_vec();

    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        engine_id.clone(),
        |dealer, push| {
            Box::pin(async move {
                for _ in 0..2 {
                    let add = recv_engine_message(dealer).await;
                    let request: EngineCoreRequest = rmp_serde::from_slice(&add[1]).unwrap();
                    send_outputs(
                        push,
                        RequestBatchOutputs {
                            outputs: vec![
                                request_output_with_logprobs(
                                    &request.request_id,
                                    vec![b'H' as u32],
                                    None,
                                    None,
                                    Some(sample_logprobs_for_token(b'H' as u32, b'h' as u32)),
                                    Some(prompt_logprobs_for_hi()),
                                ),
                                request_output_with_logprobs(
                                    &request.request_id,
                                    vec![b'i' as u32],
                                    Some(EngineCoreFinishReason::Length),
                                    None,
                                    Some(sample_logprobs_for_token(b'i' as u32, b'I' as u32)),
                                    None,
                                ),
                            ],
                            finished_requests: Some(BTreeSet::from([request.request_id])),
                            ..Default::default()
                        }
                        .into(),
                    )
                    .await;
                }
            })
        },
    );

    let backend: Arc<dyn ChatTextBackend> = Arc::new(FakeChatBackend::new());
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address.clone()),
        &ipc,
        backend,
    )
    .await;

    let mut request = sample_request("chat-logprobs");
    request.sampling_params.logprobs = Some(1);
    request.sampling_params.prompt_logprobs = Some(1);
    request.return_prompt_text = true;

    let mut stream = chat.chat(request.clone()).await.unwrap();
    assert_eq!(
        stream.prompt_text(),
        Some("system: You are terse.\nuser: Say hi\nassistant:")
    );
    match next_semantic(&mut stream).await.unwrap().unwrap() {
        ChatEvent::Start {
            prompt_token_ids,
            prompt_logprobs,
            ..
        } => {
            assert_eq!(
                prompt_token_ids.len(),
                "system: You are terse.\nuser: Say hi\nassistant:".len()
            );
            assert!(!prompt_token_ids.is_empty());
            assert_eq!(
                prompt_logprobs,
                Some(DecodedPromptLogprobs {
                    first_token_id: b's' as u32,
                    first_token: "s".to_string(),
                    detokenized: true,
                    scored_positions: vec![DecodedPositionLogprobs {
                        entries: vec![
                            DecodedTokenLogprob::from_text(b'i' as u32, "i", -0.3, 1),
                            DecodedTokenLogprob::from_text(b'!' as u32, "!", -0.4, 1),
                        ],
                    }],
                })
            );
        }
        other => panic!("expected Start, got {other:?}"),
    }
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockStart {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::BlockDelta {
            index: 0,
            kind: AssistantBlockKind::Text { phase: None },
            delta: "H".to_string(),
            token_count: 1,
            logprobs: Vec::new(),
        }
    );
    assert_eq!(
        next_semantic(&mut stream).await.unwrap().unwrap(),
        ChatEvent::LogprobsDelta {
            logprobs: Some(DecodedLogprobs {
                positions: vec![DecodedPositionLogprobs {
                    entries: vec![
                        DecodedTokenLogprob::from_text(b'H' as u32, "H", -0.1, 1),
                        DecodedTokenLogprob::from_text(b'h' as u32, "h", -0.2, 1),
                    ],
                }],
            }),
            token_ids: vec![b'H' as u32],
        }
    );
    while !matches!(
        next_semantic(&mut stream).await,
        Some(Ok(ChatEvent::Done { .. }))
    ) {}

    request.request_id = "chat-logprobs-collect".to_string();
    let collected = chat.chat(request).await.unwrap().collect_message().await.unwrap();
    assert_eq!(collected.message.text(), "Hi");
    assert_eq!(
        collected.prompt_text.as_deref(),
        Some("system: You are terse.\nuser: Say hi\nassistant:")
    );
    assert_eq!(
        collected.prompt_logprobs,
        Some(DecodedPromptLogprobs {
            first_token_id: b's' as u32,
            first_token: "s".to_string(),
            detokenized: true,
            scored_positions: vec![DecodedPositionLogprobs {
                entries: vec![
                    DecodedTokenLogprob::from_text(b'i' as u32, "i", -0.3, 1),
                    DecodedTokenLogprob::from_text(b'!' as u32, "!", -0.4, 1),
                ],
            }],
        })
    );
    assert_eq!(
        collected.logprobs,
        Some(DecodedLogprobs {
            positions: vec![
                DecodedPositionLogprobs {
                    entries: vec![
                        DecodedTokenLogprob::from_text(b'H' as u32, "H", -0.1, 1),
                        DecodedTokenLogprob::from_text(b'h' as u32, "h", -0.2, 1),
                    ],
                },
                DecodedPositionLogprobs {
                    entries: vec![
                        DecodedTokenLogprob::from_text(b'i' as u32, "i", -0.1, 1),
                        DecodedTokenLogprob::from_text(b'I' as u32, "I", -0.2, 1),
                    ],
                },
            ],
        })
    );

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_rejects_tool_requests_when_tool_parser_is_disabled() {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let engine_id = b"engine-chat-tool-parser-disabled".to_vec();
    let (shutdown_tx, engine_task) =
        spawn_mock_engine_task(handshake_address.clone(), engine_id, |dealer, _| {
            Box::pin(async move {
                assert!(
                    timeout(Duration::from_millis(100), recv_engine_message(dealer)).await.is_err(),
                    "chat request should fail before any engine request is sent"
                );
            })
        });

    let backend: Arc<dyn ChatTextBackend> = Arc::new(
        FakeChatBackend::new().with_parser_selections(ParserSelection::None, ParserSelection::Auto),
    );
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        backend,
    )
    .await;
    let error = match chat.chat(sample_tool_request("chat-tool-parser-disabled")).await {
        Ok(_) => panic!("tool requests should fail when tool parsing is disabled"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        vllm_chat::Error::ParserDisabled { kind: "tool" }
    ));

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
}

#[tokio::test]
async fn processor_excludes_request_tools_for_tool_choice_none_when_configured() {
    let tool = |name: &str| ChatTool {
        name: name.to_string(),
        description: None,
        parameters: serde_json::json!({"type": "object"}),
        strict: None,
        defer_loading: None,
    };
    let render = async |tool_choice, exclude| {
        let mut request = sample_request("exclude-tools");
        request.messages.insert(
            0,
            ChatMessage::tool_declaration_with_text(
                vec![tool("lookup")],
                OperatorRole::Developer,
                "Dynamic tools.",
            ),
        );
        request.tool_context = ResolvedToolContext::new(
            &request.messages,
            vec![tool("get_weather")],
            Some(tool_choice),
            true,
        )
        .unwrap();
        let processor = ChatRequestProcessor::new(Arc::new(FakeChatBackend::new()), None, None)
            .with_exclude_tools_when_tool_choice_none(exclude);
        let text_request = processor.prepare_for_tokenization(request).await.unwrap();
        let Prompt::Text(prompt) = text_request.prompt else {
            panic!("expected a text prompt");
        };
        prompt.lines().next().unwrap().to_string()
    };

    // Like Python, tools stay in the prompt for `none` unless the server opts out.
    assert_eq!(
        render(ChatToolChoice::None, false).await,
        "tools: get_weather,lookup"
    );
    // Opting out drops request-level tools only; message-scoped ones belong to the history.
    assert_eq!(render(ChatToolChoice::None, true).await, "tools: lookup");
    assert_eq!(
        render(ChatToolChoice::Auto, true).await,
        "tools: get_weather,lookup"
    );
}

/// What a chat request returns, whatever the updates its events come from.
#[derive(Debug, PartialEq)]
struct Outcome {
    content: Vec<AssistantContentBlock>,
    /// Positions of the logprobs that the deltas of each block carry.
    block_logprobs: Vec<Vec<usize>>,
    token_ids: Vec<u32>,
    /// Positions of the per-update logprobs.
    logprobs: Vec<usize>,
    output_tokens: usize,
    reasoning_tokens: usize,
    finish_reason: FinishReason,
}

/// Run `request` with an engine that generates `updates` and then ends at its
/// length limit. The token at position `i` has logprob `-i`.
async fn run_chat(
    backend: FakeChatBackend,
    mut request: ChatRequest,
    updates: Vec<Vec<u32>>,
) -> (Outcome, Vec<ChatEvent>) {
    let ipc = IpcNamespace::new().unwrap();
    let handshake_address = ipc.handshake_endpoint();
    let request_id = request.request_id.clone();
    let (shutdown_tx, engine_task) = spawn_mock_engine_task(
        handshake_address.clone(),
        b"engine-chat-stop".to_vec(),
        |dealer, push| {
            Box::pin(async move {
                let _ = recv_engine_message(dealer).await;
                let last = updates.len() - 1;
                let mut position = 0;
                let outputs = updates.into_iter().enumerate().map(|(index, token_ids)| {
                    let positions = token_ids
                        .iter()
                        .map(|&token_id| {
                            position += 1;
                            PositionLogprobs {
                                entries: vec![TokenLogprob {
                                    token_id,
                                    logprob: 1.0 - position as f32,
                                    rank: 1,
                                }],
                            }
                        })
                        .collect();
                    request_output_with_logprobs(
                        &request_id,
                        token_ids,
                        (index == last).then_some(EngineCoreFinishReason::Length),
                        None,
                        Some(Logprobs { positions }),
                        None,
                    )
                });
                let outputs = RequestBatchOutputs {
                    outputs: outputs.collect(),
                    ..Default::default()
                };
                send_outputs(push, outputs.into()).await;
            })
        },
    );
    let chat = connect_chat_llm_with_ipc(
        EngineCoreClientConfig::new_single(handshake_address),
        &ipc,
        Arc::new(backend),
    )
    .await;
    request.sampling_params.logprobs = Some(1);
    request.attach_logprobs_to_blocks = true;

    let events: Vec<ChatEvent> =
        chat.chat(request).await.unwrap().map(Result::unwrap).collect().await;

    let _ = shutdown_tx.send(());
    engine_task.await.unwrap();
    chat.shutdown().await.unwrap();
    (outcome(&events), events)
}

fn outcome(events: &[ChatEvent]) -> Outcome {
    let positions = |rows: &[DecodedPositionLogprobs]| -> Vec<usize> {
        rows.iter().map(|row| -row.entries[0].logprob as usize).collect()
    };
    let mut block_logprobs = Vec::new();
    let mut token_ids = Vec::new();
    let mut update_logprobs = Vec::new();
    for event in events {
        match event {
            ChatEvent::BlockStart { .. } => block_logprobs.push(Vec::new()),
            ChatEvent::BlockDelta {
                index, logprobs, ..
            } => block_logprobs[*index].extend(positions(logprobs)),
            ChatEvent::LogprobsDelta {
                logprobs,
                token_ids: update,
            } => {
                token_ids.extend(update);
                if let Some(logprobs) = logprobs {
                    update_logprobs.extend(positions(&logprobs.positions));
                }
            }
            _ => {}
        }
    }
    let Some(ChatEvent::Done {
        message,
        usage,
        finish_reason,
        ..
    }) = events.last()
    else {
        panic!("expected Done, got {:?}", events.last());
    };
    Outcome {
        content: message.content.clone(),
        block_logprobs,
        token_ids,
        logprobs: update_logprobs,
        output_tokens: usage.output_token_count,
        reasoning_tokens: usage.reasoning_tokens,
        finish_reason: finish_reason.clone(),
    }
}

/// The Qwen3 reasoning parser and, for requests with tools, its tool parser.
fn qwen3_backend() -> FakeChatBackend {
    FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B").with_tokenizer(Arc::new(
        fake_chat_tokenizer()
            .with_regular_token("First", FIRST_TOKEN_ID)
            .with_regular_token("toolbox", TOOLBOX_TOKEN_ID),
    ))
}

fn stop_request(mut request: ChatRequest, stop: &[&str]) -> ChatRequest {
    request.decode_options.stop_strings = Some(stop.iter().map(|stop| stop.to_string()).collect());
    request
}

/// A stop string in the content ends the output at the token that lets the
/// parser release the text completing it, however the engine groups the tokens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn content_stop_string_ends_at_the_same_token_in_any_grouping() {
    let tokens = |text: &str| qwen3_backend().tokenizer.encode(text, false).unwrap();
    let tool = || sample_tool_request("chat-stop");
    let plain = || sample_request("chat-stop");
    let min_tokens = |mut request: ChatRequest, min_tokens| {
        request.decode_options.min_tokens = min_tokens;
        request
    };
    let text = |text: &str| AssistantContentBlock::Text {
        text: text.to_string(),
        phase: None,
    };
    let reasoning = |text: &str| AssistantContentBlock::Reasoning {
        text: text.to_string(),
    };
    let stop = |stop: &str| FinishReason::Stop(Some(StopReason::Text(stop.to_string())));
    for (name, request, output, content, output_tokens, finish_reason) in [
        (
            "the tool parser holds the newline until `toolbox`",
            stop_request(tool(), &["\n"]),
            tokens("First\n<toolbox>"),
            vec![text("First")],
            4,
            stop("\n"),
        ),
        (
            "a skipped token after `toolbox` is cut",
            stop_request(tool(), &["\n"]),
            tokens("First\n<toolbox<stop>>"),
            vec![text("First")],
            4,
            stop("\n"),
        ),
        (
            "`toolbox` is one of the first `min_tokens` tokens",
            min_tokens(stop_request(tool(), &["\n"]), 4),
            tokens("First\n<toolbox>\n."),
            vec![text("First\n<toolbox>")],
            7,
            stop("\n"),
        ),
        (
            "the newline is released at the end of the output",
            stop_request(tool(), &["\n"]),
            tokens("First\n"),
            vec![text("First")],
            2,
            stop("\n"),
        ),
        (
            "reasoning is not content",
            stop_request(plain(), &["b"]),
            tokens("<think>ab</think>abc"),
            vec![reasoning("ab"), text("a")],
            6,
            stop("b"),
        ),
        (
            "content on the two sides of reasoning is not one text",
            stop_request(plain(), &["ab"]),
            tokens("a<think>r</think>bc"),
            vec![text("a"), reasoning("r"), text("bc")],
            6,
            FinishReason::Length,
        ),
        (
            "reasoning without text leaves the content one text",
            stop_request(plain(), &["ab"]),
            tokens("a<think><stop></think>bc"),
            vec![],
            5,
            stop("ab"),
        ),
    ] {
        let grouped = |sizes: Vec<usize>| {
            let mut rest = &output[..];
            let updates = sizes.into_iter().map(|size| {
                let (update, tail) = rest.split_at(size);
                rest = tail;
                update.to_vec()
            });
            run_chat(qwen3_backend(), request.clone(), updates.collect())
        };
        let len = output.len();
        let (at_once, events) = grouped(vec![len]).await;
        assert_eq!(at_once.content, content, "{name}");
        assert_eq!(at_once.output_tokens, output_tokens, "{name}");
        assert_eq!(at_once.token_ids, output[..output_tokens], "{name}");
        assert_eq!(at_once.logprobs, Vec::from_iter(0..output_tokens), "{name}");
        assert_eq!(at_once.finish_reason, finish_reason, "{name}");
        // One update gives one delta for each block.
        let deltas = events.iter().filter(|event| matches!(event, ChatEvent::BlockDelta { .. }));
        assert_eq!(deltas.count(), content.len(), "{name}");
        for sizes in [vec![1; len], vec![1, len - 1], vec![len - 1, 1]] {
            let (outcome, _) = grouped(sizes.clone()).await;
            assert_eq!(outcome, at_once, "{name}: {sizes:?}");
        }
    }
}

/// With a parser that finds only content, stop strings end the output exactly
/// where they do without a parser.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn content_stop_string_matches_like_the_text_layer() {
    let output = token_ids("one, two, one<stop> two, 你");
    for (stop, min_tokens, include) in [
        (&["two"][..], 0, false),
        (&["two"], 0, true),
        (&["two", ", "], 0, false),
        (&["one"], 3, false),
        (&["one two"], 0, true),
        (&["你"], 0, false),
        (&["absent"], 0, false),
    ] {
        let mut request = stop_request(sample_request("chat-stop"), stop);
        request.decode_options.min_tokens = min_tokens;
        request.decode_options.include_stop_str_in_output = include;
        for size in [1, 4, output.len()] {
            let updates: Vec<_> = output.chunks(size).map(<[u32]>::to_vec).collect();
            let without_parser = FakeChatBackend::new()
                .with_parser_selections(ParserSelection::None, ParserSelection::None);
            let (expected, _) = run_chat(without_parser, request.clone(), updates.clone()).await;
            let (outcome, _) = run_chat(qwen3_backend(), request.clone(), updates).await;
            assert_eq!(
                outcome, expected,
                "{stop:?}, {min_tokens}, {include}, {size}"
            );
        }
    }
}
