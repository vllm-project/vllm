// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::num::NonZeroU32;

use itertools::Itertools as _;
use vllm_chat::{
    AssistantContentBlock, AssistantToolCall, ChatContent, ChatContentPart,
    ChatMessage as VllmChatMessage, ChatOptions, ChatRequest, ChatTool, ChatToolChoice,
    GenerationPromptMode, OperatorRole, ResolvedToolContext, SamplingParams,
};
use vllm_text::BeamSearchParams;

use super::types::ChatCompletionRequest;
use super::validate;
use crate::error::{ApiError, bail_invalid_request, chat_request_error, text_request_error};
use crate::lora::LoraModelResolution;
use crate::routes::openai::utils::structured_outputs::convert_from_response_format;
use crate::routes::openai::utils::types::{
    ChatMessage, ContentPart, MessageContent, Tool, ToolChoice, ToolChoiceObject, ToolChoiceValue,
    VllmXargs,
};
use crate::routes::openai::utils::{
    resolve_beam_search, resolve_generation_prompt_truncation, resolve_n,
};
use crate::utils::{
    ResolvedRequestContext, convert_logit_bias, merge_ec_transfer_params, merge_kv_transfer_params,
    resolve_session_id, strip_system_billing_headers,
};

/// Lowered chat request plus the public response metadata carried by every SSE
/// chunk.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PreparedRequest {
    /// Stable OpenAI-style request ID, reused as the external chat request ID.
    pub request_id: String,
    /// Public model ID echoed back to the client.
    pub response_model: String,
    /// Number of choices to generate.
    pub n: NonZeroU32,
    /// Public response rendering options for route-layer helpers.
    pub options: ResponseOptions,
    /// Set when the request uses beam search.
    pub beam_search: Option<BeamSearchParams>,
    /// Lowered chat request for `vllm-chat`.
    pub chat_request: ChatRequest,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct ResponseOptions {
    /// Whether the caller asked for the final streamed usage chunk.
    pub include_usage: bool,
    /// Whether every streamed chunk should carry cumulative usage.
    pub include_continuous_usage: bool,
    /// Whether the caller requested output logprobs on chat choices.
    pub requested_logprobs: bool,
    /// Number of top logprobs to include for each output token.
    pub output_top_logprobs: i32,
    /// Whether the caller requested top-level prompt logprobs.
    pub include_prompt_logprobs: bool,
    /// Whether to include reasoning content in OpenAI responses.
    pub include_reasoning: bool,
    /// Role of the last message when the response continues it
    /// (`add_generation_prompt=false`). `None` means the response starts a new
    /// message, whose role is the server's `--response-role`.
    pub continued_role: Option<String>,
    /// The last message when `echo=true`, echoed back if its role is the
    /// response's.
    pub echo: Option<EchoedMessage>,
    /// Whether to include token IDs alongside generated text.
    pub return_token_ids: bool,
    /// The request's `return_tokens_as_token_ids`; `None` falls back to the
    /// server's `--return-tokens-as-token-ids`.
    pub return_tokens_as_token_ids: Option<bool>,
    /// Whether to return the weight-version spans on each finished choice.
    pub return_weight_versions: bool,
    /// Whether the request forces one named function tool.
    pub is_named_tool_choice: bool,
}

/// A request message that `echo=true` may prepend to the response content.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct EchoedMessage {
    /// The message's role, as the request names it.
    pub role: String,
    /// The message's text, never empty.
    pub text: String,
}

/// Validate and lower one OpenAI chat completion request into the internal chat
/// format.
///
/// `lora_resolution.model_names` must be non-empty; the first entry is used as
/// the base `model` field in responses when no LoRA adapter is selected.
pub(super) fn prepare_chat_request(
    request: ChatCompletionRequest,
    lora_resolution: &LoraModelResolution,
    ctx: ResolvedRequestContext,
) -> Result<PreparedRequest, ApiError> {
    lora_resolution.model_names.check(request.model.as_deref())?;
    validate::validate_request(&request)?;
    let n = resolve_n(request.n)?;
    let beam_search = resolve_beam_search(request.use_beam_search, n, request.length_penalty);

    let prompt_truncation = resolve_generation_prompt_truncation(
        request.truncate_prompt_tokens,
        request.truncation_side,
    )
    .map_err(|error| text_request_error("invalid prompt truncation", error))?;

    let request_id = ctx.request_id.clone();
    let response_model = lora_resolution.response_model();
    let include_reasoning = request.include_reasoning;
    // Like Python, the response continues the last message only when the
    // request sets `add_generation_prompt=false`, even under
    // `continue_final_message`.
    let last_role = request.messages.last().map(|message| message.role().to_string());
    let continued_role = last_role.clone().filter(|_| request.add_generation_prompt == Some(false));
    let messages: Vec<_> = request.messages.into_iter().map(convert_message).try_collect()?;
    let echo = (request.echo)
        .then(|| last_message_text(&messages))
        .flatten()
        .zip(last_role)
        .map(|(text, role)| EchoedMessage { role, text });
    let generation_prompt_mode = normalize_generation_prompt_mode(
        request.add_generation_prompt,
        request.continue_final_message,
        &messages,
    )?;

    let template_kwargs = request.chat_template_kwargs.unwrap_or_default();
    let response_format =
        request.response_format.as_ref().map(serde_json::to_value).transpose().map_err(
            |error| {
                ApiError::invalid_request(
                    format!("failed to serialize response_format: {error}"),
                    Some("response_format"),
                )
            },
        )?;

    let include_usage = (request.stream_options.as_ref())
        .and_then(|options| options.include_usage)
        .unwrap_or(false);
    let include_continuous_usage = include_usage
        && request
            .stream_options
            .as_ref()
            .and_then(|options| options.continuous_usage_stats)
            .unwrap_or(false);
    let requested_logprobs = request.logprobs;
    let is_named_tool_choice = matches!(
        &request.tool_choice,
        Some(ToolChoice::Object(ToolChoiceObject::Function { .. }))
    );

    // Auto-enable prompt logprobs for non-streaming echo, matching Python vLLM's
    // behavior. Python's beam search computes none, so echo does not ask for them.
    let top_logprobs = request.top_logprobs.unwrap_or(0);
    let prompt_logprobs = request
        .prompt_logprobs
        .or((request.echo && !request.stream && !request.use_beam_search).then_some(top_logprobs));
    let include_prompt_logprobs = prompt_logprobs.is_some();
    let logprob_token_ids = request.logprob_token_ids.filter(|ids| !ids.is_empty());
    let logprobs = (request.logprobs && logprob_token_ids.is_none()).then_some(top_logprobs);
    let output_top_logprobs = if logprob_token_ids.is_some() {
        -1
    } else {
        top_logprobs
    };

    let structured_outputs = convert_from_response_format(
        request.response_format.as_ref(),
        &request.structured_outputs,
    )?;
    let session_id = resolve_session_id(
        &ctx,
        request.session_id.as_deref(),
        request.vllm_xargs.as_ref().map(VllmXargs::as_map),
    );

    let tool_context = ResolvedToolContext::new(
        &messages,
        convert_tools(request.tools)?,
        request.tool_choice.as_ref().map(convert_tool_choice).transpose()?,
        request.parallel_tool_calls.unwrap_or(true),
    )
    .map_err(|error| chat_request_error("failed to resolve request tools", error))?;

    #[expect(deprecated)]
    let max_tokens = request.max_completion_tokens.or(request.max_tokens);

    let chat_request = ChatRequest {
        request_id: request_id.clone(),
        messages,
        sampling_params: SamplingParams {
            temperature: request.temperature,
            watermarking: request.watermarking,
            top_p: request.top_p,
            top_k: request.top_k,
            seed: request.seed,
            max_tokens,
            min_tokens: request.min_tokens,
            thinking_token_budget: request.thinking_token_budget,
            logprobs,
            prompt_logprobs,
            prompt_logprob_token_ids: None,
            prompt_logprob_start: None,
            min_p: request.min_p,
            frequency_penalty: request.frequency_penalty,
            presence_penalty: request.presence_penalty,
            repetition_penalty: request.repetition_penalty,
            repetition_detection: request.repetition_detection,
            stop_token_ids: request.stop_token_ids,
            ignore_eos: request.ignore_eos,
            logit_bias: convert_logit_bias(request.logit_bias)?,
            allowed_token_ids: request.allowed_token_ids,
            bad_words: request.bad_words,
            bad_words_token_ids: None,
            logprob_token_ids,
            structured_outputs,
            skip_reading_prefix_cache: None,
            routed_experts_prompt_start: request.routed_experts_prompt_start,
            vllm_xargs: merge_kv_transfer_params(
                merge_ec_transfer_params(
                    request.vllm_xargs.map(VllmXargs::into_inner),
                    request.ec_transfer_params.as_ref(),
                ),
                request.kv_transfer_params.as_ref(),
            ),
            stream_interval: request.stream_interval,
        },
        chat_options: ChatOptions {
            generation_prompt_mode,
            chat_template: request.chat_template,
            reasoning_effort: request.reasoning_effort.map(|effort| effort.as_str().into()),
            response_format,
            template_kwargs,
        },
        tool_context,
        decode_options: vllm_text::output::TextDecodeOptions {
            skip_special_tokens: request.skip_special_tokens,
            include_stop_str_in_output: request.include_stop_str_in_output,
            stop_strings: request.stop.map(|stop| stop.into_vec()),
            min_tokens: request.min_tokens.unwrap_or(0),
            detokenize: true,
        },
        intermediate: request.stream,
        prompt_truncation,
        priority: ctx.priority.or(request.priority).unwrap_or(0),
        documents: request.documents,
        cache_salt: request.cache_salt,
        add_special_tokens: request.add_special_tokens,
        data_parallel_rank: ctx.data_parallel_rank,
        session_id,
        lora_request: lora_resolution.lora_request.clone(),
        return_prompt_text: request.return_prompt_text.unwrap_or(false),
        attach_logprobs_to_blocks: false,
        label_commentary: false,
    };

    Ok(PreparedRequest {
        request_id,
        response_model,
        n,
        beam_search,
        options: ResponseOptions {
            include_usage,
            include_continuous_usage,
            requested_logprobs,
            output_top_logprobs,
            include_prompt_logprobs,
            include_reasoning,
            continued_role,
            echo,
            return_token_ids: request.return_token_ids.unwrap_or(false),
            return_tokens_as_token_ids: request.return_tokens_as_token_ids,
            return_weight_versions: request.return_weight_versions.unwrap_or(false),
            is_named_tool_choice,
        },
        chat_request,
    })
}
pub(crate) fn normalize_generation_prompt_mode(
    add_generation_prompt: Option<bool>,
    continue_final_message: bool,
    messages: &[VllmChatMessage],
) -> Result<GenerationPromptMode, ApiError> {
    if add_generation_prompt == Some(true) && continue_final_message {
        bail_invalid_request!(
            "Cannot set both `continue_final_message` and `add_generation_prompt` to True."
        );
    }

    let last_role = messages.last().map(VllmChatMessage::role);
    match (add_generation_prompt, continue_final_message, last_role) {
        (Some(true), true, _) => unreachable!("rejected above"),
        (_, true, Some(vllm_chat::ChatRole::Assistant)) => {
            Ok(GenerationPromptMode::ContinueFinalAssistant)
        }
        (_, true, _) => {
            bail_invalid_request!(
                param = "continue_final_message",
                "Cannot set `continue_final_message` to True when the last message is not from the assistant."
            );
        }
        (Some(false), false, _) => Ok(GenerationPromptMode::NoGenerationPrompt),
        (None | Some(true), false, _) => Ok(GenerationPromptMode::StartNewAssistant),
    }
}

/// The last message's text for `echo`: text parts joined by newlines like
/// Python's `get_echo_content`, without multimodal parts. Assistant messages
/// contribute only their text blocks. `None` when the text is empty.
fn last_message_text(messages: &[VllmChatMessage]) -> Option<String> {
    let message = messages.last()?;
    let text = match message {
        VllmChatMessage::Assistant { content } => content
            .iter()
            .filter_map(|block| match block {
                AssistantContentBlock::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .join("\n"),
        VllmChatMessage::System { content }
        | VllmChatMessage::Developer { content, .. }
        | VllmChatMessage::User { content }
        | VllmChatMessage::ToolResponse { content, .. }
        | VllmChatMessage::Custom { content, .. } => chat_content_text(content),
        // A message that declared tools beside its content echoes that content.
        VllmChatMessage::ToolDeclaration { text, .. } => {
            text.as_ref().map(|text| chat_content_text(&text.content)).unwrap_or_default()
        }
    };
    (!text.is_empty()).then_some(text)
}

/// The text parts of `content`, joined by newlines.
fn chat_content_text(content: &ChatContent) -> String {
    match content {
        ChatContent::Text(text) => text.clone(),
        ChatContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                ChatContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .join("\n"),
    }
}

/// The content an assistant message gives the prompt: `content`, or `refusal`
/// as a refusal part when `content` is absent or empty. Like Python's
/// `parse_chat_message_content`, non-empty content wins and an empty refusal
/// adds nothing.
fn assistant_content(
    content: Option<MessageContent>,
    refusal: Option<String>,
) -> Option<MessageContent> {
    match refusal {
        Some(refusal)
            if !refusal.is_empty() && content.as_ref().is_none_or(MessageContent::is_empty) =>
        {
            Some(MessageContent::Parts(vec![ContentPart::Refusal {
                refusal,
            }]))
        }
        _ => content,
    }
}

/// Lower one OpenAI chat message into the `vllm-chat` message shape.
pub(crate) fn convert_message(message: ChatMessage) -> Result<VllmChatMessage, ApiError> {
    match message {
        ChatMessage::System {
            content,
            tools,
            name: _,
        } => {
            let mut content = match content {
                Some(content) => convert_content(content)?,
                None => ChatContent::Text(String::new()),
            };
            strip_system_billing_headers(&mut content);
            Ok(match convert_message_tools(tools)? {
                Some(tools) => VllmChatMessage::tool_declaration_with_text(
                    tools,
                    OperatorRole::System,
                    content,
                ),
                None => VllmChatMessage::system(content),
            })
        }
        ChatMessage::User { content, .. } => Ok(VllmChatMessage::user(convert_content(content)?)),
        ChatMessage::Assistant {
            content,
            refusal,
            tool_calls,
            reasoning,
            name: _,
        } => {
            let mut blocks = Vec::new();
            if let Some(reasoning) = reasoning {
                blocks.push(AssistantContentBlock::Reasoning { text: reasoning });
            }
            if let Some(content) = assistant_content(content, refusal) {
                blocks.extend(convert_assistant_text_blocks(content)?);
            }
            if let Some(tool_calls) = tool_calls {
                blocks.extend(convert_assistant_tool_calls(tool_calls)?);
            }

            Ok(VllmChatMessage::assistant_blocks(blocks))
        }
        ChatMessage::Tool {
            content,
            tool_call_id,
        } => Ok(VllmChatMessage::tool_response(
            convert_content(content)?,
            tool_call_id,
        )),
        ChatMessage::Developer {
            content,
            tools,
            name: _,
        } => {
            let content = convert_content(content)?;
            Ok(match convert_message_tools(tools)? {
                Some(tools) => VllmChatMessage::tool_declaration_with_text(
                    tools,
                    OperatorRole::Developer,
                    content,
                ),
                None => VllmChatMessage::developer(content),
            })
        }
        ChatMessage::Custom { role, content } => {
            Ok(VllmChatMessage::custom(role, convert_content(content)?))
        }
    }
}

/// Convert the given OpenAI message content value into the internal format in
/// `vllm-chat`.
fn convert_content(content: MessageContent) -> Result<ChatContent, ApiError> {
    match content {
        MessageContent::Text(text) => Ok(ChatContent::Text(text)),
        MessageContent::Parts(parts) => parts
            .into_iter()
            .map(|part| match part {
                ContentPart::Text { text } => Ok(ChatContentPart::text(text)),
                ContentPart::Refusal { .. } => bail_invalid_request!(
                    "Only assistant messages can have a 'refusal' content type."
                ),
                ContentPart::ImageUrl { image_url, uuid } => Ok(ChatContentPart::ImageUrl {
                    image_url: image_url.url,
                    detail: image_url.detail.map(Into::into),
                    uuid,
                }),
                ContentPart::VideoUrl { video_url, uuid } => Ok(ChatContentPart::VideoUrl {
                    video_url: video_url.url,
                    uuid,
                }),
                ContentPart::AudioUrl { audio_url, uuid } => Ok(ChatContentPart::AudioUrl {
                    audio_url: audio_url.url,
                    uuid,
                }),
                ContentPart::InputAudio { input_audio, uuid } => Ok(ChatContentPart::InputAudio {
                    data: input_audio.data,
                    format: Some(input_audio.format),
                    uuid,
                }),
                ContentPart::ToolReference { name } => Ok(ChatContentPart::ToolReference { name }),
            })
            .try_collect()
            .map(ChatContent::Parts),
    }
}

/// Convert the given OpenAI assistant message content into the internal format
/// in `vllm-chat`.
fn convert_assistant_text_blocks(
    content: MessageContent,
) -> Result<Vec<AssistantContentBlock>, ApiError> {
    match content {
        MessageContent::Text(text) => Ok(vec![AssistantContentBlock::Text { text, phase: None }]),
        MessageContent::Parts(parts) => parts
            .into_iter()
            .map(|part| match part {
                ContentPart::Text { text } | ContentPart::Refusal { refusal: text } => {
                    Ok(AssistantContentBlock::Text { text, phase: None })
                }
                _ => bail_invalid_request!(
                    "Only text content parts are supported for assistant messages."
                ),
            })
            .try_collect(),
    }
}

fn convert_assistant_tool_calls(
    tool_calls: Vec<crate::routes::openai::utils::types::ToolCall>,
) -> Result<Vec<AssistantContentBlock>, ApiError> {
    tool_calls
        .into_iter()
        .map(|tool_call| {
            if tool_call.tool_type != "function" {
                bail_invalid_request!("Only function tool calls are supported.");
            }

            Ok(AssistantContentBlock::ToolCall(AssistantToolCall {
                id: tool_call.id,
                name: tool_call.function.name,
                // Like Python, an empty `arguments` string means no arguments,
                // the same as an absent one: clients send it for calls to tools
                // without parameters.
                arguments: tool_call
                    .function
                    .arguments
                    .filter(|arguments| !arguments.is_empty())
                    .unwrap_or_else(|| "{}".to_string()),
            }))
        })
        .collect()
}

fn convert_tools_with_param(
    tools: Option<Vec<Tool>>,
    param: &'static str,
) -> Result<Vec<ChatTool>, ApiError> {
    tools
        .unwrap_or_default()
        .into_iter()
        .map(|tool| {
            if tool.tool_type != "function" {
                bail_invalid_request!(param = param, "Only function tools are supported.");
            }
            let mut function = tool.function;
            function.defer_loading = function.defer_loading.or(tool.defer_loading);
            Ok(ChatTool::from(function))
        })
        .collect()
}

pub(crate) fn convert_tools(tools: Option<Vec<Tool>>) -> Result<Vec<ChatTool>, ApiError> {
    convert_tools_with_param(tools, "tools")
}

fn convert_message_tools(tools: Option<Vec<Tool>>) -> Result<Option<Vec<ChatTool>>, ApiError> {
    let tools = convert_tools_with_param(tools, "messages[].tools")?;
    Ok((!tools.is_empty()).then_some(tools))
}

fn convert_tool_choice(tool_choice: &ToolChoice) -> Result<ChatToolChoice, ApiError> {
    match tool_choice {
        ToolChoice::Value(ToolChoiceValue::Auto) => Ok(ChatToolChoice::Auto),
        ToolChoice::Value(ToolChoiceValue::None) => Ok(ChatToolChoice::None),
        ToolChoice::Value(ToolChoiceValue::Required) => Ok(ChatToolChoice::Required),
        ToolChoice::Object(ToolChoiceObject::Function { function }) => {
            Ok(ChatToolChoice::Function {
                name: function.name.clone(),
            })
        }
        ToolChoice::Object(ToolChoiceObject::AllowedTools { allowed_tools }) => {
            let names = allowed_tools
                .tools
                .iter()
                .map(|tool| {
                    if tool.tool_type != "function" {
                        bail_invalid_request!(
                            param = "tool_choice",
                            "Only function tools are supported in allowed_tools."
                        );
                    }
                    Ok(tool.function.name.clone())
                })
                .collect::<Result<_, ApiError>>()?;
            Ok(ChatToolChoice::AllowedTools {
                mode: allowed_tools.mode,
                names,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::num::NonZeroU32;
    use std::sync::Arc;

    use axum::http::{HeaderMap, StatusCode};
    use expect_test::expect;
    use serde_json::{Value, json};
    use thiserror_ext::AsReport as _;
    use vllm_chat::{
        AllowedToolsMode, AssistantContentBlock, AssistantToolCall, ChatContentPart,
        ChatMessage as VllmChatMessage, ChatRenderer, ChatTool as VllmChatTool, ChatToolChoice,
        GenerationPromptMode, InputAudioFormat, KimiK3ChatRenderer, KimiK3Variant, OperatorRole,
        SamplingParams as VllmSamplingParams,
    };
    use vllm_text::{
        Prompt, PromptTruncation, PromptTruncationLimit, TruncationSide, output::TextDecodeOptions,
    };
    use vllm_tokenizer::{Tokenizer, test_utils::TestTokenizer};

    use super::prepare_chat_request;
    use crate::lora::LoraModelResolution;
    use crate::model_names::ServedModelNames;
    use crate::routes::openai::chat_completions::types::{
        ChatCompletionMessage, ChatCompletionRequest,
    };
    use crate::routes::openai::utils::structured_outputs::{JsonSchemaFormat, ResponseFormat};
    use crate::routes::openai::utils::types::{
        AudioUrl, ChatMessage, ContentPart, Function, FunctionCallResponse, ImageDetail, ImageUrl,
        InputAudio, MessageContent, StreamOptions, Tool, ToolCall, ToolChoice, ToolChoiceObject,
        ToolChoiceValue, VideoUrl,
    };
    use crate::utils::{ResolvedRequestContext, resolve_request_context};

    fn request_context(headers: &HeaderMap, request_id: Option<&str>) -> ResolvedRequestContext {
        resolve_request_context(headers, "chatcmpl-", request_id).expect("valid headers")
    }

    fn served(names: &[&str]) -> LoraModelResolution {
        LoraModelResolution {
            model_names: ServedModelNames::new(names.iter().map(|s| s.to_string()).collect()),
            lora_request: None,
        }
    }

    fn base_request() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: Some("Qwen/Qwen1.5-0.5B-Chat".to_string()),
            messages: vec![ChatMessage::User {
                content: MessageContent::Text("hello".to_string()),
                name: None,
            }],
            stream: true,
            ..Default::default()
        }
    }

    #[test]
    fn chat_http_reasoning_effort_preserves_omission_none_and_kwargs() {
        for effort in [None, Some(json!(null))].into_iter().chain(
            ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
                .map(|name| Some(json!(name))),
        ) {
            let kwargs = json!({"reasoning_effort": 37, "thinking": true});
            let mut value = json!({
                "messages": [{"role": "user", "content": "hello"}],
                "chat_template_kwargs": kwargs,
            });
            if let Some(effort) = &effort {
                value["reasoning_effort"] = effort.clone();
            }
            let request: ChatCompletionRequest = serde_json::from_value(value).unwrap();
            let prepared = prepare_chat_request(
                request,
                &served(&["test-model"]),
                request_context(&HeaderMap::new(), None),
            )
            .unwrap();
            let options = prepared.chat_request.chat_options;
            assert_eq!(
                serde_json::to_value(options.reasoning_effort).unwrap(),
                effort.unwrap_or(serde_json::Value::Null)
            );
            assert_eq!(
                serde_json::to_value(options.template_kwargs).unwrap(),
                kwargs
            );
        }
    }

    #[test]
    fn chat_http_reasoning_effort_rejects_model_extensions_at_top_level() {
        for effort in [json!(37), json!("custom")] {
            let request = json!({
                "messages": [{"role": "user", "content": "hello"}],
                "reasoning_effort": effort,
            });
            assert!(serde_json::from_value::<ChatCompletionRequest>(request).is_err());
        }
    }

    #[test]
    fn chat_http_request_rejects_zero_stream_interval() {
        let request = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "stream_interval": 0,
        });
        assert!(serde_json::from_value::<ChatCompletionRequest>(request).is_err());
    }

    #[test]
    fn chat_http_input_audio_format_accepts_only_openai_names() {
        let request = |format: Option<Value>| {
            let mut input_audio = json!({"data": "dGVzdA=="});
            if let Some(format) = format {
                input_audio["format"] = format;
            }
            json!({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": input_audio}],
                }],
            })
        };
        for format in ["wav", "mp3"] {
            serde_json::from_value::<ChatCompletionRequest>(request(Some(json!(format))))
                .expect("OpenAI format names are accepted");
        }
        for (format, expected) in [
            (None, "missing field `format`"),
            (Some(Value::Null), "invalid type: null"),
            (Some(json!("WAV")), "expected `wav` or `mp3`"),
            (Some(json!("MP3")), "expected `wav` or `mp3`"),
            (Some(json!("flac")), "expected `wav` or `mp3`"),
        ] {
            let error = serde_json::from_value::<ChatCompletionRequest>(request(format.clone()))
                .expect_err("format must be rejected")
                .to_string();
            assert!(error.contains(expected), "format {format:?}: {error}");
        }
    }

    #[test]
    fn chat_http_request_defaults_missing_or_null_model() {
        for model in [None, Some(serde_json::Value::Null)] {
            let mut value = json!({
                "messages": [{"role": "user", "content": "hello"}],
                "stream": true,
            });
            if let Some(model) = model {
                value
                    .as_object_mut()
                    .expect("request object")
                    .insert("model".to_string(), model);
            }

            let request: ChatCompletionRequest =
                serde_json::from_value(value).expect("parse request without model");
            assert!(request.model.is_none());
        }

        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hello"}],
            "model": "",
        }))
        .expect("parse empty model");
        assert_eq!(request.model.as_deref(), Some(""));
    }

    #[test]
    fn prepare_chat_request_normalizes_top_k_sentinels() {
        for (top_k, expected) in [
            (serde_json::Value::Null, None),
            (json!(-1), Some(0)),
            (json!(0), Some(0)),
            (json!(20), Some(20)),
        ] {
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": true,
                "top_k": top_k,
            }))
            .expect("parse top_k");
            let prepared = prepare_chat_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .expect("prepare top_k");

            assert_eq!(prepared.chat_request.sampling_params.top_k, expected);
        }
    }

    #[test]
    fn prepare_chat_request_preserves_explicit_truncation_side() {
        let mut request = base_request();
        request.truncate_prompt_tokens = Some(2);
        request.truncation_side = Some(TruncationSide::Right);
        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("prepare truncation");

        assert_eq!(
            prepared.chat_request.prompt_truncation,
            Some(PromptTruncation {
                limit: PromptTruncationLimit::Fixed(2),
                side: TruncationSide::Right,
            })
        );
    }

    #[test]
    fn prepare_chat_request_accepts_zero_min_tokens() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true,
            "min_tokens": 0,
        }))
        .expect("parse zero min_tokens");

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("prepare zero min_tokens");

        assert_eq!(prepared.chat_request.sampling_params.min_tokens, Some(0));
        assert_eq!(prepared.chat_request.decode_options.min_tokens, 0);
    }

    #[test]
    fn prepare_chat_request_rejects_empty_json_schema() {
        let mut request = base_request();
        request.response_format = Some(ResponseFormat::JsonSchema {
            json_schema: JsonSchemaFormat {
                name: "answer".to_string(),
                description: None,
                schema: json!("  "),
                strict: None,
            },
        });

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .unwrap_err();

        assert_eq!(error.status_code(), StatusCode::BAD_REQUEST);
        assert!(
            error
                .to_error_response()
                .error
                .message
                .contains("json cannot be an empty string")
        );
    }

    #[test]
    fn prepare_chat_request_rejects_non_object_json_schema() {
        let mut request = base_request();
        request.response_format = Some(ResponseFormat::JsonSchema {
            json_schema: JsonSchemaFormat {
                name: "answer".to_string(),
                description: None,
                schema: json!(true),
                strict: None,
            },
        });

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .unwrap_err();

        assert_eq!(error.status_code(), StatusCode::BAD_REQUEST);
        assert!(
            error
                .to_error_response()
                .error
                .message
                .contains("must be a JSON object or a string")
        );
    }

    #[test]
    fn prepare_chat_request_rejects_deeply_nested_json_schema() {
        let schema = (1..65).fold(
            json!({"type": "string"}),
            |items, _| json!({"type": "array", "items": items}),
        );
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema},
            },
        }))
        .expect("parse response_format");

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .unwrap_err();

        assert_eq!(error.status_code(), StatusCode::BAD_REQUEST);
        assert!(
            error
                .to_error_response()
                .error
                .message
                .contains("The JSON schema is nested too deeply")
        );
    }

    #[test]
    fn prepare_chat_request_rejects_whitespace_only_structured_outputs_grammar() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "structured_outputs": {"grammar": " \t\n"},
        }))
        .expect("parse structured_outputs");

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .unwrap_err();

        assert_eq!(error.status_code(), StatusCode::BAD_REQUEST);
        assert!(
            error
                .to_error_response()
                .error
                .message
                .contains("grammar cannot be an empty string")
        );
    }

    #[test]
    fn prepare_chat_request_defaults_function_tool_fields() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"function": {"name": "lookup"}}],
        }))
        .expect("parse tool defaults");

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("prepare tool defaults");

        assert_eq!(
            prepared.chat_request.listed_tools(),
            &[VllmChatTool {
                name: "lookup".to_string(),
                description: None,
                parameters: serde_json::Value::Null,
                strict: None,
                defer_loading: None,
            }]
        );
    }

    #[test]
    fn prepare_chat_request_maps_tool_defer_loading() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [
                {"function": {"name": "tool_level"}, "defer_loading": true},
                {"function": {"name": "function_level", "defer_loading": true}},
                {
                    "function": {"name": "function_wins", "defer_loading": false},
                    "defer_loading": true,
                },
            ],
        }))
        .expect("parse defer_loading");

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("prepare defer_loading");

        let defer_loading = prepared
            .chat_request
            .listed_tools()
            .iter()
            .map(|tool| (tool.name.as_str(), tool.defer_loading))
            .collect::<Vec<_>>();
        assert_eq!(
            defer_loading,
            [
                ("tool_level", Some(true)),
                ("function_level", Some(true)),
                ("function_wins", Some(false)),
            ]
        );
    }

    #[test]
    fn prepare_chat_request_falls_back_to_deprecated_max_tokens() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 32,
        }))
        .expect("parse deprecated max_tokens");

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("prepare deprecated max_tokens");
        assert_eq!(prepared.chat_request.sampling_params.max_tokens, Some(32));

        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 32,
            "max_completion_tokens": 64,
        }))
        .expect("parse both max_tokens and max_completion_tokens");
        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("max_completion_tokens wins");
        assert_eq!(prepared.chat_request.sampling_params.max_tokens, Some(64));
    }

    #[test]
    fn prepare_chat_request_rejects_non_function_developer_tools() {
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::Developer {
                content: MessageContent::Text("policy".to_string()),
                tools: Some(vec![Tool {
                    tool_type: "mcp".to_string(),
                    function: Function {
                        name: "tool".to_string(),
                        description: None,
                        parameters: Some(serde_json::Map::new()),
                        strict: None,
                        defer_loading: None,
                    },
                    defer_loading: None,
                }]),
                name: None,
            }],
            ..base_request()
        };

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .unwrap_err();
        assert_eq!(
            error.to_error_response().error.param.as_deref(),
            Some("messages[].tools")
        );
    }

    #[test]
    fn prepare_chat_request_maps_parallel_tool_calls() {
        let mut request = base_request();
        request.parallel_tool_calls = Some(false);

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert!(!prepared.chat_request.parallel_tool_calls());
    }

    #[test]
    fn prepare_chat_request_defaults_parallel_tool_calls_to_true() {
        let prepared = prepare_chat_request(
            base_request(),
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert!(prepared.chat_request.parallel_tool_calls());
    }

    #[test]
    fn prepare_chat_request_passes_response_format_to_kimi_k3_renderer() {
        let mut request = base_request();
        request.model = Some("moonshotai/Kimi-K3".to_string());
        let response_format = ResponseFormat::JsonSchema {
            json_schema: JsonSchemaFormat {
                name: "answer".to_string(),
                description: None,
                schema: json!({
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"}
                    },
                    "required": ["answer"]
                }),
                strict: Some(true),
            },
        };
        request.response_format = Some(response_format.clone());
        let template_response_format = json!({"type": "json_object"});
        request.chat_template_kwargs = Some(HashMap::from([(
            "response_format".to_string(),
            template_response_format.clone(),
        )]));

        let prepared = prepare_chat_request(
            request,
            &served(&["moonshotai/Kimi-K3"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.chat_options.response_format.as_ref(),
            Some(&serde_json::to_value(response_format).unwrap())
        );
        assert_eq!(
            prepared.chat_request.chat_options.template_kwargs.get("response_format"),
            Some(&template_response_format)
        );

        let tokenizer = Arc::new(TestTokenizer::new());
        let prompt =
            KimiK3ChatRenderer::new(tokenizer.clone(), Default::default(), KimiK3Variant::K3)
                .render(&prepared.chat_request)
                .expect("Kimi K3 rendering succeeds")
                .prompt;
        let Prompt::TokenIds(prompt_token_ids) = prompt else {
            panic!("Kimi K3 renders token IDs");
        };
        let prompt = tokenizer.decode(&prompt_token_ids, false).expect("Kimi K3 prompt decodes");
        assert!(prompt.contains("response_format=json_schema"));
        assert!(prompt.contains(r#""answer":{"type":"string"}"#));
    }

    #[test]
    fn prepare_chat_request_maps_text_parts() {
        let mut request = base_request();
        request.messages = vec![ChatMessage::Assistant {
            content: Some(MessageContent::Parts(vec![ContentPart::Text {
                text: "hello".to_string(),
            }])),
            refusal: None,
            name: None,
            tool_calls: None,
            reasoning: None,
        }];
        request.add_generation_prompt = Some(false);
        request.continue_final_message = true;
        request.skip_special_tokens = Some(false);
        request.chat_template_kwargs = Some(HashMap::from([("foo".to_string(), json!("bar"))]));

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&HeaderMap::new(), None),
        )
        .expect("request is valid");

        assert!(prepared.request_id.starts_with("chatcmpl-"));
        assert_eq!(
            prepared.chat_request.messages,
            vec![VllmChatMessage::assistant_text("hello")]
        );
        assert_eq!(
            prepared.chat_request.sampling_params,
            VllmSamplingParams::default()
        );
        assert_eq!(
            prepared.chat_request.chat_options.generation_prompt_mode,
            GenerationPromptMode::ContinueFinalAssistant
        );
        assert_eq!(
            prepared.chat_request.chat_options.template_kwargs,
            HashMap::from([("foo".to_string(), json!("bar"))])
        );
        assert_eq!(
            prepared.chat_request.decode_options,
            TextDecodeOptions {
                skip_special_tokens: Some(false),
                include_stop_str_in_output: false,
                stop_strings: None,
                min_tokens: 0,
                detokenize: true,
            }
        );
        assert!(prepared.chat_request.initial_tools().is_empty());
        assert_eq!(prepared.chat_request.tool_choice(), &ChatToolChoice::None);
    }

    #[test]
    fn prepare_chat_request_maps_stream_usage_and_token_format_options() {
        let mut request = base_request();
        request.return_tokens_as_token_ids = Some(true);
        request.stream_options = Some(StreamOptions {
            include_usage: Some(true),
            continuous_usage_stats: Some(true),
        });

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert!(prepared.options.include_usage);
        assert!(prepared.options.include_continuous_usage);
        assert_eq!(prepared.options.return_tokens_as_token_ids, Some(true));
    }

    #[test]
    fn prepare_chat_request_gates_continuous_usage_on_include_usage() {
        let mut request = base_request();
        request.stream_options = Some(StreamOptions {
            include_usage: None,
            continuous_usage_stats: Some(true),
        });

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert!(!prepared.options.include_usage);
        assert!(!prepared.options.include_continuous_usage);
    }

    #[test]
    fn prepare_chat_request_keeps_optional_sampling_fields_unset() {
        let prepared = prepare_chat_request(
            base_request(),
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&HeaderMap::new(), None),
        )
        .expect("request is valid");

        assert!(prepared.request_id.starts_with("chatcmpl-"));
        assert_eq!(
            prepared.chat_request.messages,
            vec![VllmChatMessage::user("hello")]
        );
        assert_eq!(
            prepared.chat_request.sampling_params,
            VllmSamplingParams::default()
        );
        assert_eq!(
            prepared.chat_request.chat_options.generation_prompt_mode,
            GenerationPromptMode::StartNewAssistant
        );
        assert_eq!(
            prepared.chat_request.decode_options,
            TextDecodeOptions {
                skip_special_tokens: None,
                include_stop_str_in_output: false,
                stop_strings: None,
                min_tokens: 0,
                detokenize: true,
            }
        );
        assert!(prepared.chat_request.initial_tools().is_empty());
        assert_eq!(prepared.chat_request.tool_choice(), &ChatToolChoice::None);
    }

    #[test]
    fn prepare_chat_request_preserves_include_reasoning_false() {
        let request = ChatCompletionRequest {
            include_reasoning: false,
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert!(!prepared.options.include_reasoning);
    }

    #[test]
    fn prepare_chat_request_preserves_sampling_passthrough_fields() {
        let request = ChatCompletionRequest {
            seed: Some(42),
            min_p: Some(0.2),
            frequency_penalty: Some(0.3),
            presence_penalty: Some(0.4),
            repetition_penalty: Some(1.1),
            stream_interval: NonZeroU32::new(4),
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");
        let expected = VllmSamplingParams {
            seed: Some(42),
            min_p: Some(0.2),
            frequency_penalty: Some(0.3),
            presence_penalty: Some(0.4),
            repetition_penalty: Some(1.1),
            stream_interval: NonZeroU32::new(4),
            ..VllmSamplingParams::default()
        };
        assert_eq!(prepared.chat_request.sampling_params, expected);
    }

    #[test]
    fn prepare_chat_request_passes_through_thinking_token_budget() {
        let prepare = |budget: Option<i64>| {
            prepare_chat_request(
                ChatCompletionRequest {
                    thinking_token_budget: budget,
                    ..base_request()
                },
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .expect("request is valid")
            .chat_request
            .sampling_params
            .thinking_token_budget
        };

        // The convert layer forwards the raw value verbatim (including the `-1`
        // "unlimited" sentinel); normalization/validation happens during
        // lowering (see `vllm_text::lower`).
        assert_eq!(prepare(Some(64)), Some(64));
        assert_eq!(prepare(Some(-1)), Some(-1));
        assert_eq!(prepare(None), None);
    }

    #[test]
    fn prepare_chat_request_accepts_developer_messages() {
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::Developer {
                content: MessageContent::Text("hello".to_string()),
                tools: Some(vec![Tool {
                    tool_type: "function".to_string(),
                    function: Function {
                        name: "get_weather".to_string(),
                        description: Some("Get weather".to_string()),
                        parameters: json!({
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        })
                        .as_object()
                        .cloned(),
                        strict: Some(true),
                        defer_loading: None,
                    },
                    defer_loading: None,
                }]),
                name: None,
            }],
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.messages,
            vec![VllmChatMessage::tool_declaration_with_text(
                vec![VllmChatTool {
                    name: "get_weather".to_string(),
                    description: Some("Get weather".to_string()),
                    parameters: json!({
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    }),
                    strict: Some(true),
                    defer_loading: None,
                }],
                OperatorRole::Developer,
                "hello"
            )]
        );
    }

    #[test]
    fn prepare_chat_request_accepts_custom_role_messages() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [
                {"role": "root", "content": "Custom identity."},
                {"role": "user", "content": "hello"},
            ],
        }))
        .expect("parse custom role message");

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.messages,
            vec![
                VllmChatMessage::custom("root", "Custom identity."),
                VllmChatMessage::user("hello"),
            ]
        );
    }

    /// `echo` reads a tool-declaring message's text, like the message's
    /// `content` in Python's `get_echo_content`.
    #[test]
    fn prepare_chat_request_echoes_tool_declaration_text() {
        let echo = |content: Option<Value>| {
            let mut declaration = json!({
                "role": "system",
                "tools": [{
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }],
            });
            if let Some(content) = content {
                declaration["content"] = content;
            }
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "messages": [{"role": "user", "content": "hello"}, declaration],
                "echo": true,
            }))
            .expect("parse request");
            prepare_chat_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .expect("request is valid")
            .options
            .echo
        };
        assert_eq!(
            echo(Some(json!("Use lookup."))),
            Some(super::EchoedMessage {
                role: "system".to_string(),
                text: "Use lookup.".to_string(),
            })
        );
        assert_eq!(echo(None), None);
    }

    /// A system message that declares tools is a tool declaration, as a
    /// developer message that does is. Its text keeps the system role, and
    /// absent, null or empty `content` is no text.
    #[test]
    fn prepare_chat_request_lowers_system_tools_to_tool_declaration() {
        let prepare = |role: &str, content: Option<Value>| {
            let mut declaration = json!({
                "role": role,
                "tools": [{
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }],
            });
            if let Some(content) = content {
                declaration["content"] = content;
            }
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "messages": [
                    {"role": "user", "content": "hello"},
                    declaration,
                ],
                "tool_choice": "required",
            }))
            .expect("parse request");
            prepare_chat_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .expect("request is valid")
            .chat_request
        };

        let tools = || {
            vec![VllmChatTool {
                name: "lookup".to_string(),
                description: None,
                parameters: json!({"type": "object"}),
                strict: None,
                defer_loading: None,
            }]
        };
        let declared = prepare("developer", Some(json!("")));
        assert_eq!(
            declared.messages[1],
            VllmChatMessage::tool_declaration(tools())
        );
        // The declared tool is callable without request-level `tools`.
        assert_eq!(declared.tool_choice(), &ChatToolChoice::Required);
        for content in [None, Some(Value::Null), Some(json!(""))] {
            assert_eq!(prepare("system", content.clone()), declared, "{content:?}");
        }
        for (role, text_role) in [
            ("system", OperatorRole::System),
            ("developer", OperatorRole::Developer),
        ] {
            assert_eq!(
                prepare(role, Some(json!("policy"))).messages[1],
                VllmChatMessage::tool_declaration_with_text(tools(), text_role, "policy")
            );
        }

        // Kimi K3 renders the declaration where the message stands.
        let tokenizer = Arc::new(TestTokenizer::new());
        let prompt =
            KimiK3ChatRenderer::new(tokenizer.clone(), Default::default(), KimiK3Variant::K3)
                .render(&prepare("system", None))
                .expect("Kimi K3 rendering succeeds")
                .prompt;
        let Prompt::TokenIds(prompt_token_ids) = prompt else {
            panic!("Kimi K3 renders token IDs");
        };
        expect![[r#"
            <|open|>message role="system" type="thinking-effort"<|sep|>`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.
            Now the system is invoked with `thinking_effort=max`.<|close|>message<|sep|><|end_of_msg|><|open|>message role="user"<|sep|>hello<|close|>message<|sep|><|end_of_msg|><|open|>message role="system" type="tool-declare"<|sep|>## New Tools Available
            The system dynamically extends the toolset via lazy-loading.
            You have access to all existing and extended tools.
            Here are the specs for the extended tools.

            ```json
            [{"function":{"name":"lookup","parameters":{"type":"object"}},"type":"function"}]
            ```<|close|>message<|sep|><|end_of_msg|><|open|>message role="system" type="tool-choice"<|sep|>The system is invoked with `tool_choice=required`.
            You MUST call tools in the next message.<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>think<|sep|>"#]].assert_eq(&tokenizer.decode(&prompt_token_ids, false).unwrap());
    }

    #[test]
    fn chat_http_system_message_requires_content_without_tools() {
        for message in [
            json!({"role": "system"}),
            json!({"role": "system", "content": null}),
            json!({"role": "system", "tools": []}),
        ] {
            let error = serde_json::from_value::<ChatMessage>(message).unwrap_err();
            expect!["a system message requires `content` unless it declares `tools`"]
                .assert_eq(&error.to_report_string());
        }
    }

    #[test]
    fn chat_http_message_keeps_standard_role_errors() {
        let error = serde_json::from_value::<ChatMessage>(json!({
            "role": "tool",
            "content": "Sunny",
        }))
        .unwrap_err();

        expect!["missing field `tool_call_id`"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn prepare_chat_request_maps_image_url_content_parts() {
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::User {
                content: MessageContent::Parts(vec![
                    ContentPart::Text {
                        text: "describe ".to_string(),
                    },
                    ContentPart::ImageUrl {
                        image_url: ImageUrl {
                            url: "https://example.com/image.png".to_string(),
                            detail: Some(ImageDetail::Original),
                        },
                        uuid: Some("image-1".to_string()),
                    },
                    ContentPart::Text {
                        text: " briefly".to_string(),
                    },
                ]),
                name: None,
            }],
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.messages,
            vec![VllmChatMessage::user(vec![
                ChatContentPart::text("describe "),
                ChatContentPart::ImageUrl {
                    image_url: "https://example.com/image.png".to_string(),
                    detail: Some(llm_multimodal::ImageDetail::High),
                    uuid: Some("image-1".to_string()),
                },
                ChatContentPart::text(" briefly"),
            ])]
        );
    }

    #[test]
    fn prepare_chat_request_maps_developer_image_url_content_parts() {
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::Developer {
                content: MessageContent::Parts(vec![ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "https://example.com/image.png".to_string(),
                        detail: None,
                    },
                    uuid: None,
                }]),
                tools: None,
                name: None,
            }],
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.messages,
            vec![VllmChatMessage::developer(vec![
                ChatContentPart::image_url("https://example.com/image.png")
            ])]
        );
    }

    #[test]
    fn prepare_chat_request_accepts_video_content_parts() {
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::User {
                content: MessageContent::Parts(vec![ContentPart::VideoUrl {
                    video_url: VideoUrl {
                        url: "https://example.com/video.mp4".to_string(),
                    },
                    uuid: Some("video-uuid".to_string()),
                }]),
                name: None,
            }],
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.messages,
            vec![VllmChatMessage::user(vec![ChatContentPart::VideoUrl {
                video_url: "https://example.com/video.mp4".to_string(),
                uuid: Some("video-uuid".to_string()),
            }])]
        );
    }

    #[test]
    fn prepare_chat_request_accepts_audio_content_parts() {
        let request = ChatCompletionRequest {
            model: Some("Qwen/Qwen3-ASR-1.7B".to_string()),
            messages: vec![ChatMessage::User {
                content: MessageContent::Parts(vec![
                    ContentPart::InputAudio {
                        input_audio: InputAudio {
                            data: "dGVzdA==".to_string(),
                            format: InputAudioFormat::Wav,
                        },
                        uuid: Some("audio-1".to_string()),
                    },
                    ContentPart::AudioUrl {
                        audio_url: AudioUrl {
                            url: "https://example.com/audio.mp3".to_string(),
                        },
                        uuid: None,
                    },
                ]),
                name: None,
            }],
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen3-ASR-1.7B"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.messages,
            vec![VllmChatMessage::user(vec![
                ChatContentPart::InputAudio {
                    data: "dGVzdA==".to_string(),
                    format: Some(InputAudioFormat::Wav),
                    uuid: Some("audio-1".to_string()),
                },
                ChatContentPart::audio_url("https://example.com/audio.mp3"),
            ])]
        );
    }

    #[test]
    fn prepare_chat_request_rejects_assistant_image_url_content_parts() {
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::Assistant {
                content: Some(MessageContent::Parts(vec![ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "https://example.com/image.png".to_string(),
                        detail: None,
                    },
                    uuid: None,
                }])),
                refusal: None,
                name: None,
                tool_calls: None,
                reasoning: None,
            }],
            ..base_request()
        };

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .unwrap_err();

        expect!["Only text content parts are supported for assistant messages."]
            .assert_eq(&error.to_error_response().error.message);
    }

    #[test]
    fn prepare_chat_request_replays_assistant_refusal_parts_as_text() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": [
                    {"type": "refusal", "refusal": "I can't help with that."},
                ]},
            ],
            "echo": true,
        }))
        .expect("refusal parts parse in assistant messages");

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.messages[1],
            VllmChatMessage::assistant_blocks(vec![AssistantContentBlock::Text {
                text: "I can't help with that.".to_string(),
                phase: None,
            }])
        );
        assert_eq!(
            prepared.options.echo.map(|message| message.text).as_deref(),
            Some("I can't help with that.")
        );
    }

    #[test]
    fn prepare_chat_request_replays_assistant_refusal_field_like_refusal_parts() {
        let lower = |assistant: serde_json::Value| {
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{"role": "user", "content": "hello"}, assistant],
                "echo": true,
            }))
            .expect("request parses");
            let prepared = prepare_chat_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .expect("request is valid");
            (
                prepared.chat_request.messages[1].clone(),
                prepared.options.echo,
            )
        };
        let refusal = "I can't help with that.";
        let explicit_part = lower(json!({"role": "assistant", "content": [
            {"type": "refusal", "refusal": refusal},
        ]}));
        let existing_answer = lower(json!({"role": "assistant", "content": "Here is the answer."}));

        // The OpenAI SDK replays a refused turn without `content`.
        for empty_content in [None, Some(json!(null)), Some(json!("")), Some(json!([]))] {
            let mut assistant = json!({"role": "assistant", "refusal": refusal});
            if let Some(content) = &empty_content {
                assistant["content"] = content.clone();
            }
            assert_eq!(
                lower(assistant),
                explicit_part,
                "content: {empty_content:?}"
            );
        }
        for content in [
            json!("Here is the answer."),
            json!([{"type": "text", "text": "Here is the answer."}]),
        ] {
            let assistant =
                json!({"role": "assistant", "content": content, "refusal": "Do not append me."});
            assert_eq!(lower(assistant), existing_answer, "content: {content}");
        }
    }

    #[test]
    fn prepare_chat_request_rejects_refusal_parts_outside_assistant_messages() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": [
                {"type": "refusal", "refusal": "no"},
            ]}],
        }))
        .expect("refusal parts parse in any message");

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .unwrap_err();

        expect!["Only assistant messages can have a 'refusal' content type."]
            .assert_eq(&error.to_error_response().error.message);
    }

    #[test]
    fn prepare_chat_request_maps_tool_reference_parts() {
        let request = |reference: &str| -> ChatCompletionRequest {
            serde_json::from_value(json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [
                    {"role": "user", "content": "find a weather tool"},
                    {"role": "assistant", "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "tool_search", "arguments": "{}"},
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": [
                        {"type": "tool_reference", "name": reference},
                    ]},
                ],
                "tools": [
                    {"type": "function", "function": {"name": "tool_search"}},
                    {"type": "function", "function": {"name": "get_weather"}, "defer_loading": true},
                ],
            }))
            .expect("tool_reference parts parse")
        };
        let prepare = |reference| {
            prepare_chat_request(
                request(reference),
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
        };

        let prepared = prepare("get_weather").expect("request is valid");
        assert_eq!(
            prepared.chat_request.messages[2],
            VllmChatMessage::tool_response(
                vec![ChatContentPart::tool_reference("get_weather")],
                "call_1",
            )
        );

        let error = prepare("get_time").unwrap_err();
        assert_eq!(error.status_code(), StatusCode::BAD_REQUEST);
        expect!["tool_reference `get_time` was not found in the available tools"]
            .assert_eq(&error.to_error_response().error.message);
    }

    #[test]
    fn prepare_chat_request_accepts_assistant_reasoning_history() {
        let message = ChatCompletionMessage {
            role: "assistant".to_string(),
            content: Some("answer".to_string()),
            refusal: None,
            annotations: None,
            audio: None,
            function_call: None,
            tool_calls: Vec::new(),
            reasoning: Some("inner".to_string()),
        };
        let message_json = serde_json::to_value(message).expect("message serializes");

        let request = ChatCompletionRequest {
            messages: vec![
                serde_json::from_value(message_json).expect("response message is valid history"),
            ],
            add_generation_prompt: Some(false),
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");
        assert_eq!(
            prepared.chat_request.messages,
            vec![VllmChatMessage::assistant_blocks(vec![
                AssistantContentBlock::Reasoning {
                    text: "inner".to_string(),
                },
                AssistantContentBlock::Text {
                    text: "answer".to_string(),
                    phase: None,
                },
            ])]
        );
        assert!(prepared.chat_request.initial_tools().is_empty());
        assert_eq!(prepared.chat_request.tool_choice(), &ChatToolChoice::None);
    }

    #[test]
    fn prepare_chat_request_accepts_legacy_reasoning_content_alias() {
        for reasoning in ["inner", ""] {
            let request = ChatCompletionRequest {
                messages: vec![
                    serde_json::from_value(json!({
                        "role": "assistant",
                        "content": "answer",
                        "reasoning_content": reasoning,
                    }))
                    .expect("legacy reasoning_content alias is accepted"),
                ],
                add_generation_prompt: Some(false),
                ..base_request()
            };

            let prepared = prepare_chat_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .expect("request is valid");
            assert_eq!(
                prepared.chat_request.messages,
                vec![VllmChatMessage::assistant_blocks(vec![
                    AssistantContentBlock::Reasoning {
                        text: reasoning.to_string(),
                    },
                    AssistantContentBlock::Text {
                        text: "answer".to_string(),
                        phase: None,
                    },
                ])]
            );
        }
    }

    #[test]
    fn prepare_chat_request_accepts_tools_and_tool_history() {
        let request = ChatCompletionRequest {
            messages: vec![
                ChatMessage::Assistant {
                    content: None,
                    refusal: None,
                    name: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_1".to_string(),
                        tool_type: "function".to_string(),
                        function: FunctionCallResponse {
                            name: "get_weather".to_string(),
                            arguments: Some(r#"{"city":"Paris"}"#.to_string()),
                        },
                    }]),
                    reasoning: None,
                },
                ChatMessage::Tool {
                    content: MessageContent::Text("Sunny".to_string()),
                    tool_call_id: "call_1".to_string(),
                },
            ],
            tools: Some(vec![Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "get_weather".to_string(),
                    description: Some("Get weather".to_string()),
                    parameters: json!({
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    })
                    .as_object()
                    .cloned(),
                    strict: None,
                    defer_loading: None,
                },
                defer_loading: None,
            }]),
            tool_choice: Some(ToolChoice::Value(ToolChoiceValue::None)),
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");
        assert_eq!(
            prepared.chat_request.messages,
            vec![
                VllmChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(
                    AssistantToolCall {
                        id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: r#"{"city":"Paris"}"#.to_string(),
                    },
                )]),
                VllmChatMessage::tool_response("Sunny", "call_1"),
            ]
        );
        assert_eq!(
            prepared.chat_request.initial_tools(),
            vec![VllmChatTool {
                name: "get_weather".to_string(),
                description: Some("Get weather".to_string()),
                parameters: json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                }),
                strict: None,
                defer_loading: None,
            }]
        );
        assert_eq!(prepared.chat_request.tool_choice(), &ChatToolChoice::None);
    }

    #[test]
    fn prepare_chat_request_lowers_empty_tool_call_arguments_as_absent() {
        let tool_call_arguments = |arguments: serde_json::Value| {
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "messages": [{
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_current_time", "arguments": arguments},
                    }],
                }],
            }))
            .expect("parse request");
            let prepared = prepare_chat_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .expect("request is valid");
            let [VllmChatMessage::Assistant { content }] =
                prepared.chat_request.messages.as_slice()
            else {
                panic!("expected one assistant message");
            };
            let [AssistantContentBlock::ToolCall(call)] = content.as_slice() else {
                panic!("expected one tool call");
            };
            call.arguments.clone()
        };

        assert_eq!(tool_call_arguments(json!("")), "{}");
        assert_eq!(tool_call_arguments(json!(null)), "{}");
        assert_eq!(
            tool_call_arguments(json!(r#"{"tz":"UTC"}"#)),
            r#"{"tz":"UTC"}"#
        );
    }

    #[test]
    fn prepare_chat_request_lowers_required_tool_choice() {
        let request = ChatCompletionRequest {
            tools: Some(vec![Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "get_weather".to_string(),
                    description: Some("Get weather".to_string()),
                    parameters: json!({
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    })
                    .as_object()
                    .cloned(),
                    strict: None,
                    defer_loading: None,
                },
                defer_loading: None,
            }]),
            tool_choice: Some(ToolChoice::Value(ToolChoiceValue::Required)),
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.tool_choice(),
            &ChatToolChoice::Required
        );
        assert!(!prepared.options.is_named_tool_choice);
    }

    /// Tools declared in a developer message stay available under `tools: []`,
    /// as they would with `tools` omitted.
    #[test]
    fn prepare_chat_request_keeps_developer_tools_with_empty_tools() {
        for tool_choice in [ToolChoiceValue::Auto, ToolChoiceValue::Required] {
            let request = ChatCompletionRequest {
                messages: vec![
                    ChatMessage::Developer {
                        content: MessageContent::Text("Use tools.".to_string()),
                        tools: Some(vec![Tool {
                            tool_type: "function".to_string(),
                            function: Function {
                                name: "lookup".to_string(),
                                description: None,
                                parameters: json!({"type": "object"}).as_object().cloned(),
                                strict: None,
                                defer_loading: None,
                            },
                            defer_loading: None,
                        }]),
                        name: None,
                    },
                    ChatMessage::User {
                        content: MessageContent::Text("hello".to_string()),
                        name: None,
                    },
                ],
                tools: Some(Vec::new()),
                tool_choice: Some(ToolChoice::Value(tool_choice)),
                ..base_request()
            };

            let prepared = prepare_chat_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .unwrap_or_else(|error| panic!("{tool_choice:?}: {error:?}"));

            let expected = match tool_choice {
                ToolChoiceValue::Auto => ChatToolChoice::Auto,
                _ => ChatToolChoice::Required,
            };
            assert_eq!(prepared.chat_request.tool_choice(), &expected);
        }
    }

    /// A named tool choice with empty `tools` reports the missing function.
    #[test]
    fn prepare_chat_request_rejects_named_tool_choice_with_empty_tools() {
        let request = ChatCompletionRequest {
            tools: Some(Vec::new()),
            tool_choice: Some(ToolChoice::Object(ToolChoiceObject::Function {
                function: crate::routes::openai::utils::types::FunctionChoice {
                    name: "f".to_string(),
                },
            })),
            ..base_request()
        };

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect_err("no tool matches the named choice");

        expect![[r#"
            InvalidRequest {
                message: "tool_choice function `f` was not found in the available tools",
                param: Some(
                    "tool_choice",
                ),
            }
        "#]]
        .assert_debug_eq(&error);
    }

    #[test]
    fn prepare_chat_request_lowers_named_function_tool_choice() {
        let request = ChatCompletionRequest {
            tools: Some(vec![Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "get_weather".to_string(),
                    description: Some("Get weather".to_string()),
                    parameters: json!({
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    })
                    .as_object()
                    .cloned(),
                    strict: None,
                    defer_loading: None,
                },
                defer_loading: None,
            }]),
            tool_choice: Some(ToolChoice::Object(ToolChoiceObject::Function {
                function: crate::routes::openai::utils::types::FunctionChoice {
                    name: "get_weather".to_string(),
                },
            })),
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.tool_choice(),
            &ChatToolChoice::Function {
                name: "get_weather".to_string(),
            }
        );
        assert!(prepared.options.is_named_tool_choice);
    }

    /// The nested Chat Completions `allowed_tools` shape lowers to an
    /// allowed-tools choice, while every declared tool stays in the request.
    #[test]
    fn prepare_chat_request_lowers_allowed_tools_tool_choice() {
        let tool = |name: &str| json!({"type": "function", "function": {"name": name}});
        for (mode, expected_mode) in [
            ("auto", AllowedToolsMode::Auto),
            ("required", AllowedToolsMode::Required),
        ] {
            let request = serde_json::from_value(json!({
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [tool("get_weather"), tool("get_time")],
                "tool_choice": {
                    "type": "allowed_tools",
                    "allowed_tools": {"mode": mode, "tools": [tool("get_time")]},
                },
            }))
            .unwrap();

            let prepared = prepare_chat_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .unwrap_or_else(|error| panic!("{mode}: {error:?}"));

            let tool_names = prepared.chat_request.initial_tools().iter();
            assert_eq!(
                tool_names.map(|tool| tool.name.as_str()).collect::<Vec<_>>(),
                ["get_weather", "get_time"]
            );
            assert_eq!(
                prepared.chat_request.tool_choice(),
                &ChatToolChoice::AllowedTools {
                    mode: expected_mode,
                    names: vec!["get_time".to_string()],
                },
                "{mode}"
            );
            assert!(!prepared.options.is_named_tool_choice);
        }
    }

    #[test]
    fn prepare_chat_request_rejects_invalid_allowed_tools() {
        let prepare = |allowed: serde_json::Value| {
            let request = serde_json::from_value(json!({
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": {"type": "allowed_tools", "allowed_tools": allowed},
            }))
            .unwrap();
            prepare_chat_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
            )
            .expect_err("invalid allowed_tools")
        };

        let errors = [
            json!({"mode": "auto", "tools": [{"type": "function", "function": {"name": "f"}}]}),
            json!({"mode": "required", "tools": []}),
            json!({"mode": "auto", "tools": [{"type": "custom", "function": {"name": "f"}}]}),
        ]
        .map(prepare);

        expect![[r#"
            [
                InvalidRequest {
                    message: "tool_choice function `f` was not found in the available tools",
                    param: Some(
                        "tool_choice",
                    ),
                },
                InvalidRequest {
                    message: "tool_choice requires at least one available tool",
                    param: Some(
                        "tool_choice",
                    ),
                },
                InvalidRequest {
                    message: "Only function tools are supported in allowed_tools.",
                    param: Some(
                        "tool_choice",
                    ),
                },
            ]
        "#]]
        .assert_debug_eq(&errors);
    }

    #[test]
    fn selected_logprobs_override_chat_top_k_unless_empty() {
        for ids in [vec![10, 20], vec![]] {
            let request = serde_json::from_value(json!({
                "messages": [{"role": "user", "content": "hello"}],
                "logprobs": true, "top_logprobs": 1, "logprob_token_ids": ids,
            }))
            .unwrap();
            let prepared = prepare_chat_request(
                request,
                &served(&["test-model"]),
                ResolvedRequestContext::default(),
            )
            .unwrap();
            let params = prepared.chat_request.sampling_params;
            let selected = !ids.is_empty();
            assert_eq!(params.logprob_token_ids, selected.then_some(ids));
            assert_eq!(params.logprobs, (!selected).then_some(1));
            assert_eq!(
                prepared.options.output_top_logprobs,
                if selected { -1 } else { 1 }
            );
        }
    }

    #[test]
    fn prepare_chat_request_lowers_logprobs_fields() {
        let request = ChatCompletionRequest {
            stream: false,
            logprobs: true,
            prompt_logprobs: Some(2),
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert!(prepared.options.requested_logprobs);
        assert!(prepared.options.include_prompt_logprobs);
        assert_eq!(prepared.chat_request.sampling_params.logprobs, Some(0));
        assert_eq!(
            prepared.chat_request.sampling_params.prompt_logprobs,
            Some(2)
        );
    }

    #[test]
    fn prepare_chat_request_keeps_prompt_logprobs_independent_from_echo() {
        let request = ChatCompletionRequest {
            logprobs: true,
            top_logprobs: Some(3),
            echo: true,
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(prepared.chat_request.sampling_params.logprobs, Some(3));
        assert_eq!(prepared.chat_request.sampling_params.prompt_logprobs, None);
        assert!(!prepared.options.include_prompt_logprobs);
    }

    #[test]
    fn prepare_chat_request_threads_data_parallel_rank() {
        let mut headers = HeaderMap::new();
        headers.insert("X-data-parallel-rank", "7".parse().unwrap());
        let prepared = prepare_chat_request(
            base_request(),
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&headers, None),
        )
        .expect("request is valid");
        assert_eq!(prepared.chat_request.data_parallel_rank, Some(7));
    }

    #[test]
    fn prepare_chat_request_threads_header_session_id() {
        let mut headers = HeaderMap::new();
        headers.insert("X-Session-ID", "header-session".parse().unwrap());
        let prepared = prepare_chat_request(
            base_request(),
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&headers, None),
        )
        .expect("request is valid");
        assert_eq!(
            prepared.chat_request.session_id.as_deref(),
            Some("header-session")
        );
    }

    #[test]
    fn prepare_chat_request_header_priority_overrides_body() {
        let mut headers = HeaderMap::new();
        headers.insert("X-Vllm-Priority", "-5".parse().unwrap());
        let request = ChatCompletionRequest {
            priority: Some(10),
            ..base_request()
        };
        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&headers, None),
        )
        .expect("request is valid");
        assert_eq!(prepared.chat_request.priority, -5);
    }

    #[test]
    fn prepare_chat_request_ignores_correlation_header() {
        let mut headers = HeaderMap::new();
        headers.insert("X-Correlation-ID", "correlation-header".parse().unwrap());
        let prepared = prepare_chat_request(
            base_request(),
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&headers, None),
        )
        .expect("request is valid");
        assert_eq!(prepared.chat_request.session_id, None);
    }

    #[test]
    fn prepare_chat_request_ignores_empty_session_header_without_fallback() {
        let mut headers = HeaderMap::new();
        headers.insert("X-Session-ID", "".parse().unwrap());
        headers.insert("X-Correlation-ID", "correlation-header".parse().unwrap());
        let prepared = prepare_chat_request(
            base_request(),
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&headers, None),
        )
        .expect("request is valid");
        assert_eq!(prepared.chat_request.session_id, None);
    }

    #[test]
    fn prepare_chat_request_leaves_data_parallel_rank_none_when_absent() {
        let prepared = prepare_chat_request(
            base_request(),
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");
        assert_eq!(prepared.chat_request.data_parallel_rank, None);
    }

    #[test]
    fn prepare_chat_request_maps_no_generation_prompt_mode() {
        let mut request = base_request();
        request.add_generation_prompt = Some(false);

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.chat_options.generation_prompt_mode,
            GenerationPromptMode::NoGenerationPrompt
        );
    }

    #[test]
    fn prepare_chat_request_rejects_conflicting_explicit_generation_prompt_flags() {
        let mut request = base_request();
        request.add_generation_prompt = Some(true);
        request.continue_final_message = true;

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .unwrap_err();

        expect!["Cannot set both `continue_final_message` and `add_generation_prompt` to True."]
            .assert_eq(&error.to_error_response().error.message);
    }

    #[test]
    fn prepare_chat_request_accepts_continue_final_message_with_implicit_add_generation_prompt() {
        let mut request = base_request();
        request.messages = vec![ChatMessage::Assistant {
            content: Some(MessageContent::Text("hello".to_string())),
            refusal: None,
            name: None,
            tool_calls: None,
            reasoning: None,
        }];
        request.continue_final_message = true;

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.chat_options.generation_prompt_mode,
            GenerationPromptMode::ContinueFinalAssistant
        );
    }

    #[test]
    fn prepare_chat_request_rejects_continue_final_message_without_final_assistant() {
        let mut request = base_request();
        request.continue_final_message = true;

        let error = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .unwrap_err();

        expect!["Cannot set `continue_final_message` to True when the last message is not from the assistant."]
            .assert_eq(&error.to_error_response().error.message);
    }

    #[test]
    fn prepare_chat_request_allows_new_assistant_mode_after_final_assistant() {
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::Assistant {
                content: Some(MessageContent::Text("hello".to_string())),
                refusal: None,
                name: None,
                tool_calls: None,
                reasoning: None,
            }],
            ..base_request()
        };

        let prepared = prepare_chat_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
        )
        .expect("request is valid");

        assert_eq!(
            prepared.chat_request.chat_options.generation_prompt_mode,
            GenerationPromptMode::StartNewAssistant
        );
    }
}
