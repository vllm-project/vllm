// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Conversion between the OpenAI Responses API surface and the internal
//! `vllm-chat` request types.
//!
//! Message lowering mirrors the Python frontend's `construct_input_messages`
//! and `_construct_message_from_response_item` in
//! `vllm/entrypoints/openai/responses/utils.py`: reasoning, message, and
//! function-call (or tool-search-call) items belonging to one assistant turn
//! are merged into a single assistant chat message, and function-call (or
//! tool-search) output items become tool-response messages.

use std::collections::{HashSet, VecDeque};

use itertools::Itertools as _;
use serde_json::Value;
use tracing::warn;
use uuid::Uuid;
use vllm_chat::{
    AssistantContentBlock, AssistantToolCall, ChatContent, ChatContentPart, ChatMessage,
    ChatOptions, ChatRequest, ChatTool, ChatToolChoice, GenerationPromptMode, Phase,
    ResolvedToolContext,
};
use vllm_text::output::TextDecodeOptions;
use vllm_text::{EffectiveSampling, SamplingParams};

use super::tools::{
    ResponsesToolNames, TOOL_SEARCH_NAME, ToolIdentity, hoist_additional_tools,
    place_additional_tools,
};
use super::types::{
    AgentMessageContentPart, InputTokensDetails, OutputTokensDetails, ResponseEchoFields,
    ResponseInclude, ResponseInputAgentMessage, ResponseInputContentPart, ResponseInputItem,
    ResponseInputReasoning, ResponseInputRole, ResponseItemStatus, ResponseMessageContent,
    ResponseObject, ResponseTextConfig, ResponseTextFormat, ResponseToolChoice,
    ResponseToolChoiceObject, ResponseTruncation, ResponseUsage, ResponsesInput,
    ResponsesReasoning, ResponsesRequest, ResponsesResponse, ResponsesTool, ServiceTier,
};
use super::validate;
use crate::error::{ApiError, bail_invalid_request, chat_request_error};
use crate::lora::LoraModelResolution;
use crate::routes::openai::utils::resolve_generation_prompt_truncation;
use crate::routes::openai::utils::structured_outputs::{
    JsonSchemaFormat, ResponseFormat, convert_from_response_format,
};
use crate::routes::openai::utils::types::{
    FunctionChoice, ToolChoiceValue, ToolReference, VllmXargs,
};
use crate::utils::{
    ResolvedRequestContext, convert_logit_bias, merge_ec_transfer_params, merge_kv_transfer_params,
    resolve_session_id, strip_billing_header_line, strip_system_billing_headers,
};

/// Response payload metadata echoed back on the final response object and
/// carried by lifecycle streaming events.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResponseMeta {
    pub model: String,
    pub instructions: Option<String>,
    /// Request fields echoed back unchanged.
    pub echo: ResponseEchoFields,
    pub tools: Vec<ResponsesTool>,
    pub tool_choice: ResponseToolChoice,
    pub parallel_tool_calls: bool,
    pub previous_response_id: Option<String>,
    pub reasoning: Option<ResponsesReasoning>,
    pub service_tier: ServiceTier,
    pub top_logprobs: i32,
    pub text: Option<ResponseTextConfig>,
    pub truncation: ResponseTruncation,
}

/// Lowered responses request plus the response metadata carried by every SSE
/// lifecycle event.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PreparedResponsesRequest {
    pub request_id: String,
    pub meta: ResponseMeta,
    /// Whether reasoning items appear in the output.
    pub include_reasoning: bool,
    /// The ranked candidates per sampled token of the answer's `output_text`
    /// parts, when `include` selects their logprobs.
    pub output_text_top_logprobs: Option<usize>,
    /// Maps called tool names back to namespaced functions in the output.
    pub tool_names: ResponsesToolNames,
    pub chat_request: ChatRequest,
}

/// Validate and lower one Responses API request into the internal chat
/// format.
pub(crate) fn prepare_responses_request(
    request: ResponsesRequest,
    lora_resolution: &LoraModelResolution,
    ctx: ResolvedRequestContext,
) -> Result<PreparedResponsesRequest, ApiError> {
    lora_resolution.model_names.check(request.model.as_deref())?;
    validate::validate_request(&request)?;

    let request_id = ctx.request_id.clone();

    let ResponsesRequest {
        model: _,
        mut input,
        instructions,
        mut tools,
        tool_choice,
        parallel_tool_calls,
        max_output_tokens,
        echo,
        previous_response_id,
        previous_input_messages: _,
        prompt: _,
        reasoning,
        include_reasoning,
        service_tier,
        background: _,
        stream,
        temperature,
        watermarking,
        top_p,
        top_k,
        min_p,
        top_logprobs,
        text,
        truncation,
        include,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        seed,
        stop,
        ignore_eos,
        skip_special_tokens,
        spaces_between_special_tokens: _,
        include_stop_str_in_output,
        min_tokens,
        logit_bias,
        stop_token_ids,
        thinking_token_budget,
        request_id: _,
        session_id,
        priority,
        cache_salt,
        chat_template_kwargs,
        media_io_kwargs: _,
        mm_processor_kwargs: _,
        enable_response_messages: _,
        structured_outputs,
        kv_transfer_params,
        ec_transfer_params,
        vllm_xargs,
    } = request;

    let response_model = lora_resolution.response_model();

    hoist_additional_tools(&mut input, &mut tools);
    let (converted_tools, mut tool_names) = ResponsesToolNames::convert(&tools);
    let ConvertedInput {
        mut messages,
        continue_final,
        loaded_tools,
        additional_tools,
    } = convert_input(&instructions, input, &mut tool_names, &converted_tools)?;
    let generation_prompt_mode = if continue_final {
        GenerationPromptMode::ContinueFinalAssistant
    } else {
        GenerationPromptMode::StartNewAssistant
    };

    let requested_tool_choice = normalize_tool_choice(
        tool_choice,
        tools.iter().chain(&loaded_tools),
        &tool_names,
        converted_tools.is_empty() && loaded_tools.is_empty(),
    )?;
    let converted_tools = place_additional_tools(&mut messages, converted_tools, additional_tools);
    let tool_context = ResolvedToolContext::new(
        &messages,
        converted_tools,
        requested_tool_choice,
        parallel_tool_calls.unwrap_or(true),
    )
    .map_err(|error| chat_request_error("failed to resolve request tools", error))?;

    let tool_choice_echo = echo_tool_choice(&tool_context);

    let reasoning_effort = reasoning.as_ref().and_then(|reasoning| reasoning.effort);

    // Map the flat Responses `text.format` shape onto the nested
    // chat-completions `response_format` shape before conversion.
    let response_format =
        text.as_ref().and_then(|text| text.format.as_ref()).map(|format| match format {
            ResponseTextFormat::Text => ResponseFormat::Text,
            ResponseTextFormat::JsonObject => ResponseFormat::JsonObject,
            ResponseTextFormat::JsonSchema {
                name,
                description,
                schema,
                strict,
            } => ResponseFormat::JsonSchema {
                json_schema: JsonSchemaFormat {
                    name: name.clone(),
                    description: description.clone(),
                    schema: schema.clone(),
                    strict: *strict,
                },
            },
        });
    if structured_outputs.is_some() && response_format.is_some() {
        bail_invalid_request!(
            param = "structured_outputs",
            "Cannot specify both structured_outputs and text.format"
        );
    }
    let structured_outputs =
        convert_from_response_format(response_format.as_ref(), &structured_outputs)?;
    let response_format_value = response_format
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|error| {
            ApiError::invalid_request(
                format!("failed to serialize text.format: {error}"),
                Some("text"),
            )
        })?;

    let session_id = resolve_session_id(
        &ctx,
        session_id.as_deref(),
        vllm_xargs.as_ref().map(VllmXargs::as_map),
    );
    let truncation = truncation.unwrap_or_default();
    let prompt_truncation = response_prompt_truncation(truncation)?;

    // Validated to 0–20. The engine scores tokens only for a selected part,
    // which is always visible: `include_reasoning` hides reasoning only.
    let top_logprobs = top_logprobs.unwrap_or(0);
    let output_text_logprobs = include
        .iter()
        .flatten()
        .any(|value| *value == ResponseInclude::OutputTextLogprobs);

    let chat_request = ChatRequest {
        request_id: request_id.clone(),
        messages,
        sampling_params: SamplingParams {
            temperature,
            watermarking,
            top_p,
            top_k,
            seed,
            max_tokens: max_output_tokens,
            min_tokens,
            thinking_token_budget,
            logprobs: output_text_logprobs.then_some(top_logprobs),
            prompt_logprobs: None,
            prompt_logprob_token_ids: None,
            prompt_logprob_start: None,
            min_p,
            frequency_penalty,
            presence_penalty,
            repetition_penalty,
            repetition_detection: None,
            stop_token_ids,
            ignore_eos,
            logit_bias: convert_logit_bias(logit_bias)?,
            allowed_token_ids: None,
            bad_words: None,
            logprob_token_ids: None,
            structured_outputs,
            skip_reading_prefix_cache: None,
            vllm_xargs: merge_kv_transfer_params(
                merge_ec_transfer_params(
                    vllm_xargs.map(VllmXargs::into_inner),
                    ec_transfer_params.as_ref(),
                ),
                kv_transfer_params.as_ref(),
            ),
            ..SamplingParams::default()
        },
        chat_options: ChatOptions {
            generation_prompt_mode,
            chat_template: None,
            reasoning_effort: reasoning_effort.map(|effort| effort.as_str().into()),
            response_format: response_format_value,
            template_kwargs: chat_template_kwargs.unwrap_or_default(),
        },
        tool_context,
        decode_options: TextDecodeOptions {
            skip_special_tokens,
            include_stop_str_in_output,
            stop_strings: stop.map(|stop| stop.into_vec()),
            min_tokens: min_tokens.unwrap_or(0),
            detokenize: true,
        },
        intermediate: stream.unwrap_or(false),
        prompt_truncation,
        priority: ctx.priority.or(priority).unwrap_or(0),
        documents: None,
        cache_salt,
        add_special_tokens: false,
        data_parallel_rank: ctx.data_parallel_rank,
        session_id,
        lora_request: lora_resolution.lora_request.clone(),
        return_prompt_text: false,
        attach_logprobs_to_blocks: output_text_logprobs,
        // The `phase` of output messages labels commentary.
        label_commentary: true,
    };

    let meta = ResponseMeta {
        model: response_model,
        instructions,
        echo,
        tools,
        tool_choice: tool_choice_echo,
        parallel_tool_calls: parallel_tool_calls.unwrap_or(true),
        previous_response_id,
        reasoning,
        service_tier: service_tier.unwrap_or_default(),
        top_logprobs,
        text,
        truncation,
    };

    Ok(PreparedResponsesRequest {
        request_id,
        meta,
        include_reasoning,
        output_text_top_logprobs: output_text_logprobs.then_some(top_logprobs as usize),
        tool_names,
        chat_request,
    })
}

/// Map Responses API truncation onto the shared chat prompt policy.
///
/// `auto` keeps the newest `max_model_len - 1` prompt tokens, as
/// `truncate_prompt_tokens=-1` does in the Python Responses frontend; the
/// output-token limit is then clamped to the remaining context.
fn response_prompt_truncation(
    truncation: ResponseTruncation,
) -> Result<Option<vllm_text::PromptTruncation>, ApiError> {
    if truncation == ResponseTruncation::Disabled {
        return Ok(None);
    }

    resolve_generation_prompt_truncation(Some(-1), None).map_err(|error| {
        ApiError::invalid_request(
            format!("invalid automatic prompt truncation: {error}"),
            Some("truncation"),
        )
    })
}

/// Resolve the requested tool choice, mirroring the Python
/// `check_tool_usage` validator: without tools, `auto` is normalized to
/// `none` and named function choices are errors; with tools, named choices
/// must exist and resolve to the name the model sees (see
/// [`ResponsesToolNames::resolve_choice`]).
fn normalize_tool_choice<'a>(
    tool_choice: Option<ResponseToolChoice>,
    tools: impl IntoIterator<Item = &'a ResponsesTool> + Clone,
    tool_names: &ResponsesToolNames,
    tools_empty: bool,
) -> Result<Option<ChatToolChoice>, ApiError> {
    let Some(tool_choice) = tool_choice else {
        return Ok(None);
    };
    Ok(Some(match tool_choice {
        ResponseToolChoice::Value(ToolChoiceValue::None) => ChatToolChoice::None,
        ResponseToolChoice::Value(ToolChoiceValue::Auto) => ChatToolChoice::Auto,
        ResponseToolChoice::Value(ToolChoiceValue::Required) => ChatToolChoice::Required,
        ResponseToolChoice::Object(ResponseToolChoiceObject::Function(FunctionChoice { name })) => {
            if tools_empty {
                bail_invalid_request!(
                    param = "tool_choice",
                    "Tool choice 'function' not found in 'tools' parameter."
                );
            }
            ChatToolChoice::Function {
                name: tool_names.resolve_choice(name, tools)?,
            }
        }
        ResponseToolChoice::Object(ResponseToolChoiceObject::AllowedTools {
            mode,
            tools: allowed,
        }) => ChatToolChoice::AllowedTools {
            mode,
            names: allowed
                .into_iter()
                .map(|tool| match tool {
                    ToolReference::Function { name } => {
                        tool_names.resolve_choice(name, tools.clone())
                    }
                    tool => bail_invalid_request!(
                        param = "tool_choice",
                        "allowed_tools tool `{}` is not supported; only function tools are.",
                        tool.identifier()
                    ),
                })
                .collect::<Result<_, _>>()?,
        },
    }))
}

/// Echoed tool choice in the response, after resolution: without tools the
/// resolved choice is always `none` (Python parity).
fn echo_tool_choice(tool_context: &ResolvedToolContext) -> ResponseToolChoice {
    match &tool_context.tool_choice {
        ChatToolChoice::None => ResponseToolChoice::Value(ToolChoiceValue::None),
        ChatToolChoice::Auto => ResponseToolChoice::Value(ToolChoiceValue::Auto),
        ChatToolChoice::Required => ResponseToolChoice::Value(ToolChoiceValue::Required),
        ChatToolChoice::Function { name } => {
            ResponseToolChoice::Object(ResponseToolChoiceObject::Function(FunctionChoice {
                name: name.clone(),
            }))
        }
        ChatToolChoice::AllowedTools { mode, names } => {
            ResponseToolChoice::Object(ResponseToolChoiceObject::AllowedTools {
                mode: *mode,
                tools: names
                    .iter()
                    .map(|name| ToolReference::Function { name: name.clone() })
                    .collect(),
            })
        }
    }
}

/// The request input converted into chat messages.
struct ConvertedInput {
    messages: Vec<ChatMessage>,
    /// Whether generation should continue the final assistant message
    /// (Anthropic-style partial completion), mirroring
    /// `should_continue_final_message` in the Python frontend.
    continue_final: bool,
    /// The tools `tool_search_output` items loaded, in input order.
    loaded_tools: Vec<ResponsesTool>,
    /// The tools of each `additional_tools` item, with the index of the empty
    /// developer message that stands at its position.
    additional_tools: Vec<(usize, Vec<ResponsesTool>)>,
}

/// Convert the request input into chat messages.
///
/// The names of the tools that `tool_search_output` items load are recorded
/// in `tool_names`; `declared` are the request's tools as the model sees
/// them.
fn convert_input(
    instructions: &Option<String>,
    input: ResponsesInput,
    tool_names: &mut ResponsesToolNames,
    declared: &[ChatTool],
) -> Result<ConvertedInput, ApiError> {
    let mut messages = Vec::new();
    let instructions = instructions
        .as_deref()
        .filter(|text| !text.is_empty())
        .map(strip_billing_header);

    let items = match input {
        ResponsesInput::Text(text) => {
            if let Some(instructions) = instructions {
                messages.push(ChatMessage::system(system_content(instructions)));
            }
            messages.push(ChatMessage::user(text));
            return Ok(ConvertedInput {
                messages,
                continue_final: false,
                loaded_tools: Vec::new(),
                additional_tools: Vec::new(),
            });
        }
        ResponsesInput::Items(items) => items,
    };

    let continue_final = should_continue_final_message(&items);

    let mut items = items.into_iter().peekable();
    if let Some(instructions) = instructions {
        // Merge the system items that directly follow `instructions`, as the Python
        // frontend does: chat templates such as Qwen3.5's reject a second system message.
        // Each piece loses its billing header before the join, since only the
        // start of a system text is checked for it.
        let mut texts = vec![instructions];
        while let Some(text) = items.peek().and_then(system_message_text) {
            texts.push(text);
            items.next();
        }
        texts.retain(|text| !text.is_empty());
        messages.push(ChatMessage::system(system_content(texts.join("\n\n"))));
    }

    let mut assistant = AssistantTurn::default();
    let mut tool_search_call_ids = ToolSearchCallIds::new(&items);
    let mut loaded_tools = Vec::new();
    let mut additional_tools = Vec::new();
    for item in items {
        match item {
            ResponseInputItem::Message(message) => match message.role {
                role @ (ResponseInputRole::System
                | ResponseInputRole::Developer
                | ResponseInputRole::User) => {
                    assistant.flush(&mut messages);
                    let mut content = convert_content_parts(message.content)?;
                    messages.push(match role {
                        ResponseInputRole::System => {
                            strip_system_billing_headers(&mut content);
                            ChatMessage::system(content)
                        }
                        ResponseInputRole::Developer => ChatMessage::developer(content),
                        _ => ChatMessage::user(content),
                    });
                }
                ResponseInputRole::Assistant => {
                    let blocks = assistant_text_blocks(message.content, message.phase)?;
                    assistant.push_text(&mut messages, blocks, message.phase);
                }
            },
            ResponseInputItem::FunctionCall(call) => {
                let name = match &call.namespace {
                    Some(namespace) => ToolIdentity {
                        namespace: Some(namespace),
                        name: &call.name,
                    }
                    .flat_name()
                    .into_owned(),
                    None => call.name,
                };
                assistant.push_block(AssistantContentBlock::ToolCall(AssistantToolCall {
                    id: call.call_id,
                    name,
                    arguments: call.arguments,
                }));
            }
            ResponseInputItem::FunctionCallOutput(output) => {
                assistant.flush(&mut messages);
                messages.push(ChatMessage::tool_response(
                    output.output.into_text_content()?,
                    output.call_id,
                ));
            }
            ResponseInputItem::ToolSearchCall(call) => {
                let arguments = match call.arguments {
                    Value::String(arguments) => arguments,
                    arguments => arguments.to_string(),
                };
                assistant.push_block(AssistantContentBlock::ToolCall(AssistantToolCall {
                    id: tool_search_call_ids.call(call.call_id, call.id),
                    name: TOOL_SEARCH_NAME.to_string(),
                    arguments,
                }));
            }
            ResponseInputItem::ToolSearchOutput(output) => {
                assistant.flush(&mut messages);
                // The result shows the model a reference to each loaded tool;
                // the renderer decides how to write them.
                let tools = tool_names.load(&output.tools, declared)?;
                let references = tools
                    .iter()
                    .map(|tool| ChatContentPart::tool_reference(&tool.name))
                    .collect_vec();
                messages.push(ChatMessage::ToolResponse {
                    content: ChatContent::Parts(references),
                    tool_call_id: tool_search_call_ids.output(output.call_id, output.id),
                    tools: Some(tools),
                });
                loaded_tools.extend(output.tools);
            }
            ResponseInputItem::Reasoning(reasoning) => {
                if reasoning.encrypted_content.is_some() {
                    bail_invalid_request!(
                        param = "input",
                        "Encrypted reasoning content is not supported by this frontend."
                    );
                }
                let text = reasoning_content_string(&reasoning);
                if !text.is_empty() {
                    assistant.push_reasoning(&mut messages, text);
                }
            }
            ResponseInputItem::AgentMessage(message) => {
                assistant.flush(&mut messages);
                let content = agent_message_content(message)?;
                messages.push(ChatMessage::user(convert_content_parts(content)?));
            }
            ResponseInputItem::AdditionalTools(item) => {
                assistant.flush(&mut messages);
                additional_tools.push((messages.len(), item.tools));
                messages.push(ChatMessage::developer(""));
            }
            ResponseInputItem::ItemReference {} => {
                bail_invalid_request!(
                    param = "input",
                    "item_reference input items require the Responses API store, which is \
                     not supported by this frontend."
                );
            }
        }
    }
    assistant.flush(&mut messages);
    if messages.is_empty() {
        bail_invalid_request!(param = "input", "input must contain at least one message");
    }
    if continue_final && !matches!(messages.last(), Some(ChatMessage::Assistant { .. })) {
        bail_invalid_request!(
            param = "input",
            "continuing a final assistant item requires non-empty assistant content"
        );
    }

    Ok(ConvertedInput {
        messages,
        continue_final,
        loaded_tools,
        additional_tools,
    })
}

/// The text of a system message item whose parts are all text parts, or `None`.
fn system_message_text(item: &ResponseInputItem) -> Option<String> {
    let ResponseInputItem::Message(message) = item else {
        return None;
    };
    if message.role != ResponseInputRole::System {
        return None;
    }
    match &message.content {
        ResponseMessageContent::Text(text) => Some(strip_billing_header(text)),
        ResponseMessageContent::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                ResponseInputContentPart::InputText { text }
                | ResponseInputContentPart::OutputText { text, .. } => Some(text),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .map(|texts| {
                // A part that held only the header leaves no line, as in
                // `strip_system_billing_headers`.
                texts
                    .into_iter()
                    .filter_map(|text| {
                        let stripped = strip_billing_header(text);
                        (text.is_empty() || !stripped.is_empty()).then_some(stripped)
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            }),
    }
}

/// `text` without Claude Code's billing header line.
fn strip_billing_header(text: &str) -> String {
    let mut text = text.to_owned();
    strip_billing_header_line(&mut text);
    text
}

/// System content for merged text; nothing left after the billing header is
/// stripped gives no parts, as `strip_system_billing_headers` does.
fn system_content(text: String) -> ChatContent {
    if text.is_empty() {
        ChatContent::Parts(Vec::new())
    } else {
        ChatContent::Text(text)
    }
}

/// Convert message content into internal chat content.
fn convert_content_parts(content: ResponseMessageContent) -> Result<ChatContent, ApiError> {
    match content {
        ResponseMessageContent::Text(text) => Ok(ChatContent::Text(text)),
        ResponseMessageContent::Parts(parts) => {
            let mut converted = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    ResponseInputContentPart::InputText { text }
                    | ResponseInputContentPart::OutputText { text, .. } => {
                        converted.push(ChatContentPart::text(text));
                    }
                    ResponseInputContentPart::Refusal { refusal } => {
                        // Refusals carry refusable-answer text only; keep it
                        // so templates still see the turn.
                        converted.push(ChatContentPart::text(refusal));
                    }
                    ResponseInputContentPart::InputImage {
                        image_url,
                        detail,
                        file_id,
                    } => {
                        if file_id.is_some() {
                            bail_invalid_request!(
                                param = "input",
                                "input_image parts with file_id are not supported; pass \
                                 an image_url instead."
                            );
                        }
                        let Some(image_url) = image_url else {
                            bail_invalid_request!(
                                param = "input",
                                "input_image parts require 'image_url'."
                            );
                        };
                        converted.push(ChatContentPart::ImageUrl {
                            image_url,
                            detail: detail.map(Into::into),
                            uuid: None,
                        });
                    }
                    ResponseInputContentPart::InputAudio { input_audio } => {
                        converted.push(ChatContentPart::InputAudio {
                            data: input_audio.data,
                            format: Some(input_audio.format),
                            uuid: None,
                        });
                    }
                    ResponseInputContentPart::InputFile { .. } => {
                        bail_invalid_request!(
                            param = "input",
                            "input_file parts are not supported by this frontend."
                        );
                    }
                }
            }
            Ok(ChatContent::Parts(converted))
        }
    }
}

/// The user message content of an `agent_message` item, as Python's
/// `_agent_message_to_user_message`: adjacent text parts are joined, so
/// renderers that give each part its own turn do not split the message.
fn agent_message_content(
    message: ResponseInputAgentMessage,
) -> Result<ResponseMessageContent, ApiError> {
    let mut parts = Vec::new();
    let mut text = None::<String>;
    for part in message.content {
        let part_text = match part {
            AgentMessageContentPart::EncryptedContent { encrypted_content } => encrypted_content,
            AgentMessageContentPart::Part(ResponseInputContentPart::InputText { text }) => text,
            AgentMessageContentPart::Part(image @ ResponseInputContentPart::InputImage { .. }) => {
                parts.extend(text.take().map(|text| ResponseInputContentPart::InputText { text }));
                parts.push(image);
                continue;
            }
            AgentMessageContentPart::Part(part) => bail_invalid_request!(
                param = "input",
                "Unsupported content part '{}' in agent_message input item",
                part_type_name(&part)
            ),
        };
        text.get_or_insert_default().push_str(&part_text);
    }
    parts.extend(text.map(|text| ResponseInputContentPart::InputText { text }));
    Ok(ResponseMessageContent::Parts(parts))
}

/// Fills in the `call_id`s that `tool_search_call` and `tool_search_output`
/// items may omit, as Python does, so replayed calls and their results pair
/// up: a call without one uses its `id`, or a new ID, and an output without
/// one answers the oldest call that no output names and no earlier output
/// answered.
struct ToolSearchCallIds {
    /// The `call_id`s that outputs name.
    answered: HashSet<String>,
    /// Calls no output answered yet, oldest first.
    pending: VecDeque<String>,
}

impl ToolSearchCallIds {
    fn new(items: &[ResponseInputItem]) -> Self {
        let answered = items
            .iter()
            .filter_map(|item| match item {
                ResponseInputItem::ToolSearchOutput(output) => output.call_id.clone(),
                _ => None,
            })
            .collect();
        Self {
            answered,
            pending: VecDeque::new(),
        }
    }

    /// The `call_id` of a `tool_search_call` item.
    fn call(&mut self, call_id: Option<String>, id: Option<String>) -> String {
        let call_id = call_id.or(id).unwrap_or_else(|| format!("tsc_{}", Uuid::new_v4().simple()));
        if !self.answered.contains(&call_id) {
            self.pending.push_back(call_id.clone());
        }
        call_id
    }

    /// The `call_id` of a `tool_search_output` item.
    fn output(&mut self, call_id: Option<String>, id: Option<String>) -> String {
        call_id
            .or_else(|| self.pending.pop_front())
            .or(id)
            .unwrap_or_else(|| format!("tso_{}", Uuid::new_v4().simple()))
    }
}

/// Accumulates content blocks across consecutive input items belonging to one
/// assistant turn, flushing at turn boundaries.
///
/// Merging rules mirror `_construct_message_from_response_item` in the Python
/// frontend: a text item starts a new assistant turn when the pending turn
/// already has visible text, a reasoning item starts a new turn when the
/// pending turn already has reasoning, and function calls always merge.
///
/// Text that carries a `phase` adds three rules, so that it keeps its place
/// among the items around it: such text starts a new turn when the pending turn
/// already has a function call, a reasoning item after it starts a new turn,
/// and a `final_answer` item ends its turn. Every turn holds the text of at
/// most one item, and so of one phase.
#[derive(Default)]
struct AssistantTurn {
    blocks: Vec<AssistantContentBlock>,
}

impl AssistantTurn {
    /// Push the text blocks of one assistant message item of `phase`.
    fn push_text(
        &mut self,
        messages: &mut Vec<ChatMessage>,
        blocks: Vec<AssistantContentBlock>,
        phase: Option<Phase>,
    ) {
        if self.blocks.iter().any(|block| match block {
            AssistantContentBlock::Text { .. } => true,
            AssistantContentBlock::ToolCall(_) => phase.is_some(),
            AssistantContentBlock::Reasoning { .. } => false,
        }) {
            self.flush(messages);
        }
        self.blocks.extend(blocks);
        if phase == Some(Phase::FinalAnswer) {
            self.flush(messages);
        }
    }

    fn push_reasoning(&mut self, messages: &mut Vec<ChatMessage>, text: String) {
        if self.blocks.iter().any(|block| {
            matches!(
                block,
                AssistantContentBlock::Reasoning { .. }
                    | AssistantContentBlock::Text { phase: Some(_), .. }
            )
        }) {
            self.flush(messages);
        }
        self.push_block(AssistantContentBlock::Reasoning { text });
    }

    fn push_block(&mut self, block: AssistantContentBlock) {
        self.blocks.push(block);
    }

    /// Flush the pending assistant turn into the message list if non-empty.
    fn flush(&mut self, messages: &mut Vec<ChatMessage>) {
        if self.blocks.is_empty() {
            return;
        }
        messages.push(ChatMessage::assistant_blocks(std::mem::take(
            &mut self.blocks,
        )));
    }
}

/// Extract the reasoning text from one reasoning input item, mirroring the
/// Python converter: prefer full `content`, fall back to the first summary
/// text with a warning.
fn reasoning_content_string(reasoning: &ResponseInputReasoning) -> String {
    if let Some(content) = &reasoning.content
        && let Some(first) = content.first()
    {
        return first.text().to_string();
    }
    if let Some(summary) = &reasoning.summary
        && let Some(first) = summary.first()
    {
        warn!(
            item_id = reasoning.id.as_deref().unwrap_or_default(),
            "Using summary text as reasoning content; use content instead"
        );
        return first.text().to_string();
    }
    String::new()
}

/// Lower the content of an assistant message item of `phase` into one text
/// block per part, as chat completions does, so the renderer joins them.
/// Python's converter keeps only the first part.
fn assistant_text_blocks(
    content: ResponseMessageContent,
    phase: Option<Phase>,
) -> Result<Vec<AssistantContentBlock>, ApiError> {
    let texts = match content {
        ResponseMessageContent::Text(text) => vec![text],
        ResponseMessageContent::Parts(parts) => parts
            .into_iter()
            .map(|part| -> Result<String, ApiError> {
                match part {
                    ResponseInputContentPart::InputText { text }
                    | ResponseInputContentPart::OutputText { text, .. }
                    // Refusals are answer text; keep them so templates still see the turn.
                    | ResponseInputContentPart::Refusal { refusal: text } => Ok(text),
                    other => bail_invalid_request!(
                        param = "input",
                        "assistant input items only support text content; got part type '{}'",
                        part_type_name(&other)
                    ),
                }
            })
            .try_collect()?,
    };
    // An item with no parts still makes an assistant turn, as before.
    if texts.is_empty() {
        return Ok(vec![AssistantContentBlock::Text {
            text: String::new(),
            phase,
        }]);
    }
    Ok(texts
        .into_iter()
        .map(|text| AssistantContentBlock::Text { text, phase })
        .collect())
}

impl ResponseMessageContent {
    /// Lower `function_call_output` content, keeping its text parts so the
    /// renderer joins them as for a chat tool message; non-text parts are
    /// rejected (tool outputs support text only in this frontend).
    fn into_text_content(self) -> Result<ChatContent, ApiError> {
        match self {
            Self::Text(text) => Ok(ChatContent::Text(text)),
            Self::Parts(parts) => parts
                .into_iter()
                .map(|part| -> Result<ChatContentPart, ApiError> {
                    match part {
                        ResponseInputContentPart::InputText { text }
                        | ResponseInputContentPart::OutputText { text, .. } => {
                            Ok(ChatContentPart::text(text))
                        }
                        other => bail_invalid_request!(
                            param = "input",
                            "function_call_output only supports text content parts; got part type \
                         '{}'",
                            part_type_name(&other)
                        ),
                    }
                })
                .try_collect()
                .map(ChatContent::Parts),
        }
    }
}

/// Build the `usage` block of a completed response.
pub(crate) fn build_usage(usage: &vllm_chat::ChatTokenUsage) -> ResponseUsage {
    ResponseUsage {
        input_tokens: usage.prompt_token_count,
        input_tokens_details: InputTokensDetails {
            cached_tokens: usage.prompt_cache_usage.cached_token_count,
            cache_write_tokens: usage.prompt_cache_usage.cache_creation_token_count,
            input_tokens_per_turn: vec![],
            cached_tokens_per_turn: vec![],
        },
        output_tokens: usage.output_token_count,
        output_tokens_details: OutputTokensDetails {
            reasoning_tokens: usage.reasoning_tokens,
            tool_output_tokens: 0,
            output_tokens_per_turn: vec![],
            tool_output_tokens_per_turn: vec![],
        },
        total_tokens: usage.prompt_token_count + usage.output_token_count,
    }
}

/// Build the in-progress response object of one request. The lifecycle
/// events and the final response all start from it.
pub(crate) fn build_response(
    ResponseMeta {
        model,
        instructions,
        echo,
        tools,
        tool_choice,
        parallel_tool_calls,
        previous_response_id,
        reasoning,
        service_tier,
        top_logprobs,
        text,
        truncation,
    }: ResponseMeta,
    sampling: EffectiveSampling,
    request_id: String,
    created_at: u64,
) -> ResponsesResponse {
    ResponsesResponse {
        id: request_id,
        object: ResponseObject,
        created_at,
        status: ResponseItemStatus::InProgress,
        error: None,
        background: false,
        incomplete_details: None,
        instructions,
        max_output_tokens: sampling.max_tokens,
        echo,
        model,
        output: vec![],
        parallel_tool_calls,
        previous_response_id,
        prompt: None,
        reasoning,
        service_tier,
        temperature: sampling.temperature,
        text,
        tool_choice,
        tools,
        top_p: sampling.top_p,
        top_logprobs,
        truncation,
        usage: None,
        metrics: None,
        presence_penalty: sampling.presence_penalty,
        frequency_penalty: sampling.frequency_penalty,
        kv_transfer_params: None,
        ec_transfer_params: None,
    }
}

/// Return the wire `type` name of one input content part for error messages.
fn part_type_name(part: &ResponseInputContentPart) -> &'static str {
    match part {
        ResponseInputContentPart::InputText { .. } => "input_text",
        ResponseInputContentPart::InputImage { .. } => "input_image",
        ResponseInputContentPart::InputAudio { .. } => "input_audio",
        ResponseInputContentPart::InputFile { .. } => "input_file",
        ResponseInputContentPart::OutputText { .. } => "output_text",
        ResponseInputContentPart::Refusal { .. } => "refusal",
    }
}

/// Determine whether the final input item is a partial assistant message or
/// reasoning item that generation should continue.
///
/// Mirrors `should_continue_final_message` in the Python frontend.
fn should_continue_final_message(items: &[ResponseInputItem]) -> bool {
    let partial = |status: Option<ResponseItemStatus>| {
        matches!(
            status,
            Some(ResponseItemStatus::InProgress | ResponseItemStatus::Incomplete)
        )
    };
    match items.last() {
        Some(ResponseInputItem::Reasoning(reasoning)) => partial(reasoning.status),
        Some(ResponseInputItem::Message(message)) => {
            message.role == ResponseInputRole::Assistant && partial(message.status)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use expect_test::expect;
    use serde_json::{Value, json};
    use vllm_chat::{
        AllowedToolsMode, AssistantMessageExt as _, ChatRenderer as _, ChatTokenUsage, ChatTool,
        InputAudioFormat, KimiK3ChatRenderer, KimiK3Variant,
    };
    use vllm_llm::TokenUsage;
    use vllm_text::Prompt;
    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::*;
    use crate::model_names::ServedModelNames;

    #[test]
    fn responses_function_tool_defaults_parameters_to_null() {
        let Ok(ResponsesTool::Function(function)) = serde_json::from_value(json!({
            "type": "function",
            "name": "lookup",
        })) else {
            panic!("deserialize function tool");
        };

        assert_eq!(ChatTool::from(function).parameters, Value::Null);
    }

    #[test]
    fn namespace_tools_reach_the_model_by_their_flat_names() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {"role": "user", "content": "Who is Ada?"},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_contact",
                    "namespace": "crm",
                    "arguments": "{\"name\":\"Ada\"}"
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "found"}
            ],
            "tools": [{
                "type": "namespace",
                "name": "crm",
                "description": "CRM tools.",
                "tools": [{"type": "function", "name": "get_contact"}]
            }],
            "tool_choice": {"type": "function", "name": "get_contact"}
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let prepared = prepare_responses_request(request, &served, Default::default())
            .expect("prepare request");

        let tool_context = &prepared.chat_request.tool_context;
        let names = tool_context.initial_tools().iter().map(|tool| tool.name.as_str());
        assert_eq!(names.collect::<Vec<_>>(), ["crm__get_contact"]);
        let flat_choice = ChatToolChoice::Function {
            name: "crm__get_contact".to_string(),
        };
        assert_eq!(tool_context.tool_choice, flat_choice);
        assert_eq!(
            prepared.meta.tool_choice,
            ResponseToolChoice::Object(ResponseToolChoiceObject::Function(FunctionChoice {
                name: "crm__get_contact".to_string(),
            }))
        );
        let ChatMessage::Assistant { content } = &prepared.chat_request.messages[1] else {
            panic!("assistant turn: {:?}", prepared.chat_request.messages);
        };
        assert!(
            matches!(
                content.as_slice(),
                [AssistantContentBlock::ToolCall(call)] if call.name == "crm__get_contact"
            ),
            "{content:?}"
        );
    }

    /// Allowed function names resolve like a named choice, the tools all stay
    /// in the prompt, and the resolved choice is echoed.
    #[test]
    fn allowed_tools_choice_resolves_names_and_keeps_every_tool() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": "Who is Ada?",
            "tools": [
                {"type": "function", "name": "get_weather"},
                {
                    "type": "namespace",
                    "name": "crm",
                    "description": "CRM tools.",
                    "tools": [{"type": "function", "name": "get_contact"}]
                }
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "get_contact"}]
            }
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let prepared = prepare_responses_request(request, &served, Default::default())
            .expect("prepare request");

        let tool_context = &prepared.chat_request.tool_context;
        let names = tool_context.initial_tools().iter().map(|tool| tool.name.as_str());
        assert_eq!(
            names.collect::<Vec<_>>(),
            ["get_weather", "crm__get_contact"]
        );
        assert_eq!(
            tool_context.tool_choice,
            ChatToolChoice::AllowedTools {
                mode: AllowedToolsMode::Required,
                names: vec!["crm__get_contact".to_string()],
            }
        );
        expect![[r#"{"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"crm__get_contact"}]}"#]].assert_eq(&serde_json::to_string(&prepared.meta.tool_choice).unwrap());
    }

    #[test]
    fn allowed_tools_choice_rejects_unsupported_tool_types() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": "hi",
            "tools": [{"type": "function", "name": "get_weather"}],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "mcp", "server_label": "deepwiki"}]
            }
        }))
        .expect("deserialize request");
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };

        let Err(error) = prepare_responses_request(request, &served, Default::default()) else {
            panic!("mcp tools are not supported");
        };
        expect![[r#"
            InvalidRequest {
                message: "allowed_tools tool `mcp:deepwiki` is not supported; only function tools are.",
                param: Some(
                    "tool_choice",
                ),
            }
        "#]].assert_debug_eq(&error);
    }

    #[test]
    fn additional_tools_items_reach_the_model_like_tools() {
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };
        let prepare = |tool_choice: Option<Value>| {
            let mut request = json!({
                "input": [
                    {
                        "type": "additional_tools",
                        "role": "developer",
                        "tools": [{
                            "type": "namespace",
                            "name": "clock",
                            "description": "",
                            "tools": [{"type": "function", "name": "sleep"}]
                        }]
                    },
                    {"role": "user", "content": "hi"}
                ],
            });
            if let Some(tool_choice) = tool_choice {
                request["tool_choice"] = tool_choice;
            }
            let request = serde_json::from_value(request).expect("deserialize request");
            prepare_responses_request(request, &served, Default::default())
                .expect("prepare request")
        };

        let prepared = prepare(None);
        assert_eq!(prepared.chat_request.messages, [ChatMessage::user("hi")]);
        let tool_context = &prepared.chat_request.tool_context;
        let names = tool_context.initial_tools().iter().map(|tool| tool.name.as_str());
        assert_eq!(names.collect::<Vec<_>>(), ["clock__sleep"]);
        // Tool choice is resolved against the hoisted tools, or it would
        // become `none` for a request without top-level `tools`.
        assert_eq!(tool_context.tool_choice, ChatToolChoice::Auto);
        assert!(
            matches!(&prepared.meta.tools[..], [ResponsesTool::Namespace(namespace)] if namespace.name == "clock"),
            "{:?}",
            prepared.meta.tools
        );

        let resolved =
            |tool_choice| prepare(Some(tool_choice)).chat_request.tool_context.tool_choice;
        assert_eq!(resolved(json!("required")), ChatToolChoice::Required);
        assert_eq!(
            resolved(json!({"type": "function", "name": "sleep"})),
            ChatToolChoice::Function {
                name: "clock__sleep".to_string()
            }
        );
    }

    /// An `additional_tools` item after the conversation started loads its
    /// functions where it stands, and the response still echoes every
    /// declared tool.
    #[test]
    fn additional_tools_items_in_the_conversation_declare_tools_in_place() {
        let item =
            |tools: Value| json!({"type": "additional_tools", "role": "developer", "tools": tools});
        let weather = |description: &str| json!({"type": "function", "name": "get_weather", "description": description});
        let prepared = prepare_json(json!({
            "input": [
                {"role": "developer", "content": "rules"},
                item(json!([github(&["open_pr"])])),
                {"role": "user", "content": "one"},
                // Declared again by the last item, so nothing is left here.
                item(json!([github(&["close_pr"])])),
                {"role": "user", "content": "two"},
                item(json!([weather("v2"), jira_search(), tool_search_tool()])),
                {"role": "user", "content": "three"},
                item(json!([github(&["close_pr"])])),
            ],
            "tools": [weather("v1")],
            "tool_choice": {"type": "function", "name": "close_pr"},
        }))
        .unwrap();

        let names = |tools: &[ChatTool]| {
            tools
                .iter()
                .map(|tool| match (&tool.description, tool.defer_loading) {
                    (_, Some(true)) => format!("{} (deferred)", tool.name),
                    (Some(description), _) => format!("{} ({description})", tool.name),
                    (None, _) => tool.name.clone(),
                })
                .join(", ")
        };
        let request = &prepared.chat_request;
        let messages = request
            .messages
            .iter()
            .map(|message| match message.declared_tools() {
                Some(tools) => format!("{} [{}]", message.role().as_str(), names(tools)),
                None => message.role().as_str().to_string(),
            })
            .join(", ");
        let echoed = serde_json::to_value(&prepared.meta.tools).unwrap();
        let lines = [
            format!("messages: {messages}"),
            format!(
                "request tools: {}",
                names(request.tool_context.initial_tools())
            ),
            format!("tool choice: {:?}", request.tool_context.tool_choice),
            format!("echoed: {echoed}"),
        ]
        .join("\n");
        expect![[r#"
            messages: developer, user, user, developer [get_weather (v2)], user, developer [github__close_pr]
            request tools: github__open_pr, jira_search (deferred), tool_search (Search for tools that are not loaded yet and load the matching ones.)
            tool choice: Function { name: "github__close_pr" }
            echoed: [{"type":"function","name":"get_weather","description":"v2","parameters":null},{"type":"namespace","name":"github","description":"GitHub","tools":[{"type":"function","name":"open_pr","parameters":{"type":"object"}},{"type":"function","name":"close_pr","parameters":{"type":"object"}}]},{"type":"function","name":"jira_search","description":"Search Jira","parameters":{"type":"object","properties":{}},"defer_loading":true},{"type":"tool_search","execution":"client"}]"#]].assert_eq(&lines);
    }

    /// On a renderer whose format declares tools mid-conversation, an item
    /// that adds functions leaves the prompt before it unchanged: the next
    /// request's Kimi K3 prompt extends the previous one's.
    #[test]
    fn additional_tools_item_keeps_the_prompt_before_it() {
        let item =
            |tools: Value| json!({"type": "additional_tools", "role": "developer", "tools": tools});
        let function = |name: &str| json!({"type": "function", "name": name, "parameters": {"type": "object"}});
        let render = |input: Value| {
            let prepared = prepare_json(json!({"input": input})).unwrap();
            let tokenizer = Arc::new(TestTokenizer::new());
            let prompt =
                KimiK3ChatRenderer::new(tokenizer.clone(), Default::default(), KimiK3Variant::K3)
                    .render(&prepared.chat_request)
                    .expect("Kimi K3 rendering succeeds")
                    .prompt;
            let Prompt::TokenIds(prompt_token_ids) = prompt else {
                panic!("Kimi K3 renders token IDs");
            };
            tokenizer.decode(&prompt_token_ids, false).unwrap()
        };

        let first = render(json!([
            item(json!([function("get_weather")])),
            {"role": "user", "content": "Weather in Paris?"},
        ]));
        let second = render(json!([
            item(json!([function("get_weather")])),
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "It is sunny."},
            item(json!([function("get_time")])),
            {"role": "user", "content": "And the time?"},
        ]));

        let added = second.strip_prefix(&first).expect("the second prompt extends the first");
        expect![[r#"
            <|close|>think<|sep|><|open|>response<|sep|>It is sunny.<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="system" type="tool-declare"<|sep|>## New Tools Available
            The system dynamically extends the toolset via lazy-loading.
            You have access to all existing and extended tools.
            Here are the specs for the extended tools.

            ```json
            [{"function":{"name":"get_time","parameters":{"type":"object"}},"type":"function"}]
            ```<|close|>message<|sep|><|end_of_msg|><|open|>message role="user"<|sep|>And the time?<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>think<|sep|>"#]].assert_eq(added);
    }

    #[test]
    fn usage_preserves_reasoning_and_prompt_cache_token_counts() {
        let usage = build_usage(&ChatTokenUsage {
            engine: TokenUsage {
                prompt_token_count: 5,
                output_token_count: 7,
                prompt_cache_usage: vllm_llm::PromptCacheUsage {
                    cached_token_count: 3,
                    cache_creation_token_count: 4,
                },
            },
            reasoning_tokens: 2,
        });

        assert_eq!(usage.input_tokens_details.cached_tokens, 3);
        assert_eq!(usage.input_tokens_details.cache_write_tokens, 4);
        assert_eq!(usage.output_tokens_details.reasoning_tokens, 2);
        assert_eq!(usage.total_tokens, 12);
    }

    #[test]
    fn auto_truncation_uses_the_shared_input_budget_policy() {
        assert!(response_prompt_truncation(ResponseTruncation::Disabled).unwrap().is_none());
        assert_eq!(
            response_prompt_truncation(ResponseTruncation::Auto).unwrap(),
            Some(vllm_text::PromptTruncation {
                limit: vllm_text::PromptTruncationLimit::InputBudget,
                side: vllm_text::TruncationSide::Left,
            })
        );
    }

    #[test]
    fn text_parts_reach_the_renderer_as_parts() {
        let input = serde_json::from_value(json!([
            {"role": "user", "content": "What is the weather?"},
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Let me check."},
                    {"type": "output_text", "text": "One moment."}
                ]
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": "Sunny"},
                    {"type": "input_text", "text": "25C"}
                ]
            }
        ]))
        .expect("deserialize Responses input");

        let messages = convert_input(&None, input, &mut ResponsesToolNames::default(), &[])
            .expect("convert Responses input")
            .messages;
        assert_eq!(
            messages[1..],
            [
                ChatMessage::assistant_blocks(vec![
                    AssistantContentBlock::Text {
                        text: "Let me check.".to_string(),
                        phase: None,
                    },
                    AssistantContentBlock::Text {
                        text: "One moment.".to_string(),
                        phase: None,
                    },
                    AssistantContentBlock::ToolCall(AssistantToolCall {
                        id: "call_1".to_string(),
                        name: "get_weather".to_string(),
                        arguments: "{}".to_string(),
                    }),
                ]),
                ChatMessage::tool_response(
                    ChatContent::Parts(vec![
                        ChatContentPart::text("Sunny"),
                        ChatContentPart::text("25C"),
                    ]),
                    "call_1",
                ),
            ]
        );
    }

    #[test]
    fn each_assistant_message_holds_text_of_one_phase() {
        let messages = convert_messages(json!([
            {"role": "user", "content": "What is the weather?"},
            // Commentary items stay apart, and a call joins the last one.
            {"role": "assistant", "phase": "commentary", "content": "Checking."},
            {"role": "assistant", "phase": "commentary", "content": "Calling."},
            {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "25C"},
            // Reasoning stays in front of the answer, a call after the answer
            // does not join it, and commentary after the call does not join
            // the call.
            {"role": "assistant", "phase": "commentary", "content": "Got it."},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Warm."}]},
            {"role": "assistant", "phase": "final_answer", "content": "Sunny."},
            {"type": "function_call", "call_id": "call_2", "name": "f", "arguments": "{}"},
            {"role": "assistant", "phase": "commentary", "content": "Calling again."},
            {"type": "function_call", "call_id": "call_3", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_2", "output": "26C"},
            {"type": "function_call_output", "call_id": "call_3", "output": "27C"},
            {"role": "assistant", "phase": "commentary", "content": "Checked again."},
            {"role": "assistant", "phase": "final_answer", "content": "Still sunny."},
            {"role": "assistant", "phase": "commentary", "content": "Anything else?"},
            // Reasoning after text without a phase joins it, as in Python.
            {"role": "assistant", "content": "Unlabeled."},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Done."}]}
        ]))
        .expect("convert Responses input");
        let text = |text: &str, phase| AssistantContentBlock::Text {
            text: text.to_string(),
            phase,
        };
        let commentary = |content| text(content, Some(Phase::Commentary));
        let answer = |content| text(content, Some(Phase::FinalAnswer));
        let reasoning = |text: &str| AssistantContentBlock::Reasoning {
            text: text.to_string(),
        };
        let call = |id: &str| {
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: id.to_string(),
                name: "f".to_string(),
                arguments: "{}".to_string(),
            })
        };
        assert_eq!(
            messages[1..],
            [
                ChatMessage::assistant_blocks(vec![commentary("Checking.")]),
                ChatMessage::assistant_blocks(vec![commentary("Calling."), call("call_1")]),
                ChatMessage::tool_response("25C", "call_1"),
                ChatMessage::assistant_blocks(vec![commentary("Got it.")]),
                ChatMessage::assistant_blocks(vec![reasoning("Warm."), answer("Sunny.")]),
                ChatMessage::assistant_blocks(vec![call("call_2")]),
                ChatMessage::assistant_blocks(vec![commentary("Calling again."), call("call_3")]),
                ChatMessage::tool_response("26C", "call_2"),
                ChatMessage::tool_response("27C", "call_3"),
                ChatMessage::assistant_blocks(vec![commentary("Checked again.")]),
                ChatMessage::assistant_blocks(vec![answer("Still sunny.")]),
                ChatMessage::assistant_blocks(vec![commentary("Anything else?")]),
                ChatMessage::assistant_blocks(vec![text("Unlabeled.", None), reasoning("Done.")]),
            ]
        );
    }

    fn convert_messages(input: Value) -> Result<Vec<ChatMessage>, ApiError> {
        let input = serde_json::from_value(input).expect("deserialize Responses input");
        convert_input(&None, input, &mut ResponsesToolNames::default(), &[])
            .map(|converted| converted.messages)
    }

    #[test]
    fn agent_message_reads_as_one_user_message() {
        // What Codex sends a subagent when the parent's model is not OpenAI's:
        // the envelope in `input_text`, the task itself in `encrypted_content`.
        let agent_message = json!({
            "type": "agent_message",
            "id": "amsg_0000",
            "author": "/root",
            "recipient": "/root/child",
            "content": [
                {"type": "input_text", "text": "Message Type: NEW_TASK\nPayload:\n"},
                {"type": "encrypted_content", "encrypted_content": "Reply with: ALPHA"}
            ],
            "agent": {"agent_name": "/root/child"}
        });
        let user_message = json!({
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Message Type: NEW_TASK\nPayload:\nReply with: ALPHA"}
            ]
        });

        let messages = convert_messages(
            json!([{"role": "user", "content": "Relay the task."}, agent_message]),
        )
        .expect("convert agent_message input");
        let expected =
            convert_messages(json!([{"role": "user", "content": "Relay the task."}, user_message]))
                .expect("convert user message input");
        assert_eq!(messages, expected);
        assert_eq!(
            messages[1],
            ChatMessage::user(ChatContent::Parts(vec![ChatContentPart::text(
                "Message Type: NEW_TASK\nPayload:\nReply with: ALPHA"
            )]))
        );
    }

    #[test]
    fn agent_message_keeps_images_in_place() {
        let messages = convert_messages(json!([{
            "type": "agent_message",
            "content": [
                {"type": "input_text", "text": "Compare "},
                {"type": "input_text", "text": "this:"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                {"type": "encrypted_content", "encrypted_content": "and say"}
            ]
        }]))
        .expect("convert agent_message input");
        assert_eq!(
            messages,
            [ChatMessage::user(ChatContent::Parts(vec![
                ChatContentPart::text("Compare this:"),
                ChatContentPart::ImageUrl {
                    image_url: "data:image/png;base64,AAAA".to_string(),
                    detail: None,
                    uuid: None,
                },
                ChatContentPart::text("and say"),
            ]))]
        );
    }

    #[test]
    fn malformed_agent_message_is_rejected() {
        for content in [Value::Null, json!([{"type": "encrypted_content"}])] {
            let item = json!([{"type": "agent_message", "content": content}]);
            assert!(
                serde_json::from_value::<ResponsesInput>(item).is_err(),
                "{content} must be rejected"
            );
        }

        let Err(error) = convert_messages(json!([{
            "type": "agent_message",
            "content": [{"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}]
        }])) else {
            panic!("input_audio parts are not accepted in agent_message items");
        };
        expect![[r#"
            InvalidRequest {
                message: "Unsupported content part 'input_audio' in agent_message input item",
                param: Some(
                    "input",
                ),
            }
        "#]]
        .assert_debug_eq(&error);
    }

    fn prepare_json(request: Value) -> Result<PreparedResponsesRequest, ApiError> {
        let served = LoraModelResolution {
            model_names: ServedModelNames::new(vec!["test-model".to_string()]),
            lora_request: None,
        };
        let request = serde_json::from_value(request).expect("deserialize request");
        prepare_responses_request(request, &served, Default::default())
    }

    fn tool_search_tool() -> Value {
        json!({"type": "tool_search", "execution": "client"})
    }

    fn jira_search() -> Value {
        json!({
            "type": "function",
            "name": "jira_search",
            "description": "Search Jira",
            "defer_loading": true,
            "parameters": {"type": "object", "properties": {}},
        })
    }

    fn github(functions: &[&str]) -> Value {
        json!({
            "type": "namespace",
            "name": "github",
            "description": "GitHub",
            "tools": functions
                .iter()
                .map(|name| json!({"type": "function", "name": name, "parameters": {"type": "object"}}))
                .collect::<Vec<_>>(),
        })
    }

    /// A user turn, a search call, and a search result loading `loaded`.
    fn tool_search_turn(loaded: Value) -> Value {
        json!([
            {"role": "user", "content": "Find my open bugs"},
            {
                "type": "tool_search_call",
                "id": "tsc_1",
                "call_id": "call_1",
                "execution": "client",
                "status": "completed",
                "arguments": {"query": "jira"},
            },
            {
                "type": "tool_search_output",
                "id": "tso_1",
                "call_id": "call_1",
                "execution": "client",
                "status": "completed",
                "tools": loaded,
            },
        ])
    }

    /// The search call becomes an assistant call of `tool_search`, and the
    /// result a tool response that references each loaded function, namespace
    /// functions by their flat names, and carries their definitions.
    #[test]
    fn tool_search_history_replays_as_a_tool_call_and_its_result() {
        let prepared = prepare_json(json!({
            "input": tool_search_turn(json!([jira_search(), github(&["open_pr"])])),
            "tools": [tool_search_tool()],
        }))
        .unwrap();

        expect![[r#"
            [
                Assistant {
                    content: [
                        ToolCall(
                            AssistantToolCall {
                                id: "call_1",
                                name: "tool_search",
                                arguments: "{\"query\":\"jira\"}",
                            },
                        ),
                    ],
                },
                ToolResponse {
                    content: Parts(
                        [
                            ToolReference {
                                name: "jira_search",
                            },
                            ToolReference {
                                name: "github__open_pr",
                            },
                        ],
                    ),
                    tool_call_id: "call_1",
                    tools: Some(
                        [
                            Tool {
                                name: "jira_search",
                                description: Some(
                                    "Search Jira",
                                ),
                                parameters: Object {
                                    "type": String("object"),
                                    "properties": Object {},
                                },
                                strict: None,
                                defer_loading: Some(
                                    true,
                                ),
                            },
                            Tool {
                                name: "github__open_pr",
                                description: None,
                                parameters: Object {
                                    "type": String("object"),
                                },
                                strict: None,
                                defer_loading: None,
                            },
                        ],
                    ),
                },
            ]
        "#]]
        .assert_debug_eq(&&prepared.chat_request.messages[1..]);
    }

    /// A tool search output without `call_id` answers the oldest call no
    /// output names and no earlier output answered; a call without one uses
    /// its `id`.
    #[test]
    fn tool_search_outputs_without_call_id_answer_calls_in_order() {
        let call = |query: &str| json!({"type": "tool_search_call", "arguments": {"query": query}});
        let output = |name: &str| json!({"type": "tool_search_output", "tools": [{"type": "function", "name": name}]});
        let prepared = prepare_json(json!({
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "tool_search_call", "call_id": "call_a", "arguments": {"query": "a"}},
                {"type": "tool_search_call", "id": "tsc_b", "arguments": {"query": "b"}},
                call("c"),
                output("b"),
                {"type": "tool_search_output", "call_id": "call_a", "tools": []},
                output("c"),
            ],
            "tools": [tool_search_tool()],
        }))
        .unwrap();

        let messages = &prepared.chat_request.messages;
        let ChatMessage::Assistant { content } = &messages[1] else {
            panic!("assistant turn: {messages:?}");
        };
        let calls = content.tool_calls().map(|call| call.id.as_str()).collect_vec();
        let [a, b, c] = calls[..] else {
            panic!("three calls: {calls:?}");
        };
        assert_eq!((a, b), ("call_a", "tsc_b"));
        assert!(c.starts_with("tsc_"), "{c}");
        let answered = messages[2..]
            .iter()
            .map(|message| match message {
                ChatMessage::ToolResponse { tool_call_id, .. } => tool_call_id.as_str(),
                message => panic!("tool response: {message:?}"),
            })
            .collect_vec();
        assert_eq!(answered, [b, a, c]);
    }

    /// Tools a search loads are callable but leave the listed tools, and so
    /// the prompt's tool list, as without the search: a declared tool,
    /// including one an `additional_tools` item declares, keeps its
    /// declaration. The response echoes the declared tools.
    #[test]
    fn tools_loaded_by_tool_search_stay_out_of_the_listed_tools() {
        let mut jira_undeferred = jira_search();
        jira_undeferred["defer_loading"] = Value::Null;
        let mut declared_by_item = tool_search_turn(json!([jira_search()]));
        declared_by_item.as_array_mut().unwrap().insert(
            0,
            json!({"type": "additional_tools", "role": "developer", "tools": [jira_search()]}),
        );
        let cases = [
            (
                "declared",
                tool_search_turn(json!([jira_undeferred])),
                json!([tool_search_tool(), jira_search()]),
            ),
            (
                "undeclared",
                tool_search_turn(json!([jira_search(), github(&["close_pr"])])),
                json!([tool_search_tool(), github(&["open_pr"])]),
            ),
            (
                "additional_tools",
                declared_by_item,
                json!([tool_search_tool()]),
            ),
            (
                "named tool_search",
                tool_search_turn(json!([{"type": "function", "name": "tool_search"}])),
                json!([tool_search_tool()]),
            ),
        ];

        let names = |tools: &[ChatTool]| {
            tools
                .iter()
                .map(|tool| match tool.defer_loading {
                    Some(true) => format!("{} (deferred)", tool.name),
                    _ => tool.name.clone(),
                })
                .join(", ")
        };
        let lines = cases
            .into_iter()
            .map(|(name, input, tools)| {
                let prepared = prepare_json(json!({"input": input, "tools": tools})).unwrap();
                let request = &prepared.chat_request;
                let echoed = serde_json::to_value(&prepared.meta.tools).unwrap();
                format!(
                    "{name}: listed [{}], loaded [{}], echoed {echoed}",
                    names(request.listed_tools()),
                    names(request.loaded_tools()),
                )
            })
            .join("\n");
        expect![[r#"
            declared: listed [tool_search, jira_search (deferred)], loaded [], echoed [{"type":"tool_search","execution":"client"},{"type":"function","name":"jira_search","description":"Search Jira","parameters":{"type":"object","properties":{}},"defer_loading":true}]
            undeclared: listed [tool_search, github__open_pr], loaded [jira_search (deferred), github__close_pr], echoed [{"type":"tool_search","execution":"client"},{"type":"namespace","name":"github","description":"GitHub","tools":[{"type":"function","name":"open_pr","parameters":{"type":"object"}}]}]
            additional_tools: listed [tool_search, jira_search (deferred)], loaded [], echoed [{"type":"tool_search","execution":"client"},{"type":"function","name":"jira_search","description":"Search Jira","parameters":{"type":"object","properties":{}},"defer_loading":true}]
            named tool_search: listed [tool_search], loaded [], echoed [{"type":"tool_search","execution":"client"}]"#]].assert_eq(&lines);
    }

    /// A request shows the model one `tool_search` function, so a second
    /// `tool_search` tool or a function of that name is a duplicate, and a
    /// search cannot load a `tool_search` tool.
    #[test]
    fn tool_search_tool_conflicts_are_rejected() {
        let named_tool_search = json!({"type": "function", "name": "tool_search"});
        for (tools, input, param) in [
            (
                json!([tool_search_tool(), tool_search_tool()]),
                json!("hi"),
                "tools",
            ),
            (
                json!([tool_search_tool(), named_tool_search]),
                json!("hi"),
                "tools",
            ),
            (
                json!([tool_search_tool()]),
                tool_search_turn(json!([tool_search_tool()])),
                "input",
            ),
        ] {
            let error = prepare_json(json!({"input": input, "tools": tools}))
                .expect_err("conflicting tool search tools");
            let ApiError::InvalidRequest {
                param: error_param,
                message,
            } = error
            else {
                panic!("unexpected error: {error:?}");
            };
            assert_eq!(error_param, Some(param), "{message}");
        }
    }

    #[test]
    fn input_audio_requires_an_openai_format_name() {
        for input_audio in [
            json!({"data": "dGVzdA=="}),
            json!({"data": "dGVzdA==", "format": "WAV"}),
            json!({"data": "dGVzdA==", "format": "flac"}),
        ] {
            let content = json!([{"type": "input_audio", "input_audio": input_audio}]);
            assert!(
                serde_json::from_value::<Vec<ResponseInputContentPart>>(content).is_err(),
                "{input_audio} must be rejected"
            );
        }
    }

    #[test]
    fn instructions_merge_only_leading_system_items() {
        let input = serde_json::from_value(json!([
            {"role": "system", "content": "a"},
            {
                "type": "message",
                "role": "system",
                "content": [
                    {"type": "input_text", "text": "b"},
                    {"type": "input_text", "text": "c"}
                ]
            },
            {"role": "user", "content": "hi"},
            {"role": "system", "content": "d"}
        ]))
        .expect("deserialize Responses input");

        let (messages, _) =
            convert_input(&Some("inst".to_string()), input).expect("convert Responses input");
        assert_eq!(
            messages,
            [
                ChatMessage::system("inst\n\na\n\nb\nc".to_string()),
                ChatMessage::user("hi".to_string()),
                ChatMessage::system(ChatContent::Text("d".to_string())),
            ]
        );
    }

    #[test]
    fn instructions_merge_stops_at_a_system_item_with_media() {
        let input = serde_json::from_value(json!([
            {
                "type": "message",
                "role": "system",
                "content": [
                    {"type": "input_text", "text": "a"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
                ]
            },
            {"role": "system", "content": "b"},
            {"role": "user", "content": "hi"}
        ]))
        .expect("deserialize Responses input");

        let (messages, _) =
            convert_input(&Some("inst".to_string()), input).expect("convert Responses input");
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0], ChatMessage::system("inst".to_string()));
        assert_eq!(
            messages[2],
            ChatMessage::system(ChatContent::Text("b".to_string()))
        );
    }

    #[test]
    fn instructions_merge_strips_each_billing_header() {
        let header = "x-anthropic-billing-header: cc_version=2.1.220.300; cch=7adab;";
        let input = serde_json::from_value(json!([
            {"role": "system", "content": format!("{header}\na")},
            {
                "type": "message",
                "role": "system",
                "content": [
                    {"type": "input_text", "text": header},
                    {"type": "input_text", "text": "b"}
                ]
            },
            {"role": "system", "content": header},
            {"role": "user", "content": "hi"}
        ]))
        .expect("deserialize Responses input");

        let (messages, _) = convert_input(&Some(format!("{header}\ninst")), input)
            .expect("convert Responses input");
        assert_eq!(
            messages,
            [
                ChatMessage::system("inst\n\na\n\nb".to_string()),
                ChatMessage::user("hi".to_string()),
            ]
        );

        // Nothing left after stripping gives an empty system message, as for
        // a header-only system item.
        let input = serde_json::from_value(json!("hi")).expect("deserialize Responses input");
        let (messages, _) =
            convert_input(&Some(header.to_string()), input).expect("convert Responses input");
        assert_eq!(
            messages[0],
            ChatMessage::system(ChatContent::Parts(Vec::new()))
        );
    }

    #[test]
    fn instructions_precede_text_input() {
        let input = serde_json::from_value(json!("hi")).expect("deserialize Responses input");
        let (messages, _) =
            convert_input(&Some("inst".to_string()), input).expect("convert Responses input");
        assert_eq!(
            messages,
            [
                ChatMessage::system("inst".to_string()),
                ChatMessage::user("hi".to_string()),
            ]
        );
    }

    #[test]
    fn input_audio_uses_the_nested_responses_wire_shape() {
        let content = serde_json::from_value(json!([
            {
                "type": "input_audio",
                "input_audio": {
                    "data": "dGVzdA==",
                    "format": "wav"
                }
            }
        ]))
        .expect("deserialize Responses audio content");

        let converted = convert_content_parts(content).expect("convert Responses audio content");
        assert_eq!(
            converted,
            ChatContent::Parts(vec![ChatContentPart::InputAudio {
                data: "dGVzdA==".to_string(),
                format: Some(InputAudioFormat::Wav),
                uuid: None,
            }])
        );
    }

    #[test]
    fn input_image_detail_reads_null_as_omitted_and_original_as_high() {
        let content = serde_json::from_value(json!([
            {"type": "input_image", "image_url": "u"},
            {"type": "input_image", "image_url": "u", "detail": null},
            {"type": "input_image", "image_url": "u", "detail": "original"}
        ]))
        .expect("deserialize Responses image content");

        let converted = convert_content_parts(content).expect("convert Responses image content");
        let image = |detail| ChatContentPart::ImageUrl {
            image_url: "u".to_string(),
            detail,
            uuid: None,
        };
        assert_eq!(
            converted,
            ChatContent::Parts(vec![
                image(None),
                image(None),
                image(Some(llm_multimodal::ImageDetail::High))
            ])
        );
    }
}
