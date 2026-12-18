// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Shared DeepSeek V4 and V4.1 prompt rendering.
//!
//! Official Python reference:
//! <https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/encoding/encoding_dsv4.py>

use std::borrow::Cow;
use std::collections::HashMap;
use std::io;

use llm_multimodal::DEEPSEEK_V41_IMAGE_PLACEHOLDER;
use serde::Serialize;
use serde_json::{Map, Value};
use serde_json_fmt::JsonFormat;

use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;

use super::MediaPartSource;
use super::prompt_writer::{PromptWriter, SpecialTokenizer, control};
use crate::EffortValue;
use crate::error::{Error, Result, bail_invalid_messages};
use crate::reasoning::ReasoningControl;
use crate::request::{
    ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool, ResolvedToolContext,
};
use crate::{AssistantContentBlock, AssistantMessageExt, AssistantToolCall};

const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
const THINKING_START_TOKEN: &str = "<think>";
const THINKING_END_TOKEN: &str = "</think>";
const DSML_TOKEN: &str = "｜DSML｜";
const USER_SP_TOKEN: &str = "<｜User｜>";
const SYSTEM_SP_TOKEN: &str = "<｜System｜>";
const ASSISTANT_SP_TOKEN: &str = "<｜Assistant｜>";
const FIM_BEGIN_TOKEN: &str = "<｜fim▁begin｜>";
const FIM_HOLE_TOKEN: &str = "<｜fim▁hole｜>";
const FIM_END_TOKEN: &str = "<｜fim▁end｜>";
const MAX_UPDATED_TOOL_SCHEMA_BYTES: usize = 4 * 1024 * 1024;

/// Special tokens the V4 template writes.
const V4_TEMPLATE_TOKENS: [&str; 7] = [
    BOS_TOKEN,
    EOS_TOKEN,
    USER_SP_TOKEN,
    ASSISTANT_SP_TOKEN,
    THINKING_START_TOKEN,
    THINKING_END_TOKEN,
    DSML_TOKEN,
];

/// Special tokens the V4.1 template writes: V4's plus the system turn and the
/// image placeholder, which V4's vocabulary lacks.
const V41_TEMPLATE_TOKENS: [&str; 9] = [
    BOS_TOKEN,
    EOS_TOKEN,
    SYSTEM_SP_TOKEN,
    USER_SP_TOKEN,
    ASSISTANT_SP_TOKEN,
    THINKING_START_TOKEN,
    THINKING_END_TOKEN,
    DSML_TOKEN,
    DEEPSEEK_V41_IMAGE_PLACEHOLDER,
];

/// Grounding tokens, the only special tokens replayed assistant text keeps,
/// as deepseek-recipe's `ASSISTANT_SPECIAL_TOKENS`.
const GROUNDING_TOKENS: [&str; 8] = [
    "<｜ref｜>",
    "<｜/ref｜>",
    "<｜box｜>",
    "<｜/box｜>",
    "<｜point｜>",
    "<｜/point｜>",
    "<｜polygon｜>",
    "<｜/polygon｜>",
];

const REASONING_EFFORT_HIGH: &str = concat!(
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n",
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n",
    "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n",
);
const REASONING_EFFORT_MAX: &str = concat!(
    "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n",
    "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n",
    "Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n",
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThinkingMode {
    Chat,
    Thinking,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DsDialect {
    V4,
    V41,
}

impl DsDialect {
    fn template_tokens(self) -> &'static [&'static str] {
        match self {
            Self::V4 => &V4_TEMPLATE_TOKENS,
            Self::V41 => &V41_TEMPLATE_TOKENS,
        }
    }

    fn tool_calls_tag(self) -> &'static str {
        match self {
            Self::V4 => "tool_calls",
            Self::V41 => " calls",
        }
    }

    fn invoke_tag(self) -> &'static str {
        match self {
            Self::V4 => "invoke",
            Self::V41 => " invoke",
        }
    }

    fn parameter_tag(self) -> &'static str {
        match self {
            Self::V4 => "parameter",
            Self::V41 => " parameter",
        }
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Serialize)]
struct RenderedToolSchema<'a> {
    name: &'a str,
    description: Option<&'a str>,
    parameters: &'a Value,
    strict: Option<bool>,
}

impl<'a> From<&'a ChatTool> for RenderedToolSchema<'a> {
    fn from(tool: &'a ChatTool) -> Self {
        Self {
            name: &tool.name,
            description: tool.description.as_deref(),
            parameters: &tool.parameters,
            strict: tool.strict,
        }
    }
}

/// Tokenizer for the dialect's template tokens and the grounding tokens.
pub(super) fn special_tokenizer(
    tokenizer: DynTokenizer,
    dialect: DsDialect,
) -> Result<SpecialTokenizer> {
    SpecialTokenizer::new(tokenizer, dialect.template_tokens(), &GROUNDING_TOKENS)
}

/// Fill-in-the-middle prompt, as vLLM's Python `DeepseekV4Renderer` renders a
/// completions `suffix`.
pub(super) fn render_completion_suffix(prompt: &str, suffix: &str) -> String {
    format!("{FIM_BEGIN_TOKEN}{prompt}{FIM_HOLE_TOKEN}{suffix}{FIM_END_TOKEN}")
}

/// Render one chat request and record media in placeholder order. With a
/// tokenizer, the prompt is token IDs in which only the template's special
/// tokens, the image placeholders of image parts, and the grounding tokens of
/// replayed assistant text (in V4.1, tool-call arguments too) are special.
pub(super) fn render_request_with_media_order(
    request: &ChatRequest,
    dialect: DsDialect,
    reasoning: &ReasoningControl,
    tokenizer: Option<&SpecialTokenizer>,
) -> Result<(Prompt, Vec<MediaPartSource>)> {
    let thinking_mode = if reasoning.is_enabled() {
        ThinkingMode::Thinking
    } else {
        ThinkingMode::Chat
    };
    let reasoning_effort_prompt = reasoning_prompt(reasoning, dialect);
    let request_tools = request.initial_tools();
    let tool_context = &request.tool_context;
    let synthetic_tool_system = needs_synthetic_tool_system(request, request_tools);
    let drop_thinking = request.parse_template_bool("drop_thinking")?.unwrap_or(true)
        && !rendered_tools_present(request, request_tools);
    let drop_historical_developers = thinking_mode == ThinkingMode::Thinking && drop_thinking;
    if dialect == DsDialect::V41 {
        // As deepseek-recipe: V4.1 lists deferred tools only once a tool
        // search result references them, so at least one tool, request-level
        // or message-scoped, must be listed.
        if !request.listed_tools().is_empty() && request.listed_tools().iter().all(is_deferred) {
            return Err(Error::AllToolsDeferred);
        }
    }
    let last_user_like_message_index = (0..request.messages.len())
        .rev()
        .find(|&index| starts_user_turn(&request.messages, index, index, dialect));
    let last_user_render_index = find_last_user_render_index(
        request.messages.as_slice(),
        synthetic_tool_system,
        drop_historical_developers,
        last_user_like_message_index,
        dialect,
    );
    let mut out = PromptWriter::new(tokenizer);
    out.control(BOS_TOKEN);
    let mut media_order = Vec::new();
    if dialect == DsDialect::V41
        && (thinking_mode == ThinkingMode::Thinking
            || synthetic_tool_system
            || matches!(request.messages.first(), Some(ChatMessage::System { .. })))
    {
        out.control(SYSTEM_SP_TOKEN);
    }
    if thinking_mode == ThinkingMode::Thinking {
        out.control(&reasoning_effort_prompt);
    }

    let mut request_tools_attached = false;
    let mut render_index = 0isize;
    if synthetic_tool_system {
        render_system_message(
            &mut out,
            tool_context,
            None,
            request_tools,
            dialect,
            &mut media_order,
        )?;
        request_tools_attached = true;
        render_index += 1;
    }

    let mut last_tool_call_order = HashMap::new();
    let mut updated_tool_schemas = UpdatedToolSchemas::new(MAX_UPDATED_TOOL_SCHEMA_BYTES);
    for (message_index, message) in request.messages.iter().enumerate() {
        if is_following_user_content(request.messages.as_slice(), message_index) {
            continue;
        }

        if drop_historical_developers
            && is_historical_developer(message, message_index, last_user_like_message_index)
        {
            continue;
        }

        let current_render_index = render_index;
        render_index += 1;

        match message {
            ChatMessage::System { content } => {
                if dialect == DsDialect::V41 && current_render_index > 0 {
                    out.control(SYSTEM_SP_TOKEN);
                }
                let tools = if !request_tools_attached {
                    request_tools_attached = true;
                    request_tools
                } else {
                    &[]
                };
                render_system_message(
                    &mut out,
                    tool_context,
                    Some((message_index, content)),
                    tools,
                    dialect,
                    &mut media_order,
                )?;
            }
            ChatMessage::Developer { content, tools } => {
                render_developer_message(
                    &mut out,
                    tool_context,
                    message_index,
                    content,
                    tools.as_deref().unwrap_or(&[]),
                    dialect,
                    &mut media_order,
                )?;
            }
            ChatMessage::User { .. } | ChatMessage::ToolResponse { .. } => {
                render_user_content_block(
                    &mut out,
                    request.messages.as_slice(),
                    tool_context,
                    message_index,
                    &last_tool_call_order,
                    dialect,
                    &mut media_order,
                )?;
                if dialect == DsDialect::V41 {
                    write_updated_tool_schemas(
                        &mut out,
                        request,
                        message_index,
                        &mut updated_tool_schemas,
                    )?;
                }
            }
            ChatMessage::Assistant { content } => {
                // Mirror Python: thinking block (reasoning + </think>) is
                // emitted whenever thinking is active and reasoning isn't
                // dropped - i.e. drop_thinking is off OR this turn lies
                // strictly after the last user turn.
                let emit_thinking_block = thinking_mode == ThinkingMode::Thinking
                    && (!drop_thinking || current_render_index > last_user_render_index);
                let append_eos = !(message_index + 1 == request.messages.len()
                    && request.chat_options.continue_final_message());
                render_assistant_message(
                    &mut out,
                    emit_thinking_block,
                    append_eos,
                    content,
                    dialect,
                )?;

                if content.has_tool_calls() {
                    last_tool_call_order.clear();
                    last_tool_call_order.extend(
                        content
                            .tool_calls()
                            .enumerate()
                            .map(|(index, tool_call)| (tool_call.id.clone(), index)),
                    );
                }
            }
            ChatMessage::Custom { role, .. } => {
                return Err(Error::UnsupportedChatRole { role: role.clone() });
            }
        }

        if is_user_like_entry(message, current_render_index as usize, dialect)
            || (dialect == DsDialect::V4 && matches!(message, ChatMessage::System { .. }))
        {
            // Skip the opener only at the last rendered entry when
            // add_generation_prompt is off. Inspect the next rendered
            // entry, not the raw index: V4 merges trailing tool results.
            let should_write_transition = match next_rendered_entry(
                request.messages.as_slice(),
                message_index,
                drop_historical_developers,
                last_user_like_message_index,
            ) {
                Some(ChatMessage::Assistant { .. }) => true,
                None => request.chat_options.add_generation_prompt(),
                Some(_) => false,
            };
            if should_write_transition {
                write_assistant_transition(
                    &mut out,
                    thinking_mode,
                    drop_thinking,
                    current_render_index >= last_user_render_index,
                );
            }
        }
    }

    Ok((out.finish()?, media_order))
}

/// Map the shared reasoning decision to the selected DeepSeek effort dialect.
pub(super) fn resolve_reasoning(
    control: ReasoningControl,
    dialect: DsDialect,
) -> Result<ReasoningControl> {
    let control = control.fallback(ReasoningControl::enabled("high"));
    if !control.is_enabled() {
        return Ok(control);
    }
    let effort = control.effort().expect("enabled DeepSeek reasoning has a default effort");
    let effort = match dialect {
        DsDialect::V4 => {
            let effort = match effort.as_str() {
                Some("minimal" | "medium" | "low") => "low",
                Some("high" | "xhigh") => "high",
                Some("max") => "max",
                _ => {
                    return Err(Error::InvalidReasoningEffort(format!(
                        "DeepSeek V4 reasoning_effort must be minimal, low, medium, high, xhigh, or max, got {effort}"
                    )));
                }
            };
            EffortValue::from(effort)
        }
        DsDialect::V41 => {
            let budget = match effort {
                EffortValue::String(effort) => match effort.as_str() {
                    "low" => 50,
                    "high" => 75,
                    "xhigh" => 75,
                    "max" => 100,
                    _ => return Err(invalid_v41_reasoning_effort()),
                },
                EffortValue::Number(budget) => budget
                    .as_u64()
                    .filter(|budget| (1..=100).contains(budget))
                    .ok_or_else(invalid_v41_reasoning_effort)?,
            };
            EffortValue::Number(budget.into())
        }
    };
    Ok(ReasoningControl::enabled(effort))
}

fn reasoning_prompt(control: &ReasoningControl, dialect: DsDialect) -> Cow<'static, str> {
    let Some(effort) = control.effort() else {
        return Cow::Borrowed("");
    };
    match dialect {
        DsDialect::V4 => Cow::Borrowed(match effort.as_str() {
            Some("high") => REASONING_EFFORT_HIGH,
            Some("max") => REASONING_EFFORT_MAX,
            _ => "",
        }),
        DsDialect::V41 => Cow::Owned(format!(
            "Reasoning Effort: {effort} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        )),
    }
}

fn invalid_v41_reasoning_effort() -> Error {
    Error::InvalidReasoningEffort(
        "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, or an integer within [1, 100] in chat_template_kwargs".to_string(),
    )
}

/// Return whether request tools need a synthetic leading system entry.
fn needs_synthetic_tool_system(request: &ChatRequest, request_tools: &[ChatTool]) -> bool {
    !request_tools.is_empty()
        && !request
            .messages
            .iter()
            .any(|message| matches!(message, ChatMessage::System { .. }))
}

/// Return whether any rendered message carries tool schemas.
fn rendered_tools_present(request: &ChatRequest, request_tools: &[ChatTool]) -> bool {
    !request_tools.is_empty()
        || request.messages.iter().any(|message| {
            matches!(
                message,
                ChatMessage::Developer {
                    tools: Some(tools),
                    ..
                } if !tools.is_empty()
            )
        })
}

/// Find the last user-like turn after inline tool-response merging.
fn find_last_user_render_index(
    messages: &[ChatMessage],
    synthetic_tool_system: bool,
    drop_historical_developers: bool,
    last_user_like_message_index: Option<usize>,
    dialect: DsDialect,
) -> isize {
    let mut render_index = isize::from(synthetic_tool_system);
    let mut last_user_index = -1;

    for (message_index, message) in messages.iter().enumerate() {
        if is_following_user_content(messages, message_index)
            || (drop_historical_developers
                && is_historical_developer(message, message_index, last_user_like_message_index))
        {
            continue;
        }

        if starts_user_turn(messages, message_index, render_index as usize, dialect) {
            last_user_index = render_index;
        }
        render_index += 1;
    }

    last_user_index
}

/// Return whether this message is already covered by a previous user-content
/// entry.
fn is_following_user_content(messages: &[ChatMessage], message_index: usize) -> bool {
    is_user_content_entry(&messages[message_index])
        && message_index > 0
        && is_user_content_entry(&messages[message_index - 1])
}

/// Return whether one message contributes content to a V4 user turn.
fn is_user_content_entry(message: &ChatMessage) -> bool {
    matches!(
        message,
        ChatMessage::User { .. } | ChatMessage::ToolResponse { .. }
    )
}

/// Return whether one rendered entry should be treated as user-like.
fn is_user_like_entry(message: &ChatMessage, message_index: usize, dialect: DsDialect) -> bool {
    matches!(
        message,
        ChatMessage::Developer { .. } | ChatMessage::User { .. } | ChatMessage::ToolResponse { .. }
    ) || (dialect == DsDialect::V41
        && message_index > 0
        && matches!(message, ChatMessage::System { .. }))
}

/// Return whether an entry starts a new user turn. In V4.1, tool results
/// alone do not.
fn starts_user_turn(
    messages: &[ChatMessage],
    message_index: usize,
    render_index: usize,
    dialect: DsDialect,
) -> bool {
    let message = &messages[message_index];
    if dialect == DsDialect::V41 && is_user_content_entry(message) {
        let (block_start, block_end) = user_content_block_bounds(messages, message_index);
        return messages[block_start..block_end]
            .iter()
            .any(|message| matches!(message, ChatMessage::User { .. }));
    }
    is_user_like_entry(message, render_index, dialect)
}

/// Return whether a developer entry precedes another user-like turn.
fn is_historical_developer(
    message: &ChatMessage,
    message_index: usize,
    last_user_like_message_index: Option<usize>,
) -> bool {
    matches!(message, ChatMessage::Developer { .. })
        && last_user_like_message_index.is_some_and(|last_index| message_index < last_index)
}

/// Return the next rendered message after `message_index`.
///
/// Skips merged user-content tails and dropped historical developers so the
/// caller can tell a following assistant turn apart from the end of the
/// conversation.
fn next_rendered_entry(
    messages: &[ChatMessage],
    message_index: usize,
    drop_historical_developers: bool,
    last_user_like_message_index: Option<usize>,
) -> Option<&ChatMessage> {
    let mut next_index = message_index + 1;
    while next_index < messages.len()
        && (is_following_user_content(messages, next_index)
            || (drop_historical_developers
                && is_historical_developer(
                    &messages[next_index],
                    next_index,
                    last_user_like_message_index,
                )))
    {
        next_index += 1;
    }

    messages.get(next_index)
}

/// Render the tool preamble shown to the model for one DeepSeek dialect.
fn render_tools(out: &mut PromptWriter<'_>, tools: &[ChatTool], dialect: DsDialect) -> Result<()> {
    let tool_calls_tag = dialect.tool_calls_tag();
    let invoke_tag = dialect.invoke_tag();
    let parameter_tag = dialect.parameter_tag();
    control!(
        out,
        r#"## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜{tool_calls_tag}>" block like the following:

<｜DSML｜{tool_calls_tag}>
<｜DSML｜{invoke_tag} name="$TOOL_NAME">
<｜DSML｜{parameter_tag} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜{parameter_tag}>
...
</｜DSML｜{invoke_tag}>
<｜DSML｜{invoke_tag} name="$TOOL_NAME2">
...
</｜DSML｜{invoke_tag}>
</｜DSML｜{tool_calls_tag}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

"#,
    );

    // V4.1 leaves deferred tools out until a tool search result references
    // them (`write_updated_tool_schemas`); V4 lists every tool, as
    // deepseek-recipe ignores `defer_loading` there.
    let listed = tools.iter().filter(|tool| dialect == DsDialect::V4 || !is_deferred(tool));
    for (index, tool) in listed.enumerate() {
        if index > 0 {
            out.control("\n");
        }
        render_tool_schema(out, tool)?;
    }

    out.control(
        "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
    );
    Ok(())
}

/// Serialize one typed tool schema into the JSON shape embedded in the prompt.
fn render_tool_schema(out: &mut PromptWriter<'_>, tool: &ChatTool) -> Result<()> {
    out.ordinary(&json_dumps(&RenderedToolSchema::from(tool))?);
    Ok(())
}

/// Return whether the tool's schema is loaded on demand by tool search.
fn is_deferred(tool: &ChatTool) -> bool {
    tool.defer_loading == Some(true)
}

/// Bound the cumulative JSON written for tool references before appending it to the prompt.
struct UpdatedToolSchemas<'a> {
    tools: Option<HashMap<&'a str, &'a ChatTool>>,
    bytes: Vec<u8>,
    remaining: usize,
    limit: usize,
}

impl<'a> UpdatedToolSchemas<'a> {
    fn new(limit: usize) -> Self {
        Self {
            tools: None,
            bytes: Vec::new(),
            remaining: limit,
            limit,
        }
    }

    fn tool(&mut self, request: &'a ChatRequest, name: &str) -> Option<&'a ChatTool> {
        let tools = self.tools.get_or_insert_with(|| {
            let mut tools = HashMap::with_capacity(request.tools().len());
            for tool in request.tools() {
                tools.entry(tool.name.as_str()).or_insert(tool);
            }
            tools
        });
        tools.get(name).copied()
    }

    fn serialize(&mut self, tool: &ChatTool) -> Result<&str> {
        self.bytes.clear();
        match json_format().format_to_writer(&mut *self, &RenderedToolSchema::from(tool)) {
            Ok(()) => {
                Ok(std::str::from_utf8(&self.bytes).expect("JSON serialization writes UTF-8"))
            }
            Err(error) if error.io_error_kind() == Some(io::ErrorKind::FileTooLarge) => {
                bail_invalid_messages!(
                    "Referenced tool schemas exceed the {}-byte request limit.",
                    self.limit
                );
            }
            Err(error) => Err(deepseek_json_error(error)),
        }
    }
}

impl io::Write for UpdatedToolSchemas<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.remaining =
            self.remaining.checked_sub(bytes.len()).ok_or(io::ErrorKind::FileTooLarge)?;
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// V4.1: after a user turn whose tool results reference tools, write a system
/// turn with the referenced tools' schemas, as deepseek-recipe does for tools
/// found by tool search. References keep their order, duplicates included.
fn write_updated_tool_schemas<'a>(
    out: &mut PromptWriter<'_>,
    request: &'a ChatRequest,
    message_index: usize,
    updated_tool_schemas: &mut UpdatedToolSchemas<'a>,
) -> Result<()> {
    let messages = request.messages.as_slice();
    let (block_start, block_end) = user_content_block_bounds(messages, message_index);
    let references = messages[block_start..block_end]
        .iter()
        .filter_map(|message| match message {
            ChatMessage::ToolResponse { content, .. } => Some(content),
            _ => None,
        })
        .flat_map(ChatContent::tool_references);
    let mut wrote_schema = false;
    for name in references {
        // A referenced tool is missing only when `tool_choice: none` excluded the
        // request-level tools from the prompt; it stays unlisted then.
        let Some(tool) = updated_tool_schemas.tool(request, name) else {
            continue;
        };
        let schema = updated_tool_schemas.serialize(tool)?;
        if wrote_schema {
            out.control("\n");
        } else {
            out.control(SYSTEM_SP_TOKEN);
            out.control("\n\n### Updated Tool Schemas\n\n");
            wrote_schema = true;
        }
        out.ordinary(schema);
    }
    Ok(())
}

/// Render a system turn, optionally followed by the V4 tool preamble.
fn render_system_message(
    out: &mut PromptWriter<'_>,
    tool_context: &ResolvedToolContext,
    content: Option<(usize, &ChatContent)>,
    tools: &[ChatTool],
    dialect: DsDialect,
    media_order: &mut Vec<MediaPartSource>,
) -> Result<()> {
    if let Some((message_index, content)) = content {
        write_chat_content(
            out,
            tool_context,
            content,
            dialect,
            message_index,
            media_order,
        )?;
    }
    if !tools.is_empty() {
        out.control("\n\n");
        render_tools(out, tools, dialect)?;
    }
    Ok(())
}

/// Developer messages are rendered as user-like turns with optional tools.
fn render_developer_message(
    out: &mut PromptWriter<'_>,
    tool_context: &ResolvedToolContext,
    message_index: usize,
    content: &ChatContent,
    tools: &[ChatTool],
    dialect: DsDialect,
    media_order: &mut Vec<MediaPartSource>,
) -> Result<()> {
    if content.is_empty() && tools.is_empty() {
        bail_invalid_messages!("invalid DeepSeek developer message: empty content");
    }

    out.control(USER_SP_TOKEN);
    write_chat_content(
        out,
        tool_context,
        content,
        dialect,
        message_index,
        media_order,
    )?;
    if !tools.is_empty() {
        out.control("\n\n");
        render_tools(out, tools, dialect)?;
    }
    Ok(())
}

/// Render contiguous user and tool-response messages as one V4 user turn.
fn render_user_content_block(
    out: &mut PromptWriter<'_>,
    messages: &[ChatMessage],
    tool_context: &ResolvedToolContext,
    message_index: usize,
    tool_call_order: &HashMap<String, usize>,
    dialect: DsDialect,
    media_order: &mut Vec<MediaPartSource>,
) -> Result<()> {
    let (block_start, block_end) = user_content_block_bounds(messages, message_index);
    let mut sorted_tool_indices =
        sorted_tool_response_indices(messages, block_start, block_end, tool_call_order).into_iter();

    out.control(USER_SP_TOKEN);
    for (offset, message_index) in (block_start..block_end).enumerate() {
        if offset > 0 {
            out.control("\n\n");
        }
        match &messages[message_index] {
            ChatMessage::User { content } => {
                write_chat_content(
                    out,
                    tool_context,
                    content,
                    dialect,
                    message_index,
                    media_order,
                )?;
            }
            ChatMessage::ToolResponse { .. } => {
                let sorted_index = sorted_tool_indices
                    .next()
                    .expect("tool response block should include this tool message");
                let ChatMessage::ToolResponse { content, .. } = &messages[sorted_index] else {
                    unreachable!("sorted tool response index should reference a tool message");
                };
                write_tool_result(
                    out,
                    tool_context,
                    content,
                    dialect,
                    sorted_index,
                    media_order,
                )?;
            }
            _ => unreachable!("user content block should only contain user content messages"),
        }
    }

    Ok(())
}

/// Return the contiguous user-content block containing `actual_index`.
fn user_content_block_bounds(messages: &[ChatMessage], actual_index: usize) -> (usize, usize) {
    let mut block_start = actual_index;
    while block_start > 0 && is_user_content_entry(&messages[block_start - 1]) {
        block_start -= 1;
    }

    let mut block_end = actual_index + 1;
    while block_end < messages.len() && is_user_content_entry(&messages[block_end]) {
        block_end += 1;
    }

    (block_start, block_end)
}

fn sorted_tool_response_indices(
    messages: &[ChatMessage],
    block_start: usize,
    block_end: usize,
    tool_call_order: &HashMap<String, usize>,
) -> Vec<usize> {
    let mut indices = (block_start..block_end)
        .filter(|index| matches!(messages[*index], ChatMessage::ToolResponse { .. }))
        .collect::<Vec<_>>();
    if indices.len() <= 1 || tool_call_order.is_empty() {
        return indices;
    }

    indices.sort_by_key(|index| {
        let ChatMessage::ToolResponse { tool_call_id, .. } = &messages[*index] else {
            unreachable!("tool response block should only contain tool messages");
        };
        tool_call_order.get(tool_call_id.as_str()).copied().unwrap_or(0)
    });
    indices
}

/// Render one tool response payload inside a V4 `<tool_result>` block.
fn write_tool_result(
    out: &mut PromptWriter<'_>,
    tool_context: &ResolvedToolContext,
    content: &ChatContent,
    dialect: DsDialect,
    message_index: usize,
    media_order: &mut Vec<MediaPartSource>,
) -> Result<()> {
    out.control("<tool_result>");
    write_chat_content(
        out,
        tool_context,
        content,
        dialect,
        message_index,
        media_order,
    )?;
    out.control("</tool_result>");
    Ok(())
}

/// Append the assistant transition token after a user-like or system turn.
fn write_assistant_transition(
    out: &mut PromptWriter<'_>,
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    opens_thinking: bool,
) {
    out.control(ASSISTANT_SP_TOKEN);
    if thinking_mode == ThinkingMode::Thinking && (!drop_thinking || opens_thinking) {
        out.control(THINKING_START_TOKEN);
    } else {
        out.control(THINKING_END_TOKEN);
    }
}

/// Render one assistant turn, including optional reasoning, DSML tool calls,
/// and the trailing EOS marker.
fn render_assistant_message(
    out: &mut PromptWriter<'_>,
    emit_thinking_block: bool,
    append_eos: bool,
    content: &[AssistantContentBlock],
    dialect: DsDialect,
) -> Result<()> {
    let has_tool_calls = content.has_tool_calls();

    if emit_thinking_block {
        if content.has_reasoning() {
            write_assistant_reasoning(out, content);
        }
        out.control(THINKING_END_TOKEN);
    }

    write_assistant_text(out, content);

    if has_tool_calls {
        let tool_calls_tag = dialect.tool_calls_tag();
        control!(out, "\n\n<{DSML_TOKEN}{tool_calls_tag}>\n");
        for (index, tool_call) in content.tool_calls().enumerate() {
            if index > 0 {
                out.control("\n");
            }
            render_tool_call(out, tool_call, dialect)?;
        }
        control!(out, "\n</{DSML_TOKEN}{tool_calls_tag}>");
    }

    if append_eos {
        out.control(EOS_TOKEN);
    }
    Ok(())
}

/// Render one assistant tool call in DSML XML-like format.
fn render_tool_call(
    out: &mut PromptWriter<'_>,
    tool_call: &AssistantToolCall,
    dialect: DsDialect,
) -> Result<()> {
    let invoke_tag = dialect.invoke_tag();
    control!(out, "<{DSML_TOKEN}{invoke_tag} name=\"");
    out.ordinary(&tool_call.name);
    out.control("\">\n");
    encode_arguments_to_dsml(out, tool_call, dialect)?;
    control!(out, "\n</{DSML_TOKEN}{invoke_tag}>");
    Ok(())
}

/// Convert one assistant tool-call arguments object into DSML parameter form.
///
/// String values are emitted raw with `string="true"`, while all other JSON
/// values are rendered with JSON syntax and `string="false"`.
fn encode_arguments_to_dsml(
    out: &mut PromptWriter<'_>,
    tool_call: &AssistantToolCall,
    dialect: DsDialect,
) -> Result<()> {
    let parameter_tag = dialect.parameter_tag();
    // Match deepseek-recipe's render_tool_arguments for both V4 and V4.1:
    // https://github.com/deepseek-ai/deepseek-recipe/blob/8cadfede7063c896b944e7bae05daa3549ae97ea/deepseek-recipe-encoding/src/v4/mod.rs#L48-L58
    let arguments = serde_json::from_str::<Map<String, Value>>(&tool_call.arguments)
        .unwrap_or_else(|_| {
            Map::from_iter([(
                "arguments".to_owned(),
                Value::String(tool_call.arguments.clone()),
            )])
        });
    // V4.1's reference encoding keeps the grounding tokens in argument keys
    // and values, as in other replayed assistant text; V4 writes them as
    // plain text, as deepseek-recipe does for both.
    let write_text = |out: &mut PromptWriter<'_>, text: &str| match dialect {
        DsDialect::V4 => out.ordinary(text),
        DsDialect::V41 => out.assistant(text),
    };

    let mut wrote_parameter = false;
    for (key, value) in &arguments {
        if wrote_parameter {
            out.control("\n");
        }

        let is_string = matches!(value, Value::String(_));
        control!(out, "<{DSML_TOKEN}{parameter_tag} name=\"");
        write_text(out, key);
        out.control(if is_string {
            "\" string=\"true\">"
        } else {
            "\" string=\"false\">"
        });

        match value {
            Value::String(value) => write_text(out, value),
            value => write_text(out, &json_dumps(value)?),
        }

        control!(out, "</{DSML_TOKEN}{parameter_tag}>");
        wrote_parameter = true;
    }

    Ok(())
}

/// Write chat content directly into the destination buffer without flattening
/// it into an intermediate `String`.
///
/// Content parts are joined by a blank line for every role, as the reference
/// Chat Completions conversion joins content blocks, and a tool reference is
/// written as the tool's name, as deepseek-recipe's Messages conversion does.
/// V4 names only tools it lists: a message referencing any other tool gets
/// the referenced tools' schema lines instead, never both.
/// The V4.1 dialect inlines the image placeholder at each image part's
/// position unconditionally (matching the Python encoding's
/// `IMAGE_PLACEHOLDER`); other dialects reject multimodal parts.
fn write_chat_content(
    out: &mut PromptWriter<'_>,
    tool_context: &ResolvedToolContext,
    content: &ChatContent,
    dialect: DsDialect,
    message_index: usize,
    media_order: &mut Vec<MediaPartSource>,
) -> Result<()> {
    let listed = |name: &str| tool_context.listed_tools().iter().any(|tool| tool.name == name);
    let content = match dialect {
        DsDialect::V4 if !content.tool_references().all(listed) => {
            content.tool_references_as_schema_lines(tool_context)
        }
        DsDialect::V4 | DsDialect::V41 => Cow::Borrowed(content),
    };
    match content.as_ref() {
        ChatContent::Text(text) => out.ordinary(text),
        ChatContent::Parts(parts) => {
            for (index, part) in parts.iter().enumerate() {
                if index > 0 {
                    out.control("\n\n");
                }
                match part {
                    ChatContentPart::ImageUrl { .. } if dialect == DsDialect::V41 => {
                        out.control(DEEPSEEK_V41_IMAGE_PLACEHOLDER);
                        media_order.push(MediaPartSource {
                            message_index,
                            content_part_index: index,
                        });
                    }
                    ChatContentPart::ToolReference { name } => out.ordinary(name),
                    _ => out.ordinary(part.as_text()?),
                }
            }
        }
    }
    Ok(())
}

/// Write all reasoning blocks in encounter order.
fn write_assistant_reasoning(out: &mut PromptWriter<'_>, content: &[AssistantContentBlock]) {
    for block in content {
        if let AssistantContentBlock::Reasoning { text } = block {
            out.assistant(text);
        }
    }
}

/// Write all visible assistant text blocks in encounter order, joined by a
/// blank line like any other content parts.
fn write_assistant_text(out: &mut PromptWriter<'_>, content: &[AssistantContentBlock]) {
    let texts = content.iter().filter_map(|block| match block {
        AssistantContentBlock::Text { text } => Some(text.as_str()),
        _ => None,
    });
    for (index, text) in texts.enumerate() {
        if index > 0 {
            out.control("\n\n");
        }
        out.assistant(text);
    }
}

/// Compact JSON serialization used by this renderer for exact prompt text.
fn json_dumps<T: Serialize>(value: &T) -> Result<String> {
    json_format().format_to_string(value).map_err(deepseek_json_error)
}

fn json_format() -> JsonFormat {
    JsonFormat::new()
        .comma(", ")
        .expect("literal comma separator is valid JSON")
        .colon(": ")
        .expect("literal colon separator is valid JSON")
        .ascii(false)
}

fn deepseek_json_error(error: serde_json::Error) -> Error {
    Error::ChatTemplate(format!(
        "failed to serialize DeepSeek JSON payload: {error}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::test_utils::tool_search_request;

    #[test]
    fn limits_referenced_schema_bytes_across_blocks() {
        let mut request = tool_search_request(&["get_time"]);
        let first = request.messages.len() - 1;
        request.messages.extend_from_within(..);
        let second = request.messages.len() - 1;

        let schema =
            json_dumps(&RenderedToolSchema::from(request.tool("get_time").unwrap())).unwrap();
        let total = 2 * schema.len();
        let block = format!("{SYSTEM_SP_TOKEN}\n\n### Updated Tool Schemas\n\n{schema}");

        for limit in [total - 1, total] {
            let mut out = PromptWriter::new(None);
            let mut schemas = UpdatedToolSchemas::new(limit);
            write_updated_tool_schemas(&mut out, &request, first, &mut schemas).unwrap();
            assert_eq!(out.text(), block);

            let result = write_updated_tool_schemas(&mut out, &request, second, &mut schemas);
            if limit == total {
                result.unwrap();
                assert_eq!(out.text(), block.repeat(2));
            } else {
                let error = result.unwrap_err();
                assert_eq!(error.kind(), crate::ErrorKind::invalid_param("messages"));
                assert_eq!(out.text(), block);
            }
        }
    }
}
