// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Native Harmony chat renderer for `gpt_oss`.
//!
//! The renderer writes a chat request straight into token IDs with the model
//! tokenizer, matching Python vLLM's Harmony path (`harmony_utils.py`, which
//! renders through oss-harmony) token for token: formatting tokens are their
//! added-vocabulary IDs, and each text piece is encoded on its own with the
//! base vocabulary, so special-token spellings in client text stay plain text.
//! Unlike Python, it writes the blocks of an assistant message in their order;
//! see [`write_assistant`].

mod format;

use std::collections::HashMap;
use std::sync::Arc;

use itertools::Itertools as _;
use serde_json::Value;
use time::macros::format_description;
use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;
use vllm_tokenizer::Tokenizer;

use self::format::{DEFAULT_MODEL_IDENTITY, developer_text, system_text};
use super::{ChatRenderer, DynChatRenderer, RenderedPrompt, RendererContext};
use crate::AssistantMessageExt as _;
use crate::EffortValue;
use crate::error::{Error, Result, invalid_messages};
use crate::event::{AssistantContentBlock, Phase};
use crate::reasoning::ReasoningControl;
use crate::request::{
    ChatContent, ChatMessage, ChatRequest, ChatTool, GenerationPromptMode, OperatorRole,
    ResolvedToolContext,
};

const SYSTEM_START_DATE_ENV: &str = "VLLM_SYSTEM_START_DATE";
const HARMONY_SYSTEM_INSTRUCTIONS_ENV: &str = "VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS";

/// GPT-OSS renderer writing the Harmony format with the model tokenizer.
pub struct HarmonyChatRenderer {
    tokenizer: DynTokenizer,
    tokens: FormattingTokens,
    options: Options,
    default_template_kwargs: HashMap<String, Value>,
}

struct Options {
    system_start_date: String,
    use_system_instructions: bool,
}

/// Added-vocabulary IDs of the Harmony formatting tokens the renderer writes.
struct FormattingTokens {
    start: u32,
    channel: u32,
    message: u32,
    end: u32,
    call: u32,
}

impl FormattingTokens {
    fn resolve(tokenizer: &dyn Tokenizer) -> Result<Self> {
        let resolve = |token: &str| {
            tokenizer.token_to_id(token).ok_or_else(|| {
                Error::ChatTemplate(format!(
                    "Harmony tokenizer is missing special token `{token}`"
                ))
            })
        };
        Ok(Self {
            start: resolve("<|start|>")?,
            channel: resolve("<|channel|>")?,
            message: resolve("<|message|>")?,
            end: resolve("<|end|>")?,
            call: resolve("<|call|>")?,
        })
    }
}

impl HarmonyChatRenderer {
    /// Create a Harmony renderer for production use.
    ///
    /// Environment-derived options are resolved once at construction time:
    ///
    /// - `VLLM_SYSTEM_START_DATE` pins the Harmony system start date. When it is
    ///   unset, the renderer uses the current local date with a UTC fallback.
    /// - `VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS` moves leading instructions
    ///   into the system model identity when set to a non-zero integer.
    pub fn new(
        tokenizer: DynTokenizer,
        default_template_kwargs: HashMap<String, Value>,
    ) -> Result<Self> {
        Self::with_options(
            tokenizer,
            default_template_kwargs,
            env_system_start_date(),
            env_use_harmony_system_instructions(),
        )
    }

    /// Create a Harmony renderer with explicit preamble options.
    ///
    /// Tests use this constructor to avoid process-global environment mutation.
    /// Production code should call [`Self::new`] so the renderer observes the
    /// same environment contract as the Python Harmony path.
    pub fn with_options(
        tokenizer: DynTokenizer,
        default_template_kwargs: HashMap<String, Value>,
        system_start_date: impl Into<String>,
        use_system_instructions: bool,
    ) -> Result<Self> {
        Ok(Self {
            tokens: FormattingTokens::resolve(tokenizer.as_ref())?,
            tokenizer,
            default_template_kwargs,
            options: Options {
                system_start_date: system_start_date.into(),
                use_system_instructions,
            },
        })
    }

    /// Render a chat request directly to Harmony token IDs.
    ///
    /// The request is lowered as Python's `build_harmony_preamble` plus
    /// `parse_chat_inputs_to_harmony_messages` lower it: the Harmony
    /// system/developer preamble, at most one peeled leading system/developer
    /// instruction message, and then the remaining chat history
    /// message-by-message.
    fn render_token_ids(&self, request: &ChatRequest, reasoning_effort: &str) -> Result<Vec<u32>> {
        if request.has_multimodal() {
            return Err(Error::UnsupportedMultimodalContent("image_url"));
        }
        if matches!(
            request.chat_options.generation_prompt_mode,
            GenerationPromptMode::ContinueFinalAssistant
        ) {
            return Err(Error::UnsupportedContinueFinalMessage {
                renderer: "Harmony",
            });
        }

        let (instructions, leading_developer_tools, remaining_messages) =
            peel_leading_instructions(&request.messages, &request.tool_context)?;
        let conversation = Conversation {
            tool_call_names: tool_call_names(&request.messages),
            // oss-harmony adds the function-call line to every system message
            // when any developer message declares function tools.
            has_function_tools: !request.initial_tools().is_empty()
                || request.messages.iter().any(|message| message.declared_tools().is_some()),
            analysis_cutoff: last_final_assistant_index(remaining_messages),
        };
        let mut out = HarmonyWriter {
            tokenizer: self.tokenizer.as_ref(),
            tokens: &self.tokens,
            token_ids: Vec::new(),
        };

        self.write_preamble(
            &mut out,
            request,
            instructions.as_deref(),
            leading_developer_tools,
            reasoning_effort,
            &conversation,
        )?;
        for (index, message) in remaining_messages.iter().enumerate() {
            self.write_chat_message(
                &mut out,
                &request.tool_context,
                index,
                message,
                &conversation,
            )?;
        }

        match request.chat_options.generation_prompt_mode {
            GenerationPromptMode::StartNewAssistant => out.generation_prompt()?,
            GenerationPromptMode::NoGenerationPrompt => {}
            GenerationPromptMode::ContinueFinalAssistant => unreachable!("checked above"),
        }
        Ok(out.token_ids)
    }

    /// Write the Harmony preamble for one request.
    ///
    /// The preamble always contains a system message with date and reasoning-effort
    /// metadata. Leading instructions live either in the system model identity or in
    /// a developer message depending on `use_system_instructions`; request-level and
    /// leading developer tools are attached to the developer message.
    fn write_preamble(
        &self,
        out: &mut HarmonyWriter<'_>,
        request: &ChatRequest,
        instructions: Option<&str>,
        leading_developer_tools: Option<&[ChatTool]>,
        reasoning_effort: &str,
        conversation: &Conversation,
    ) -> Result<()> {
        let use_system_instructions = self.options.use_system_instructions;
        let system_instructions = instructions.filter(|_| use_system_instructions);
        let developer_instructions = instructions.filter(|_| !use_system_instructions);

        out.message(
            Header::Role("system"),
            [self
                .system_message_text(system_instructions, reasoning_effort, conversation)
                .as_str()],
        )?;

        let tools = request
            .initial_tools()
            .iter()
            .chain(leading_developer_tools.unwrap_or_default())
            .collect::<Vec<_>>();
        // Python checks the instructions for truthiness here but writes them
        // whenever they are present, even when empty.
        if developer_instructions.is_some_and(|text| !text.is_empty()) || !tools.is_empty() {
            out.message(
                Header::Role("developer"),
                [developer_text(developer_instructions, &tools).as_str()],
            )?;
        }
        Ok(())
    }

    /// Text of a system message. In system-instructions mode, `instructions`
    /// extend the default model identity.
    fn system_message_text(
        &self,
        instructions: Option<&str>,
        reasoning_effort: &str,
        conversation: &Conversation,
    ) -> String {
        let model_identity = match instructions {
            Some(instructions) => format!("{DEFAULT_MODEL_IDENTITY}\n{instructions}"),
            None => DEFAULT_MODEL_IDENTITY.to_string(),
        };
        system_text(
            &model_identity,
            reasoning_effort,
            &self.options.system_start_date,
            conversation.has_function_tools,
        )
    }

    /// Write a single non-leading vLLM chat message as one or more Harmony
    /// messages.
    ///
    /// Assistant messages can split into separate analysis, final, commentary, and
    /// tool-call messages. Tool responses require the earlier assistant tool-call ID
    /// map so the Harmony tool author can include `functions.{name}`.
    fn write_chat_message(
        &self,
        out: &mut HarmonyWriter<'_>,
        tool_context: &ResolvedToolContext,
        index: usize,
        message: &ChatMessage,
        conversation: &Conversation,
    ) -> Result<()> {
        match message {
            // Harmony treats most extra system/developer messages as developer
            // instructions. When system-instructions mode is enabled, system messages are
            // rendered as system model-identity additions to match Python. Later
            // system messages use Harmony's default reasoning effort.
            // Like Python, a message without instruction text writes nothing.
            ChatMessage::System { content, .. } => {
                let Some(instructions) = instruction_text(tool_context, content)? else {
                    return Ok(());
                };
                if self.options.use_system_instructions {
                    out.message(
                        Header::Role("system"),
                        [self
                            .system_message_text(Some(&instructions), "medium", conversation)
                            .as_str()],
                    )
                } else {
                    out.message(
                        Header::Role("developer"),
                        [developer_text(Some(&instructions), &[]).as_str()],
                    )
                }
            }
            // Python keeps the instructions of a later developer message only
            // outside system-instructions mode; Rust keeps them in both.
            ChatMessage::Developer { content, .. } => {
                let Some(instructions) = instruction_text(tool_context, content)? else {
                    return Ok(());
                };
                out.message(
                    Header::Role("developer"),
                    [developer_text(Some(&instructions), &[]).as_str()],
                )
            }
            // A tool declaration is a developer message with a tools section,
            // and its text is that message's instructions. System text in
            // system-instructions mode is a system message before it, as
            // without the tools. Python drops the tools of a later message.
            ChatMessage::ToolDeclaration { tools, text } => {
                let mut instructions = match text {
                    Some(text) => instruction_text(tool_context, &text.content)?,
                    None => None,
                };
                if self.options.use_system_instructions
                    && text.as_ref().is_some_and(|text| text.role == OperatorRole::System)
                    && let Some(instructions) = instructions.take()
                {
                    out.message(
                        Header::Role("system"),
                        [self
                            .system_message_text(Some(&instructions), "medium", conversation)
                            .as_str()],
                    )?;
                }
                let tools = tools.iter().collect::<Vec<_>>();
                out.message(
                    Header::Role("developer"),
                    [developer_text(instructions.as_deref(), &tools).as_str()],
                )
            }
            // Python renders each text part as its own text content.
            ChatMessage::User { content, .. } => {
                match content.tool_references_as_schema_lines(tool_context).as_ref() {
                    ChatContent::Text(text) => out.message(Header::Role("user"), [text.as_str()]),
                    ChatContent::Parts(parts) => out.message(
                        Header::Role("user"),
                        parts.iter().map(|part| part.as_text()).collect::<Result<Vec<_>>>()?,
                    ),
                }
            }
            ChatMessage::Assistant { content, .. } => write_assistant(
                out,
                content,
                conversation.analysis_cutoff.is_none_or(|cutoff| index > cutoff),
            ),
            ChatMessage::ToolResponse {
                content,
                tool_call_id,
                ..
            } => {
                let name = conversation.tool_call_names.get(tool_call_id).ok_or_else(|| {
                    invalid_messages!(
                        "invalid Harmony tool message: unknown tool_call_id `{tool_call_id}`"
                    )
                })?;
                let text =
                    content.tool_references_as_schema_lines(tool_context).try_flatten_to_text()?;
                out.message(Header::ToolResult { name }, [text.as_str()])
            }
            ChatMessage::Custom { role, .. } => {
                Err(Error::UnsupportedChatRole { role: role.clone() })
            }
        }
    }

    pub fn create(ctx: RendererContext<'_>) -> Result<DynChatRenderer> {
        Ok(Arc::new(Self::new(
            ctx.tokenizer,
            ctx.default_chat_template_kwargs,
        )?))
    }
}

impl ChatRenderer for HarmonyChatRenderer {
    /// Render a chat request as [`Prompt::TokenIds`] with template kwargs echoed
    /// for downstream accounting/debugging.
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        let reasoning = ReasoningControl::resolve(request, &self.default_template_kwargs)?
            .fallback(ReasoningControl::enabled("medium"));
        let reasoning_effort = harmony_reasoning_effort(reasoning.effort())?;
        Ok(RenderedPrompt {
            prompt: Prompt::TokenIds(self.render_token_ids(request, reasoning_effort)?),
            media_order: None,
            effective_template_kwargs: reasoning.template_kwargs(request),
        })
    }

    /// Harmony has no `none` effort; `low` is its lowest.
    fn none_effort_fallback(&self) -> Option<&'static str> {
        Some("low")
    }
}

/// Facts about the whole conversation that individual messages depend on.
struct Conversation {
    /// Tool-call ID to function name, for the authors of later tool responses.
    tool_call_names: HashMap<String, String>,
    /// Whether any developer message declares function tools.
    has_function_tools: bool,
    /// Index of the last assistant message with a `final` answer; see
    /// [`last_final_assistant_index`].
    analysis_cutoff: Option<usize>,
}

/// Header of one Harmony message, in the shapes the renderer writes.
///
/// Each text piece is encoded on its own, as oss-harmony encodes the role, the
/// channel and ` to={recipient}` separately. The tool-call header instead
/// follows Python's `_use_legacy_tool_call_headers` rewrite, which encodes
/// `assistant to={recipient}` and `{channel} {content_type}` as joined pieces.
#[derive(Clone, Copy)]
enum Header<'a> {
    /// `<|start|>{role}<|message|>`.
    Role(&'a str),
    /// `<|start|>assistant<|channel|>{channel}<|message|>`.
    Assistant { channel: &'a str },
    /// `<|start|>assistant to=functions.{name}<|channel|>commentary json<|message|>`,
    /// ended by `<|call|>`.
    ///
    /// oss-harmony 0.0.10 moved the recipient after the channel
    /// (`<|channel|>commentary to=functions.{name} <|constrain|>json`); Python
    /// rewrites it back to this legacy shape, which matches the checkpoint's
    /// chat template, because GPT-OSS can echo the newer shape as a malformed
    /// header.
    ToolCall { name: &'a str },
    /// `<|start|>functions.{name}<|channel|>commentary to=assistant<|message|>`.
    ToolResult { name: &'a str },
}

/// Token writer for Harmony messages.
struct HarmonyWriter<'a> {
    tokenizer: &'a dyn Tokenizer,
    tokens: &'a FormattingTokens,
    token_ids: Vec<u32>,
}

impl HarmonyWriter<'_> {
    /// Encode one text piece with the base vocabulary only.
    fn text(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            self.token_ids.extend(self.tokenizer.encode_ordinary(text)?);
        }
        Ok(())
    }

    /// Write one message whose body is the given text pieces.
    fn message<'t>(
        &mut self,
        header: Header<'_>,
        body: impl IntoIterator<Item = &'t str>,
    ) -> Result<()> {
        let tokens = self.tokens;
        self.token_ids.push(tokens.start);
        match header {
            Header::Role(role) => self.text(role)?,
            Header::Assistant { channel } => {
                self.text("assistant")?;
                self.token_ids.push(tokens.channel);
                self.text(channel)?;
            }
            Header::ToolCall { name } => {
                self.text(&format!("assistant to=functions.{name}"))?;
                self.token_ids.push(tokens.channel);
                self.text("commentary json")?;
            }
            Header::ToolResult { name } => {
                self.text(&format!("functions.{name}"))?;
                self.token_ids.push(tokens.channel);
                self.text("commentary")?;
                self.text(" to=assistant")?;
            }
        }
        self.token_ids.push(tokens.message);
        for piece in body {
            self.text(piece)?;
        }
        self.token_ids.push(match header {
            Header::ToolCall { .. } => tokens.call,
            Header::Role(_) | Header::Assistant { .. } | Header::ToolResult { .. } => tokens.end,
        });
        Ok(())
    }

    /// Open the assistant turn to be generated.
    fn generation_prompt(&mut self) -> Result<()> {
        self.token_ids.push(self.tokens.start);
        self.text("assistant")
    }
}

/// Extract the optional leading instruction message used by the Harmony preamble.
///
/// Python only peels the first leading `system` or `developer` message. Later
/// system/developer messages stay in the conversation and are lowered normally.
#[allow(clippy::type_complexity)]
fn peel_leading_instructions<'a>(
    messages: &'a [ChatMessage],
    tool_context: &ResolvedToolContext,
) -> Result<(Option<String>, Option<&'a [ChatTool]>, &'a [ChatMessage])> {
    let Some(first) = messages.first() else {
        return Ok((None, None, messages));
    };

    match first {
        ChatMessage::System { content, .. } | ChatMessage::Developer { content, .. } => Ok((
            instruction_text(tool_context, content)?,
            None,
            &messages[1..],
        )),
        ChatMessage::ToolDeclaration { tools, text } => Ok((
            match text {
                Some(text) => instruction_text(tool_context, &text.content)?,
                None => None,
            },
            Some(tools.as_slice()),
            &messages[1..],
        )),
        ChatMessage::User { .. }
        | ChatMessage::Assistant { .. }
        | ChatMessage::ToolResponse { .. }
        | ChatMessage::Custom { .. } => Ok((None, None, messages)),
    }
}

/// Write assistant history as Harmony messages, in the order of its blocks.
///
/// Each function call becomes a `commentary` message to `functions.{name}`
/// with JSON content, and consecutive other blocks of one channel (see
/// [`block_channel`]) become one message.
///
/// Python instead always writes commentary, reasoning, calls, then the answer,
/// since its input has no order between them. The model writes reasoning before
/// the commentary of a call, so Python's order rewrites its turn in the history.
fn write_assistant(
    out: &mut HarmonyWriter<'_>,
    content: &[AssistantContentBlock],
    keep_analysis: bool,
) -> Result<()> {
    let has_tool_calls = content.has_tool_calls();
    let messages = content
        .iter()
        .filter(|block| match block {
            AssistantContentBlock::Reasoning { text } => keep_analysis && !text.is_empty(),
            AssistantContentBlock::Text { text, .. } => !text.is_empty(),
            AssistantContentBlock::ToolCall(_) => true,
        })
        .chunk_by(|block| block_channel(block, has_tool_calls));

    for (channel, blocks) in &messages {
        let Some(channel) = channel else {
            for call in blocks.filter_map(AssistantContentBlock::as_tool_call) {
                out.message(
                    Header::ToolCall { name: &call.name },
                    [call.arguments.as_str()],
                )?;
            }
            continue;
        };
        let texts = blocks
            .filter_map(|block| match block {
                AssistantContentBlock::Reasoning { text }
                | AssistantContentBlock::Text { text, .. } => Some(text.as_str()),
                AssistantContentBlock::ToolCall(_) => None,
            })
            .collect::<Vec<_>>();
        let header = Header::Assistant { channel };
        // Python encodes each part of an answer on its own, and joins the text
        // of other messages.
        if channel == "final" {
            out.message(header, texts)?;
        } else {
            out.message(header, [texts.concat().as_str()])?;
        }
    }
    Ok(())
}

/// The channel that holds `block` of an assistant message, or `None` for a
/// function call, which is a message of its own.
///
/// Reasoning goes to `analysis`, and text whose phase names its message to that
/// channel: `commentary` for commentary and `final` for the answer. Text
/// without a phase goes to `commentary` when the message has tool calls, and to
/// `final` otherwise.
fn block_channel(block: &AssistantContentBlock, has_tool_calls: bool) -> Option<&'static str> {
    match block {
        AssistantContentBlock::Reasoning { .. } => Some("analysis"),
        AssistantContentBlock::Text { phase, .. } => Some(match phase {
            Some(Phase::Commentary) => "commentary",
            Some(Phase::FinalAnswer) => "final",
            None if has_tool_calls => "commentary",
            None => "final",
        }),
        AssistantContentBlock::ToolCall(_) => None,
    }
}

/// Whether an assistant message has a `final` answer: any non-empty text for
/// that channel.
///
/// Python checks only the first part (`contents[0].text`), so it drops an
/// answer behind an empty first part; we keep it.
fn has_final(content: &[AssistantContentBlock]) -> bool {
    let has_tool_calls = content.has_tool_calls();
    content.iter().any(|block| {
        matches!(block, AssistantContentBlock::Text { text, .. } if !text.is_empty())
            && block_channel(block, has_tool_calls) == Some("final")
    })
}

/// Instruction text of a system or developer message, or `None` for an empty
/// part list, for which Python's `flatten_input_text_content` finds no text.
fn instruction_text(
    tool_context: &ResolvedToolContext,
    content: &ChatContent,
) -> Result<Option<String>> {
    let content = content.tool_references_as_schema_lines(tool_context);
    match content.as_ref() {
        ChatContent::Parts(parts) if parts.is_empty() => Ok(None),
        ChatContent::Text(_) | ChatContent::Parts(_) => content.try_flatten_to_text().map(Some),
    }
}

/// Index of the last assistant message with a `final` answer, under vLLM
/// Python's analysis-drop policy.
///
/// Once an assistant final message exists, earlier analysis messages represent
/// chain-of-thought for completed turns and should not be replayed to the model.
/// Python drops every analysis message before the last final one, including the
/// analysis of the final message's own assistant turn, so the reasoning of
/// assistant messages up to and including this index is dropped.
fn last_final_assistant_index(messages: &[ChatMessage]) -> Option<usize> {
    messages.iter().rposition(|message| match message {
        ChatMessage::Assistant { content, .. } => has_final(content),
        _ => false,
    })
}

/// Build the tool-call ID to function-name map used by later tool responses.
fn tool_call_names(messages: &[ChatMessage]) -> HashMap<String, String> {
    let mut names = HashMap::new();
    for message in messages {
        let ChatMessage::Assistant { content, .. } = message else {
            continue;
        };
        for tool_call in content.tool_calls() {
            names.insert(tool_call.id.clone(), tool_call.name.clone());
        }
    }
    names
}

/// Map supported reasoning-effort values onto Harmony's efforts.
fn harmony_reasoning_effort(reasoning_effort: Option<&EffortValue>) -> Result<&'static str> {
    match reasoning_effort.and_then(EffortValue::as_str) {
        Some("low") => Ok("low"),
        Some("medium") => Ok("medium"),
        Some("high") => Ok("high"),
        _ => Err(Error::InvalidReasoningEffort(format!(
            "reasoning_effort={} is not supported by Harmony. Supported values are: low, medium, high.",
            reasoning_effort.unwrap_or(&EffortValue::from("none"))
        ))),
    }
}

/// Resolve the system start date from the environment or the current date.
fn env_system_start_date() -> String {
    std::env::var(SYSTEM_START_DATE_ENV)
        .ok()
        .filter(|date| !date.is_empty())
        .unwrap_or_else(current_date)
}

/// Format today's date as `YYYY-MM-DD`, preferring local time.
fn current_date() -> String {
    const DATE_FORMAT: &[time::format_description::FormatItem<'static>] =
        format_description!("[year]-[month]-[day]");
    let now = time::OffsetDateTime::now_local().unwrap_or_else(|_| time::OffsetDateTime::now_utc());
    now.format(DATE_FORMAT).expect("static date format should be valid")
}

/// Resolve the env flag that places leading instructions in system identity.
fn env_use_harmony_system_instructions() -> bool {
    std::env::var(HARMONY_SYSTEM_INSTRUCTIONS_ENV)
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
        .is_some_and(|value| value != 0)
}

#[cfg(test)]
mod tests;
