// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Content format of the messages handed to a chat template.
//!
//! In `auto` mode, the format is chosen per message from what the template
//! renders correctly, found once per template by rendering small probe
//! conversations through it. Rendering observes macros, aliases, and
//! `content is string` branches directly, which inspecting the template source
//! has to reconstruct.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use serde_json::Value as JsonValue;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use tracing::{debug, warn};
use vllm_text::backend::hf::HfSpecialTokens;

use super::error::TemplateError;
use super::template::TemplateContext;
use super::{
    TemplateContent, TemplateContentPart, TemplateMessage, TemplateTool, TemplateToolCall,
    TemplateToolDefinition, TemplateToolFunction, effective_template_kwargs,
};
use crate::EffortValue;
use crate::request::{
    ChatContent, ChatContentPart, ChatMessage, ChatOptions, OperatorRole, OperatorText,
};

/// Chat template content format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplateContentFormat {
    /// Content is a simple string.
    #[default]
    String,
    /// Content is a list of structured parts (OpenAI format).
    OpenAi,
}

/// Configurable chat-template content format selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, DeserializeFromStr, SerializeDisplay)]
pub enum ChatTemplateContentFormatOption {
    /// Choose the format per message from what the template renders
    /// correctly.
    #[default]
    Auto,
    /// Always flatten content into plain strings before rendering.
    String,
    /// Always pass content through in OpenAI-compatible structured form.
    OpenAi,
}

impl ChatTemplateContentFormatOption {
    pub const AUTO_LITERAL: &str = "auto";
    pub const OPENAI_LITERAL: &str = "openai";
    pub const STRING_LITERAL: &str = "string";
}

impl FromStr for ChatTemplateContentFormatOption {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case(Self::AUTO_LITERAL) {
            Ok(Self::Auto)
        } else if value.eq_ignore_ascii_case(Self::STRING_LITERAL) {
            Ok(Self::String)
        } else if value.eq_ignore_ascii_case(Self::OPENAI_LITERAL) {
            Ok(Self::OpenAi)
        } else {
            Err(format!(
                "invalid content format `{value}`; expected one of: {}, {}, {}",
                Self::AUTO_LITERAL,
                Self::STRING_LITERAL,
                Self::OPENAI_LITERAL
            ))
        }
    }
}

impl fmt::Display for ChatTemplateContentFormatOption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str(Self::AUTO_LITERAL),
            Self::String => f.write_str(Self::STRING_LITERAL),
            Self::OpenAi => f.write_str(Self::OPENAI_LITERAL),
        }
    }
}

/// Renderer inputs that every probe renders with: the same for all requests.
#[derive(Default)]
pub(super) struct ProbeContext<'a> {
    pub(super) special_tokens: Option<&'a HfSpecialTokens>,
    pub(super) template_kwargs: Option<&'a HashMap<String, JsonValue>>,
}

/// Content shapes a chat template renders correctly, found by rendering probe
/// conversations through it.
///
/// A probe passes when the render succeeds, contains every text it was given,
/// and does not print a content-part list into the prompt. The `openai` format
/// turns every role's content into parts, and many templates loop over parts
/// only in user messages, so text parts are probed per role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ContentCapabilities {
    /// A user message with plain-string content.
    string: bool,
    /// Text parts in a message of each role.
    typed_user: bool,
    /// Mixed scalar and text-part user turns can move the template's last
    /// query boundary backwards, retaining stale assistant reasoning.
    user_strings_for_reasoning: bool,
    typed_system: bool,
    typed_developer: bool,
    typed_assistant: bool,
    typed_tool: bool,
    /// Media parts per modality, rendered as something: the prompt differs
    /// from the same message without the part. A media-only template, such as
    /// an ASR model's, may drop the message's text parts.
    typed_image: bool,
    typed_video: bool,
    typed_audio: bool,
}

/// Probe texts; each is checked for in the rendered prompt.
const PROBE_STRING: &str = "PROBE_STRING";
const PROBE_USER: &str = "PROBE_USER";
const PROBE_USER_2: &str = "PROBE_USER_2";
const PROBE_SYSTEM: &str = "PROBE_SYSTEM";
const PROBE_DEVELOPER: &str = "PROBE_DEVELOPER";
const PROBE_ASSISTANT: &str = "PROBE_ASSISTANT";
const PROBE_TOOL: &str = "PROBE_TOOL";

impl ContentCapabilities {
    /// Render the probe conversations with `render`, which renders the
    /// template being probed.
    ///
    /// A template that renders nothing without tools, such as a `tool_use`
    /// template, is probed again with one tool.
    pub(super) fn probe(
        render: &impl Fn(TemplateContext<'_>) -> Result<String, TemplateError>,
        ctx: &ProbeContext<'_>,
    ) -> Self {
        let mut capabilities = Self::probe_with_tools(render, ctx, None);
        if !capabilities.renders_any() {
            capabilities = Self::probe_with_tools(render, ctx, Some(&[probe_tool()]));
        }
        if capabilities.renders_any() {
            debug!(?capabilities, "probed chat template content capabilities");
        } else {
            warn!(
                "chat template renders none of the content probes; using string content. \
                 Set `--chat-template-content-format` if this is wrong."
            );
        }
        capabilities
    }

    /// Render the probe conversations with `tools`; a tool round trip is
    /// always rendered with a tool, since a request carrying one has tools.
    fn probe_with_tools(
        render_template: &impl Fn(TemplateContext<'_>) -> Result<String, TemplateError>,
        ctx: &ProbeContext<'_>,
        tools: Option<&[TemplateTool]>,
    ) -> Self {
        let render = |messages: &[TemplateMessage<'_>], tools: Option<&[TemplateTool]>| {
            render_template(TemplateContext {
                messages,
                add_generation_prompt: true,
                continue_final_message: false,
                tools,
                documents: None,
                template_kwargs: ctx.template_kwargs,
                special_tokens: ctx.special_tokens,
            })
            .ok()
        };
        let passes = |messages: &[TemplateMessage<'_>], expected: &[&str]| {
            render(messages, tools).is_some_and(|prompt| renders_texts(&prompt, expected))
        };

        let typed_tool = render(
            &tool_round_trip(text_parts(&[PROBE_TOOL])),
            Some(&[probe_tool()]),
        )
        .is_some_and(|prompt| renders_texts(&prompt, &[PROBE_USER, PROBE_TOOL]));

        let text_only = [probe_message(
            "user",
            text_parts(&[PROBE_USER, PROBE_USER_2]),
        )];
        let text_only_prompt = render(&text_only, tools);
        let renders_media = |part: TemplateContentPart| {
            let Some(text_only_prompt) = &text_only_prompt else {
                return false;
            };
            let with_media = [probe_message(
                "user",
                TemplateContent::OpenAi(vec![
                    TemplateContentPart::Text {
                        text: PROBE_USER.to_string(),
                    },
                    part,
                    TemplateContentPart::Text {
                        text: PROBE_USER_2.to_string(),
                    },
                ]),
            )];
            let expected: &[&str] = if renders_texts(text_only_prompt, &[PROBE_USER, PROBE_USER_2])
            {
                &[PROBE_USER, PROBE_USER_2]
            } else {
                &[]
            };
            render(&with_media, tools).is_some_and(|prompt| {
                renders_texts(&prompt, expected) && prompt != *text_only_prompt
            })
        };

        let mut capabilities = Self {
            string: passes(
                &[probe_message(
                    "user",
                    TemplateContent::String(PROBE_STRING.to_string()),
                )],
                &[PROBE_STRING],
            ),
            typed_user: passes(
                &[probe_message("user", text_parts(&[PROBE_USER]))],
                &[PROBE_USER],
            ),
            user_strings_for_reasoning: false,
            typed_system: passes(
                &[
                    probe_message("system", text_parts(&[PROBE_SYSTEM])),
                    probe_message("user", text_parts(&[PROBE_USER])),
                ],
                &[PROBE_SYSTEM, PROBE_USER],
            ),
            typed_developer: passes(
                &[
                    probe_message("developer", text_parts(&[PROBE_DEVELOPER])),
                    probe_message("user", text_parts(&[PROBE_USER])),
                ],
                &[PROBE_DEVELOPER, PROBE_USER],
            ),
            typed_assistant: passes(
                &[
                    probe_message("user", text_parts(&[PROBE_USER])),
                    probe_message("assistant", text_parts(&[PROBE_ASSISTANT])),
                    probe_message("user", text_parts(&[PROBE_USER_2])),
                ],
                &[PROBE_USER, PROBE_ASSISTANT, PROBE_USER_2],
            ),
            typed_tool,
            typed_image: renders_media(TemplateContentPart::Image),
            typed_video: renders_media(TemplateContentPart::Video),
            typed_audio: renders_media(TemplateContentPart::Audio),
        };
        // Only dual-format templates can mistake a structured latest user
        // turn for part of the prior query. Compare the same visible history
        // and change just that latest turn's shape.
        if capabilities.string && capabilities.typed_user {
            const PRIOR: &str = "PROBE_PRIOR_QUERY";
            const LATEST: &str = "PROBE_LATEST_QUERY";
            const STALE: &str = "PROBE_STALE_REASONING";
            let assistant_content = if capabilities.typed_assistant {
                text_parts(&[PROBE_ASSISTANT])
            } else {
                TemplateContent::String(PROBE_ASSISTANT.to_string())
            };
            let mut messages = [
                probe_message("user", TemplateContent::String(PRIOR.to_string())),
                TemplateMessage {
                    reasoning: Some(STALE.to_string()),
                    reasoning_content: Some(STALE.to_string()),
                    ..probe_message("assistant", assistant_content)
                },
                probe_message("user", TemplateContent::String(LATEST.to_string())),
            ];
            let expected = &[PRIOR, PROBE_ASSISTANT, LATEST];
            let scalar_omits_reasoning = render(&messages, tools)
                .is_some_and(|prompt| renders_texts(&prompt, expected) && !prompt.contains(STALE));
            messages[2].content = text_parts(&[LATEST]);
            capabilities.user_strings_for_reasoning = scalar_omits_reasoning
                && render(&messages, tools).is_some_and(|prompt| {
                    renders_texts(&prompt, expected) && prompt.contains(STALE)
                });
        }
        capabilities
    }

    fn renders_any(&self) -> bool {
        self.string || self.typed_user || self.typed_image || self.typed_video || self.typed_audio
    }

    /// Normalize text-part user turns only in an entirely textual user
    /// history. A structured non-text turn cannot become a string without
    /// changing its representation, so keep the existing formats throughout
    /// those histories rather than moving the query boundary backwards.
    pub(super) fn normalize_user_text_parts(&self, messages: &[ChatMessage]) -> bool {
        self.user_strings_for_reasoning
            && messages.iter().all(|message| match message {
                ChatMessage::User {
                    content: ChatContent::Parts(parts),
                } => parts.iter().all(|part| matches!(part, ChatContentPart::Text { .. })),
                _ => true,
            })
    }

    /// Choose the content format for one message, preserving media and role
    /// capabilities independently. Text-only user histories may use strings
    /// when the probed reasoning boundary requires a consistent shape.
    pub(super) fn content_format_for(
        &self,
        message: &ChatMessage,
        normalize_user_text_parts: bool,
    ) -> ChatTemplateContentFormat {
        if self.renders_parts(message, normalize_user_text_parts) {
            ChatTemplateContentFormat::OpenAi
        } else if self.string || !self.typed_user {
            ChatTemplateContentFormat::String
        } else {
            ChatTemplateContentFormat::OpenAi
        }
    }

    fn renders_parts(&self, message: &ChatMessage, normalize_user_text_parts: bool) -> bool {
        match message {
            // Media parts were probed in a user message, where a media-only
            // template may drop the text parts beside them.
            ChatMessage::User { content } => match self.renders_media(content) {
                Some(renders_media) => renders_media,
                None => {
                    self.typed_user
                        && (!self.string
                            || match content {
                                ChatContent::Text(_) => false,
                                ChatContent::Parts(parts) => {
                                    !normalize_user_text_parts
                                        || !self.user_strings_for_reasoning
                                        || parts.iter().any(|part| {
                                            !matches!(part, ChatContentPart::Text { .. })
                                        })
                                }
                            })
                }
            },
            ChatMessage::System { content }
            | ChatMessage::ToolDeclaration {
                text:
                    Some(OperatorText {
                        role: OperatorRole::System,
                        content,
                    }),
                ..
            } => self.typed_system && self.renders_media(content) != Some(false),
            ChatMessage::Assistant { .. } => self.typed_assistant,
            ChatMessage::ToolResponse { content, .. } => {
                self.typed_tool && self.renders_media(content) != Some(false)
            }
            // Lowered to another role before this, unless the template names
            // it.
            ChatMessage::Developer { content }
            | ChatMessage::ToolDeclaration {
                text:
                    Some(OperatorText {
                        role: OperatorRole::Developer,
                        content,
                    }),
                ..
            } => self.typed_developer && self.renders_media(content) != Some(false),
            // A developer message with empty content.
            ChatMessage::ToolDeclaration { text: None, .. } => self.typed_developer,
            // Not probed: how the template handles this role is unknown.
            ChatMessage::Custom { .. } => false,
        }
    }

    /// Whether the template renders every media part of `content`; `None` if
    /// it has none.
    fn renders_media(&self, content: &ChatContent) -> Option<bool> {
        let ChatContent::Parts(parts) = content else {
            return None;
        };
        let mut media = parts
            .iter()
            .filter_map(|part| match part {
                ChatContentPart::Text { .. } | ChatContentPart::ToolReference { .. } => None,
                ChatContentPart::ImageUrl { .. } => Some(self.typed_image),
                ChatContentPart::VideoUrl { .. } => Some(self.typed_video),
                ChatContentPart::InputAudio { .. } | ChatContentPart::AudioUrl { .. } => {
                    Some(self.typed_audio)
                }
            })
            .peekable();
        media.peek().is_some().then(|| media.all(|renders| renders))
    }
}

/// Whether the template renders `tool_reference` parts, as GLM-5.3's prints
/// each referenced tool's definition from `tools`: a tool result referencing a
/// deferred tool must print that tool's description more often than the same
/// result as text. Python only checks the source for "tool_reference", which
/// a template may mention without expanding the part.
pub(super) fn renders_tool_references(
    render: &impl Fn(TemplateContext<'_>) -> Result<String, TemplateError>,
    ctx: &ProbeContext<'_>,
) -> bool {
    let mut tool = probe_tool();
    tool.function.defer_loading = Some(true);
    let name = tool.function.name.clone();
    let description = tool.function.description.clone().expect("probe tool has a description");
    let tools = [tool];
    let descriptions = |tool_result| {
        render(TemplateContext {
            messages: &tool_round_trip(tool_result),
            add_generation_prompt: true,
            continue_final_message: false,
            tools: Some(&tools),
            documents: None,
            template_kwargs: ctx.template_kwargs,
            special_tokens: ctx.special_tokens,
        })
        .ok()
        .map(|prompt| prompt.matches(description.as_str()).count())
    };
    let referenced = descriptions(TemplateContent::OpenAi(vec![
        TemplateContentPart::ToolReference { name },
    ]));
    let unreferenced = descriptions(text_parts(&[PROBE_TOOL]));
    matches!((referenced, unreferenced), (Some(referenced), Some(unreferenced)) if referenced > unreferenced)
}

/// The effort to use for `none` if the template cannot turn reasoning off with
/// it, as Python resolves Anthropic disabled thinking: `low` if a user turn in
/// `content_format` fails to render with `none` or renders as with a thinking
/// effort (GLM-5.3 renders unknown efforts as `max`).
pub(super) fn none_effort_fallback(
    render: &impl Fn(TemplateContext<'_>) -> Result<String, TemplateError>,
    ctx: &ProbeContext<'_>,
    content_format: ChatTemplateContentFormat,
) -> Option<&'static str> {
    let content = match content_format {
        ChatTemplateContentFormat::String => TemplateContent::String(PROBE_USER.to_string()),
        ChatTemplateContentFormat::OpenAi => text_parts(&[PROBE_USER]),
    };
    let messages = [probe_message("user", content)];
    let defaults = ctx.template_kwargs.cloned().unwrap_or_default();
    let render_with = |effort: &str| {
        let chat_options = ChatOptions {
            reasoning_effort: Some(EffortValue::from(effort)),
            ..Default::default()
        };
        let template_kwargs = effective_template_kwargs(&defaults, &chat_options);
        render(TemplateContext {
            messages: &messages,
            add_generation_prompt: true,
            continue_final_message: false,
            tools: None,
            documents: None,
            template_kwargs: Some(&template_kwargs),
            special_tokens: ctx.special_tokens,
        })
        .ok()
    };
    let none = render_with("none");
    let keeps_reasoning = none.is_none()
        || ["low", "medium", "high", "xhigh", "max"]
            .into_iter()
            .any(|effort| render_with(effort) == none);
    keeps_reasoning.then(|| {
        debug!("chat template does not turn reasoning off with reasoning_effort=none");
        "low"
    })
}

/// A user turn, an assistant call of the probe tool, and the call's result.
fn tool_round_trip(tool_result: TemplateContent) -> [TemplateMessage<'static>; 3] {
    [
        probe_message("user", text_parts(&[PROBE_USER])),
        TemplateMessage {
            tool_calls: Some(vec![TemplateToolCall {
                // 9 alphanumeric characters: Mistral templates reject other IDs.
                id: "call00000".to_string(),
                r#type: "function",
                function: TemplateToolFunction {
                    name: probe_tool().function.name,
                    arguments: JsonValue::Object(Default::default()),
                },
            }]),
            ..probe_message("assistant", text_parts(&[""]))
        },
        TemplateMessage {
            tool_call_id: Some("call00000".to_string()),
            ..probe_message("tool", tool_result)
        },
    ]
}

pub(super) fn probe_message(
    role: &'static str,
    content: TemplateContent,
) -> TemplateMessage<'static> {
    TemplateMessage {
        role,
        content,
        tools: None,
        reasoning: None,
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
    }
}

fn text_parts(texts: &[&str]) -> TemplateContent {
    TemplateContent::OpenAi(
        texts
            .iter()
            .map(|text| TemplateContentPart::Text {
                text: text.to_string(),
            })
            .collect(),
    )
}

/// The tool a probe declares when it renders with tools.
pub(super) fn probe_tool() -> TemplateTool {
    TemplateTool {
        tool_type: "function",
        function: TemplateToolDefinition {
            name: "get_weather".to_string(),
            description: Some("Get the weather for a city.".to_string()),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }),
            strict: None,
            defer_loading: None,
        },
    }
}

/// Whether `prompt` contains every expected text and no content-part list,
/// which MiniJinja prints as `[{'type': 'text', 'text': ...}]` and `tojson` as
/// `[{"type": "text", "text": ...}]`.
fn renders_texts(prompt: &str, expected: &[&str]) -> bool {
    const PART_TYPES: [&str; 8] = [
        "'type': 'text'",
        "'type': 'image'",
        "'type': 'video'",
        "'type': 'audio'",
        r#""type": "text""#,
        r#""type": "image""#,
        r#""type": "video""#,
        r#""type": "audio""#,
    ];
    expected.iter().all(|text| prompt.contains(text))
        && !PART_TYPES.iter().any(|part| prompt.contains(part))
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use vllm_text::backend::hf::{HfSpecialTokens, NamedSpecialToken};

    use super::{
        ChatTemplateContentFormat, ChatTemplateContentFormatOption, ContentCapabilities,
        ProbeContext,
    };
    use crate::renderer::hf::template::CompiledChatTemplate;
    use crate::renderer::test_utils::tool;
    use crate::request::{ChatContentPart, ChatMessage, OperatorRole};

    /// Probe `template` with generic special tokens, as a model's tokenizer
    /// config provides them.
    fn probe(template: &str) -> ContentCapabilities {
        let special_tokens = HfSpecialTokens {
            bos_token: Some(NamedSpecialToken::Text("<s>".to_string())),
            eos_token: Some(NamedSpecialToken::Text("</s>".to_string())),
            ..Default::default()
        };
        let ctx = ProbeContext {
            special_tokens: Some(&special_tokens),
            template_kwargs: None,
        };
        let template = CompiledChatTemplate::new(
            template.to_string(),
            ChatTemplateContentFormatOption::String,
            None,
            &ctx,
        )
        .expect("template should compile");
        ContentCapabilities::probe(&|ctx| template.apply(ctx), &ctx)
    }

    /// Whether strings render, then the roles and media modalities whose parts
    /// render.
    fn summary(capabilities: ContentCapabilities) -> String {
        let ContentCapabilities {
            string,
            typed_user,
            user_strings_for_reasoning: _,
            typed_system,
            typed_developer,
            typed_assistant,
            typed_tool,
            typed_image,
            typed_video,
            typed_audio,
        } = capabilities;
        let names = |flags: &[(bool, &str)]| {
            flags
                .iter()
                .filter(|(flag, _)| *flag)
                .map(|(_, name)| *name)
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            "string={:5} parts=[{}] media=[{}]",
            string,
            names(&[
                (typed_user, "user"),
                (typed_system, "system"),
                (typed_developer, "developer"),
                (typed_assistant, "assistant"),
                (typed_tool, "tool"),
            ]),
            names(&[
                (typed_image, "image"),
                (typed_video, "video"),
                (typed_audio, "audio"),
            ]),
        )
    }

    fn format_name(format: ChatTemplateContentFormat) -> &'static str {
        match format {
            ChatTemplateContentFormat::String => "string",
            ChatTemplateContentFormat::OpenAi => "openai",
        }
    }

    fn image() -> ChatContentPart {
        ChatContentPart::image_url("https://example.com/a.png")
    }

    fn audio() -> ChatContentPart {
        ChatContentPart::audio_url("https://example.com/a.wav")
    }

    fn user_text_parts() -> ChatMessage {
        ChatMessage::user(vec![ChatContentPart::text("a"), ChatContentPart::text("b")])
    }

    #[test]
    fn string_reasoning_boundary_only_normalizes_text_parts() {
        let capabilities = ContentCapabilities {
            string: true,
            typed_user: true,
            user_strings_for_reasoning: true,
            typed_system: false,
            typed_developer: false,
            typed_assistant: false,
            typed_tool: false,
            typed_image: true,
            typed_video: true,
            typed_audio: true,
        };
        for content in [vec![ChatContentPart::text("text")], Vec::new()] {
            assert_eq!(
                capabilities.content_format_for(&ChatMessage::user(content), true),
                ChatTemplateContentFormat::String
            );
        }
        assert!(capabilities.normalize_user_text_parts(&[
            ChatMessage::user("a"),
            user_text_parts(),
            ChatMessage::user(Vec::<ChatContentPart>::new()),
        ]));
        for part in [
            image(),
            ChatContentPart::video_url("https://example.com/a.mp4"),
            audio(),
            ChatContentPart::input_audio("test", None),
            ChatContentPart::tool_reference("lookup"),
        ] {
            let structured = ChatMessage::user(vec![part]);
            assert_eq!(
                capabilities.content_format_for(&structured, true),
                ChatTemplateContentFormat::OpenAi
            );
            for history in [
                [user_text_parts(), structured.clone()],
                [structured.clone(), user_text_parts()],
            ] {
                let normalize = capabilities.normalize_user_text_parts(&history);
                assert!(!normalize);
                for message in &history {
                    assert_eq!(
                        capabilities.content_format_for(message, normalize),
                        ChatTemplateContentFormat::OpenAi
                    );
                }
            }
        }
    }

    #[test]
    fn content_format_per_capabilities_and_request() {
        let none = ContentCapabilities {
            string: false,
            typed_user: false,
            user_strings_for_reasoning: false,
            typed_system: false,
            typed_developer: false,
            typed_assistant: false,
            typed_tool: false,
            typed_image: false,
            typed_video: false,
            typed_audio: false,
        };
        let capabilities = [
            (
                "all",
                ContentCapabilities {
                    string: true,
                    typed_user: true,
                    user_strings_for_reasoning: false,
                    typed_system: true,
                    typed_developer: true,
                    typed_assistant: true,
                    typed_tool: true,
                    typed_image: true,
                    typed_video: true,
                    typed_audio: true,
                },
            ),
            (
                "string",
                ContentCapabilities {
                    string: true,
                    ..none
                },
            ),
            (
                "text_parts",
                ContentCapabilities {
                    string: true,
                    typed_user: true,
                    typed_system: true,
                    typed_developer: true,
                    typed_assistant: true,
                    typed_tool: true,
                    ..none
                },
            ),
            (
                "user_parts",
                ContentCapabilities {
                    string: true,
                    typed_user: true,
                    typed_image: true,
                    ..none
                },
            ),
            (
                "parts_only",
                ContentCapabilities {
                    typed_user: true,
                    typed_system: true,
                    typed_image: true,
                    ..none
                },
            ),
            (
                "audio_only",
                ContentCapabilities {
                    typed_audio: true,
                    ..none
                },
            ),
            ("none", none),
        ];
        let messages = [
            ("user", ChatMessage::user("u")),
            ("user_text_parts", user_text_parts()),
            (
                "user_image",
                ChatMessage::user(vec![image(), ChatContentPart::text("a")]),
            ),
            (
                "user_audio",
                ChatMessage::user(vec![audio(), ChatContentPart::text("a")]),
            ),
            (
                "user_image_audio",
                ChatMessage::user(vec![image(), audio()]),
            ),
            ("system", ChatMessage::system("s")),
            ("system_image", ChatMessage::system(vec![image()])),
            ("assistant", ChatMessage::assistant_text("a")),
            ("tool", ChatMessage::tool_response("t", "call00000")),
            (
                "tool_image",
                ChatMessage::tool_response(vec![image()], "call00000"),
            ),
            ("developer", ChatMessage::developer("d")),
            ("developer_image", ChatMessage::developer(vec![image()])),
            (
                "declaration",
                ChatMessage::tool_declaration(vec![tool(
                    "lookup",
                    "Look up",
                    serde_json::json!({"type": "object"}),
                    false,
                )]),
            ),
            ("custom", ChatMessage::custom("c", "c")),
        ];

        let header = capabilities.iter().map(|(name, _)| format!(" {name:11}"));
        let rows = messages.iter().map(|(name, message)| {
            let formats = capabilities.iter().map(|(_, capabilities)| {
                format!(
                    " {:11}",
                    format_name(capabilities.content_format_for(message, false))
                )
            });
            format!("{name:18}{}", formats.collect::<String>())
        });
        let table = std::iter::once(format!("{:18}{}", "", header.collect::<String>()))
            .chain(rows)
            .map(|line| line.trim_end().to_string())
            .collect::<Vec<_>>()
            .join("\n");
        expect![[r#"
                               all         string      text_parts  user_parts  parts_only  audio_only  none
            user               string      string      string      string      openai      string      string
            user_text_parts    openai      string      openai      openai      openai      string      string
            user_image         openai      string      string      openai      openai      string      string
            user_audio         openai      string      string      string      openai      openai      string
            user_image_audio   openai      string      string      string      openai      string      string
            system             openai      string      openai      string      openai      string      string
            system_image       openai      string      string      string      openai      string      string
            assistant          openai      string      openai      string      openai      string      string
            tool               openai      string      openai      string      openai      string      string
            tool_image         openai      string      string      string      openai      string      string
            developer          openai      string      openai      string      openai      string      string
            developer_image    openai      string      string      string      openai      string      string
            declaration        openai      string      openai      string      openai      string      string
            custom             string      string      string      string      openai      string      string"#]].assert_eq(&table);
    }

    /// Chat template constructs that decide the content format, each distilled
    /// from a public model's template, with messages that exercise it.
    #[test]
    fn probes_chat_template_constructs() {
        // Every role's content may be parts.
        const PARTS_EVERY_ROLE: &str = "{%- for m in messages %}<{{ m.role }}>{%- if m.content is string %}{{ m.content }}{%- else %}{%- for p in m.content %}{%- if p.type == 'image' %}<image>{%- elif p.type == 'video' %}<video>{%- elif p.type == 'text' %}{{ p.text }}{%- endif %}{%- endfor %}{%- endif %}{%- endfor %}";
        // Only user content may be parts; other roles print it.
        const PARTS_IN_USER: &str = "{%- for m in messages %}<{{ m.role }}>{%- if m.role == 'user' and m.content is not string %}{%- for p in m.content %}{%- if p.type == 'image' %}<image>{%- elif p.type == 'text' %}{{ p.text }}{%- endif %}{%- endfor %}{%- else %}{{ m.content }}{%- endif %}{%- endfor %}";
        // Parts are looped over without a string branch.
        const PARTS_ONLY: &str = "{%- for m in messages %}<{{ m.role }}>{%- for p in m.content %}{%- if p.type == 'image' %}<image>{%- else %}{{ p.text }}{%- endif %}{%- endfor %}{%- endfor %}";
        // Developer content is printed; other roles may be parts.
        const DEVELOPER_PRINTED: &str = "{%- for m in messages %}<{{ m.role }}>{%- if m.role == 'developer' or m.content is string %}{{ m.content }}{%- else %}{%- for p in m.content %}{%- if p.type == 'image' %}<image>{%- elif p.type == 'text' %}{{ p.text }}{%- endif %}{%- endfor %}{%- endif %}{%- endfor %}";
        let lookup = || {
            vec![tool(
                "lookup",
                "Look up",
                serde_json::json!({"type": "object"}),
                false,
            )]
        };
        let cases: Vec<(&str, &str, Vec<ChatMessage>)> = vec![
            // Qwen3: content is printed.
            (
                "strings",
                "{%- for m in messages %}<{{ m.role }}>{{ m.content }}{%- endfor %}",
                vec![user_text_parts()],
            ),
            // LFM2.5: content that is not a string is printed as JSON.
            (
                "strings_or_json",
                "{%- for m in messages %}<{{ m.role }}>{{ m.content if m.content is string else m.content | tojson }}{%- endfor %}",
                vec![user_text_parts()],
            ),
            // Qwen3.5.
            (
                "parts_every_role",
                PARTS_EVERY_ROLE,
                vec![ChatMessage::system("s"), ChatMessage::user(vec![image()])],
            ),
            // GLM-4.5: tool results are printed.
            (
                "tool_content_printed",
                "{%- for m in messages %}{%- if m.role == 'tool' %}<tool_response>{{ m.content }}</tool_response>{%- elif m.content is string %}{{ m.content }}{%- else %}{%- for p in m.content %}{%- if p.type == 'text' %}{{ p.text }}{%- endif %}{%- endfor %}{%- endif %}{%- endfor %}",
                vec![
                    ChatMessage::user("u"),
                    ChatMessage::tool_response("t", "call00000"),
                ],
            ),
            // InternVL2.5: system content is printed.
            (
                "system_content_printed",
                PARTS_IN_USER,
                vec![ChatMessage::system("s"), ChatMessage::user(vec![image()])],
            ),
            // GLM-4.1V: assistant content is printed.
            (
                "assistant_content_printed",
                PARTS_IN_USER,
                vec![
                    ChatMessage::user(vec![image()]),
                    ChatMessage::assistant_text("a"),
                    ChatMessage::user("u"),
                ],
            ),
            // Nemotron-Nano-12B-v2-VL: audio parts are skipped.
            (
                "audio_skipped_image",
                PARTS_EVERY_ROLE,
                vec![ChatMessage::user(vec![image()])],
            ),
            (
                "audio_skipped_audio",
                PARTS_EVERY_ROLE,
                vec![ChatMessage::user(vec![audio()])],
            ),
            // LLaVA-1.5.
            ("parts_only", PARTS_ONLY, vec![ChatMessage::user("u")]),
            (
                "parts_only_unprobed_role",
                PARTS_ONLY,
                vec![ChatMessage::custom("c", "c"), ChatMessage::user("u")],
            ),
            (
                "developer_content_printed",
                DEVELOPER_PRINTED,
                vec![
                    ChatMessage::developer("d"),
                    ChatMessage::user(vec![image()]),
                ],
            ),
            // A tool declaration is a message of its text's role.
            (
                "declaration_developer",
                DEVELOPER_PRINTED,
                vec![
                    ChatMessage::tool_declaration_with_text(lookup(), OperatorRole::Developer, "d"),
                    ChatMessage::user(vec![image()]),
                ],
            ),
            (
                "declaration_system",
                DEVELOPER_PRINTED,
                vec![
                    ChatMessage::tool_declaration_with_text(lookup(), OperatorRole::System, "s"),
                    ChatMessage::user(vec![image()]),
                ],
            ),
            // Qwen3-ASR: text is dropped, audio becomes audio tokens.
            (
                "audio_only",
                "{%- for m in messages %}{%- if m.content is not string %}{%- for p in m.content %}{%- if p.type == 'audio' %}<|audio|>{%- endif %}{%- endfor %}{%- endif %}{%- endfor %}",
                vec![ChatMessage::user(vec![audio(), ChatContentPart::text("a")])],
            ),
            // Hermes 2 Pro `tool_use`: renders only with tools.
            (
                "tools_required",
                "{%- if not tools %}{{ raise_exception('tools required') }}{%- endif %}{%- for m in messages %}{{ m.content }}{%- endfor %}",
                vec![ChatMessage::user("u")],
            ),
            // Llama 3: `bos_token` is concatenated with the content.
            (
                "bos_token_concatenated",
                "{%- for m in messages %}{%- set content = m.content %}{%- if loop.first %}{%- set content = bos_token + content %}{%- endif %}{{ content }}{%- endfor %}",
                vec![ChatMessage::user("u")],
            ),
            // A part-rendering macro that no message reaches.
            (
                "unused_part_macro",
                "{%- macro render(content) %}{%- for p in content %}{{ p.text }}{%- endfor %}{%- endmacro %}{%- for m in messages %}{{ m.role + ': ' + m.content }}{%- endfor %}",
                vec![user_text_parts()],
            ),
            // MiMo-V2.5: a macro renders the content passed to it.
            (
                "macro_bound_to_content",
                "{%- macro render_content(message_content) %}{%- if message_content is string %}{{ message_content }}{%- else %}{%- for content in message_content %}{%- if content.type == 'image' %}<image>{%- else %}{{ content.text }}{%- endif %}{%- endfor %}{%- endif %}{%- endmacro %}{%- for m in messages %}{{ render_content(m.content) }}{%- endfor %}",
                vec![ChatMessage::user(vec![image()])],
            ),
            // TranslateGemma: only its own input format renders.
            (
                "custom_input_format",
                "{%- for m in messages %}{%- if m.content is string or m.content[0].source_lang_code is not defined %}{{ raise_exception('expected source_lang_code') }}{%- endif %}{{ m.content[0].text }}{%- endfor %}",
                vec![ChatMessage::user("u")],
            ),
        ];

        let snapshot = cases
            .iter()
            .map(|(name, template, messages)| {
                let capabilities = probe(template);
                assert!(!capabilities.user_strings_for_reasoning, "{name}");
                let normalize = capabilities.normalize_user_text_parts(messages);
                let formats: Vec<_> = messages
                    .iter()
                    .map(|message| format_name(capabilities.content_format_for(message, normalize)))
                    .collect();
                format!(
                    "{name:26} {:20} {}",
                    formats.join(","),
                    summary(capabilities),
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        expect![[r#"
            strings                    string               string=true  parts=[] media=[]
            strings_or_json            string               string=true  parts=[] media=[]
            parts_every_role           openai,openai        string=true  parts=[user,system,developer,assistant,tool] media=[image,video]
            tool_content_printed       string,string        string=true  parts=[user,system,developer,assistant] media=[]
            system_content_printed     string,openai        string=true  parts=[user] media=[image]
            assistant_content_printed  openai,string,string string=true  parts=[user] media=[image]
            audio_skipped_image        openai               string=true  parts=[user,system,developer,assistant,tool] media=[image,video]
            audio_skipped_audio        string               string=true  parts=[user,system,developer,assistant,tool] media=[image,video]
            parts_only                 openai               string=false parts=[user,system,developer,assistant,tool] media=[image]
            parts_only_unprobed_role   openai,openai        string=false parts=[user,system,developer,assistant,tool] media=[image]
            developer_content_printed  string,openai        string=true  parts=[user,system,assistant,tool] media=[image]
            declaration_developer      string,openai        string=true  parts=[user,system,assistant,tool] media=[image]
            declaration_system         openai,openai        string=true  parts=[user,system,assistant,tool] media=[image]
            audio_only                 openai               string=false parts=[] media=[audio]
            tools_required             string               string=true  parts=[] media=[]
            bos_token_concatenated     string               string=true  parts=[] media=[]
            unused_part_macro          string               string=true  parts=[] media=[]
            macro_bound_to_content     openai               string=true  parts=[user,system,developer,assistant,tool] media=[image]
            custom_input_format        string               string=false parts=[] media=[]"#]].assert_eq(&snapshot);
    }

    /// A template renders tool references when it expands the referenced
    /// tool's definition, not when it only names the part.
    #[test]
    fn probes_whether_templates_render_tool_references() {
        let cases = [
            (
                "glm_5_3",
                include_str!("../glm5_next/fixtures/glm_5_3.jinja"),
            ),
            (
                "qwen3",
                include_str!("../../../tests/templates/qwen3.jinja"),
            ),
            // Python takes this template's mention of the part for support.
            (
                "names_reference",
                "{%- for m in messages %}{%- if m.content is not string and m.content[0].type == 'tool_reference' %}<ref>{{ m.content[0].name }}</ref>{%- else %}{{ m.content }}{%- endif %}{%- endfor %}{%- for t in tools %}{{ t.function.description }}{%- endfor %}",
            ),
        ];
        let summary = cases
            .iter()
            .map(|(name, template)| {
                let template = CompiledChatTemplate::new(
                    template.to_string(),
                    ChatTemplateContentFormatOption::Auto,
                    None,
                    &ProbeContext::default(),
                )
                .expect("template should compile");
                format!(
                    "{name}: {}",
                    template.renders_tool_references(ChatTemplateContentFormat::OpenAi)
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        expect![[r#"
            glm_5_3: true
            qwen3: false
            names_reference: false"#]]
        .assert_eq(&summary);
    }
}
