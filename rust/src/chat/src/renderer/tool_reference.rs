// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `tool_reference` parts on renderers with no native form of one.
//!
//! A reference names a tool that a tool search loaded. A renderer that cannot
//! expand or name it writes the referenced tools' definitions in its place,
//! one schema line per tool, as Python vLLM's `render_loaded_tools` writes the
//! tools a Responses `tool_search_output` loads. A run of adjacent references
//! is one text, so it reads as Python's tool-message text whatever separator
//! the renderer puts between content parts.

use std::borrow::Cow;

use itertools::Itertools as _;
use serde::Serialize;
use serde_json::Value;
use serde_json_fmt::JsonFormat;

use crate::request::{ChatContent, ChatContentPart, ChatTool, ResolvedToolContext};

/// A tool as Python's Responses `FunctionTool` dumps it with `exclude_none`,
/// leaving out `strict` and `defer_loading`, in that model's field order.
#[serde_with::skip_serializing_none]
#[derive(Serialize)]
struct SchemaLine<'a> {
    name: &'a str,
    parameters: Option<&'a Value>,
    #[serde(rename = "type")]
    tool_type: &'static str,
    description: Option<&'a str>,
}

impl ChatContent {
    /// The content with each run of adjacent `tool_reference` parts replaced
    /// by one text part holding the referenced tools' schema lines. Borrowed
    /// unchanged when there are no references.
    pub(super) fn tool_references_as_schema_lines(
        &self,
        tool_context: &ResolvedToolContext,
    ) -> Cow<'_, Self> {
        let Self::Parts(parts) = self else {
            return Cow::Borrowed(self);
        };
        if self.tool_references().next().is_none() {
            return Cow::Borrowed(self);
        }
        let parts = parts
            .iter()
            .enumerate()
            .filter_map(|(index, part)| match part {
                ChatContentPart::ToolReference { .. } => {
                    run_schema_lines(tool_context, parts, index).map(ChatContentPart::text)
                }
                part => Some(part.clone()),
            })
            .collect();
        Cow::Owned(Self::Parts(parts))
    }
}

/// The schema lines of the run of `tool_reference` parts that the reference at
/// `parts[index]` starts, or `None` when it continues a run. A renderer that
/// writes parts in place, so that media keep their part index, writes each run
/// once, at its first part.
pub(super) fn run_schema_lines(
    tool_context: &ResolvedToolContext,
    parts: &[ChatContentPart],
    index: usize,
) -> Option<String> {
    fn reference(part: &ChatContentPart) -> Option<&str> {
        match part {
            ChatContentPart::ToolReference { name } => Some(name),
            _ => None,
        }
    }
    if index > 0 && reference(&parts[index - 1]).is_some() {
        return None;
    }
    let lines = parts[index..]
        .iter()
        .map_while(reference)
        .map(|name| match tool_context.tool(name) {
            Some(tool) => schema_line(tool),
            // `--exclude-tools-when-tool-choice-none` dropped the request-level
            // tools after the references were checked, leaving only the name.
            None => name.to_owned(),
        })
        .join("\n");
    Some(lines)
}

/// `json.dumps(schema, ensure_ascii=False)` of one tool's schema line.
fn schema_line(tool: &ChatTool) -> String {
    let schema = SchemaLine {
        name: &tool.name,
        parameters: (!tool.parameters.is_null()).then_some(&tool.parameters),
        tool_type: "function",
        description: tool.description.as_deref(),
    };
    JsonFormat::new()
        .comma(", ")
        .expect("literal comma separator is valid JSON")
        .colon(": ")
        .expect("literal colon separator is valid JSON")
        .ascii(false)
        .format_to_string(&schema)
        .expect("JSON serialization cannot fail")
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};

    use crate::request::{
        ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool, ChatToolChoice,
        ResolvedToolContext,
    };

    fn request(content: Vec<ChatContentPart>, tool_choice: Option<ChatToolChoice>) -> ChatRequest {
        let tool = |name: &str, description: Option<&str>, parameters: Value| ChatTool {
            name: name.to_string(),
            description: description.map(str::to_string),
            parameters,
            strict: Some(true),
            defer_loading: Some(true),
        };
        let tools = vec![
            tool(
                "get_weather",
                Some("Get the \"weather\" — 天气\nin a city"),
                json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                }),
            ),
            tool("ping", None, json!({"type": "object", "properties": {}})),
            tool("noparams", None, Value::Null),
        ];
        let messages = vec![ChatMessage::tool_response(content, "call_1")];
        ChatRequest {
            tool_context: ResolvedToolContext::new(&messages, tools, tool_choice, true).unwrap(),
            messages,
            ..ChatRequest::for_test()
        }
    }

    fn schema_lines(request: &ChatRequest) -> ChatContent {
        let ChatMessage::ToolResponse { content, .. } = &request.messages[0] else {
            unreachable!();
        };
        content.tool_references_as_schema_lines(&request.tool_context).into_owned()
    }

    /// The expected text is Python's `render_loaded_tools` output for the same
    /// tools as Responses function tools, on vLLM `main`.
    #[test]
    fn schema_lines_match_python_render_loaded_tools() {
        let references = ["get_weather", "ping", "noparams"].map(ChatContentPart::tool_reference);
        let content = schema_lines(&request(references.to_vec(), None));

        let ChatContent::Parts(parts) = &content else {
            panic!("expected parts, got {content:?}");
        };
        let [ChatContentPart::Text { text, .. }] = parts.as_slice() else {
            panic!("expected one text part, got {parts:?}");
        };
        assert_eq!(
            text,
            r#"{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, "type": "function", "description": "Get the \"weather\" — 天气\nin a city"}
{"name": "ping", "parameters": {"type": "object", "properties": {}}, "type": "function"}
{"name": "noparams", "type": "function"}"#
        );
    }

    #[test]
    fn each_run_of_references_becomes_one_text_part() {
        let content = schema_lines(&request(
            vec![
                ChatContentPart::tool_reference("ping"),
                ChatContentPart::tool_reference("noparams"),
                ChatContentPart::text("found"),
                ChatContentPart::tool_reference("noparams"),
            ],
            None,
        ));

        expect![[r#"
            Parts(
                [
                    Text {
                        text: "{\"name\": \"ping\", \"parameters\": {\"type\": \"object\", \"properties\": {}}, \"type\": \"function\"}\n{\"name\": \"noparams\", \"type\": \"function\"}",
                        extra_fields: ExtraContentFields(
                            {},
                        ),
                    },
                    Text {
                        text: "found",
                        extra_fields: ExtraContentFields(
                            {},
                        ),
                    },
                    Text {
                        text: "{\"name\": \"noparams\", \"type\": \"function\"}",
                        extra_fields: ExtraContentFields(
                            {},
                        ),
                    },
                ],
            )
        "#]]
        .assert_debug_eq(&content);
    }

    #[test]
    fn references_to_tools_left_out_for_tool_choice_none_keep_their_names() {
        let mut request = request(
            vec![ChatContentPart::tool_reference("ping")],
            Some(ChatToolChoice::None),
        );
        request.tool_context.exclude_initial_tools_if_none();

        assert_eq!(
            schema_lines(&request),
            ChatContent::Parts(vec![ChatContentPart::text("ping")])
        );
    }
}
