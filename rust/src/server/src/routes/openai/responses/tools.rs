// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Function tools of a Responses request, including `namespace` and `custom`
//! tools and the tools declared by `additional_tools` input items.
//!
//! Mirrors the Python frontend (`get_function_tools` and
//! `build_responses_tool_call_name_map` in `vllm/tool_parsers/utils.py`,
//! `_resolve_named_tool_choice` in `responses/protocol.py`, the custom tool
//! input helpers in `responses/utils.py`): the model sees each namespaced
//! function as one flat `<namespace>__<name>` function tool, and a call of
//! that flat name is reported with the function name and its namespace. The
//! flat spelling is defined only by [`ToolIdentity::flat_name`]. A `custom`
//! tool is shown as a function with one string argument, `input`, and a call
//! of it is reported with that argument as its text input.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use itertools::Itertools as _;
use serde_json::{Map, Value, json};
use vllm_chat::ChatTool;

use super::types::{
    CustomTool, CustomToolFormat, NamespaceTool, NamespacedTool, ResponseInputItem, ResponsesInput,
    ResponsesTool,
};
use crate::error::{ApiError, bail_invalid_request};

const NAMESPACE_TOOL_SEPARATOR: &str = "__";

/// Move the tools of `additional_tools` input items into the request tools.
///
/// Mirrors the Python `hoist_additional_tools_items` validator and
/// `_merge_additional_tools` in `responses/protocol.py`. Clients such as Codex
/// declare tools through these items rather than the top-level `tools`, and
/// everything after this reads the request tools, so it runs first. The items
/// leave the input, and their tools follow the top-level ones in input order,
/// one definition per function: a repeated function replaces the earlier
/// definition in place, so the latest one wins (a client resending its
/// history carries every redefinition). A namespace that is already present
/// takes the new description and gains only its new functions. Duplicates
/// within the top-level `tools` alone are kept.
pub(super) fn hoist_additional_tools(input: &mut ResponsesInput, tools: &mut Vec<ResponsesTool>) {
    let ResponsesInput::Items(items) = input else {
        return;
    };
    let mut declared = Vec::new();
    items.retain_mut(|item| match item {
        ResponseInputItem::AdditionalTools(item) => {
            declared.append(&mut item.tools);
            false
        }
        _ => true,
    });
    for tool in declared {
        merge_declared_tool(tools, tool);
    }
}

/// Add one tool of an `additional_tools` item to the request tools.
fn merge_declared_tool(tools: &mut Vec<ResponsesTool>, declared: ResponsesTool) {
    match declared {
        declared @ (ResponsesTool::Function(_) | ResponsesTool::Custom(_)) => {
            let existing = tools.iter_mut().find(|tool| match (&**tool, &declared) {
                (ResponsesTool::Function(a), ResponsesTool::Function(b)) => a.name == b.name,
                (ResponsesTool::Custom(a), ResponsesTool::Custom(b)) => a.name == b.name,
                _ => false,
            });
            match existing {
                Some(existing) => *existing = declared,
                None => tools.push(declared),
            }
        }
        ResponsesTool::Namespace(NamespaceTool {
            name,
            description,
            tools: functions,
        }) => {
            let mut new_functions = Vec::new();
            for function in functions {
                let NamespacedTool::Function(declared) = &function;
                let existing = namespaces_named(tools, &name)
                    .flat_map(|namespace| namespace.tools.iter_mut())
                    .chain(&mut new_functions)
                    .find(|NamespacedTool::Function(existing)| existing.name == declared.name);
                match existing {
                    Some(existing) => *existing = function,
                    None => new_functions.push(function),
                }
            }
            let first = namespaces_named(tools, &name).next();
            match first {
                Some(namespace) => {
                    namespace.description = description;
                    namespace.tools.extend(new_functions);
                }
                None => tools.push(ResponsesTool::Namespace(NamespaceTool {
                    name,
                    description,
                    tools: new_functions,
                })),
            }
        }
        // Hosted tools have no name to merge on.
        built_in => tools.push(built_in),
    }
}

/// The namespace tools named `name`, in request order.
fn namespaces_named<'a>(
    tools: &'a mut [ResponsesTool],
    name: &str,
) -> impl Iterator<Item = &'a mut NamespaceTool> {
    tools.iter_mut().filter_map(move |tool| match tool {
        ResponsesTool::Namespace(namespace) if namespace.name == name => Some(namespace),
        _ => None,
    })
}

/// A function tool as the client names it: a namespace tool's function
/// carries its namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ToolIdentity<'a> {
    pub namespace: Option<&'a str>,
    pub name: &'a str,
}

impl<'a> ToolIdentity<'a> {
    /// The name the model sees: `<namespace>__<name>`, or the bare name.
    pub(super) fn flat_name(self) -> Cow<'a, str> {
        match self.namespace {
            Some(namespace) => Cow::Owned(format!(
                "{namespace}{NAMESPACE_TOOL_SEPARATOR}{}",
                self.name
            )),
            None => Cow::Borrowed(self.name),
        }
    }
}

/// Request-local map from the flat names of namespaced functions back to
/// their identities, and the names of `custom` tools, for reporting calls and
/// resolving `tool_choice`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ResponsesToolNames {
    /// Flat name of each namespaced function -> byte length of its namespace.
    /// Like Python, a later function with the same flat name wins.
    namespaced: HashMap<String, usize>,
    /// Names of the `custom` tools.
    custom: HashSet<String>,
}

impl ResponsesToolNames {
    /// Convert the request tools to the function tools the model is shown, in
    /// request order, together with the names to map calls back.
    pub(super) fn convert(tools: &[ResponsesTool]) -> Result<(Vec<ChatTool>, Self), ApiError> {
        let mut chat_tools = Vec::with_capacity(tools.len());
        let mut namespaced = HashMap::new();
        let mut custom = HashSet::new();
        for tool in tools {
            match tool {
                ResponsesTool::Function(function) => {
                    chat_tools.push(ChatTool::from(function.clone()));
                }
                ResponsesTool::Custom(tool) => {
                    if matches!(tool.format, Some(CustomToolFormat::Grammar(_))) {
                        bail_invalid_request!(
                            param = "tools",
                            "Custom tools with a grammar format are not supported; only \
                             free-form text custom tools are accepted."
                        );
                    }
                    custom.insert(tool.name.clone());
                    chat_tools.push(custom_tool_function(tool));
                }
                ResponsesTool::Namespace(namespace) => {
                    for NamespacedTool::Function(function) in &namespace.tools {
                        let identity = ToolIdentity {
                            namespace: Some(&namespace.name),
                            name: &function.name,
                        };
                        let flat_name = identity.flat_name().into_owned();
                        namespaced.insert(flat_name.clone(), namespace.name.len());
                        chat_tools.push(ChatTool {
                            name: flat_name,
                            ..ChatTool::from(function.clone())
                        });
                    }
                }
                _ => {}
            }
        }
        Ok((chat_tools, Self { namespaced, custom }))
    }

    /// Whether a called tool name is a `custom` tool's.
    pub(super) fn is_custom(&self, called_name: &str) -> bool {
        self.custom.contains(called_name)
    }

    /// The identity of a called tool name. Names of other tools pass through
    /// without a namespace.
    pub(super) fn decode<'a>(&self, called_name: &'a str) -> ToolIdentity<'a> {
        match self.namespaced.get(called_name) {
            Some(&namespace_len) => ToolIdentity {
                namespace: Some(&called_name[..namespace_len]),
                name: &called_name[namespace_len + NAMESPACE_TOOL_SEPARATOR.len()..],
            },
            None => ToolIdentity {
                namespace: None,
                name: called_name,
            },
        }
    }

    /// Resolve a named tool choice to the name the model sees.
    ///
    /// An exact tool name (including a flat `<namespace>__<name>`) wins;
    /// otherwise a function name defined in exactly one namespace selects
    /// that function.
    pub(super) fn resolve_choice(
        &self,
        name: String,
        tools: &[ResponsesTool],
    ) -> Result<String, ApiError> {
        let is_exact = self.namespaced.contains_key(&name)
            || self.custom.contains(&name)
            || tools.iter().any(
                |tool| matches!(tool, ResponsesTool::Function(function) if function.name == name),
            );
        if is_exact {
            return Ok(name);
        }
        let mut candidates = tools
            .iter()
            .filter_map(|tool| match tool {
                ResponsesTool::Namespace(namespace) => Some(namespace),
                _ => None,
            })
            .flat_map(|namespace| {
                namespace
                    .tools
                    .iter()
                    .filter(|NamespacedTool::Function(function)| function.name == name)
                    .map(|_| {
                        ToolIdentity {
                            namespace: Some(&namespace.name),
                            name: &name,
                        }
                        .flat_name()
                        .into_owned()
                    })
            })
            .collect_vec();
        match candidates.len() {
            0 => bail_invalid_request!(
                param = "tool_choice",
                "Tool choice 'function' not found in 'tools' parameter."
            ),
            1 => Ok(candidates.pop().expect("one candidate")),
            _ => bail_invalid_request!(
                param = "tool_choice",
                "Tool choice '{name}' is ambiguous: it is defined in more than one namespace ({}). \
                 Select it by its full '<namespace>__<name>' name.",
                candidates.iter().join(", ")
            ),
        }
    }
}

/// Name of the single string argument of the function a `custom` tool is
/// shown as.
const CUSTOM_TOOL_INPUT_KEY: &str = "input";

/// The function a `custom` tool is shown as: one string argument carrying
/// the tool's free-form input.
fn custom_tool_function(tool: &CustomTool) -> ChatTool {
    ChatTool {
        name: tool.name.clone(),
        description: tool.description.clone(),
        parameters: json!({
            "type": "object",
            "properties": {
                CUSTOM_TOOL_INPUT_KEY: {
                    "type": "string",
                    "description": "The freeform text payload for this tool."
                }
            },
            "required": [CUSTOM_TOOL_INPUT_KEY],
            "additionalProperties": false
        }),
        strict: None,
        defer_loading: None,
    }
}

/// The arguments of a replayed `custom_tool_call` with this input, spelled as
/// Python's `json.dumps` writes them, so a template that prints arguments
/// verbatim renders the same prompt.
pub(super) fn encode_custom_tool_input(input: &str) -> String {
    format!("{{\"{CUSTOM_TOOL_INPUT_KEY}\": {}}}", Value::from(input))
}

/// The input of a completed `custom` tool call. Arguments without a string
/// `input` pass through as the input.
fn decode_custom_tool_input(arguments: &str) -> String {
    match serde_json::from_str::<Map<String, Value>>(arguments) {
        Ok(mut object) => match object.remove(CUSTOM_TOOL_INPUT_KEY) {
            Some(Value::String(input)) => input,
            _ => arguments.to_owned(),
        },
        Err(_) => arguments.to_owned(),
    }
}

/// Decodes the input of a streamed `custom` tool call from its arguments, so
/// streamed input deltas stay a prefix of the final input.
///
/// Input is decoded while the arguments start as `{"input": "`, up to the
/// last complete escape; arguments of any other shape stream no input until
/// the call ends.
#[derive(Debug)]
pub(super) struct CustomToolInputDecoder {
    /// The arguments received so far.
    arguments: String,
    /// The input decoded so far.
    input: String,
    /// End of the arguments decoded into `input`, `Some(0)` until the input
    /// string opens, `None` once decoding stops.
    end: Option<usize>,
}

impl CustomToolInputDecoder {
    pub(super) fn new() -> Self {
        Self {
            arguments: String::new(),
            input: String::new(),
            end: Some(0),
        }
    }

    /// Append an arguments delta, returning the newly decoded input.
    pub(super) fn push(&mut self, delta: &str) -> String {
        self.arguments.push_str(delta);
        let Some(mut end) = self.end else {
            return String::new();
        };
        if end == 0 {
            match input_string_start(&self.arguments) {
                InputStart::Pending => return String::new(),
                InputStart::At(start) => end = start,
                InputStart::Mismatch => {
                    self.end = None;
                    return String::new();
                }
            }
        }
        let (cut, closed) = complete_string_prefix(&self.arguments[end..]);
        match serde_json::from_str::<String>(&format!("\"{}\"", &self.arguments[end..end + cut])) {
            Ok(chunk) => {
                self.input.push_str(&chunk);
                self.end = (!closed).then_some(end + cut);
                chunk
            }
            Err(_) => {
                self.end = None;
                String::new()
            }
        }
    }

    /// Finish the call with its final arguments, by default the streamed
    /// ones. Returns the input delta still to stream, if any, and the input.
    /// Like Python, input that does not extend the streamed input is resent
    /// in full.
    pub(super) fn finish(self, final_arguments: Option<&str>) -> (Option<String>, String) {
        let input = decode_custom_tool_input(final_arguments.unwrap_or(&self.arguments));
        let delta = match input.strip_prefix(self.input.as_str()) {
            Some("") => None,
            Some(rest) => Some(rest.to_owned()),
            None => Some(input.clone()),
        };
        (delta, input)
    }
}

/// Where the text of the `input` string starts in shim arguments.
enum InputStart {
    /// The arguments so far can still start as `{"input": "`.
    Pending,
    /// Byte offset of the string's text.
    At(usize),
    Mismatch,
}

/// Match the `{"input": "` head of shim arguments, with any JSON whitespace
/// between its tokens.
fn input_string_start(arguments: &str) -> InputStart {
    let mut rest = arguments;
    for token in ["{", "\"input\"", ":", "\""] {
        rest = rest.trim_start_matches([' ', '\t', '\n', '\r']);
        match rest.strip_prefix(token) {
            Some(after) => rest = after,
            None if token.starts_with(rest) => return InputStart::Pending,
            None => return InputStart::Mismatch,
        }
    }
    InputStart::At(arguments.len() - rest.len())
}

/// Length of the prefix of JSON string text that ends after the last
/// complete character or escape, and whether the string closes right after
/// it. A high surrogate escape is held back until its pair arrives.
fn complete_string_prefix(text: &str) -> (usize, bool) {
    let bytes = text.as_bytes();
    let mut end = 0;
    while end < bytes.len() {
        let len = match bytes[end] {
            b'"' => return (end, true),
            b'\\' => match bytes.get(end + 1) {
                Some(b'u') if text.get(end + 2..end + 4).is_some_and(is_high_surrogate_prefix) => {
                    12
                }
                Some(b'u') => 6,
                _ => 2,
            },
            _ => 1,
        };
        if end + len > bytes.len() {
            break;
        }
        end += len;
    }
    (end, false)
}

/// Whether the first two hex digits of a `\u` escape make a high surrogate
/// (`D800`..=`DBFF`).
fn is_high_surrogate_prefix(digits: &str) -> bool {
    matches!(
        digits.as_bytes(),
        [b'd' | b'D', b'8' | b'9' | b'a' | b'b' | b'A' | b'B']
    )
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::json;
    use thiserror_ext::AsReport as _;

    use super::*;
    use crate::routes::openai::utils::types::Function;

    fn request_tools(tools: serde_json::Value) -> Vec<ResponsesTool> {
        serde_json::from_value(tools).expect("deserialize tools")
    }

    fn namespace(name: &str, functions: &[&str]) -> serde_json::Value {
        json!({
            "type": "namespace",
            "name": name,
            "description": "Grouped tools.",
            "tools": functions
                .iter()
                .map(|function| json!({"type": "function", "name": function}))
                .collect::<Vec<_>>(),
        })
    }

    #[test]
    fn namespaced_functions_are_shown_flat_in_request_order() {
        let tools = request_tools(json!([
            {"type": "function", "name": "lookup", "description": "Top level."},
            {
                "type": "namespace",
                "name": "crm",
                "description": "CRM tools.",
                "tools": [{
                    "type": "function",
                    "name": "get_contact",
                    "description": "Get a contact.",
                    "parameters": {"type": "object"},
                    "strict": true
                }]
            }
        ]));

        let (shown, _) = ResponsesToolNames::convert(&tools).expect("convert tools");

        let names = shown.iter().map(|tool| tool.name.as_str()).collect::<Vec<_>>();
        assert_eq!(names, ["lookup", "crm__get_contact"]);
        assert_eq!(shown[1].description.as_deref(), Some("Get a contact."));
        assert_eq!(shown[1].parameters, json!({"type": "object"}));
        assert_eq!(shown[1].strict, Some(true));
    }

    #[test]
    fn custom_tools_inside_a_namespace_are_rejected() {
        let error = serde_json::from_value::<Vec<ResponsesTool>>(json!([{
            "type": "namespace",
            "name": "crm",
            "description": "CRM tools.",
            "tools": [{"type": "custom", "name": "raw"}]
        }]))
        .expect_err("custom tool inside a namespace");

        let report = error.to_report_string();
        assert!(report.contains("unknown variant `custom`"), "{report}");
    }

    #[test]
    fn custom_tools_are_shown_as_single_string_functions() {
        let tools = request_tools(json!([{
            "type": "custom",
            "name": "apply_patch",
            "description": "Edit files.",
            "format": {"type": "text"},
            "defer_loading": true
        }]));

        let (shown, names) = ResponsesToolNames::convert(&tools).expect("convert tools");

        expect![[r#"
            [
                Tool {
                    name: "apply_patch",
                    description: Some(
                        "Edit files.",
                    ),
                    parameters: Object {
                        "type": String("object"),
                        "properties": Object {
                            "input": Object {
                                "type": String("string"),
                                "description": String("The freeform text payload for this tool."),
                            },
                        },
                        "required": Array [
                            String("input"),
                        ],
                        "additionalProperties": Bool(false),
                    },
                    strict: None,
                    defer_loading: None,
                },
            ]
        "#]]
        .assert_debug_eq(&shown);
        assert!(names.is_custom("apply_patch") && !names.is_custom("lookup"));
        assert_eq!(
            names.resolve_choice("apply_patch".to_owned(), &tools).expect("resolve"),
            "apply_patch"
        );
    }

    #[test]
    fn custom_tool_input_round_trips_through_its_arguments() {
        for input in ["", "*** Begin Patch\n\"quoted\" \\ \u{e9} \u{1f600}\u{1}"] {
            let arguments = encode_custom_tool_input(input);
            assert_eq!(decode_custom_tool_input(&arguments), input, "{arguments}");
        }
        expect![[r#"{"input": "a\"b\nc"}"#]].assert_eq(&encode_custom_tool_input("a\"b\nc"));
        // Arguments without a string `input` are the input.
        for arguments in ["raw text", "{\"input\": 1}", "[\"x\"]"] {
            assert_eq!(decode_custom_tool_input(arguments), arguments);
        }
    }

    /// Stream `arguments` in chunks of `chunk_len` bytes (at char
    /// boundaries), returning the streamed input deltas and the final input.
    fn stream_custom_input(arguments: &str, chunk_len: usize) -> (Vec<String>, String) {
        let mut decoder = CustomToolInputDecoder::new();
        let mut deltas = Vec::new();
        let mut start = 0;
        while start < arguments.len() {
            let mut end = (start + chunk_len).min(arguments.len());
            while !arguments.is_char_boundary(end) {
                end += 1;
            }
            deltas.push(decoder.push(&arguments[start..end]));
            start = end;
        }
        let (rest, input) = decoder.finish(None);
        deltas.extend(rest);
        (deltas, input)
    }

    #[test]
    fn streamed_custom_input_is_a_prefix_of_the_final_input() {
        let arguments = r#"{"input": "a\"b\n\u00e9 \ud83d\ude00 é"}"#;
        for chunk_len in 1..=arguments.len() {
            let (deltas, input) = stream_custom_input(arguments, chunk_len);
            assert_eq!(input, "a\"b\n\u{e9} \u{1f600} \u{e9}");
            assert_eq!(
                deltas.concat(),
                input,
                "chunk length {chunk_len}: {deltas:?}"
            );
        }
        expect![[r#"
            [
                "",
                "",
                "a",
                "\"b",
                "\n",
                "é ",
                "",
                "",
                "😀",
                " é",
                "",
            ]
        "#]]
        .assert_debug_eq(&stream_custom_input(arguments, 4).0);
        // Arguments of another shape stream their input when the call ends.
        expect![[r#"
            (
                [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "ab",
                ],
                "ab",
            )
        "#]]
        .assert_debug_eq(&stream_custom_input(r#"{"note": 1, "input": "ab"}"#, 4));
        expect![[r#"
            (
                [
                    "",
                    "",
                    "",
                    "",
                    "*** Begin Patch",
                ],
                "*** Begin Patch",
            )
        "#]]
        .assert_debug_eq(&stream_custom_input("*** Begin Patch", 4));
    }

    #[test]
    fn called_flat_names_resolve_to_the_namespaced_function() {
        let (_, names) = ResponsesToolNames::convert(&request_tools(json!([
            {"type": "function", "name": "lookup"},
            namespace("mcp__computer_use", &["get_app_state"]),
        ])))
        .expect("convert tools");

        assert_eq!(
            names.decode("mcp__computer_use__get_app_state"),
            ToolIdentity {
                namespace: Some("mcp__computer_use"),
                name: "get_app_state",
            }
        );
        let bare = |name| ToolIdentity {
            namespace: None,
            name,
        };
        assert_eq!(names.decode("lookup"), bare("lookup"));
        assert_eq!(names.decode("get_app_state"), bare("get_app_state"));
    }

    #[test]
    fn named_tool_choice_resolves_exact_then_unique_function_names() {
        let tools = request_tools(json!([
            {"type": "function", "name": "lookup"},
            namespace("crm", &["get_contact", "lookup", "search"]),
            namespace("docs", &["search"]),
        ]));
        let (_, names) = ResponsesToolNames::convert(&tools).expect("convert tools");
        let resolve = |name: &str| names.resolve_choice(name.to_string(), &tools);

        assert_eq!(resolve("lookup").unwrap(), "lookup");
        assert_eq!(resolve("crm__lookup").unwrap(), "crm__lookup");
        assert_eq!(resolve("get_contact").unwrap(), "crm__get_contact");
        assert_eq!(resolve("docs__search").unwrap(), "docs__search");

        let invalid_tool_choice = |name: &str| {
            let error = resolve(name).expect_err("invalid tool choice");
            let ApiError::InvalidRequest { message, param } = error else {
                panic!("unexpected error: {error:?}");
            };
            assert_eq!(param, Some("tool_choice"));
            message
        };
        assert_eq!(
            invalid_tool_choice("search"),
            "Tool choice 'search' is ambiguous: it is defined in more than one namespace \
             (crm__search, docs__search). Select it by its full '<namespace>__<name>' name."
        );
        assert_eq!(
            invalid_tool_choice("missing"),
            "Tool choice 'function' not found in 'tools' parameter."
        );
    }

    fn additional_tools(tools: serde_json::Value) -> serde_json::Value {
        json!({"type": "additional_tools", "id": "at_1", "role": "developer", "tools": tools})
    }

    fn function(name: &str, description: &str) -> serde_json::Value {
        json!({"type": "function", "name": name, "description": description})
    }

    fn clock(description: &str, functions: serde_json::Value) -> serde_json::Value {
        json!({"type": "namespace", "name": "clock", "description": description, "tools": functions})
    }

    /// Hoist the `additional_tools` items of `input` into `tools`.
    fn hoist(
        input: serde_json::Value,
        tools: serde_json::Value,
    ) -> (ResponsesInput, Vec<ResponsesTool>) {
        let mut input = serde_json::from_value(input).expect("deserialize input");
        let mut tools = request_tools(tools);
        hoist_additional_tools(&mut input, &mut tools);
        (input, tools)
    }

    /// Each tool as `name: description`, with a namespace's functions nested.
    fn summary(tools: &[ResponsesTool]) -> Vec<String> {
        let function = |function: &Function| {
            format!(
                "{}: {}",
                function.name,
                function.description.as_deref().unwrap_or_default()
            )
        };
        tools
            .iter()
            .map(|tool| match tool {
                ResponsesTool::Function(f) => function(f),
                ResponsesTool::Custom(custom) => format!(
                    "custom {}: {}",
                    custom.name,
                    custom.description.as_deref().unwrap_or_default()
                ),
                ResponsesTool::Namespace(namespace) => format!(
                    "{}: {} [{}]",
                    namespace.name,
                    namespace.description,
                    namespace
                        .tools
                        .iter()
                        .map(|NamespacedTool::Function(f)| function(f))
                        .join(", ")
                ),
                built_in => format!("{built_in:?}"),
            })
            .collect()
    }

    #[test]
    fn additional_tools_items_leave_the_input_after_top_level_tools() {
        let (input, tools) = hoist(
            json!([
                additional_tools(json!([clock("", json!([function("sleep", "")]))])),
                {"role": "user", "content": "hi"},
                additional_tools(json!([function("get_time", "")])),
            ]),
            json!([function("get_weather", "")]),
        );

        let ResponsesInput::Items(items) = input else {
            panic!("item list");
        };
        assert!(
            matches!(&items[..], [ResponseInputItem::Message(_)]),
            "{items:?}"
        );
        expect![[r#"
            [
                "get_weather: ",
                "clock:  [sleep: ]",
                "get_time: ",
            ]
        "#]]
        .assert_debug_eq(&summary(&tools));
    }

    #[test]
    fn repeated_additional_tools_are_offered_once() {
        // A namespace split across items is merged, so a named choice of a
        // repeated namespaced function stays unambiguous.
        let (_, tools) = hoist(
            json!([
                additional_tools(json!([clock("", json!([function("sleep", "")]))])),
                additional_tools(json!([function("get_weather", "")])),
                {"role": "user", "content": "hi"},
                additional_tools(json!([clock("", json!([function("sleep", "")]))])),
                additional_tools(json!([clock("", json!([function("timer", "")]))])),
            ]),
            json!([function("get_weather", "")]),
        );

        expect![[r#"
            [
                "get_weather: ",
                "clock:  [sleep: , timer: ]",
            ]
        "#]]
        .assert_debug_eq(&summary(&tools));
    }

    #[test]
    fn additional_tools_redefinitions_replace_in_place() {
        let (_, tools) = hoist(
            json!([
                additional_tools(json!([clock(
                    "v1",
                    json!([function("sleep", "v1"), function("timer", "v1")])
                )])),
                additional_tools(json!([function("get_weather", "v2")])),
                {"role": "user", "content": "hi"},
                additional_tools(json!([clock(
                    "v2",
                    json!([function("sleep", "v2"), function("sleep", "v3")])
                )])),
            ]),
            json!([function("get_weather", "v1"), function("get_time", "v1")]),
        );

        expect![[r#"
            [
                "get_weather: v2",
                "get_time: v1",
                "clock: v2 [sleep: v3, timer: v1]",
            ]
        "#]]
        .assert_debug_eq(&summary(&tools));
    }

    #[test]
    fn additional_custom_tools_replace_custom_tools_of_the_same_name() {
        let custom = |description: &str| json!({"type": "custom", "name": "apply_patch", "description": description});
        let (_, tools) = hoist(
            json!([
                additional_tools(json!([custom("v2"), function("apply_patch", "v1")])),
                {"role": "user", "content": "hi"},
            ]),
            json!([custom("v1")]),
        );

        expect![[r#"
            [
                "custom apply_patch: v2",
                "apply_patch: v1",
            ]
        "#]]
        .assert_debug_eq(&summary(&tools));
    }
}
