// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Function tools of a Responses request, including `namespace` tools, the
//! client-executed `tool_search` tool, and the tools declared by
//! `additional_tools` input items or loaded by `tool_search_output` items.
//!
//! Mirrors the Python frontend (`get_function_tools`,
//! `tool_search_as_function_dict` and `build_responses_tool_call_name_map` in
//! `vllm/tool_parsers/utils.py`, `_resolve_named_tool_choice` in
//! `responses/protocol.py`): the model sees each namespaced function as one
//! flat `<namespace>__<name>` function tool, and a call of that flat name is
//! reported with the function name and its namespace. The flat spelling is
//! defined only by [`ToolIdentity::flat_name`]. The `tool_search` tool is a
//! `tool_search` function, whose calls are reported as `tool_search_call`
//! items.

use std::borrow::Cow;
use std::collections::HashMap;

use itertools::Itertools as _;
use serde_json::{Value, json};
use vllm_chat::{ChatMessage, ChatTool};

use super::types::{
    NamespaceTool, NamespacedTool, ResponseInputItem, ResponseInputRole, ResponsesInput,
    ResponsesTool, ToolSearchTool,
};
use crate::error::{ApiError, bail_invalid_request};
use crate::utils::ToolDeclarations;

const NAMESPACE_TOOL_SEPARATOR: &str = "__";

/// Name of the function a `tool_search` tool is shown as.
pub(super) const TOOL_SEARCH_NAME: &str = "tool_search";

/// Add the tools of `additional_tools` input items to the request tools.
///
/// Mirrors the Python `hoist_additional_tools_items` validator and
/// `_merge_additional_tools` in `responses/protocol.py`. Clients such as Codex
/// declare tools through these items rather than the top-level `tools`, and
/// everything after this reads the request tools, so it runs first. Their
/// tools follow the top-level ones in input order, one definition per
/// function: a repeated function replaces the earlier definition in place, so
/// the latest one wins (a client resending its history carries every
/// redefinition). A namespace that is already present takes the new
/// description and gains only its new functions. Duplicates within the
/// top-level `tools` alone are kept.
///
/// The items before the conversation starts, which declare a client's initial
/// tools, leave the input. A later item stays, and
/// [`place_additional_tools`] moves its functions to its position.
pub(super) fn hoist_additional_tools(input: &mut ResponsesInput, tools: &mut Vec<ResponsesTool>) {
    let ResponsesInput::Items(items) = input else {
        return;
    };
    let mut declared = Vec::new();
    let mut started = false;
    items.retain_mut(|item| match item {
        ResponseInputItem::AdditionalTools(item) if started => {
            declared.extend(item.tools.iter().cloned());
            true
        }
        ResponseInputItem::AdditionalTools(item) => {
            declared.append(&mut item.tools);
            false
        }
        ResponseInputItem::Message(message) => {
            started |= !matches!(
                message.role,
                ResponseInputRole::System | ResponseInputRole::Developer
            );
            true
        }
        _ => {
            started = true;
            true
        }
    });
    if declared.is_empty() {
        return;
    }

    let mut function_indices = HashMap::new();
    let mut namespace_indices = HashMap::new();
    let mut namespaced_function_indices = HashMap::new();
    for (index, tool) in tools.iter().enumerate() {
        match tool {
            ResponsesTool::ToolSearch(_) => {}
            ResponsesTool::Function(function) => {
                function_indices.entry(function.name.clone()).or_insert(index);
            }
            ResponsesTool::Namespace(namespace) => {
                namespace_indices.entry(namespace.name.clone()).or_insert(index);
                for (function_index, NamespacedTool::Function(function)) in
                    namespace.tools.iter().enumerate()
                {
                    namespaced_function_indices
                        .entry((namespace.name.clone(), function.name.clone()))
                        .or_insert((index, function_index));
                }
            }
        }
    }
    for tool in declared {
        merge_declared_tool(
            tools,
            tool,
            &mut function_indices,
            &mut namespace_indices,
            &mut namespaced_function_indices,
        );
    }
}

/// Move the functions of the `additional_tools` items left in the input from
/// the request tools to the developer messages at their positions, and return
/// the tools left at the request level.
///
/// Such an item loads tools mid-conversation, so a renderer whose format can
/// declare tools there writes them at that point instead of in the tool list
/// at the start of the prompt. `items` holds the index of each item's message
/// and its tools. A function that a later item declares again moves on to
/// that item, away from where it was declared before. A deferred function and
/// the `tool_search` tool are not loaded and stay request tools.
pub(super) fn place_additional_tools(
    messages: &mut Vec<ChatMessage>,
    tools: Vec<ChatTool>,
    items: Vec<(usize, Vec<ResponsesTool>)>,
) -> Vec<ChatTool> {
    if items.is_empty() {
        return tools;
    }

    let mut tools = ToolDeclarations::new(tools);
    for (message_index, declared) in &items {
        for name in function_names(declared) {
            let tool = tools.get(&name).expect("hoisted into the request tools");
            if tool.defer_loading != Some(true) {
                tools.declare(*message_index, tool.clone());
            }
        }
    }
    let request_tools = tools.place(messages);

    for (message_index, _) in items.into_iter().rev() {
        if messages[message_index].declared_tools().is_none() {
            messages.remove(message_index);
        }
    }
    request_tools
}

/// The names the model sees for the functions of `tools`.
fn function_names(tools: &[ResponsesTool]) -> Vec<Cow<'_, str>> {
    let mut names = Vec::new();
    for tool in tools {
        match tool {
            ResponsesTool::Function(function) => names.push(Cow::Borrowed(function.name.as_str())),
            ResponsesTool::Namespace(namespace) => {
                names.extend(
                    namespace.tools.iter().map(|NamespacedTool::Function(function)| {
                        ToolIdentity {
                            namespace: Some(&namespace.name),
                            name: &function.name,
                        }
                        .flat_name()
                    }),
                );
            }
            ResponsesTool::ToolSearch(_) => {}
        }
    }
    names
}

/// Add one tool of an `additional_tools` item to the request tools.
fn merge_declared_tool(
    tools: &mut Vec<ResponsesTool>,
    declared: ResponsesTool,
    function_indices: &mut HashMap<String, usize>,
    namespace_indices: &mut HashMap<String, usize>,
    namespaced_function_indices: &mut HashMap<(String, String), (usize, usize)>,
) {
    match declared {
        // Unnamed, so a second one is kept and rejected as a duplicate name.
        ResponsesTool::ToolSearch(_) => tools.push(declared),
        ResponsesTool::Function(function) => {
            if let Some(&index) = function_indices.get(&function.name) {
                tools[index] = ResponsesTool::Function(function);
            } else {
                let index = tools.len();
                function_indices.insert(function.name.clone(), index);
                tools.push(ResponsesTool::Function(function));
            }
        }
        ResponsesTool::Namespace(NamespaceTool {
            name,
            description,
            tools: functions,
        }) => {
            let namespace_index = *namespace_indices.entry(name.clone()).or_insert_with(|| {
                let index = tools.len();
                tools.push(ResponsesTool::Namespace(NamespaceTool {
                    name: name.clone(),
                    description: description.clone(),
                    tools: Vec::new(),
                }));
                index
            });
            let ResponsesTool::Namespace(namespace) = &mut tools[namespace_index] else {
                unreachable!("namespace index points to a function tool");
            };
            namespace.description = description;
            for NamespacedTool::Function(function) in functions {
                let key = (name.clone(), function.name.clone());
                let (owner_index, function_index) = namespaced_function_indices
                    .get(&key)
                    .map_or((namespace_index, None), |&(owner_index, function_index)| {
                        (owner_index, Some(function_index))
                    });
                let ResponsesTool::Namespace(namespace) = &mut tools[owner_index] else {
                    unreachable!("namespace index points to a function tool");
                };
                if let Some(function_index) = function_index {
                    namespace.tools[function_index] = NamespacedTool::Function(function);
                } else {
                    let function_index = namespace.tools.len();
                    namespaced_function_indices.insert(key, (owner_index, function_index));
                    namespace.tools.push(NamespacedTool::Function(function));
                }
            }
        }
    }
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
/// their identities, for reporting calls and resolving `tool_choice`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ResponsesToolNames {
    /// Flat name of each namespaced function -> byte length of its namespace.
    /// Like Python, a later function with the same flat name wins.
    namespaced: HashMap<String, usize>,
    /// Whether the request has a `tool_search` tool, whose function calls are
    /// tool search calls.
    tool_search: bool,
}

impl ResponsesToolNames {
    /// Convert the request tools to the function tools the model is shown, in
    /// request order, together with the names to map calls back.
    pub(super) fn convert(tools: &[ResponsesTool]) -> (Vec<ChatTool>, Self) {
        let mut names = Self::default();
        let chat_tools = names.convert_tools(tools, &[]);
        (chat_tools, names)
    }

    /// Convert the tools a `tool_search_output` item loaded like the request
    /// tools, and record their names. A flat name the request already
    /// declares keeps the declared tool's identity, as the declared tool keeps
    /// its definition.
    pub(super) fn load(
        &mut self,
        tools: &[ResponsesTool],
        declared: &[ChatTool],
    ) -> Result<Vec<ChatTool>, ApiError> {
        if tools.iter().any(|tool| matches!(tool, ResponsesTool::ToolSearch(_))) {
            bail_invalid_request!(
                param = "input",
                "tool_search_output items cannot load a tool_search tool."
            );
        }
        Ok(self.convert_tools(tools, declared))
    }

    /// Convert `tools` to function tools, recording the flat names of
    /// namespaced functions except those in `declared`.
    fn convert_tools(&mut self, tools: &[ResponsesTool], declared: &[ChatTool]) -> Vec<ChatTool> {
        let mut chat_tools = Vec::with_capacity(tools.len());
        for tool in tools {
            match tool {
                ResponsesTool::Function(function) => {
                    chat_tools.push(ChatTool::from(function.clone()));
                }
                ResponsesTool::Namespace(namespace) => {
                    for NamespacedTool::Function(function) in &namespace.tools {
                        let identity = ToolIdentity {
                            namespace: Some(&namespace.name),
                            name: &function.name,
                        };
                        let flat_name = identity.flat_name().into_owned();
                        if !declared.iter().any(|tool| tool.name == flat_name) {
                            self.namespaced.insert(flat_name.clone(), namespace.name.len());
                        }
                        chat_tools.push(ChatTool {
                            name: flat_name,
                            ..ChatTool::from(function.clone())
                        });
                    }
                }
                ResponsesTool::ToolSearch(tool_search) => {
                    self.tool_search = true;
                    chat_tools.push(tool_search_function(tool_search));
                }
            }
        }
        chat_tools
    }

    /// Whether a call of `called_name` is a tool search call.
    pub(super) fn is_tool_search(&self, called_name: &str) -> bool {
        self.tool_search && called_name == TOOL_SEARCH_NAME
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

    /// Resolve a named tool choice to the name the model sees, among `tools`:
    /// the request tools, then the tools its `tool_search_output` items
    /// loaded.
    ///
    /// An exact tool name (including a flat `<namespace>__<name>`) wins;
    /// otherwise a function name defined in exactly one namespace selects
    /// that function. A function loaded again counts once.
    pub(super) fn resolve_choice<'a>(
        &self,
        name: String,
        tools: impl IntoIterator<Item = &'a ResponsesTool> + Clone,
    ) -> Result<String, ApiError> {
        let is_exact = self.namespaced.contains_key(&name)
            || self.is_tool_search(&name)
            || tools.clone().into_iter().any(
                |tool| matches!(tool, ResponsesTool::Function(function) if function.name == name),
            );
        if is_exact {
            return Ok(name);
        }
        let mut candidates = tools
            .into_iter()
            .filter_map(|tool| match tool {
                ResponsesTool::Namespace(namespace) => Some(namespace),
                ResponsesTool::Function(_) | ResponsesTool::ToolSearch(_) => None,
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
            .unique()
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

/// The function a `tool_search` tool is shown as: its own description and
/// schema, or Python's defaults when they are omitted or empty.
fn tool_search_function(tool: &ToolSearchTool) -> ChatTool {
    let description = tool.description.as_deref().filter(|text| !text.is_empty());
    let parameters = tool.parameters.as_ref().filter(|schema| !schema.is_empty());
    ChatTool {
        name: TOOL_SEARCH_NAME.to_string(),
        description: Some(
            description
                .unwrap_or("Search for tools that are not loaded yet and load the matching ones.")
                .to_string(),
        ),
        parameters: parameters.map_or_else(
            || {
                json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "What to search the available tools for.",
                        }
                    },
                    "required": ["query"],
                })
            },
            |schema| Value::Object(schema.clone()),
        ),
        strict: None,
        defer_loading: None,
    }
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

        let (shown, _) = ResponsesToolNames::convert(&tools);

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
    fn called_flat_names_resolve_to_the_namespaced_function() {
        let (_, names) = ResponsesToolNames::convert(&request_tools(json!([
            {"type": "function", "name": "lookup"},
            namespace("mcp__computer_use", &["get_app_state"]),
        ])));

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
        let (_, names) = ResponsesToolNames::convert(&tools);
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

    /// A `tool_search` tool is a `tool_search` function with Python's default
    /// description and schema, or with its own; calls of it are tool search
    /// calls, and a named choice selects it.
    #[test]
    fn tool_search_is_shown_as_a_function() {
        let tools = request_tools(json!([
            {"type": "tool_search", "execution": "client"},
            {"type": "function", "name": "jira_search", "defer_loading": true},
            namespace("catalog", &["tool_search"]),
        ]));
        let (shown, names) = ResponsesToolNames::convert(&tools);

        expect![[r#"
            [
                Tool {
                    name: "tool_search",
                    description: Some(
                        "Search for tools that are not loaded yet and load the matching ones.",
                    ),
                    parameters: Object {
                        "type": String("object"),
                        "properties": Object {
                            "query": Object {
                                "type": String("string"),
                                "description": String("What to search the available tools for."),
                            },
                        },
                        "required": Array [
                            String("query"),
                        ],
                    },
                    strict: None,
                    defer_loading: None,
                },
                Tool {
                    name: "jira_search",
                    description: None,
                    parameters: Null,
                    strict: None,
                    defer_loading: Some(
                        true,
                    ),
                },
                Tool {
                    name: "catalog__tool_search",
                    description: None,
                    parameters: Null,
                    strict: None,
                    defer_loading: None,
                },
            ]
        "#]]
        .assert_debug_eq(&shown);
        assert!(names.is_tool_search("tool_search"));
        assert!(!names.is_tool_search("catalog__tool_search"));
        assert_eq!(
            names.resolve_choice("tool_search".to_string(), &tools).unwrap(),
            "tool_search"
        );

        let own = request_tools(json!([{
            "type": "tool_search",
            "execution": "client",
            "description": "Find tools",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        }]));
        let (shown, _) = ResponsesToolNames::convert(&own);
        assert_eq!(shown[0].description.as_deref(), Some("Find tools"));
        assert_eq!(
            shown[0].parameters,
            json!({"type": "object", "properties": {"q": {"type": "string"}}})
        );

        // Without a `tool_search` tool, a function of that name is ordinary.
        let (_, names) = ResponsesToolNames::convert(&request_tools(
            json!([{"type": "function", "name": "tool_search"}]),
        ));
        assert!(!names.is_tool_search("tool_search"));
    }

    /// This frontend runs no tool search itself.
    #[test]
    fn tool_search_tools_must_be_client_executed() {
        for (tool, expected) in [
            (json!({"type": "tool_search"}), "missing field `execution`"),
            (
                json!({"type": "tool_search", "execution": "server"}),
                "unknown variant `server`, expected `client`",
            ),
        ] {
            let error = serde_json::from_value::<Vec<ResponsesTool>>(json!([tool]))
                .expect_err("server-executed tool search");
            let report = error.to_report_string();
            assert!(report.contains(expected), "{report}");
        }
    }

    /// Loaded namespaced functions report their namespace, unless the request
    /// declares the flat name as a function of its own.
    #[test]
    fn loaded_namespaced_functions_report_their_namespace() {
        let declared = request_tools(json!([{"type": "function", "name": "gh__open_pr"}]));
        let (declared_shown, mut names) = ResponsesToolNames::convert(&declared);
        let loaded = names
            .load(
                &request_tools(json!([
                    namespace("gh", &["open_pr", "close_pr"]),
                    {"type": "function", "name": "jira_search"},
                ])),
                &declared_shown,
            )
            .unwrap();

        let loaded_names = loaded.iter().map(|tool| tool.name.as_str()).collect::<Vec<_>>();
        assert_eq!(loaded_names, ["gh__open_pr", "gh__close_pr", "jira_search"]);
        let bare = |name| ToolIdentity {
            namespace: None,
            name,
        };
        assert_eq!(names.decode("gh__open_pr"), bare("gh__open_pr"));
        assert_eq!(
            names.decode("gh__close_pr"),
            ToolIdentity {
                namespace: Some("gh"),
                name: "close_pr",
            }
        );

        let error = names
            .load(
                &request_tools(json!([{"type": "tool_search", "execution": "client"}])),
                &declared_shown,
            )
            .expect_err("tool search tool in a search result");
        assert!(matches!(
            error,
            ApiError::InvalidRequest {
                param: Some("input"),
                ..
            }
        ));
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
                ResponsesTool::ToolSearch(_) => "tool_search".to_string(),
            })
            .collect()
    }

    #[test]
    fn additional_tools_follow_top_level_tools_and_leading_items_leave_the_input() {
        let (input, tools) = hoist(
            json!([
                {"role": "developer", "content": "rules"},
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
            matches!(
                &items[..],
                [
                    ResponseInputItem::Message(_),
                    ResponseInputItem::Message(_),
                    ResponseInputItem::AdditionalTools(_)
                ]
            ),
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
    fn duplicate_names_in_one_namespace_keep_the_last_definition() {
        let (_, tools) = hoist(
            json!([additional_tools(json!([clock(
                "updated",
                json!([function("sleep", "first"), function("sleep", "last")])
            )]))]),
            json!([]),
        );

        expect![[r#"
            [
                "clock: updated [sleep: last]",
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
    fn additional_tools_preserve_the_owner_of_a_redefined_function() {
        let (_, tools) = hoist(
            json!([additional_tools(json!([clock(
                "updated",
                json!([function("timer", "v2"), function("sleep", "v1")])
            )]))]),
            json!([
                clock("first", json!([function("read", "v1")])),
                {"type": "tool_search", "execution": "client"},
                clock("second", json!([function("timer", "v1")])),
            ]),
        );

        expect![[r#"
            [
                "clock: updated [read: v1, sleep: v1]",
                "tool_search",
                "clock: second [timer: v2]",
            ]
        "#]]
        .assert_debug_eq(&summary(&tools));
    }
}
