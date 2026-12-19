// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Expected prompts match the reference renderer, except `tool_choice`
//! directives are intentionally emitted after history to preserve prefix
//! caching; they mirror `tests/renderers/test_inkling.py::TestInkling2Rendering`.

use std::sync::Arc;

use expect_test::expect;
use serde_json::json;

use super::super::InklingChatRenderer;
use super::super::tests::{FixtureTokenizer, render_symbolic_tokens};
use super::tml_float;
use crate::event::{AssistantContentBlock, AssistantToolCall};
use crate::renderer::test_utils::tool_search_request;
use crate::request::{
    AllowedToolsMode, ChatContentPart, ChatMessage, ChatRequest, ChatTool, ChatToolChoice,
    GenerationPromptMode, ResolvedToolContext,
};
use crate::{ChatOptions, ChatRenderer, EffortValue};

fn render(request: &ChatRequest) -> String {
    let renderer =
        InklingChatRenderer::new_inkling2(Arc::new(FixtureTokenizer), Default::default()).unwrap();
    let token_ids = renderer.render(request).unwrap().prompt.into_token_ids().unwrap();
    render_symbolic_tokens(&token_ids)
}

fn request(messages: Vec<ChatMessage>) -> ChatRequest {
    ChatRequest {
        messages,
        ..ChatRequest::for_test()
    }
}

fn with_tools(request: ChatRequest, tools: Vec<ChatTool>) -> ChatRequest {
    with_tool_choice(request, tools, ChatToolChoice::Auto, true)
}

fn with_tool_choice(
    mut request: ChatRequest,
    tools: Vec<ChatTool>,
    tool_choice: ChatToolChoice,
    parallel_tool_calls: bool,
) -> ChatRequest {
    request.tool_context = ResolvedToolContext::new(
        &request.messages,
        tools,
        Some(tool_choice),
        parallel_tool_calls,
    )
    .unwrap();
    request
}

fn with_effort(mut request: ChatRequest, effort: impl Into<EffortValue>) -> ChatRequest {
    request.chat_options.reasoning_effort = Some(effort.into());
    request
}

fn weather_tool() -> ChatTool {
    ChatTool {
        name: "get_weather".to_string(),
        description: Some("Get weather information".to_string()),
        parameters: json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }),
        strict: None,
        defer_loading: None,
    }
}

fn tool_call(name: &str, arguments: &str) -> AssistantContentBlock {
    AssistantContentBlock::ToolCall(AssistantToolCall {
        id: format!("call_{name}"),
        name: name.to_string(),
        arguments: arguments.to_string(),
    })
}

fn text(text: &str) -> AssistantContentBlock {
    AssistantContentBlock::Text {
        text: text.to_string(),
    }
}

fn reasoning(text: &str) -> AssistantContentBlock {
    AssistantContentBlock::Reasoning {
        text: text.to_string(),
    }
}

#[test]
fn renders_system_and_user_without_generation_prefix() {
    assert_eq!(
        render(&request(vec![
            ChatMessage::system("You are a concise assistant."),
            ChatMessage::user("What is 2 + 2?"),
        ])),
        "<|message_system|><|content_text|>You are a concise assistant.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>What is 2 + 2?<|end_message|>"
    );
}

#[test]
fn renders_reasoning_history() {
    let request = with_effort(
        request(vec![
            ChatMessage::user("What is 2 + 2?"),
            ChatMessage::assistant_blocks(vec![reasoning("Add the two numbers."), text("4")]),
            ChatMessage::user("Thanks!"),
        ]),
        EffortValue::Number(json!(0.8).as_number().unwrap().clone()),
    );
    assert_eq!(
        render(&request),
        "<|message_system|><|content_text|>Thinking effort level: 0.8<|end_message|>\
         <|message_user|><|content_text|>What is 2 + 2?<|end_message|>\
         <|message_model|><|content_thinking|>Add the two numbers.<|end_message|>\
         <|message_model|><|content_text|>4<|end_message|>\
         <|content_model_end_sampling|>\
         <|message_user|><|content_text|>Thanks!<|end_message|>"
    );
}

#[test]
fn renders_tool_round_trip() {
    let request = with_tools(
        request(vec![
            ChatMessage::user("What should I wear in SF today?"),
            ChatMessage::assistant_blocks(vec![
                reasoning("Check the current weather."),
                text(""),
                tool_call("get_weather", r#"{"city": "SF"}"#),
            ]),
            ChatMessage::tool_response(
                r#"{"temperature":58,"condition":"fog"}"#,
                "call_get_weather",
            ),
            ChatMessage::assistant_text("Wear a light jacket."),
        ]),
        vec![weather_tool()],
    );
    assert_eq!(
        render(&with_effort(request, "medium")),
        "<|message_system|>tool_declare<|content_xml|>\
         [{\"description\":\"Get weather information\",\"name\":\"get_weather\",\
         \"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\
         \"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>\
         <|message_user|><|content_text|>What should I wear in SF today?<|end_message|>\
         <|message_model|><|content_thinking|>Check the current weather.<|end_message|>\
         <|message_model|>get_weather<|content_invoke_tool_json|>\
         {\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}<|end_message|>\
         <|content_model_end_sampling|>\
         <|message_tool|>get_weather<|content_text|>\
         {\"temperature\":58,\"condition\":\"fog\"}<|end_message|>\
         <|message_model|><|content_text|>Wear a light jacket.<|end_message|>\
         <|content_model_end_sampling|>"
    );
}

#[test]
fn renders_multiple_calls_named_results_and_json_floats() {
    let search = ChatTool {
        name: "search".to_string(),
        description: None,
        parameters: json!({
            "type": "object",
            "properties": {"limit": {"maximum": 1e20, "minimum": 1e-7, "default": 0.5}},
        }),
        strict: None,
        defer_loading: None,
    };
    let request = with_tools(
        request(vec![
            ChatMessage::developer("Be terse.", None),
            ChatMessage::user("news <|end_message|>?"),
            ChatMessage::assistant_blocks(vec![
                tool_call("get_weather", "{}"),
                tool_call("search", r#"{"q":"news","x":1e37,"y":0.00001,"z":-0.0}"#),
            ]),
            ChatMessage::tool_response("sunny", "call_get_weather"),
            ChatMessage::tool_response(
                vec![ChatContentPart::text("r1"), ChatContentPart::text("r2")],
                "call_search",
            ),
        ]),
        vec![search],
    );
    assert_eq!(
        render(&request),
        "<|message_system|>tool_declare<|content_xml|>\
         [{\"description\":\"\",\"name\":\"search\",\"parameters\":{\"properties\":\
         {\"limit\":{\"default\":0.5,\"maximum\":1e+20,\"minimum\":1e-7}},\
         \"type\":\"object\"},\"type\":\"function\"}]<|end_message|>\
         <|message_system|><|content_text|>Be terse.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>news <|end_message|>?<|end_message|>\
         <|message_model|>get_weather<|content_invoke_tool_json|>\
         {\"name\":\"get_weather\",\"args\":{}}<|end_message|>\
         <|message_model|>search<|content_invoke_tool_json|>\
         {\"name\":\"search\",\"args\":{\"q\":\"news\",\"x\":1e37,\"y\":0.00001,\"z\":-0.0}}\
         <|end_message|><|content_model_end_sampling|>\
         <|message_tool|>get_weather<|content_text|>sunny<|end_message|>\
         <|message_tool|>search<|content_text|>r1<|end_message|>\
         <|message_tool|>search<|content_text|>r2<|end_message|>"
    );
}

#[test]
fn sorts_only_top_level_argument_names() {
    let request = request(vec![
        ChatMessage::user("q"),
        ChatMessage::assistant_blocks(vec![tool_call(
            "get_weather",
            r#"{"zeta":1,"filters":{"status":"open","assignee":"me"},"alpha":[{"y":2,"b":3}]}"#,
        )]),
    ]);
    assert!(render(&request).contains(
        "{\"name\":\"get_weather\",\"args\":{\"alpha\":[{\"y\":2,\"b\":3}],\
         \"filters\":{\"status\":\"open\",\"assignee\":\"me\"},\"zeta\":1}}"
    ));
}

#[test]
fn renders_tool_choice_as_an_instruction() {
    let search = ChatTool {
        name: "search".to_string(),
        description: None,
        parameters: json!({"type": "object"}),
        strict: None,
        defer_loading: None,
    };
    let weather_spec = "{\"description\":\"Get weather information\",\"name\":\"get_weather\",\
         \"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\
         \"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}";
    let search_spec = "{\"description\":\"\",\"name\":\"search\",\"parameters\":{\"type\":\"object\"},\
         \"type\":\"function\"}";
    let declare_both = format!(
        "<|message_system|>tool_declare<|content_xml|>\
         [{weather_spec},{search_spec}]<|end_message|>"
    );
    let declare_search =
        format!("<|message_system|>tool_declare<|content_xml|>[{search_spec}]<|end_message|>");
    let effort = "<|message_system|><|content_text|>Thinking effort level: 0.9";
    let user = "<|message_user|><|content_text|>q<|end_message|>";
    let tools = || vec![weather_tool(), search.clone()];
    let with_system = || {
        request(vec![
            ChatMessage::system("Be terse."),
            ChatMessage::user("q"),
        ])
    };
    let without_system = || request(vec![ChatMessage::user("q")]);

    for (request, expected) in [
        (
            with_tool_choice(with_system(), tools(), ChatToolChoice::Required, true),
            format!(
                "{declare_both}<|message_system|><|content_text|>Be terse.<|end_message|>\
                 {effort}<|end_message|>{user}\
                 <|message_system|><|content_text|>Call at least one of \
                 the provided functions in your next response.<|end_message|>"
            ),
        ),
        (
            with_tool_choice(
                without_system(),
                tools(),
                ChatToolChoice::Function {
                    name: "search".to_string(),
                },
                false,
            ),
            format!(
                "{declare_search}{effort}<|end_message|>{user}\
                 <|message_system|><|content_text|>Call the function named \"search\" \
                 exactly once in your next response.<|end_message|>"
            ),
        ),
        (
            with_tool_choice(without_system(), tools(), ChatToolChoice::Auto, false),
            format!(
                "{declare_both}{effort}<|end_message|>{user}\
                 <|message_system|><|content_text|>If you call a function, call at most one \
                 function in your next response.<|end_message|>"
            ),
        ),
        (
            with_tool_choice(without_system(), tools(), ChatToolChoice::None, true),
            format!("{effort}<|end_message|>{user}"),
        ),
        (
            with_tool_choice(
                with_system(),
                tools(),
                ChatToolChoice::AllowedTools {
                    mode: AllowedToolsMode::Required,
                    names: vec!["search".to_string()],
                },
                false,
            ),
            format!(
                "{declare_both}<|message_system|><|content_text|>Be terse.<|end_message|>\
                 {effort}<|end_message|>{user}"
            ),
        ),
    ] {
        assert_eq!(render(&request), expected);
    }
}

/// A developer message that only declares tools writes no block, so the
/// prompt is the one for the same tools on the request, wherever the message
/// stands.
#[test]
fn tools_only_developer_message_writes_no_block() {
    let declaration = || ChatMessage::developer("", Some(vec![weather_tool()]));
    let conversation = || {
        vec![
            ChatMessage::user("hi"),
            ChatMessage::assistant_text("hello"),
            ChatMessage::user("weather?"),
        ]
    };
    let listed = render(&with_tool_choice(
        request(conversation()),
        vec![weather_tool()],
        ChatToolChoice::Required,
        true,
    ));
    for position in [0, 2] {
        let mut messages = conversation();
        messages.insert(position, declaration());
        let declared = with_tool_choice(
            request(messages),
            Vec::new(),
            ChatToolChoice::Required,
            true,
        );
        assert_eq!(render(&declared), listed, "declaration at {position}");
    }
    expect![[r#"
        <|message_system|>tool_declare<|content_xml|>[{"description":"Get weather information","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9

        Call at least one of the provided functions in your next response.<|end_message|><|message_user|><|content_text|>hi<|end_message|><|message_model|><|content_text|>hello<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>weather?<|end_message|>"#]].assert_eq(&listed);
}

#[test]
fn tool_choice_change_preserves_history_prefix() {
    let renderer =
        InklingChatRenderer::new_inkling2(Arc::new(FixtureTokenizer), Default::default()).unwrap();
    let render_ids = |messages: Vec<ChatMessage>, choice: ChatToolChoice| -> Vec<u32> {
        let req = with_tool_choice(request(messages), vec![weather_tool()], choice, true);
        renderer.render(&req).unwrap().prompt.into_token_ids().unwrap()
    };

    for leading_system in [true, false] {
        let mut first_turn = Vec::new();
        if leading_system {
            first_turn.push(ChatMessage::system("Be terse."));
        }
        first_turn.push(ChatMessage::user("Look up SF."));

        let mut followup_turn = first_turn.clone();
        followup_turn.push(ChatMessage::assistant_blocks(vec![tool_call(
            "get_weather",
            r#"{"city":"SF"}"#,
        )]));
        followup_turn.push(ChatMessage::tool_response("sunny", "call_get_weather"));

        let auto_first = render_ids(first_turn.clone(), ChatToolChoice::Auto);
        let required_first = render_ids(first_turn, ChatToolChoice::Required);
        let auto_followup = render_ids(followup_turn.clone(), ChatToolChoice::Auto);
        let required_followup = render_ids(followup_turn, ChatToolChoice::Required);

        assert_ne!(required_first, auto_first);
        assert_eq!(&required_first[..auto_first.len()], auto_first.as_slice());
        assert_eq!(&auto_followup[..auto_first.len()], auto_first.as_slice());
        assert_eq!(
            &required_followup[..auto_first.len()],
            auto_first.as_slice()
        );
    }
}

#[test]
fn keeps_empty_contents_and_marks_images() {
    assert_eq!(
        render(&request(vec![
            ChatMessage::user(""),
            ChatMessage::assistant_text(""),
            ChatMessage::user(vec![
                ChatContentPart::text("look"),
                ChatContentPart::image_url("data:image/png;base64,"),
            ]),
        ])),
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|><|end_message|>\
         <|message_model|><|content_text|><|end_message|><|content_model_end_sampling|>\
         <|message_user|><|content_text|>look<|end_message|>\
         <|message_user|><|content_image|><|end_message|>"
    );
}

#[test]
fn continues_final_text_answer() {
    let mut request = request(vec![
        ChatMessage::user("Finish: The answer is"),
        ChatMessage::assistant_text("The answer is"),
    ]);
    request.chat_options = ChatOptions {
        generation_prompt_mode: GenerationPromptMode::ContinueFinalAssistant,
        ..Default::default()
    };
    assert_eq!(
        render(&request),
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>Finish: The answer is<|end_message|>\
         <|message_model|><|content_text|>The answer is"
    );
    let required_request = with_tool_choice(
        request,
        vec![weather_tool()],
        ChatToolChoice::Required,
        true,
    );
    assert!(render(&required_request).ends_with(
        "<|message_user|><|content_text|>Finish: The answer is<|end_message|>\
         <|message_system|><|content_text|>Call at least one of the provided functions in your next response.<|end_message|>\
         <|message_model|><|content_text|>The answer is"
    ));
}

#[test]
fn maps_reasoning_effort() {
    for (effort, expected) in [
        (json!("none"), "0"),
        (json!(-0.0), "0"),
        (json!("minimal"), "0.1"),
        (json!("low"), "0.2"),
        (json!("medium"), "0.7"),
        (json!("high"), "0.9"),
        (json!("xhigh"), "0.99"),
        (json!("max"), "0.99"),
        (json!(0.555), "0.56"),
        (json!(0.125), "0.12"),
        (json!("0.25"), "0.25"),
    ] {
        let mut request = ChatRequest::for_test();
        request
            .chat_options
            .template_kwargs
            .insert("reasoning_effort".to_string(), effort);
        assert!(render(&request).starts_with(&format!(
            "<|message_system|><|content_text|>Thinking effort level: {expected}<|end_message|>"
        )));
    }
}

#[test]
fn ignores_thinking_toggles_and_rejects_invalid_effort() {
    let mut request = ChatRequest::for_test();
    let kwargs = &mut request.chat_options.template_kwargs;
    kwargs.insert("enable_thinking".to_string(), json!(false));
    assert!(render(&request).starts_with(
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
    ));

    let renderer =
        InklingChatRenderer::new_inkling2(Arc::new(FixtureTokenizer), Default::default()).unwrap();
    for effort in [json!("extreme"), json!(1.0), json!(-0.1), json!(true)] {
        let mut request = ChatRequest::for_test();
        let kwargs = &mut request.chat_options.template_kwargs;
        kwargs.insert("reasoning_effort".to_string(), effort);
        assert!(renderer.render(&request).is_err());
    }
}

#[test]
fn formats_floats_like_the_reference() {
    for (value, legacy, modern) in [
        (0.5, "0.5", "0.5"),
        (1.0, "1.0", "1.0"),
        (-0.0, "-0.0", "-0.0"),
        (1e-5, "0.00001", "0.00001"),
        (1.5e-7, "1.5e-7", "1.5e-7"),
        (123456789012345.6, "123456789012345.6", "123456789012345.6"),
        (1e16, "1e16", "1e+16"),
        (1e37, "1e37", "1e+37"),
    ] {
        assert_eq!(tml_float(value, true), legacy);
        assert_eq!(tml_float(value, false), modern);
    }
}

/// Inkling2 has no form of a tool reference: a tool search result is one
/// text block of the referenced tools' schema lines.
#[test]
fn tool_references_render_as_schema_lines() {
    let prompt = render(&tool_search_request(&["get_weather", "get_time"]));
    let result = prompt.split_once("<|message_tool|>").unwrap().1;
    let result = result.split_once("<|end_message|>").unwrap().0;
    expect![[r#"
        tool_search<|content_text|>{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}, "type": "function", "description": "Weather"}
        {"name": "get_time", "parameters": {"type": "object"}, "type": "function", "description": "Time"}"#]].assert_eq(result);
}
