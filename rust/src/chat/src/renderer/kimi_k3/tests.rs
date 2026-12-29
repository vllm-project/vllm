// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Golden fixtures generated from HF remote-code `encoding_k3.py`.

use std::path::PathBuf;
use std::sync::Arc;

use expect_test::{expect, expect_file};
use serde_json::json;
use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;
use vllm_tokenizer::Tokenizer;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::{KimiK3ChatRenderer, KimiK3Variant};
use crate::ChatRenderer;
use crate::EffortValue;
use crate::MediaPartSource;
use crate::renderer::kimi_k3::encoding::{CLOSE, END_OF_MSG, IMAGE_PLACEHOLDER, OPEN, SEP};
use crate::renderer::test_utils::{
    FixtureRequestOptions, fixture_chat_request, tool_declaration_request, tool_search_request,
};
use crate::request::{ChatContentPart, ChatMessage, ChatTool, GenerationPromptMode, OperatorRole};
use crate::{AssistantContentBlock, AssistantToolCall};

const OPEN_ID: u32 = 256;
const CLOSE_ID: u32 = 257;
const SEP_ID: u32 = 258;
const END_OF_MSG_ID: u32 = 259;
const MEDIA_ID: u32 = 260;

fn test_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_special_token(OPEN, OPEN_ID)
        .with_special_token(CLOSE, CLOSE_ID)
        .with_special_token(SEP, SEP_ID)
        .with_special_token(END_OF_MSG, END_OF_MSG_ID)
        .with_special_token(IMAGE_PLACEHOLDER, MEDIA_ID)
}

#[test]
fn standard_effort_controls_prompt_and_exported_native_effort() {
    let tokenizer = Arc::new(test_tokenizer());
    for (kwargs, typed, defaults, effort) in [
        (json!({}), None, json!({}), "max"),
        (
            json!({}),
            Some(EffortValue::from("low")),
            json!({"reasoning_effort": "high"}),
            "low",
        ),
        (
            json!({"enable_thinking": true, "reasoning_effort": "none"}),
            None,
            json!({"reasoning_effort": "low"}),
            "low",
        ),
        (
            json!({}),
            Some(EffortValue::from("none")),
            json!({"reasoning_effort": "low"}),
            "none",
        ),
        (
            json!({"thinking": true}),
            Some(EffortValue::from("none")),
            json!({}),
            "max",
        ),
    ] {
        let renderer = KimiK3ChatRenderer::new(
            tokenizer.clone(),
            serde_json::from_value(defaults).unwrap(),
            KimiK3Variant::K3,
        );
        let mut request = crate::ChatRequest::for_test();
        request.chat_options.reasoning_effort = typed;
        request.chat_options.template_kwargs = serde_json::from_value(kwargs).unwrap();
        let rendered = renderer.render(&request).unwrap();
        let prompt = tokenizer.decode(&rendered.prompt.into_token_ids().unwrap(), false).unwrap();
        let enabled = effort != "none";
        assert_eq!(prompt.ends_with("<|open|>think<|sep|>"), enabled);
        assert_eq!(
            rendered.effective_template_kwargs["reasoning_effort"],
            effort
        );
        assert_eq!(
            rendered.effective_template_kwargs["enable_thinking"],
            enabled
        );
        if enabled {
            assert!(prompt.contains(&format!("thinking_effort={effort}")));
            assert_eq!(
                rendered.effective_template_kwargs["thinking_effort"],
                effort
            );
        } else {
            assert!(!rendered.effective_template_kwargs.contains_key("thinking_effort"));
        }
    }
}

fn render_token_ids(request: &crate::request::ChatRequest, tokenizer: DynTokenizer) -> Vec<u32> {
    let prompt = KimiK3ChatRenderer::new(tokenizer, Default::default(), KimiK3Variant::K3)
        .render(request)
        .unwrap()
        .prompt;
    let Prompt::TokenIds(token_ids) = prompt else {
        panic!("kimi k3 renderer should return token IDs")
    };
    token_ids
}

fn render_request(request: &crate::request::ChatRequest) -> String {
    let tokenizer: DynTokenizer = Arc::new(test_tokenizer());
    let token_ids = render_token_ids(request, tokenizer.clone());
    tokenizer.decode(&token_ids, false).unwrap()
}

/// A tool message nothing can name (no matching id, no non-empty `name`, and
/// no preceding assistant tool call at its position) is the request's
/// `messages` error.
#[test]
fn message_refusals_are_request_errors() {
    let renderer = KimiK3ChatRenderer::new(
        Arc::new(test_tokenizer()),
        Default::default(),
        KimiK3Variant::K3,
    );
    let call = ChatMessage::assistant_blocks(vec![tool_call("call-known", "lookup", "{}")]);
    for messages in [
        vec![
            ChatMessage::user("hi"),
            ChatMessage::tool_response("orphaned result", "unknown-id"),
        ],
        vec![
            ChatMessage::user("hi"),
            call,
            ChatMessage::tool_response("first", "rewritten-1"),
            ChatMessage::tool_response("extra", "rewritten-2"),
        ],
    ] {
        let request = crate::request::ChatRequest {
            messages,
            ..crate::request::ChatRequest::for_test()
        };
        let error = renderer.render(&request).unwrap_err();
        assert_eq!(
            error.kind(),
            crate::error::ErrorKind::invalid_param("messages"),
            "{error:?}"
        );
        expect![[r#"
            InvalidMessages {
                message: "Tool messages need a resolvable tool name: carry a matching tool_call_id, an explicit `name`, or match a preceding assistant tool_call by order.",
            }
        "#]]
        .assert_debug_eq(&error);
    }
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/renderer/kimi_k3/fixtures")
        .join(name)
}

fn kimi_k3_fixture_options() -> FixtureRequestOptions {
    FixtureRequestOptions {
        // Fixture JSON owns thinking via `template_kwargs`.
        enable_thinking: None,
        no_generation_prompt_when_last_assistant: false,
    }
}

fn assert_golden(name: &str) {
    let input_name = format!("{name}_input.json");
    let mut request = fixture_chat_request(&fixture_path(&input_name), kimi_k3_fixture_options());
    // Reference fixtures use encoder-native keys; Rust accepts standard effort input.
    if let Some(effort) = request.chat_options.template_kwargs.remove("thinking_effort") {
        request.chat_options.reasoning_effort = Some(EffortValue::try_from(effort).unwrap());
    }
    let rendered = render_request(&request);
    expect_file![format!("fixtures/{name}_output.txt")].assert_eq(&rendered);
}

#[test]
fn golden_history_preserve_and_image() {
    assert_golden("history_preserve_and_image");
}

#[test]
fn golden_tools_history_and_required() {
    assert_golden("tools_history_and_required");
}

#[test]
fn golden_controls_thinking_off() {
    assert_golden("controls_thinking_off");
}

#[test]
fn golden_dynamic_system_tool_declare() {
    assert_golden("dynamic_system_tool_declare");
}

#[test]
fn golden_dynamic_only_tool_declare() {
    assert_golden("dynamic_only_tool_declare");
}

/// The text of a tool declaration follows the tool-declare as a system
/// message, whatever its role.
#[test]
fn tool_declaration_text_follows_the_tool_declare() {
    let prompt = render_request(&tool_declaration_request(Some(OperatorRole::System)));
    assert_eq!(
        prompt,
        render_request(&tool_declaration_request(Some(OperatorRole::Developer)))
    );
    let (_, declaration) = prompt.split_once("question").unwrap();
    expect![[r#"
        <|close|>message<|sep|><|end_of_msg|><|open|>message role="system" type="tool-declare"<|sep|>## New Tools Available
        The system dynamically extends the toolset via lazy-loading.
        You have access to all existing and extended tools.
        Here are the specs for the extended tools.

        ```json
        [{"function":{"description":"Look up","name":"lookup","parameters":{"type":"object"}},"type":"function"}]
        ```<|close|>message<|sep|><|end_of_msg|><|open|>message role="system"<|sep|>policy<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>think<|sep|>"#]].assert_eq(declaration);
}

#[test]
fn tool_declare_omits_absent_fields_and_preserves_parameter_nulls() {
    let mut request = crate::request::ChatRequest::for_test();
    let tools = vec![ChatTool {
        name: "lookup".to_string(),
        description: None,
        parameters: json!({
            "type": "object",
            "properties": {
                "limit": {
                    "type": ["integer", "null"],
                    "default": null
                }
            }
        }),
        strict: None,
        defer_loading: None,
    }];
    request.tool_context =
        crate::request::ResolvedToolContext::new(&request.messages, tools, None, true)
            .expect("tool context should resolve");

    let rendered = render_request(&request);

    assert!(rendered.contains(
        r#"[{"function":{"name":"lookup","parameters":{"properties":{"limit":{"default":null,"type":["integer","null"]}},"type":"object"}},"type":"function"}]"#
    ));
    assert!(!rendered.contains(r#""description":"#));
    assert!(!rendered.contains(r#""strict":"#));
}

/// A tool sent without `parameters` (lowered to `null`) declares no
/// `parameters` key, like the other absent fields.
#[test]
fn tool_declare_omits_absent_parameters() {
    let mut request = crate::request::ChatRequest::for_test();
    let tools = vec![ChatTool {
        name: "ping".to_string(),
        description: None,
        parameters: json!(null),
        strict: None,
        defer_loading: None,
    }];
    request.tool_context =
        crate::request::ResolvedToolContext::new(&request.messages, tools, None, true)
            .expect("tool context should resolve");

    let rendered = render_request(&request);

    assert!(rendered.contains(r#"[{"function":{"name":"ping"},"type":"function"}]"#));
}

#[test]
fn tool_declare_preserves_present_optional_fields() {
    let mut request = crate::request::ChatRequest::for_test();
    let tools = vec![ChatTool {
        name: "lookup".to_string(),
        description: Some("Look up a record".to_string()),
        parameters: json!({"type": "object"}),
        strict: Some(false),
        defer_loading: None,
    }];
    request.tool_context =
        crate::request::ResolvedToolContext::new(&request.messages, tools, None, true)
            .expect("tool context should resolve");

    let rendered = render_request(&request);

    assert!(rendered.contains(
        r#"[{"function":{"description":"Look up a record","name":"lookup","parameters":{"type":"object"},"strict":false},"type":"function"}]"#
    ));
}

#[test]
fn malformed_tool_arguments_render_as_raw_text() {
    let malformed = "  {\"city\":\"Beijing\"  ";
    let mut request = crate::request::ChatRequest::for_test();
    request.messages = vec![ChatMessage::assistant_blocks(vec![
        AssistantContentBlock::ToolCall(AssistantToolCall {
            id: "call-1".to_string(),
            name: "weather".to_string(),
            arguments: malformed.to_string(),
        }),
    ])];
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    let rendered = render_request(&request);

    assert!(rendered.contains(&format!(
        "<|open|>json type=\"object\"<|sep|>{malformed}<|close|>json<|sep|>"
    )));
}

#[test]
fn token_writer_protects_literal_control_and_media_markers() {
    let tokenizer = Arc::new(test_tokenizer());
    let user_text = format!("literal {OPEN} and {}", super::encoding::IMAGE_PLACEHOLDER);
    let mut request = crate::request::ChatRequest::for_test();
    request.messages = vec![ChatMessage::user(vec![
        ChatContentPart::text(user_text),
        ChatContentPart::image_url("data:image/png;base64,test"),
    ])];
    request
        .chat_options
        .template_kwargs
        .insert("thinking".to_string(), json!(false));
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    let token_ids = render_token_ids(&request, tokenizer.clone());

    assert_eq!(
        token_ids.iter().filter(|&&token_id| token_id == OPEN_ID).count(),
        1
    );
    assert_eq!(
        token_ids.iter().filter(|&&token_id| token_id == MEDIA_ID).count(),
        1
    );

    let flattened = tokenizer.decode(&token_ids, false).unwrap();
    let flattened_ids = tokenizer.encode(&flattened, false).unwrap();
    assert_eq!(
        flattened_ids.iter().filter(|&&token_id| token_id == OPEN_ID).count(),
        2
    );
    assert_eq!(
        flattened_ids.iter().filter(|&&token_id| token_id == MEDIA_ID).count(),
        2
    );
}

#[test]
fn thinking_history_renders_empty_think_channel() {
    let mut request = crate::request::ChatRequest::for_test();
    request.messages = vec![
        ChatMessage::user("question"),
        ChatMessage::assistant_text("answer"),
        ChatMessage::user("follow-up"),
    ];
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    let rendered = render_request(&request);

    assert!(rendered.contains(
        "<|open|>message role=\"assistant\"<|sep|>\
         <|open|>think<|sep|><|close|>think<|sep|>\
         <|open|>response<|sep|>answer<|close|>response<|sep|>"
    ));
}

#[test]
fn non_thinking_history_omits_reasoning_channel() {
    let mut request = crate::request::ChatRequest::for_test();
    request.messages = vec![
        ChatMessage::user("question"),
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning {
                text: "hidden reasoning".to_string(),
            },
            AssistantContentBlock::Text {
                text: "answer".to_string(),
                phase: None,
            },
        ]),
        ChatMessage::user("follow-up"),
    ];
    request
        .chat_options
        .template_kwargs
        .insert("thinking".to_string(), json!(false));
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    let rendered = render_request(&request);

    assert!(!rendered.contains("hidden reasoning"));
    assert!(!rendered.contains("<|open|>think<|sep|>"));
    assert!(rendered.contains(
        "<|open|>message role=\"assistant\"<|sep|>\
         <|open|>response<|sep|>answer<|close|>response<|sep|>"
    ));
}

#[test]
fn partial_tool_results_keep_assistant_call_position() {
    let mut request = crate::request::ChatRequest::for_test();
    request.messages = vec![
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call-a".to_string(),
                name: "weather".to_string(),
                arguments: "{}".to_string(),
            }),
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call-b".to_string(),
                name: "search".to_string(),
                arguments: "{}".to_string(),
            }),
        ]),
        ChatMessage::tool_response("result-b", "call-b"),
    ];
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    let rendered = render_request(&request);

    assert!(rendered.contains("<|open|>call tool=\"search\" index=\"2\"<|sep|>"));
    assert!(
        rendered
            .contains("<|open|>message role=\"tool\" tool=\"search\" index=\"2\"<|sep|>result-b")
    );
}

#[test]
fn media_order_follows_reordered_tool_results() {
    let mut request = crate::request::ChatRequest::for_test();
    request.messages = vec![
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call-a".to_string(),
                name: "tool-a".to_string(),
                arguments: "{}".to_string(),
            }),
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call-b".to_string(),
                name: "tool-b".to_string(),
                arguments: "{}".to_string(),
            }),
        ]),
        ChatMessage::tool_response(
            vec![ChatContentPart::text("result-b"), image_part("image-b")],
            "call-b",
        ),
        ChatMessage::tool_response(
            vec![ChatContentPart::text("result-a"), image_part("image-a")],
            "call-a",
        ),
    ];
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;
    let renderer = KimiK3ChatRenderer::new(
        Arc::new(test_tokenizer()),
        Default::default(),
        KimiK3Variant::K3,
    );

    let rendered = renderer.render(&request).unwrap();
    let media_order = rendered.media_order.unwrap();
    let Prompt::TokenIds(token_ids) = rendered.prompt else {
        panic!("kimi k3 renderer should return token IDs")
    };
    let prompt = test_tokenizer().decode(&token_ids, false).unwrap();

    assert!(prompt.find("result-a").unwrap() < prompt.find("result-b").unwrap());
    expect![[r#"
        [
            MediaPartSource {
                message_index: 2,
                content_part_index: 1,
            },
            MediaPartSource {
                message_index: 1,
                content_part_index: 1,
            },
        ]
    "#]]
    .assert_debug_eq(&media_order);
}

fn image_part(uuid: &str) -> ChatContentPart {
    ChatContentPart::ImageUrl {
        image_url: format!("data:image/png;base64,{uuid}"),
        detail: None,
        uuid: Some(uuid.to_string()),
    }
}

fn tool_call(id: &str, name: &str, arguments: &str) -> AssistantContentBlock {
    AssistantContentBlock::ToolCall(AssistantToolCall {
        id: id.to_string(),
        name: name.to_string(),
        arguments: arguments.to_string(),
    })
}

/// Render a history alone: no thinking-effort preamble, no generation prompt.
fn render_history_with_media(messages: Vec<ChatMessage>) -> (String, Vec<MediaPartSource>) {
    let mut request = crate::request::ChatRequest::for_test();
    request.messages = messages;
    request
        .chat_options
        .template_kwargs
        .insert("thinking".to_string(), json!(false));
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;
    let renderer = KimiK3ChatRenderer::new(
        Arc::new(test_tokenizer()),
        Default::default(),
        KimiK3Variant::K3,
    );
    let rendered = renderer.render(&request).unwrap();
    let media_order = rendered.media_order.unwrap();
    let Prompt::TokenIds(token_ids) = rendered.prompt else {
        panic!("kimi k3 renderer should return token IDs")
    };
    let prompt = test_tokenizer().decode(&token_ids, false).unwrap();
    (prompt, media_order)
}

fn render_history(messages: Vec<ChatMessage>) -> String {
    render_history_with_media(messages).0
}

/// A client that rewrote `tool_call_id` (a gateway, a session compactor) can
/// still name the tool on the message.
#[test]
fn unmatched_tool_call_id_falls_back_to_explicit_name() {
    let rendered = render_history(vec![
        ChatMessage::user("weather?"),
        ChatMessage::tool_response_named(
            "Sunny",
            "compacted-call-id",
            Some("get_weather".to_string()),
        ),
    ]);

    expect![[r#"<|open|>message role="user"<|sep|>weather?<|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="get_weather" index="1"<|sep|>Sunny<|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&rendered);
}

fn weather_and_search_calls() -> ChatMessage {
    ChatMessage::assistant_blocks(vec![
        tool_call("call-a", "weather", "{}"),
        tool_call("call-b", "search", "{}"),
    ])
}

/// Matching Python's `_order_k3_tool_messages`, synthetic `{name}:{zero_based_index}`
/// aliases reorder out-of-order tool results and keep their images aligned with
/// rendered call order.
#[test]
fn synthetic_tool_call_id_alias_reorders_results_and_media() {
    let (prompt, media_order) = render_history_with_media(vec![
        weather_and_search_calls(),
        ChatMessage::tool_response(
            vec![ChatContentPart::text("result-b"), image_part("image-b")],
            "search:1",
        ),
        ChatMessage::tool_response(
            vec![ChatContentPart::text("result-a"), image_part("image-a")],
            "weather:0",
        ),
    ]);

    expect![[r#"<|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|close|>call<|sep|><|open|>call tool="search" index="2"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="weather" index="1"<|sep|>result-a<|media_pad|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="search" index="2"<|sep|>result-b<|media_pad|><|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&prompt);
    expect![[r#"
        [
            MediaPartSource {
                message_index: 2,
                content_part_index: 1,
            },
            MediaPartSource {
                message_index: 1,
                content_part_index: 1,
            },
        ]
    "#]]
    .assert_debug_eq(&media_order);
}

/// Matching `encoding_k3.py::normalize_xtml_tool_result_messages`, an
/// intervening non-assistant message keeps the current turn's `id_index` so
/// explicit `tool_call_id`s still resolve without swapping tool names, while a
/// subsequent assistant turn resets both `id_index` and positional fallback.
#[test]
fn intervening_user_message_preserves_id_index_until_next_assistant_turn() {
    let rendered = render_history(vec![
        weather_and_search_calls(),
        ChatMessage::user("interjection"),
        ChatMessage::tool_response("result-b", "call-b"),
        ChatMessage::tool_response("result-a", "call-a"),
    ]);

    expect![[r#"<|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|close|>call<|sep|><|open|>call tool="search" index="2"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="user"<|sep|>interjection<|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="weather" index="1"<|sep|>result-a<|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="search" index="2"<|sep|>result-b<|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&rendered);

    let renderer = KimiK3ChatRenderer::new(
        Arc::new(test_tokenizer()),
        Default::default(),
        KimiK3Variant::K3,
    );
    let request = crate::request::ChatRequest {
        messages: vec![
            ChatMessage::assistant_blocks(vec![tool_call("call-a", "weather", "{}")]),
            ChatMessage::tool_response("result-a", "call-a"),
            ChatMessage::assistant_text("Done."),
            ChatMessage::tool_response("orphan", "call-a"),
        ],
        ..crate::request::ChatRequest::for_test()
    };
    let error = renderer.render(&request).unwrap_err();
    assert_eq!(
        error.kind(),
        crate::error::ErrorKind::invalid_param("messages"),
        "{error:?}"
    );
}

/// Empty `call.id` never matches an empty `tool_call_id` (falling back to call
/// order instead of aliasing every result to call 0), while synthetic
/// `{name}:{pos}` aliases and duplicate tool names still resolve in call order.
#[test]
fn empty_call_id_and_duplicate_tool_names_use_aliases_and_positions() {
    let aliased = render_history(vec![
        ChatMessage::assistant_blocks(vec![
            tool_call("", "lookup", "{}"),
            tool_call("", "lookup", "{}"),
        ]),
        ChatMessage::tool_response("second", "lookup:1"),
        ChatMessage::tool_response("first", "lookup:0"),
    ]);

    expect![[r#"<|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="lookup" index="1"<|sep|><|close|>call<|sep|><|open|>call tool="lookup" index="2"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="lookup" index="1"<|sep|>first<|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="lookup" index="2"<|sep|>second<|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&aliased);

    let empty_ids = render_history(vec![
        ChatMessage::assistant_blocks(vec![
            tool_call("", "weather", "{}"),
            tool_call("", "search", "{}"),
        ]),
        ChatMessage::tool_response("first", ""),
        ChatMessage::tool_response("second", ""),
    ]);

    expect![[r#"<|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|close|>call<|sep|><|open|>call tool="search" index="2"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="weather" index="1"<|sep|>first<|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="search" index="2"<|sep|>second<|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&empty_ids);
}

/// As in `build_chat_segments()`, the name on the message wins over call order.
#[test]
fn explicit_name_takes_precedence_over_preceding_assistant_order() {
    let rendered = render_history(vec![
        weather_and_search_calls(),
        ChatMessage::tool_response_named("result-b", "rewritten-b", Some("search".to_string())),
    ]);

    expect![[r#"<|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|close|>call<|sep|><|open|>call tool="search" index="2"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="search" index="1"<|sep|>result-b<|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&rendered);
}

#[test]
fn unmatched_tool_call_id_falls_back_to_preceding_assistant_order() {
    let rendered = render_history(vec![
        weather_and_search_calls(),
        ChatMessage::tool_response("result-a", "rewritten-a"),
        ChatMessage::tool_response("result-b", "rewritten-b"),
    ]);

    expect![[r#"<|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|close|>call<|sep|><|open|>call tool="search" index="2"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="weather" index="1"<|sep|>result-a<|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="search" index="2"<|sep|>result-b<|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&rendered);
}

/// As in `build_chat_segments()` and Python's `_order_k3_tool_messages`, one
/// unmatched id makes the whole run stay in arrival order (both text and
/// media) and fall back to call-order naming.
#[test]
fn partly_matched_tool_run_ignores_ids_and_preserves_media_order() {
    let (prompt, media_order) = render_history_with_media(vec![
        weather_and_search_calls(),
        ChatMessage::tool_response(
            vec![ChatContentPart::text("result-b"), image_part("image-b")],
            "call-b",
        ),
        ChatMessage::tool_response(
            vec![ChatContentPart::text("result-a"), image_part("image-a")],
            "rewritten-a",
        ),
    ]);

    expect![[r#"<|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|close|>call<|sep|><|open|>call tool="search" index="2"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="weather" index="1"<|sep|>result-b<|media_pad|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="search" index="2"<|sep|>result-a<|media_pad|><|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&prompt);
    expect![[r#"
        [
            MediaPartSource {
                message_index: 1,
                content_part_index: 1,
            },
            MediaPartSource {
                message_index: 2,
                content_part_index: 1,
            },
        ]
    "#]]
    .assert_debug_eq(&media_order);
}

/// An empty `name` is no name: the result falls back to call order.
#[test]
fn empty_tool_name_counts_as_absent() {
    let rendered = render_history(vec![
        ChatMessage::assistant_blocks(vec![tool_call("call-a", "weather", "{}")]),
        ChatMessage::tool_response_named("result-a", "rewritten-a", Some(String::new())),
    ]);

    expect![[r#"<|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|><|open|>message role="tool" tool="weather" index="1"<|sep|>result-a<|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&rendered);
}

/// Like malformed text, valid JSON that is not an object keeps its raw text.
#[test]
fn non_object_json_tool_arguments_render_as_raw_json_block() {
    let rendered = ["[1, 2]", "123", "true", "null", "\"str\""]
        .map(|raw| {
            render_history(vec![ChatMessage::assistant_blocks(vec![tool_call(
                "call-1", "weather", raw,
            )])])
        })
        .join("\n");

    expect![[r#"
        <|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|open|>json type="object"<|sep|>[1, 2]<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>
        <|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|open|>json type="object"<|sep|>123<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>
        <|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|open|>json type="object"<|sep|>true<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>
        <|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|open|>json type="object"<|sep|>null<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>
        <|open|>message role="assistant"<|sep|><|open|>response<|sep|><|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|><|open|>json type="object"<|sep|>"str"<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>"#]]
        .assert_eq(&rendered);
}

#[test]
fn defaults_thinking_effort_to_max() {
    let rendered = render_request(&crate::request::ChatRequest::for_test());

    expect![[r#"<|open|>message role="system" type="thinking-effort"<|sep|>`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), supported values include `low`, `medium`, `high`, and `max`.
Now the system is invoked with `thinking_effort=max`.<|close|>message<|sep|><|end_of_msg|><|open|>message role="user"<|sep|>test<|close|>message<|sep|><|end_of_msg|><|open|>message role="assistant"<|sep|><|open|>think<|sep|>"#]]
        .assert_eq(&rendered);
}

#[test]
fn translates_standard_thinking_kwargs() {
    let mut request = crate::request::ChatRequest::for_test();
    request
        .chat_options
        .template_kwargs
        .insert("enable_thinking".to_string(), json!(true));
    request
        .chat_options
        .template_kwargs
        .insert("reasoning_effort".to_string(), json!("high"));

    let rendered = render_request(&request);

    assert!(rendered.contains("thinking_effort=high"));
    assert!(rendered.ends_with("<|open|>think<|sep|>"));
}

#[test]
fn thinking_alias_takes_precedence() {
    let mut request = crate::request::ChatRequest::for_test();
    request.chat_options.template_kwargs.extend([
        ("thinking".to_string(), json!(true)),
        ("enable_thinking".to_string(), json!(false)),
        ("reasoning_effort".to_string(), json!("high")),
    ]);

    let rendered = render_request(&request);

    assert!(rendered.contains("thinking_effort=high"));
    assert!(rendered.ends_with("<|open|>think<|sep|>"));
}

#[test]
fn standard_none_disables_thinking() {
    let mut request = crate::request::ChatRequest::for_test();
    request
        .chat_options
        .template_kwargs
        .insert("reasoning_effort".to_string(), json!("none"));

    let rendered = render_request(&request);

    assert!(!rendered.contains("type=\"thinking-effort\""));
    assert!(rendered.ends_with("<|open|>response<|sep|>"));
}

#[test]
fn native_thinking_true_overrides_standard_none() {
    let mut request = crate::request::ChatRequest::for_test();
    request.chat_options.template_kwargs.extend([
        ("thinking".to_string(), json!(true)),
        ("reasoning_effort".to_string(), json!("none")),
    ]);

    let rendered = render_request(&request);

    assert!(rendered.contains("thinking_effort=max"));
    assert!(rendered.ends_with("<|open|>think<|sep|>"));
}

#[test]
fn enable_thinking_true_overrides_standard_none() {
    let mut request = crate::request::ChatRequest::for_test();
    request.chat_options.template_kwargs.extend([
        ("enable_thinking".to_string(), json!(true)),
        ("reasoning_effort".to_string(), json!("none")),
    ]);

    let rendered = render_request(&request);

    assert!(rendered.contains("thinking_effort=max"));
    assert!(rendered.ends_with("<|open|>think<|sep|>"));
}

#[test]
fn typed_none_disables_thinking() {
    let mut request = crate::request::ChatRequest::for_test();
    request.chat_options.reasoning_effort = Some(EffortValue::from("none"));

    let rendered = render_request(&request);

    assert!(!rendered.contains("type=\"thinking-effort\""));
    assert!(rendered.ends_with("<|open|>response<|sep|>"));
}

#[test]
fn rejects_unsupported_standard_reasoning_effort() {
    let mut request = crate::request::ChatRequest::for_test();
    request.chat_options.reasoning_effort = Some(EffortValue::from("medium"));

    let error = KimiK3ChatRenderer::new(
        Arc::new(test_tokenizer()),
        Default::default(),
        KimiK3Variant::K3,
    )
    .render(&request)
    .unwrap_err();

    expect![[r#"
        InvalidReasoningEffort(
            "unsupported reasoning_effort=\"medium\"; supported values are `low`, `high`, and `max`",
        )
    "#]]
    .assert_debug_eq(&error);
}

#[test]
fn k31_accepts_medium_reasoning_effort() {
    let mut request = crate::request::ChatRequest::for_test();
    request.chat_options.reasoning_effort = Some(EffortValue::from("medium"));
    let tokenizer: DynTokenizer = Arc::new(test_tokenizer());

    let rendered =
        KimiK3ChatRenderer::new(tokenizer.clone(), Default::default(), KimiK3Variant::K31)
            .render(&request)
            .unwrap();

    assert_eq!(
        rendered.effective_template_kwargs["thinking_effort"],
        "medium"
    );
    let Prompt::TokenIds(token_ids) = rendered.prompt else {
        panic!("Kimi K3 renders token IDs");
    };
    assert!(tokenizer.decode(&token_ids, false).unwrap().contains("thinking_effort=medium"));
}

/// K3 has no form of a tool reference: a tool search result is written as the
/// referenced tools' schema lines.
#[test]
fn tool_references_render_as_schema_lines() {
    let prompt = render_request(&tool_search_request(&["get_weather", "get_time"]));
    let result = prompt.split_once("role=\"tool\"").unwrap().1;
    let result = result.split_once(END_OF_MSG).unwrap().0;
    expect![[r#"
         tool="tool_search" index="1"<|sep|>{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}, "type": "function", "description": "Weather"}
        {"name": "get_time", "parameters": {"type": "object"}, "type": "function", "description": "Time"}<|close|>message<|sep|>"#]].assert_eq(result);
}
