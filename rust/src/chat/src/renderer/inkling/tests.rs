// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::assert_matches;
use std::path::PathBuf;
use std::sync::Arc;

use expect_test::{ExpectFile, expect, expect_file};
use serde_json::json;
use thiserror_ext::AsReport;
use vllm_text::tokenizer::{AddedTokens, Tokenizer};

use crate::EffortValue;
use crate::renderer::test_utils::{
    FixtureRequestOptions, assert_tool_declaration_lists_tools_up_front, fixture_chat_request,
    tool_search_request,
};

use super::{
    AUDIO_END, AUDIO_SOFT_PLACEHOLDER, CONTENT_AUDIO_INPUT, CONTENT_IMAGE,
    CONTENT_INVOKE_TOOL_JSON, CONTENT_TEXT, CONTENT_THINKING, CONTENT_XML, END_MESSAGE,
    IMAGE_SOFT_PLACEHOLDER, InklingChatRenderer, MESSAGE_MODEL, MESSAGE_SYSTEM, MESSAGE_TOOL,
    MESSAGE_USER,
};
use crate::event::{AssistantContentBlock, AssistantToolCall};
use crate::request::{ChatContentPart, ChatMessage, ChatRequest, GenerationPromptMode};
use crate::{ChatRenderer, Error};

pub(super) struct FixtureTokenizer;

impl Tokenizer for FixtureTokenizer {
    fn encode_with(
        &self,
        text: &str,
        _add_special_tokens: bool,
        _added_tokens: AddedTokens,
    ) -> vllm_text::tokenizer::Result<Vec<u32>> {
        Ok(text.bytes().map(u32::from).collect())
    }

    fn decode(
        &self,
        token_ids: &[u32],
        _skip_special_tokens: bool,
    ) -> vllm_text::tokenizer::Result<String> {
        Ok(token_ids
            .iter()
            .map(|token_id| char::from_u32(*token_id).unwrap_or('\u{FFFD}'))
            .collect())
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        match token {
            "<|message_user|>" => Some(200000),
            "<|message_model|>" => Some(200001),
            "<|message_system|>" => Some(200002),
            "<|message_tool|>" => Some(200003),
            "<|content_text|>" => Some(200004),
            "<|content_image|>" => Some(200005),
            "<|content_model_end_sampling|>" => Some(200006),
            "<|content_thinking|>" => Some(200008),
            "<|end_message|>" => Some(200010),
            "<|content_audio_input|>" => Some(200020),
            CONTENT_XML => Some(200024),
            "<|audio_end|>" => Some(200043),
            "<|content_invoke_tool_json|>" => Some(200049),
            AUDIO_SOFT_PLACEHOLDER => Some(200053),
            IMAGE_SOFT_PLACEHOLDER => Some(200054),
            _ => None,
        }
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        let token = match id {
            200000 => "<|message_user|>",
            200001 => "<|message_model|>",
            200002 => "<|message_system|>",
            200003 => "<|message_tool|>",
            200004 => "<|content_text|>",
            200005 => "<|content_image|>",
            200006 => "<|content_model_end_sampling|>",
            200008 => "<|content_thinking|>",
            200010 => "<|end_message|>",
            200020 => "<|content_audio_input|>",
            200024 => CONTENT_XML,
            200043 => "<|audio_end|>",
            200049 => "<|content_invoke_tool_json|>",
            200053 => AUDIO_SOFT_PLACEHOLDER,
            200054 => IMAGE_SOFT_PLACEHOLDER,
            _ => return None,
        };
        Some(token.to_string())
    }
}

fn renderer() -> InklingChatRenderer {
    InklingChatRenderer::new(Arc::new(FixtureTokenizer), Default::default()).unwrap()
}

fn render_token_ids(request: &ChatRequest) -> Vec<u32> {
    renderer()
        .render(request)
        .unwrap()
        .prompt
        .into_token_ids()
        .expect("Inkling renderer returns token IDs")
}

fn fixture_request(name: &str) -> ChatRequest {
    fixture_chat_request(&fixture_path(name), inkling_fixture_options())
}

fn inkling_fixture_options() -> FixtureRequestOptions {
    FixtureRequestOptions {
        enable_thinking: None,
        no_generation_prompt_when_last_assistant: false,
    }
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/renderer/inkling")
        .join("fixtures")
        .join(name)
}

fn assert_fixture(input_name: &str, expected: ExpectFile) {
    let request = fixture_request(input_name);
    let rendered = format!("{}\n", render_symbolic_tokens(&render_token_ids(&request)));

    expected.assert_eq(&rendered);
}

pub(super) fn render_symbolic_tokens(token_ids: &[u32]) -> String {
    let mut out = String::new();
    let mut text_bytes = Vec::new();
    for token_id in token_ids {
        if let Some(marker) = symbolic_tokens()
            .iter()
            .find_map(|(marker, marker_id)| (token_id == marker_id).then_some(*marker))
        {
            flush_text_bytes(&mut out, &mut text_bytes);
            out.push_str(marker);
            continue;
        }

        let byte = u8::try_from(*token_id)
            .unwrap_or_else(|_| panic!("unexpected non-byte fixture text token {token_id}"));
        text_bytes.push(byte);
    }
    flush_text_bytes(&mut out, &mut text_bytes);
    out
}

fn flush_text_bytes(out: &mut String, text_bytes: &mut Vec<u8>) {
    if text_bytes.is_empty() {
        return;
    }
    out.push_str(std::str::from_utf8(text_bytes).unwrap());
    text_bytes.clear();
}

fn symbolic_tokens() -> [(&'static str, u32); 15] {
    [
        (MESSAGE_USER, 200000),
        (MESSAGE_MODEL, 200001),
        (MESSAGE_SYSTEM, 200002),
        (MESSAGE_TOOL, 200003),
        (CONTENT_TEXT, 200004),
        (CONTENT_IMAGE, 200005),
        (super::CONTENT_MODEL_END_SAMPLING, 200006),
        (CONTENT_THINKING, 200008),
        (END_MESSAGE, 200010),
        (CONTENT_AUDIO_INPUT, 200020),
        (CONTENT_XML, 200024),
        (AUDIO_END, 200043),
        (CONTENT_INVOKE_TOOL_JSON, 200049),
        (AUDIO_SOFT_PLACEHOLDER, 200053),
        (IMAGE_SOFT_PLACEHOLDER, 200054),
    ]
}

#[test]
fn renders_text_and_image_as_inkling_tokens() {
    assert_fixture(
        "text_image_input.json",
        expect_file!["fixtures/text_image_output.txt"],
    );
}

#[test]
fn renders_audio_blocks_with_soft_placeholder() {
    assert_fixture(
        "text_audio_input.json",
        expect_file!["fixtures/text_audio_output.txt"],
    );
}

#[test]
fn renders_reasoning_text_tool_call_and_tool_response() {
    assert_fixture(
        "tool_round_trip_input.json",
        expect_file!["fixtures/tool_round_trip_output.txt"],
    );
}

#[test]
fn renders_tool_response_media_and_coalesces_text_parts() {
    assert_fixture(
        "tool_media_input.json",
        expect_file!["fixtures/tool_media_output.txt"],
    );
}

#[test]
fn rejects_tool_response_video() {
    let request = ChatRequest {
        messages: vec![ChatMessage::tool_response(
            vec![ChatContentPart::video_url("data:video/mp4;base64,")],
            "call_1",
        )],
        ..ChatRequest::for_test()
    };
    let error = renderer().render(&request).unwrap_err();
    assert_matches!(
        error,
        Error::UnsupportedMultimodalContent("video_url"),
        "{}",
        error.as_report()
    );
}

#[test]
fn renders_request_and_developer_tools_as_tool_declare() {
    assert_fixture(
        "tool_declare_input.json",
        expect_file!["fixtures/tool_declare_output.txt"],
    );
}

#[test]
fn renders_named_reasoning_effort_after_tool_declarations() {
    for (effort, expected) in [
        (EffortValue::from("none"), "0.0"),
        (EffortValue::from("minimal"), "0.1"),
        (EffortValue::from("low"), "0.2"),
        (EffortValue::from("medium"), "0.7"),
        (EffortValue::from("high"), "0.9"),
        (EffortValue::from("xhigh"), "0.99"),
        (EffortValue::from("max"), "0.99"),
    ] {
        let mut request = fixture_request("tool_declare_input.json");
        request.chat_options.reasoning_effort = Some(effort);

        let rendered = render_symbolic_tokens(&render_token_ids(&request));
        let tool_end = rendered.find("<|end_message|>").unwrap();
        let effort_block = format!(
            "<|message_system|><|content_text|>Thinking effort level: \
             {expected}<|end_message|>"
        );
        let effort_start = rendered.find(&effort_block).unwrap();
        let system_end = rendered.find("rules<|end_message|>").unwrap();

        assert!(effort_start > tool_end);
        assert!(effort_start > system_end);
    }
}

#[test]
fn emits_one_reasoning_effort_for_multi_turn_conversation() {
    let request = ChatRequest {
        messages: vec![
            ChatMessage::system("rules"),
            ChatMessage::user("user1"),
            ChatMessage::assistant_text("assistant1"),
            ChatMessage::user("user2"),
        ],
        ..ChatRequest::for_test()
    };

    let rendered = render_symbolic_tokens(&render_token_ids(&request));
    let effort = "<|message_system|><|content_text|>Thinking effort level: 0.9\
                  <|end_message|>";

    assert_eq!(rendered.matches(effort).count(), 1);
    assert!(rendered.find("rules").unwrap() < rendered.find(effort).unwrap());
    assert!(rendered.find(effort).unwrap() < rendered.find("user1").unwrap());
    assert!(rendered.find("user1").unwrap() < rendered.find("assistant1").unwrap());
    assert!(rendered.find("assistant1").unwrap() < rendered.find("user2").unwrap());
}

#[test]
fn canonicalizes_numeric_zero_reasoning_effort() {
    for value in [0.0, -0.0] {
        let mut request = ChatRequest::for_test();
        request
            .chat_options
            .template_kwargs
            .insert("reasoning_effort".to_string(), json!(value));

        assert!(
            render_symbolic_tokens(&render_token_ids(&request)).starts_with(
                "<|message_system|><|content_text|>Thinking effort level: 0.0\
                 <|end_message|>"
            )
        );
    }
}

#[test]
fn defaults_reasoning_effort_to_high() {
    let request = ChatRequest::for_test();

    assert!(
        render_symbolic_tokens(&render_token_ids(&request)).starts_with(
            "<|message_system|><|content_text|>Thinking effort level: 0.9\
             <|end_message|>"
        )
    );
}

#[test]
fn normalized_mode_and_scalar_are_reflected_in_prompt_and_kwargs() {
    for (kwargs, expected, enabled) in [
        (
            json!({"enable_thinking": true, "reasoning_effort": "none"}),
            "0.9",
            true,
        ),
        (
            json!({"thinking": false, "reasoning_effort": 10}),
            "0.0",
            false,
        ),
        (json!({"reasoning_effort": 0}), "0.0", false),
        (json!({"reasoning_effort": null}), "0.9", true),
        (json!({"reasoning_effort": 0.37}), "0.37", true),
    ] {
        let mut request = ChatRequest::for_test();
        request.chat_options.template_kwargs = serde_json::from_value(kwargs).unwrap();
        let rendered = renderer().render(&request).unwrap();
        let prompt = render_symbolic_tokens(&rendered.prompt.into_token_ids().unwrap());
        assert!(prompt.contains(&format!("Thinking effort level: {expected}<|end_message|>")));
        assert_eq!(
            rendered.effective_template_kwargs["enable_thinking"],
            enabled
        );
        assert_eq!(
            rendered.effective_template_kwargs["reasoning_effort"],
            if enabled {
                json!(expected.parse::<f64>().unwrap())
            } else {
                json!("none")
            }
        );
    }
}

#[test]
fn renders_numeric_reasoning_effort_template_kwarg() {
    let mut request = ChatRequest::for_test();
    request
        .chat_options
        .template_kwargs
        .insert("reasoning_effort".to_string(), json!(0.8));

    assert_eq!(
        render_symbolic_tokens(&render_token_ids(&request)),
        "<|message_system|><|content_text|>Thinking effort level: 0.8\
         <|end_message|><|message_user|><|content_text|>test\
         <|end_message|><|message_model|>"
    );
}

#[test]
fn ignores_unsupported_reasoning_effort_names() {
    let mut request = ChatRequest::for_test();
    request
        .chat_options
        .template_kwargs
        .insert("reasoning_effort".to_string(), json!("invalid"));

    assert_eq!(
        render_symbolic_tokens(&render_token_ids(&request)),
        "<|message_user|><|content_text|>test<|end_message|><|message_model|>"
    );
}

#[test]
fn rejects_out_of_range_reasoning_effort() {
    for value in [0.990_000_1, 1.0, 1.5, -0.1] {
        let mut request = ChatRequest::for_test();
        request
            .chat_options
            .template_kwargs
            .insert("reasoning_effort".to_string(), json!(value));

        let error = renderer().render(&request).unwrap_err();
        assert!(error.as_report().to_string().contains("must be in [0.0, 0.99]"));
    }
}

#[test]
fn rejects_continue_final_message() {
    let request = ChatRequest {
        messages: vec![ChatMessage::assistant_text("partial")],
        chat_options: crate::ChatOptions {
            generation_prompt_mode: GenerationPromptMode::ContinueFinalAssistant,
            ..Default::default()
        },
        ..ChatRequest::for_test()
    };

    let error = renderer().render(&request).unwrap_err();
    assert_matches!(
        error,
        Error::UnsupportedContinueFinalMessage {
            renderer: "Inkling"
        }
    );
    assert_eq!(
        error.kind(),
        crate::ErrorKind::invalid_param("continue_final_message")
    );
    assert!(error.as_report().to_string().contains("continue_final_message"));
}

#[test]
fn tool_declaration_text_renders_as_its_message() {
    assert_tool_declaration_lists_tools_up_front(render_token_ids);
}

#[test]
fn renders_developer_messages_as_system() {
    let request = ChatRequest {
        messages: vec![ChatMessage::developer("rules")],
        ..ChatRequest::for_test()
    };

    assert_eq!(
        render_symbolic_tokens(&render_token_ids(&request)),
        "<|message_system|><|content_text|>rules<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.9\
         <|end_message|><|message_model|>"
    );
}

#[test]
fn coerces_tool_call_arguments_that_are_not_an_object_to_empty() {
    let render_arguments = |arguments: &str| {
        let request = ChatRequest {
            messages: vec![ChatMessage::assistant_blocks(vec![
                AssistantContentBlock::ToolCall(AssistantToolCall {
                    id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    arguments: arguments.to_string(),
                }),
            ])],
            ..ChatRequest::for_test()
        };
        renderer().render(&request).unwrap().prompt
    };

    let empty = render_arguments("{}");
    for arguments in [
        r#"{"city": "Par"#,
        "   ",
        "[]",
        "42",
        "true",
        r#""hello""#,
        "null",
    ] {
        assert_eq!(render_arguments(arguments), empty, "{arguments:?}");
    }
    assert_ne!(render_arguments(r#"{"city":"Paris"}"#), empty);
}

#[test]
fn replayed_tool_arguments_spell_floats_like_python() {
    let request = ChatRequest {
        messages: vec![ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call_1".to_string(),
                name: "tune".to_string(),
                arguments: r#"{"rate": 1e-05, "count": 6.02e+23}"#.to_string(),
            }),
        ])],
        ..ChatRequest::for_test()
    };
    let prompt = render_symbolic_tokens(&render_token_ids(&request));
    assert!(
        prompt.contains(r#"{"name":"tune","args":{"count":6.02e+23,"rate":1e-05}}"#),
        "{prompt}"
    );
}

/// Inkling has no form of a tool reference: a tool search result is one text
/// block of the referenced tools' schema lines.
#[test]
fn tool_references_render_as_schema_lines() {
    let prompt = render_symbolic_tokens(&render_token_ids(&tool_search_request(&[
        "get_weather",
        "get_time",
    ])));
    let result = prompt.split_once(MESSAGE_TOOL).unwrap().1;
    let result = result.split_once(END_MESSAGE).unwrap().0;
    expect![[r#"
        tool_search<|content_text|>{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}, "type": "function", "description": "Weather"}
        {"name": "get_time", "parameters": {"type": "object"}, "type": "function", "description": "Time"}"#]].assert_eq(result);
}
