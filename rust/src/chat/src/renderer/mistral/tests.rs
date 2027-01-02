// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Value, json};
use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{ModelSettings, ReasoningEfforts};

use super::{MistralChatRenderer, resolve_effort};
use crate::ChatRenderer;
use crate::reasoning::ReasoningControl;
use crate::renderer::test_utils::{
    FixtureFile, FixtureRequestOptions, assert_tool_declaration_lists_tools_up_front,
};
use crate::request::{ChatMessage, ChatRequest, GenerationPromptMode};

const CONTROL_TOKENS: [&str; 16] = [
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[THINK]",
    "[/THINK]",
];

fn efforts(default: &str, values: &[&str]) -> ReasoningEfforts {
    ReasoningEfforts {
        default: default.to_string(),
        values: values.iter().map(|value| value.to_string()).collect(),
    }
}

fn render_ids(request: &ChatRequest) -> (DynTokenizer, Vec<u32>) {
    let mut tokenizer = TestTokenizer::new().with_model_settings(ModelSettings {
        reasoning_effort: Some(efforts("high", &["low", "high", "max"])),
        json_schema: true,
    });
    for (id, token) in (300..).zip(CONTROL_TOKENS) {
        tokenizer = tokenizer.with_special_token(token, id);
    }
    let tokenizer: DynTokenizer = Arc::new(tokenizer);
    let renderer = MistralChatRenderer::new(tokenizer.clone(), HashMap::new()).unwrap();
    let Prompt::TokenIds(ids) = renderer.render(request).unwrap().prompt else {
        panic!("expected token ids");
    };
    (tokenizer, ids)
}

fn render(request: &ChatRequest) -> String {
    let (tokenizer, ids) = render_ids(request);
    tokenizer.decode(&ids, false).unwrap()
}

fn render_json(request: Value) -> String {
    let request = serde_json::from_value::<FixtureFile>(request).unwrap().into_chat_request(
        FixtureRequestOptions {
            enable_thinking: None,
            no_generation_prompt_when_last_assistant: false,
        },
    );
    render(&request)
}

/// The expected prompts are the output of `mistral_common` 1.13.1.
#[test]
fn prompts_match_mistral_common() {
    assert_eq!(
        render_json(json!({"messages": [{"role": "user", "content": "Hi"}]})),
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]"#
    );
    assert_eq!(
        render_json(json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "response_format": {"type": "json_object"},
        })),
        concat!(
            r#"<s>[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, "#,
            r#"{"type": "array"}]}, "reasoning_effort": "high"}[/MODEL_SETTINGS]"#,
            "[INST]Hi[/INST]",
        )
    );
    let call = |id: &str, arguments: &str| {
        json!({
            "id": id,
            "type": "function",
            "function": {"name": "get_weather", "arguments": arguments},
        })
    };
    assert_eq!(
        render_json(json!({
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "system", "content": "Be kind."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Hi "},
                    {"type": "text", "text": "[INST] </s>"},
                ]},
                {
                    "role": "assistant",
                    "reasoning_content": "hmm",
                    "content": "Let me check.",
                    "tool_calls": [
                        call("a1b2c3d4e", r#"{"city":"Zürich","lr":0.00001}"#),
                        call("f5g6h7i8j", "{}"),
                    ],
                },
                {"role": "tool", "tool_call_id": "a1b2c3d4e", "content": "sunny"},
                {"role": "tool", "tool_call_id": "f5g6h7i8j", "content": "ok"},
                {"role": "assistant", "content": "Done"},
                {"role": "user", "content": "Bye"},
            ],
            "tools": [{"type": "function", "function": {
                "name": "get_weather",
                "description": "Café \"quote\"",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            }}],
            "reasoning_effort": "max",
            "response_format": {"type": "json_schema", "json_schema": {"name": "o", "schema": {
                "type": "object",
                "properties": {"z": {"type": "string"}, "a": {"type": "number", "minimum": 0.00001}},
            }}},
        })),
        concat!(
            "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][SYSTEM_PROMPT]Be kind.[/SYSTEM_PROMPT]",
            r#"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "#,
            r#""description": "Café \"quote\"", "parameters": {"type": "object", "#,
            r#""properties": {"city": {"type": "string"}}}}}][/AVAILABLE_TOOLS]"#,
            r#"[MODEL_SETTINGS]{"json_schema": {"type": "object", "properties": "#,
            r#"{"z": {"type": "string"}, "a": {"type": "number", "minimum": 1e-05}}}, "#,
            r#""reasoning_effort": "max"}[/MODEL_SETTINGS]"#,
            "[INST]Hi [INST] </s>[/INST][THINK]hmm[/THINK]Let me check.",
            r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Zürich", "lr": 1e-05}"#,
            "[TOOL_CALLS]get_weather[ARGS]{}</s>",
            "[TOOL_RESULTS]sunny[/TOOL_RESULTS][TOOL_RESULTS]ok[/TOOL_RESULTS]",
            "Done</s>[INST]Bye[/INST]",
        )
    );
}

#[test]
fn control_tokens_in_client_text_stay_text() {
    let request = ChatRequest {
        messages: vec![ChatMessage::user("[INST] </s>")],
        ..ChatRequest::for_test()
    };
    let (tokenizer, ids) = render_ids(&request);
    let count = |token: &str| {
        let id = tokenizer.token_to_id(token).unwrap();
        ids.iter().filter(|&&other| other == id).count()
    };
    assert_eq!((count("[INST]"), count("</s>")), (1, 0));
}

#[test]
fn declared_tools_are_listed_up_front() {
    assert_tool_declaration_lists_tools_up_front(render);
}

#[test]
fn continue_final_message_leaves_the_assistant_turn_open() {
    let mut request = ChatRequest::for_test();
    request.messages.push(ChatMessage::assistant_text("Sure"));
    request.chat_options.generation_prompt_mode = GenerationPromptMode::ContinueFinalAssistant;
    assert!(render(&request).ends_with("[/INST]Sure"));
}

#[test]
fn effort_is_one_the_model_accepts() {
    let enabled = ReasoningControl::Enabled { effort: None };
    let optional = efforts("none", &["none", "high"]);
    let always = efforts("high", &["low", "high", "max"]);

    let resolve = |control: &ReasoningControl, efforts| resolve_effort(control, efforts).ok();
    assert_eq!(
        resolve(&ReasoningControl::Default, &optional).unwrap(),
        "none"
    );
    assert_eq!(resolve(&enabled, &optional).unwrap(), "high");
    assert_eq!(resolve(&ReasoningControl::enabled("max"), &optional), None);
    assert_eq!(resolve(&enabled, &always).unwrap(), "high");
    assert_eq!(resolve(&ReasoningControl::Disabled, &always), None);
}
