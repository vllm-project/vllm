// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::assert_matches;
use std::path::PathBuf;
use std::sync::Arc;

use expect_test::{ExpectFile, expect, expect_file};
use serde::Deserialize;
use thiserror_ext::AsReport as _;
use vllm_text::backend::hf::{ResolvedModelFiles, TokenizerSource};
use vllm_text::tokenizer::DynTokenizer;
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{HuggingFaceTokenizer, Tokenizer as _};

use super::HarmonyChatRenderer;
use crate::ChatRenderer;
use crate::EffortValue;
use crate::error::{Error, ErrorKind};
use crate::event::{AssistantContentBlock, AssistantToolCall, Phase};
use crate::renderer::test_utils::{
    FixtureFile, FixtureRequestOptions, fixture_chat_request, tool_declaration_request,
    tool_search_request,
};
use crate::request::{
    ChatContentPart, ChatMessage, ChatRequest, GenerationPromptMode, OperatorRole,
};

const PINNED_DATE: &str = "2025-06-28";
const FIXTURE_OPTIONS: FixtureRequestOptions = FixtureRequestOptions {
    enable_thinking: None,
    no_generation_prompt_when_last_assistant: false,
};

fn fixture_request(input_name: &str) -> ChatRequest {
    fixture_chat_request(&fixture_path(input_name), FIXTURE_OPTIONS)
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/renderer/harmony")
        .join("fixtures")
        .join(name)
}

/// Byte-level tokenizer with the GPT-OSS IDs of the Harmony formatting tokens,
/// so rendered prompts decode back to their exact text.
fn test_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_special_token("<|channel|>", 200005)
        .with_special_token("<|start|>", 200006)
        .with_special_token("<|end|>", 200007)
        .with_special_token("<|message|>", 200008)
        .with_special_token("<|call|>", 200012)
}

fn test_renderer(use_system_instructions: bool) -> HarmonyChatRenderer {
    HarmonyChatRenderer::with_options(
        Arc::new(test_tokenizer()),
        Default::default(),
        PINNED_DATE,
        use_system_instructions,
    )
    .unwrap()
}

fn render_token_ids(request: &ChatRequest) -> Vec<u32> {
    render_token_ids_with(&test_renderer(false), request)
}

fn render_token_ids_with(renderer: &HarmonyChatRenderer, request: &ChatRequest) -> Vec<u32> {
    renderer
        .render(request)
        .unwrap()
        .prompt
        .into_token_ids()
        .expect("Harmony renderer returns token IDs")
}

fn render_prompt_text(request: &ChatRequest) -> String {
    render_prompt_text_with(&test_renderer(false), request)
}

fn render_prompt_text_with(renderer: &HarmonyChatRenderer, request: &ChatRequest) -> String {
    let token_ids = render_token_ids_with(renderer, request);
    test_tokenizer().decode(&token_ids, false).unwrap()
}

fn assert_fixture(input_name: &str, expected: ExpectFile) {
    let request = fixture_request(input_name);
    let rendered = format!("{}\n", render_prompt_text(&request));
    expected.assert_eq(&rendered);
}

#[test]
fn renders_token_ids() {
    let request = fixture_request("simple_user.json");

    assert!(!render_token_ids(&request).is_empty());
}

#[test]
fn renders_simple_user_fixture() {
    assert_fixture("simple_user.json", expect_file!["fixtures/simple_user.txt"]);
}

#[test]
fn renders_leading_system_fixture() {
    assert_fixture(
        "leading_system.json",
        expect_file!["fixtures/leading_system.txt"],
    );
}

#[test]
fn renders_system_instructions_env_fixture() {
    let renderer = test_renderer(true);
    let request = fixture_request("leading_system.json");
    let rendered = format!("{}\n", render_prompt_text_with(&renderer, &request));
    expect_file!["fixtures/system_instructions_env.txt"].assert_eq(&rendered);
}

#[test]
fn renders_request_tools_fixture() {
    assert_fixture(
        "request_tools.json",
        expect_file!["fixtures/request_tools.txt"],
    );
}

#[test]
fn renders_developer_tools_fixture() {
    assert_fixture(
        "developer_tools.json",
        expect_file!["fixtures/developer_tools.txt"],
    );
}

#[test]
fn renders_assistant_history_fixture() {
    assert_fixture(
        "assistant_history.json",
        expect_file!["fixtures/assistant_history.txt"],
    );
}

#[test]
fn renders_tool_roundtrip_fixture() {
    assert_fixture(
        "tool_roundtrip.json",
        expect_file!["fixtures/tool_roundtrip.txt"],
    );
}

/// Python's Harmony path drops the tools of developer messages; the Rust
/// renderer declares them, which also adds the function-call line to the
/// system message.
#[test]
fn renders_mid_conversation_developer_tools_fixture() {
    assert_fixture(
        "mid_developer_tools.json",
        expect_file!["fixtures/mid_developer_tools.txt"],
    );
}

/// A tool declaration is a developer message with a tools section, and its
/// text is that message's instructions. System text in system-instructions
/// mode is a system message before it instead, as without the tools.
#[test]
fn tool_declaration_text_follows_its_role() {
    let system = tool_declaration_request(Some(OperatorRole::System));
    let developer = tool_declaration_request(Some(OperatorRole::Developer));
    assert_eq!(render_prompt_text(&system), render_prompt_text(&developer));

    let renderer = test_renderer(true);
    let after_user = |request| {
        let prompt = render_prompt_text_with(&renderer, request);
        let (_, declaration) = prompt.split_once("question<|end|>").unwrap();
        declaration.to_string()
    };
    expect![[r#"
        <|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.
        policy
        Knowledge cutoff: 2024-06
        Current date: 2025-06-28

        Reasoning: medium

        # Valid channels: analysis, commentary, final. Channel must be included for every message.
        Calls to these tools must go to the commentary channel: 'functions'.<|end|><|start|>developer<|message|># Tools

        ## functions

        namespace functions {

        // Look up
        type lookup = (_: {
        }) => any;

        } // namespace functions<|end|><|start|>assistant"#]].assert_eq(&after_user(&system));
    expect![[r#"
        <|start|>developer<|message|># Instructions

        policy

        # Tools

        ## functions

        namespace functions {

        // Look up
        type lookup = (_: {
        }) => any;

        } // namespace functions<|end|><|start|>assistant"#]]
    .assert_eq(&after_user(&developer));
}

#[test]
fn drops_stale_analysis_fixture() {
    assert_fixture(
        "drop_analysis.json",
        expect_file!["fixtures/drop_analysis.txt"],
    );
}

/// An answer behind an empty first text part is still a `final` answer, and
/// earlier analysis before it is dropped. Python checks only the first part
/// and drops this answer.
#[test]
fn renders_answer_after_empty_first_part_fixture() {
    assert_fixture(
        "empty_first_final_part.json",
        expect_file!["fixtures/empty_first_final_part.txt"],
    );
}

#[test]
fn rejects_invalid_reasoning_effort() {
    let mut request = ChatRequest::for_test();
    request.chat_options.reasoning_effort = Some(EffortValue::from("none"));

    let error = test_renderer(false).render(&request).unwrap_err();

    expect![[r#"reasoning_effort="none" is not supported by Harmony. Supported values are: low, medium, high."#]]
        .assert_eq(&error.to_report_string());
}

#[test]
fn normalized_reasoning_respects_harmony_capability_and_deployment_effort() {
    let renderer = HarmonyChatRenderer::with_options(
        Arc::new(test_tokenizer()),
        [("reasoning_effort".to_string(), serde_json::json!("low"))].into(),
        PINNED_DATE,
        false,
    )
    .unwrap();
    let mut request = ChatRequest::for_test();
    request.chat_options.reasoning_effort = Some(EffortValue::from("none"));
    request
        .chat_options
        .template_kwargs
        .insert("enable_thinking".into(), serde_json::json!(true));
    let rendered = renderer.render(&request).unwrap();
    let prompt = test_tokenizer()
        .decode(&rendered.prompt.into_token_ids().unwrap(), false)
        .unwrap();
    assert!(prompt.contains("Reasoning: low"));
    assert_eq!(
        rendered.effective_template_kwargs["reasoning_effort"],
        "low"
    );
    assert_eq!(rendered.effective_template_kwargs["enable_thinking"], true);

    request
        .chat_options
        .template_kwargs
        .insert("thinking".into(), serde_json::json!(false));
    assert!(renderer.render(&request).is_err());
}

#[test]
fn rejects_unknown_tool_response_id() {
    let request = ChatRequest {
        messages: vec![
            ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(
                AssistantToolCall {
                    id: "call-known".to_string(),
                    name: "lookup".to_string(),
                    arguments: "{}".to_string(),
                },
            )]),
            ChatMessage::tool_response("{}", "call-unknown"),
        ],
        ..ChatRequest::for_test()
    };

    let error = test_renderer(false).render(&request).unwrap_err();

    expect!["invalid Harmony tool message: unknown tool_call_id `call-unknown`"]
        .assert_eq(&error.to_report_string());
    assert_eq!(error.kind(), ErrorKind::invalid_param("messages"));
}

#[test]
fn rejects_multimodal_input() {
    let request = ChatRequest {
        messages: vec![ChatMessage::user(vec![ChatContentPart::image_url(
            "data:image/png;base64,test",
        )])],
        ..ChatRequest::for_test()
    };

    let error = test_renderer(false).render(&request).unwrap_err();

    assert_matches!(error, Error::UnsupportedMultimodalContent("image_url"));
}

#[test]
fn rejects_continue_final_assistant() {
    let mut request = ChatRequest {
        messages: vec![
            ChatMessage::user("write"),
            ChatMessage::assistant_text("partial"),
        ],
        ..ChatRequest::for_test()
    };
    request.chat_options.generation_prompt_mode = GenerationPromptMode::ContinueFinalAssistant;

    let error = test_renderer(false).render(&request).unwrap_err();
    assert_eq!(
        error.kind(),
        crate::ErrorKind::invalid_param("continue_final_message")
    );

    expect!["Harmony renderer does not support continue_final_message"]
        .assert_eq(&error.to_report_string());
}

#[test]
fn writes_text_to_the_channel_its_phase_names() {
    // One message that holds both phases: each text goes to its own channel,
    // and the `final` answer drops the message's analysis.
    let text = |text: &str, phase| AssistantContentBlock::Text {
        text: text.to_string(),
        phase: Some(phase),
    };
    let request = ChatRequest {
        messages: vec![
            ChatMessage::user("Weather?"),
            ChatMessage::assistant_blocks(vec![
                text("Checking.", Phase::Commentary),
                AssistantContentBlock::Reasoning {
                    text: "Dropped.".to_string(),
                },
                text("Sunny.", Phase::FinalAnswer),
            ]),
            ChatMessage::user("Thanks."),
        ],
        ..ChatRequest::for_test()
    };

    let rendered = render_prompt_text(&request);
    let (_, conversation) = rendered.split_once("<|start|>user").unwrap();
    expect!["<|message|>Weather?<|end|><|start|>assistant<|channel|>commentary<|message|>Checking.<|end|><|start|>assistant<|channel|>final<|message|>Sunny.<|end|><|start|>user<|message|>Thanks.<|end|><|start|>assistant"].assert_eq(conversation);
}

/// Python writes the commentary of a tool-call turn before its reasoning.
#[test]
fn writes_assistant_blocks_in_their_order() {
    let reasoning = |text: &str| AssistantContentBlock::Reasoning {
        text: text.to_string(),
    };
    let text = |text: &str| AssistantContentBlock::Text {
        text: text.to_string(),
        phase: None,
    };
    let call = |id: &str| {
        AssistantContentBlock::ToolCall(AssistantToolCall {
            id: id.to_string(),
            name: "f".to_string(),
            arguments: "{}".to_string(),
        })
    };
    let request = ChatRequest {
        messages: vec![
            ChatMessage::user("Weather?"),
            ChatMessage::assistant_blocks(vec![
                reasoning("Look it up."),
                text("Checking"),
                text(" now."),
                call("call_1"),
                reasoning("Once more."),
                call("call_2"),
            ]),
        ],
        ..ChatRequest::for_test()
    };

    let rendered = render_prompt_text(&request);
    let (_, conversation) = rendered.split_once("<|start|>user").unwrap();
    expect![[r#"
        <|message|>Weather?<|end|>
        <|start|>assistant<|channel|>analysis<|message|>Look it up.<|end|>
        <|start|>assistant<|channel|>commentary<|message|>Checking now.<|end|>
        <|start|>assistant to=functions.f<|channel|>commentary json<|message|>{}<|call|>
        <|start|>assistant<|channel|>analysis<|message|>Once more.<|end|>
        <|start|>assistant to=functions.f<|channel|>commentary json<|message|>{}<|call|>
        <|start|>assistant"#]]
    .assert_eq(&conversation.replace("<|start|>", "\n<|start|>"));
}

#[test]
fn no_generation_prompt_omits_trailing_assistant_start() {
    let mut request = fixture_request("simple_user.json");
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    let rendered = render_prompt_text(&request);

    assert!(!rendered.ends_with("<|start|>assistant"));
}

/// Python-generated cases, see `fixtures/generate_python_parity.py`.
#[derive(Deserialize)]
struct PythonParityFixtures {
    system_start_date: String,
    cases: Vec<PythonParityCase>,
}

#[derive(Deserialize)]
struct PythonParityCase {
    name: String,
    system_instructions: bool,
    request: FixtureFile,
    text: String,
    token_ids: Vec<u32>,
}

/// Token IDs match Python vLLM's Harmony path, with both tokenizer backends
/// of the GPT-OSS checkpoint.
#[tokio::test]
async fn matches_python_token_ids() {
    let fixtures: PythonParityFixtures =
        serde_json::from_str(include_str!("fixtures/python_parity.json")).unwrap();
    let files = ResolvedModelFiles::new("openai/gpt-oss-20b", None).await.unwrap();
    let Some(TokenizerSource::HuggingFace(path)) = files.tokenizer else {
        panic!("gpt-oss ships a tokenizer.json");
    };
    let tokenizers = [
        HuggingFaceTokenizer::new_hf,
        HuggingFaceTokenizer::new_fastokens,
    ]
    .map(|constructor| Arc::new(constructor(&path).unwrap()) as DynTokenizer);

    for case in fixtures.cases {
        let request = case.request.into_chat_request(FIXTURE_OPTIONS);
        for tokenizer in &tokenizers {
            let renderer = HarmonyChatRenderer::with_options(
                tokenizer.clone(),
                Default::default(),
                fixtures.system_start_date.as_str(),
                case.system_instructions,
            )
            .unwrap();
            let rendered = render_token_ids_with(&renderer, &request);
            let name = &case.name;
            assert_eq!(
                tokenizer.decode(&rendered, false).unwrap(),
                case.text,
                "{name}"
            );
            assert_eq!(rendered, case.token_ids, "{name}");
        }
    }
}

/// Harmony has no form of a tool reference: a tool search result is written
/// as the referenced tools' schema lines.
#[test]
fn tool_references_render_as_schema_lines() {
    let mut request = tool_search_request(&["get_weather", "get_time"]);
    request.chat_options.template_kwargs.clear();
    let prompt = render_prompt_text(&request);
    let result = prompt.split_once("<|start|>functions.tool_search").unwrap().1;
    let result = result.split_once("<|end|>").unwrap().0;
    expect![[r#"
        <|channel|>commentary to=assistant<|message|>{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}, "type": "function", "description": "Weather"}
        {"name": "get_time", "parameters": {"type": "object"}, "type": "function", "description": "Time"}"#]].assert_eq(result);
}
