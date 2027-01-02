// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::assert_matches;
use std::path::PathBuf;

use expect_test::{ExpectFile, expect, expect_file};
use serde_json::{Value, json};
use thiserror_ext::AsReport;

use super::DeepSeekV32ChatRenderer;
use crate::EffortValue;
use crate::error::{Error, ErrorKind};
use crate::event::{AssistantContentBlock, AssistantToolCall};
use crate::renderer::test_utils::{
    FixtureRequestOptions, assert_tool_search_keeps_prompt_prefix, fixture_chat_request,
    tool_declaration_request, tool_search_request,
};
use crate::request::{
    ChatContentPart, ChatMessage, ChatRequest, ChatTool, ChatToolChoice, GenerationPromptMode,
    OperatorRole, ResolvedToolContext,
};
use crate::{ChatRenderer, ChatRole};

fn render_request(request: &ChatRequest) -> String {
    DeepSeekV32ChatRenderer::default()
        .render(request)
        .unwrap()
        .prompt
        .into_text()
        .expect("deepseek renderer should return text prompt")
}

#[test]
fn effort_enables_binary_thinking_and_none_disables_it() {
    let mut request = ChatRequest::for_test();
    for (effort, enabled) in [
        (EffortValue::from("high"), true),
        (EffortValue::from("custom"), true),
        (EffortValue::Number(42.into()), true),
        (EffortValue::from("none"), false),
    ] {
        request.chat_options.reasoning_effort = Some(effort);
        let rendered = DeepSeekV32ChatRenderer::default().render(&request).unwrap();
        assert_eq!(
            rendered.prompt.into_text().unwrap().ends_with("<think>"),
            enabled
        );
        assert_eq!(
            rendered.effective_template_kwargs["enable_thinking"],
            enabled
        );
    }
}

fn render_result(request: &ChatRequest) -> Result<String, Error> {
    DeepSeekV32ChatRenderer::default().render(request).map(|rendered| {
        rendered
            .prompt
            .into_text()
            .expect("deepseek renderer should return text prompt")
    })
}

fn thinking_request(messages: Vec<ChatMessage>) -> ChatRequest {
    let mut request = ChatRequest {
        request_id: "deepseek-v32-small-test".to_string(),
        messages,
        ..ChatRequest::for_test()
    };
    if matches!(
        request.messages.last().map(ChatMessage::role),
        Some(ChatRole::Assistant)
    ) {
        request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;
    }
    request
        .chat_options
        .template_kwargs
        .insert("thinking".to_string(), Value::Bool(true));
    request
}

fn fixture_request(input_name: &str) -> ChatRequest {
    fixture_chat_request(&fixture_path(input_name), deepseek_fixture_options())
}

fn deepseek_fixture_options() -> FixtureRequestOptions {
    FixtureRequestOptions {
        enable_thinking: Some(true),
        no_generation_prompt_when_last_assistant: true,
    }
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/renderer/deepseek_v32")
        .join("fixtures")
        .join(name)
}

fn assert_fixture(input_name: &str, expected: ExpectFile) {
    let request = fixture_request(input_name);
    let rendered = render_request(&request);
    expected.assert_eq(&rendered);
}

#[test]
fn renders_vllm_parity_prompt_for_request_level_tools_fixture() {
    assert_fixture(
        "test_input.json",
        expect_file!["fixtures/test_output_vllm_parity.txt"],
    );
}

#[test]
fn renders_developer_tools_like_hf_python() {
    assert_fixture(
        "test_input_developer_tools.json",
        expect_file!["fixtures/test_output_developer_tools.txt"],
    );
}

#[test]
fn renders_official_search_fixture_without_date() {
    assert_fixture(
        "test_input_search_wo_date.json",
        expect_file!["fixtures/test_output_search_wo_date.txt"],
    );
}

#[test]
fn renders_official_search_fixture_with_date() {
    assert_fixture(
        "test_input_search_w_date.json",
        expect_file!["fixtures/test_output_search_w_date.txt"],
    );
}

#[test]
fn request_level_tools_are_lowered_as_synthetic_leading_system_message() {
    let messages = vec![
        ChatMessage::system("System prompt."),
        ChatMessage::text(ChatRole::User, "Hello"),
    ];
    let tools = vec![ChatTool {
        name: "lookup".to_string(),
        description: Some("Look things up".to_string()),
        parameters: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string"
                }
            },
            "required": ["query"]
        }),
        strict: None,
        defer_loading: None,
    }];
    let mut request = ChatRequest {
        request_id: "deepseek-v32-tools".to_string(),
        tool_context: ResolvedToolContext::new(&messages, tools, Some(ChatToolChoice::Auto), true)
            .expect("tool context should resolve"),
        messages,
        ..ChatRequest::for_test()
    };
    request
        .chat_options
        .template_kwargs
        .insert("thinking".to_string(), Value::Bool(true));

    let rendered = render_request(&request);

    assert!(rendered.starts_with("<｜begin▁of▁sentence｜>\n\n## Tools\n"));
    assert!(rendered.contains("</functions>\nSystem prompt."));
    assert!(rendered.ends_with("<｜User｜>Hello<｜Assistant｜><think>"));
}

#[test]
fn developer_turn_is_treated_as_last_user_like_turn() {
    let request = thinking_request(vec![ChatMessage::developer("Follow policy.")]);

    let rendered = render_request(&request);

    assert!(rendered.contains("# The user's message is: Follow policy."));
    assert!(rendered.ends_with("<｜Assistant｜><think>"));
}

#[test]
fn developer_turn_may_carry_only_tools() {
    let tool = ChatTool {
        name: "lookup".to_string(),
        description: None,
        parameters: json!({"type": "object"}),
        strict: None,
        defer_loading: None,
    };
    let request = thinking_request(vec![ChatMessage::tool_declaration(vec![tool])]);

    let rendered = render_request(&request);

    assert!(rendered.contains("<｜User｜>\n\n## Tools"));
    assert!(rendered.contains("\"name\": \"lookup\""));
}

#[test]
fn historical_assistant_reasoning_is_dropped_before_final_user_turn() {
    let request = thinking_request(vec![
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning {
                text: "internal reasoning".to_string(),
            },
            AssistantContentBlock::Text {
                text: "Visible answer.".to_string(),
                phase: None,
            },
        ]),
        ChatMessage::user("What about the next one?"),
    ]);

    let rendered = render_request(&request);

    assert!(!rendered.contains("internal reasoning"));
    assert!(rendered.contains("Visible answer.<｜end▁of▁sentence｜>"));
    assert!(rendered.ends_with("<｜User｜>What about the next one?<｜Assistant｜><think>"));
}

#[test]
fn historical_assistant_reasoning_is_dropped_before_final_developer_turn() {
    let request = thinking_request(vec![
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning {
                text: "internal reasoning".to_string(),
            },
            AssistantContentBlock::Text {
                text: "Visible answer.".to_string(),
                phase: None,
            },
        ]),
        ChatMessage::developer("Follow the rubric."),
    ]);

    let rendered = render_request(&request);

    assert!(!rendered.contains("internal reasoning"));
    assert!(rendered.contains("Visible answer.<｜end▁of▁sentence｜>"));
    assert!(rendered.ends_with(
        "<｜User｜>\n\n# The user's message is: Follow the rubric.<｜Assistant｜><think>"
    ));
}

#[test]
fn tool_results_after_last_user_resume_thinking() {
    let request = thinking_request(vec![
        ChatMessage::user("Check the weather."),
        ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(AssistantToolCall {
            id: "call-weather".to_string(),
            name: "weather".to_string(),
            arguments: "{\"city\":\"Hangzhou\"}".to_string(),
        })]),
        ChatMessage::tool_response("{\"ok\":true}", "call-weather"),
    ]);

    let rendered = render_request(&request);

    assert!(rendered.contains(
        "<｜User｜>Check the weather.<｜Assistant｜><think></think>\n\n<｜DSML｜function_calls>"
    ));
    assert!(rendered.ends_with("</function_results>\n\n<think>"));
}

#[test]
fn replayed_tool_arguments_spell_floats_like_python() {
    let rendered = render_request(&thinking_request(vec![
        ChatMessage::user("Tune it."),
        ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(AssistantToolCall {
            id: "call-tune".to_string(),
            name: "tune".to_string(),
            arguments: r#"{"rate": 1e-05}"#.to_string(),
        })]),
        ChatMessage::tool_response("ok", "call-tune"),
    ]));
    assert!(
        rendered.contains("name=\"rate\" string=\"false\">1e-05</｜DSML｜parameter>"),
        "{rendered}"
    );
}

#[test]
fn coerces_tool_call_arguments_that_are_not_an_object_to_empty() {
    let render_arguments = |arguments: &str| {
        render_request(&thinking_request(vec![
            ChatMessage::user("Check the weather."),
            ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(
                AssistantToolCall {
                    id: "call-weather".to_string(),
                    name: "weather".to_string(),
                    arguments: arguments.to_string(),
                },
            )]),
            ChatMessage::tool_response("{\"ok\":true}", "call-weather"),
        ]))
    };

    let empty = render_arguments("{}");
    assert!(empty.contains("<｜DSML｜invoke name=\"weather\">\n\n</｜DSML｜invoke>"));
    for arguments in [
        r#"{"city": "Hang"#,
        "   ",
        "[]",
        "42",
        "true",
        r#""hello""#,
        "null",
    ] {
        assert_eq!(render_arguments(arguments), empty, "{arguments:?}");
    }
}

#[test]
fn tool_results_follow_assistant_tool_call_id_order() {
    let request = thinking_request(vec![
        ChatMessage::user("Check two cities."),
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call-hangzhou".to_string(),
                name: "weather".to_string(),
                arguments: "{\"city\":\"Hangzhou\"}".to_string(),
            }),
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call-beijing".to_string(),
                name: "weather".to_string(),
                arguments: "{\"city\":\"Beijing\"}".to_string(),
            }),
        ]),
        ChatMessage::tool_response("{\"city\":\"Beijing\"}", "call-beijing"),
        ChatMessage::tool_response("{\"city\":\"Hangzhou\"}", "call-hangzhou"),
    ]);

    let rendered = render_request(&request);

    assert!(rendered.contains(
        "<function_results>\n<result>{\"city\":\"Hangzhou\"}</result>\n<result>{\"city\":\"Beijing\"}</result>\n</function_results>"
    ));
}

#[test]
fn tool_results_require_matching_tool_call_ids() {
    let request = thinking_request(vec![
        ChatMessage::user("Check the weather."),
        ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(AssistantToolCall {
            id: "call-weather".to_string(),
            name: "weather".to_string(),
            arguments: "{\"city\":\"Hangzhou\"}".to_string(),
        })]),
        ChatMessage::tool_response("{\"ok\":true}", "call-unknown"),
    ]);

    let error = render_result(&request).unwrap_err();

    expect!["invalid DeepSeek V3.2 tool message: unknown tool_call_id `call-unknown`"]
        .assert_eq(&error.to_report_string());
    assert_eq!(error.kind(), ErrorKind::invalid_param("messages"));
}

#[test]
fn assistant_after_last_user_requires_reasoning_or_tool_calls() {
    let request = thinking_request(vec![
        ChatMessage::user("Hello"),
        ChatMessage::assistant_text("Hi there."),
    ]);

    let error = render_result(&request).unwrap_err();

    expect!["invalid DeepSeek V3.2 assistant message after last user message: expected reasoning or tool calls"]
        .assert_eq(&error.to_report_string());
    assert_eq!(error.kind(), ErrorKind::invalid_param("messages"));
}

#[test]
fn last_user_turn_appends_generation_prompt_by_default() {
    let request = thinking_request(vec![ChatMessage::user("Hello")]);

    let rendered = render_request(&request);

    assert!(rendered.ends_with("<｜User｜>Hello<｜Assistant｜><think>"));
}

#[test]
fn last_user_turn_omits_generation_prompt_when_disabled() {
    let mut request = thinking_request(vec![ChatMessage::user("Hello")]);
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    let rendered = render_request(&request);

    assert!(rendered.ends_with("<｜User｜>Hello"));
    assert!(!rendered.contains("<｜Assistant｜>"));
    assert!(!rendered.contains("<think>"));
}

#[test]
fn user_then_assistant_still_writes_suffix_without_generation_prompt() {
    let mut request = ChatRequest {
        messages: vec![
            ChatMessage::user("Hello"),
            ChatMessage::assistant_text("Hi there."),
        ],
        ..ChatRequest::for_test()
    };
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    let rendered = render_request(&request);

    expect!["<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>Hi there.<｜end▁of▁sentence｜>"]
        .assert_eq(&rendered);
}

#[test]
fn system_turn_renders_before_the_assistant_transition() {
    let user = || ChatMessage::user("Hi");
    let note = || ChatMessage::system("NOTE");
    let tool_call = |id: &str| {
        AssistantContentBlock::ToolCall(AssistantToolCall {
            id: id.to_string(),
            name: "f".to_string(),
            arguments: "{}".to_string(),
        })
    };
    let tool_round = || {
        vec![
            user(),
            ChatMessage::assistant_blocks(vec![tool_call("call_1"), tool_call("call_2")]),
            ChatMessage::tool_response("RESULT", "call_1"),
            ChatMessage::tool_response("RESULT", "call_2"),
        ]
    };
    for (messages, expected_end) in [
        (
            vec![user(), note()],
            "<｜User｜>HiNOTE<｜Assistant｜><think>",
        ),
        (
            vec![user(), note(), note()],
            "<｜User｜>HiNOTENOTE<｜Assistant｜><think>",
        ),
        (
            vec![
                user(),
                note(),
                ChatMessage::assistant_text("Hello!"),
                user(),
            ],
            "<｜User｜>HiNOTE<｜Assistant｜></think>Hello!<｜end▁of▁sentence｜><｜User｜>Hi<｜Assistant｜><think>",
        ),
        (
            [tool_round(), vec![note()]].concat(),
            "\n</function_results>NOTE\n\n<think>",
        ),
        (
            [tool_round(), vec![note(), user()]].concat(),
            "\n</function_results>NOTE\n\n</think><｜User｜>Hi<｜Assistant｜><think>",
        ),
        (
            vec![user(), note(), user()],
            "HiNOTE<｜Assistant｜></think><｜User｜>Hi<｜Assistant｜><think>",
        ),
        (
            vec![note()],
            "<｜begin▁of▁sentence｜>NOTE<｜Assistant｜><think>",
        ),
    ] {
        let rendered = render_request(&thinking_request(messages));
        assert!(rendered.ends_with(expected_end), "{rendered}");
    }
}

#[test]
fn trailing_system_turn_omits_generation_prompt_when_disabled() {
    let mut request = thinking_request(vec![ChatMessage::user("Hi"), ChatMessage::system("NOTE")]);
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    expect!["<｜begin▁of▁sentence｜><｜User｜>HiNOTE"].assert_eq(&render_request(&request));
}

#[test]
fn continue_final_assistant_omits_final_eos() {
    let mut request = ChatRequest {
        messages: vec![
            ChatMessage::user("write"),
            ChatMessage::assistant_text("partial answer"),
        ],
        ..ChatRequest::for_test()
    };
    request.chat_options.generation_prompt_mode = GenerationPromptMode::ContinueFinalAssistant;

    let rendered = render_request(&request);

    expect!["<｜begin▁of▁sentence｜><｜User｜>write<｜Assistant｜></think>partial answer"]
        .assert_eq(&rendered);
}

/// In thinking mode a continued final turn renders like a complete one without
/// the EOS; a reasoning-only turn also leaves `</think>` off so the model keeps
/// reasoning, and a content-only turn is rejected like a complete one.
#[test]
fn continue_final_assistant_in_thinking_mode() {
    let render = |content: Vec<AssistantContentBlock>| {
        let mut request = thinking_request(vec![
            ChatMessage::user("Explain."),
            ChatMessage::assistant_blocks(content),
        ]);
        request.chat_options.generation_prompt_mode = GenerationPromptMode::ContinueFinalAssistant;
        render_result(&request)
    };
    let reasoning = || AssistantContentBlock::Reasoning {
        text: "Let me consider ".to_string(),
    };
    let text = || AssistantContentBlock::Text {
        text: "The answer is ".to_string(),
        phase: None,
    };

    expect!["<｜begin▁of▁sentence｜><｜User｜>Explain.<｜Assistant｜><think>Let me consider "]
        .assert_eq(&render(vec![reasoning()]).unwrap());
    expect!["<｜begin▁of▁sentence｜><｜User｜>Explain.<｜Assistant｜><think>Let me consider </think>The answer is "]
        .assert_eq(&render(vec![reasoning(), text()]).unwrap());
    assert_eq!(
        render(vec![text()]).unwrap_err().kind(),
        ErrorKind::invalid_param("messages")
    );
    expect![[r#"
        <｜begin▁of▁sentence｜><｜User｜>Explain.<｜Assistant｜><think>Let me consider </think>

        <｜DSML｜function_calls>
        <｜DSML｜invoke name="weather">
        <｜DSML｜parameter name="city" string="true">Hangzhou</｜DSML｜parameter>
        </｜DSML｜invoke>
        </｜DSML｜function_calls>"#]]
    .assert_eq(
        &render(vec![
            reasoning(),
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call-weather".to_string(),
                name: "weather".to_string(),
                arguments: "{\"city\":\"Hangzhou\"}".to_string(),
            }),
        ])
        .unwrap(),
    );
}

/// Text parts of every role are joined like Python's `string` content format:
/// "\n" between parts, empty parts dropped. Expected prompt from Python's
/// `parse_chat_messages(content_format="string")` plus `encode_messages`.
#[test]
fn text_parts_are_joined_with_newlines_like_python() {
    let request = ChatRequest {
        messages: vec![
            ChatMessage::system(vec![
                ChatContentPart::text("Sys one."),
                ChatContentPart::text(""),
                ChatContentPart::text("Sys two."),
            ]),
            ChatMessage::user(vec![
                ChatContentPart::text("Part one. "),
                ChatContentPart::text("Part two."),
            ]),
            ChatMessage::assistant_blocks(vec![
                AssistantContentBlock::Text {
                    text: "Answer one.".to_string(),
                    phase: None,
                },
                AssistantContentBlock::Text {
                    text: "Answer two.".to_string(),
                    phase: None,
                },
                AssistantContentBlock::ToolCall(AssistantToolCall {
                    id: "call-1".to_string(),
                    name: "weather".to_string(),
                    arguments: "{\"city\":\"Paris\"}".to_string(),
                }),
            ]),
            ChatMessage::tool_response(
                vec![ChatContentPart::text("sunny"), ChatContentPart::text("20C")],
                "call-1",
            ),
            ChatMessage::user(vec![
                ChatContentPart::text("Thanks."),
                ChatContentPart::text("Bye."),
            ]),
        ],
        ..ChatRequest::for_test()
    };

    let rendered = render_request(&request);

    expect![[r#"
        <｜begin▁of▁sentence｜>Sys one.
        Sys two.<｜User｜>Part one. 
        Part two.<｜Assistant｜></think>Answer one.
        Answer two.

        <｜DSML｜function_calls>
        <｜DSML｜invoke name="weather">
        <｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
        </｜DSML｜invoke>
        </｜DSML｜function_calls><｜end▁of▁sentence｜>

        <function_results>
        <result>sunny
        20C</result>
        </function_results>

        </think><｜User｜>Thanks.
        Bye.<｜Assistant｜></think>"#]]
    .assert_eq(&rendered);
}

#[test]
fn render_rejects_multimodal_input() {
    let request = ChatRequest {
        messages: vec![ChatMessage::user(vec![ChatContentPart::image_url(
            "data:image/png;base64,test",
        )])],
        ..ChatRequest::for_test()
    };

    let error = DeepSeekV32ChatRenderer::default().render(&request).unwrap_err();

    assert_matches!(error, Error::UnsupportedMultimodalContent("image_url"));
}

/// V3.2 has no form of a tool reference: a tool search result is written as
/// the referenced tools' schema lines.
#[test]
fn tool_references_render_as_schema_lines() {
    let prompt = render_request(&tool_search_request(&["get_weather", "get_time"]));
    let results = prompt.rsplit_once("<function_results>").unwrap().1;
    let results = results.split_once("</function_results>").unwrap().0;
    expect![[r#"

        <result>{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}, "type": "function", "description": "Weather"}
        {"name": "get_time", "parameters": {"type": "object"}, "type": "function", "description": "Time"}</result>
    "#]].assert_eq(results);
}

/// A system turn and a developer turn each carry the tools of a declaration,
/// and a declaration without text is a developer turn.
#[test]
fn tool_declaration_text_follows_its_role() {
    let after_user = |role| {
        let prompt = render_request(&tool_declaration_request(role));
        let (_, declaration) = prompt.split_once("question").unwrap();
        let (before, tools) = declaration.split_once("## Tools").unwrap();
        let (_, after) = tools.split_once("</functions>").unwrap();
        format!("{before}{{tools}}{after}")
    };
    expect![[r#"
        policy

        {tools}
        <｜Assistant｜></think>"#]]
    .assert_eq(&after_user(Some(OperatorRole::System)));
    expect![[r#"
        <｜Assistant｜></think><｜User｜>

        {tools}


        # The user's message is: policy<｜Assistant｜></think>"#]]
    .assert_eq(&after_user(Some(OperatorRole::Developer)));
    expect![[r#"
        <｜Assistant｜></think><｜User｜>

        {tools}


        # The user's message is: <｜Assistant｜></think>"#]]
    .assert_eq(&after_user(None));
}

/// A tool that a search loaded is not listed up front, so the prompt before
/// the search stays its prefix, and the result is the tool's schema line.
#[test]
fn tools_loaded_by_tool_search_render_as_schema_lines() {
    let prompt = assert_tool_search_keeps_prompt_prefix(render_request);
    let results = prompt.rsplit_once("<function_results>").unwrap().1;
    let results = results.split_once("</function_results>").unwrap().0;
    expect![[r#"

        <result>{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}, "type": "function", "description": "Weather"}</result>
    "#]].assert_eq(results);
}
