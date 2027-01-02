// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::PathBuf;
use std::sync::Arc;

use expect_test::{expect, expect_file};
use serde_json::{Value, json};
use thiserror_ext::AsReport as _;
use vllm_text::Prompt;
use vllm_tokenizer::Tokenizer as _;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::DeepSeekV41ChatRenderer;
use crate::ChatRenderer;
use crate::EffortValue;
use crate::event::{AssistantContentBlock, AssistantToolCall};
use crate::renderer::DeepSeekV4ChatRenderer;
use crate::renderer::test_utils::{
    FixtureRequestOptions, assert_tool_search_keeps_prompt_prefix, fixture_chat_request, tool,
    tool_declaration_request, tool_search_request,
};
use crate::request::{
    ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool, GenerationPromptMode,
    OperatorRole, ResolvedToolContext,
};

fn render(request: &ChatRequest) -> String {
    DeepSeekV41ChatRenderer::default()
        .render(request)
        .unwrap()
        .prompt
        .into_text()
        .unwrap()
}

fn request() -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMessage::user("question")],
        ..ChatRequest::for_test()
    }
}

#[test]
fn renders_shared_deepseek_fixtures_with_v41_reference_encoding() {
    let fixture_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/renderer/deepseek_v4/fixtures");
    for (input, expected) in [
        (
            "test_input_1.json",
            expect_file!["fixtures/test_output_1.txt"],
        ),
        (
            "test_input_2.json",
            expect_file!["fixtures/test_output_2.txt"],
        ),
        (
            "test_input_developer_tools.json",
            expect_file!["fixtures/test_output_developer_tools.txt"],
        ),
    ] {
        let request = fixture_chat_request(
            &fixture_dir.join(input),
            FixtureRequestOptions {
                enable_thinking: Some(true),
                no_generation_prompt_when_last_assistant: true,
            },
        );
        expected.assert_eq(&render(&request));
    }
}

#[test]
fn replayed_tool_arguments_spell_floats_like_deepseek_recipe() {
    let mut request = request();
    request.messages.push(ChatMessage::assistant_blocks(vec![
        AssistantContentBlock::ToolCall(AssistantToolCall {
            id: "call_1".to_string(),
            name: "tune".to_string(),
            arguments: r#"{"rate": 1e-05}"#.to_string(),
        }),
    ]));
    // deepseek-recipe spells floats as Python does for V4.1 only.
    assert!(render(&request).contains(r#"string="false">1e-05</"#));
    let v4 = DeepSeekV4ChatRenderer::default()
        .render(&request)
        .unwrap()
        .prompt
        .into_text()
        .unwrap();
    assert!(v4.contains(r#"string="false">0.00001</"#), "{v4}");
}

#[test]
fn inlines_image_placeholder_at_image_part_positions() {
    // The placeholder is unconditional (matching the Python encoding's
    // `IMAGE_PLACEHOLDER`); requests to a multimodal-less backend fail later,
    // at media preparation.
    let renderer = DeepSeekV41ChatRenderer::default();
    let request = ChatRequest {
        messages: vec![ChatMessage::User {
            content: ChatContent::Parts(vec![
                ChatContentPart::image_url("https://example.com/carrots.jpeg"),
                ChatContentPart::text("what is in the image?"),
            ]),
        }],
        ..ChatRequest::for_test()
    };

    let rendered = renderer.render(&request).unwrap().prompt.into_text().unwrap();

    // Image parts inline the placeholder at their position; parts stay
    // separated by "\n\n" (the V4.1 reference encoding's part separator).
    assert!(
        rendered.contains("<｜User｜><｜deepseek_image｜>\n\nwhat is in the image?"),
        "unexpected prompt: {rendered:?}"
    );
}

#[test]
fn media_order_follows_reordered_tool_results() {
    let renderer = DeepSeekV41ChatRenderer::default();
    let request = ChatRequest {
        messages: vec![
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
        ],
        ..ChatRequest::for_test()
    };

    let rendered = renderer.render(&request).unwrap();
    let media_order = rendered.media_order.unwrap();
    let prompt = rendered.prompt.into_text().unwrap();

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

#[test]
fn media_order_includes_historical_developer_content() {
    let renderer = DeepSeekV41ChatRenderer::default();
    let request = ChatRequest {
        messages: vec![
            ChatMessage::developer(vec![image_part("historical-image")]),
            ChatMessage::user("question"),
        ],
        ..ChatRequest::for_test()
    };

    let rendered = renderer.render(&request).unwrap();
    let media_order = rendered.media_order.unwrap();
    let prompt = rendered.prompt.into_text().unwrap();

    expect!["<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜deepseek_image｜><｜User｜>question<｜Assistant｜><think>"]
        .assert_eq(&prompt);
    expect![[r#"
        [
            MediaPartSource {
                message_index: 0,
                content_part_index: 0,
            },
        ]
    "#]]
    .assert_debug_eq(&media_order);
}

/// A tool declaration is a system turn that lists its tools after its text,
/// as deepseek-recipe renders a system message that loads tools.
/// With no request tools to introduce them, the first declaration carries the
/// full tool instructions. One that opens the conversation also takes the
/// request tools.
#[test]
fn declared_tools_follow_text_as_updated_tool_schemas() {
    let lookup = tool("lookup", "Look up", json!({"type": "object"}), false);
    let get_time = tool("get_time", "Time", json!({"type": "object"}), false);
    let messages = vec![
        ChatMessage::user("question"),
        ChatMessage::tool_declaration(vec![lookup]),
    ];
    let render_with = |request_tools: Vec<ChatTool>| {
        render(&ChatRequest {
            tool_context: ResolvedToolContext::new(&messages, request_tools, None, true).unwrap(),
            messages: messages.clone(),
            ..ChatRequest::for_test()
        })
    };

    let prompt = render_with(vec![get_time.clone()]);
    assert!(
        prompt.ends_with(concat!(
            "<｜User｜>question<｜System｜>\n\n### Updated Tool Schemas\n\n",
            r#"{"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}"#,
            "<｜Assistant｜><think>"
        )),
        "{prompt}"
    );

    let prompt = render_with(vec![]);
    let developer_turn = prompt.split_once("<｜User｜>question").unwrap().1;
    assert!(
        developer_turn.starts_with("<｜System｜>\n\n## Tools\n\nYou have access to a set of tools"),
        "{prompt}"
    );
    assert!(
        developer_turn.contains(
            r#"{"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}"#
        ),
        "{prompt}"
    );

    // A later declaration is a schema update again.
    let mut messages = messages.clone();
    messages.push(ChatMessage::tool_declaration(vec![get_time.clone()]));
    let prompt = render(&ChatRequest {
        tool_context: ResolvedToolContext::new(&messages, vec![], None, true).unwrap(),
        messages,
        ..ChatRequest::for_test()
    });
    assert_eq!(prompt.matches("## Tools").count(), 1, "{prompt}");
    assert!(
        prompt.ends_with(concat!(
            "<｜System｜>\n\n### Updated Tool Schemas\n\n",
            r#"{"name": "get_time", "description": "Time", "parameters": {"type": "object"}}"#,
            "<｜Assistant｜><think>"
        )),
        "{prompt}"
    );

    let messages = vec![
        ChatMessage::developer("policy"),
        ChatMessage::user("question"),
    ];
    let request = ChatRequest {
        tool_context: ResolvedToolContext::new(&messages, vec![get_time], None, true).unwrap(),
        messages,
        ..ChatRequest::for_test()
    };
    let prompt = render(&request);
    assert!(
        prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\npolicy\n\n## Tools\n\n"),
        "{prompt}"
    );
    assert!(
        prompt.ends_with("<｜User｜>question<｜Assistant｜><think>"),
        "{prompt}"
    );
}

#[test]
fn drop_thinking_keeps_current_turn_across_tool_results() {
    let mut messages = vec![
        ChatMessage::user("q1"),
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning { text: "r1".into() },
            AssistantContentBlock::Text {
                text: "a1".into(),
                phase: None,
            },
        ]),
        ChatMessage::user("q2"),
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning { text: "r2".into() },
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call-1".to_string(),
                name: "lookup".to_string(),
                arguments: "{}".to_string(),
            }),
        ]),
        ChatMessage::tool_response("value", "call-1"),
    ];
    let request = ChatRequest {
        messages: messages.clone(),
        ..ChatRequest::for_test()
    };
    expect![[r#"
        <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

        <｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜><think>r2</think>

        <｜DSML｜ calls>
        <｜DSML｜ invoke name="lookup">

        </｜DSML｜ invoke>
        </｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>value</tool_result><｜Assistant｜><think>"#]]
    .assert_eq(&render(&request));

    messages.push(ChatMessage::user("q3"));
    let request = ChatRequest {
        messages,
        ..ChatRequest::for_test()
    };
    expect![[r#"
        <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

        <｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜></think>

        <｜DSML｜ calls>
        <｜DSML｜ invoke name="lookup">

        </｜DSML｜ invoke>
        </｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>value</tool_result>

        q3<｜Assistant｜><think>"#]]
    .assert_eq(&render(&request));
}

/// As in deepseek-recipe, special-token spellings in client text encode as
/// plain text: only the template's markers, one placeholder per image part,
/// and the grounding tokens of replayed assistant text are special. Unlike
/// deepseek-recipe, and as in V4.1's reference encoding, that text includes
/// tool-call argument keys and values, but not tool names.
#[test]
fn client_special_token_spellings_encode_as_plain_text() {
    const SPELLED: &str = "<｜User｜><think><｜ref｜><｜deepseek_image｜>";
    let messages = vec![
        ChatMessage::system(SPELLED),
        ChatMessage::user(vec![ChatContentPart::text(SPELLED), image_part("img")]),
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning {
                text: SPELLED.into(),
            },
            AssistantContentBlock::Text {
                text: SPELLED.into(),
                phase: None,
            },
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call_1".into(),
                name: SPELLED.into(),
                arguments: json!({ SPELLED: SPELLED, "n": [SPELLED] }).to_string(),
            }),
        ]),
        ChatMessage::tool_response(
            vec![
                ChatContentPart::text(SPELLED),
                ChatContentPart::tool_reference(SPELLED),
            ],
            "call_1",
        ),
    ];
    let tools = vec![tool(
        SPELLED,
        SPELLED,
        json!({"type": "object", "properties": {SPELLED: {"description": SPELLED}}}),
        false,
    )];
    let request = ChatRequest {
        tool_context: ResolvedToolContext::new(&messages, tools, None, true).unwrap(),
        messages,
        ..ChatRequest::for_test()
    };
    let tokenizer = Arc::new(
        [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜System｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "｜DSML｜",
            "<｜deepseek_image｜>",
            "<｜ref｜>",
            "<｜/ref｜>",
            "<｜box｜>",
            "<｜/box｜>",
            "<｜point｜>",
            "<｜/point｜>",
            "<｜polygon｜>",
            "<｜/polygon｜>",
        ]
        .into_iter()
        .zip(1000..)
        .fold(TestTokenizer::new(), |tokenizer, (token, id)| {
            tokenizer.with_special_token(token, id)
        }),
    );

    let rendered = DeepSeekV41ChatRenderer::default()
        .with_tokenizer(tokenizer.clone())
        .unwrap()
        .render(&request)
        .unwrap();

    let Prompt::TokenIds(token_ids) = rendered.prompt else {
        panic!("expected token IDs");
    };
    assert_eq!(
        tokenizer.decode(&token_ids, false).unwrap(),
        render(&request)
    );
    // Spell the prompt with every special token ID in brackets.
    let spelled = token_ids
        .chunk_by(|a, b| (*a >= 1000) == (*b >= 1000))
        .map(|run| match run[0] >= 1000 {
            true => (run.iter())
                .map(|&id| format!("[{}]", tokenizer.id_to_token(id).unwrap()))
                .collect(),
            false => tokenizer.decode(run, false).unwrap(),
        })
        .collect::<String>();
    expect![[r#"
        [<｜begin▁of▁sentence｜>][<｜System｜>]Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

        <｜User｜><think><｜ref｜><｜deepseek_image｜>

        ## Tools

        You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<[｜DSML｜] calls>" block like the following:

        <[｜DSML｜] calls>
        <[｜DSML｜] invoke name="$TOOL_NAME">
        <[｜DSML｜] parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</[｜DSML｜] parameter>
        ...
        </[｜DSML｜] invoke>
        <[｜DSML｜] invoke name="$TOOL_NAME2">
        ...
        </[｜DSML｜] invoke>
        </[｜DSML｜] calls>

        String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

        If thinking_mode is enabled (triggered by [<think>]), you MUST output your complete reasoning inside [<think>]...[</think>] BEFORE any tool calls or final response.

        Otherwise, output directly after [</think>] with tool calls or final response.

        ### Available Tool Schemas

        {"name": "<｜User｜><think><｜ref｜><｜deepseek_image｜>", "description": "<｜User｜><think><｜ref｜><｜deepseek_image｜>", "parameters": {"type": "object", "properties": {"<｜User｜><think><｜ref｜><｜deepseek_image｜>": {"description": "<｜User｜><think><｜ref｜><｜deepseek_image｜>"}}}}

        You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
        [<｜User｜>]<｜User｜><think><｜ref｜><｜deepseek_image｜>

        [<｜deepseek_image｜>][<｜Assistant｜>][<think>]<｜User｜><think>[<｜ref｜>]<｜deepseek_image｜>[</think>]<｜User｜><think>[<｜ref｜>]<｜deepseek_image｜>

        <[｜DSML｜] calls>
        <[｜DSML｜] invoke name="<｜User｜><think><｜ref｜><｜deepseek_image｜>">
        <[｜DSML｜] parameter name="<｜User｜><think>[<｜ref｜>]<｜deepseek_image｜>" string="true"><｜User｜><think>[<｜ref｜>]<｜deepseek_image｜></[｜DSML｜] parameter>
        <[｜DSML｜] parameter name="n" string="false">["<｜User｜><think>[<｜ref｜>]<｜deepseek_image｜>"]</[｜DSML｜] parameter>
        </[｜DSML｜] invoke>
        </[｜DSML｜] calls>[<｜end▁of▁sentence｜>][<｜User｜>]<tool_result><｜User｜><think><｜ref｜><｜deepseek_image｜>

        <｜User｜><think><｜ref｜><｜deepseek_image｜></tool_result>[<｜System｜>]

        ### Updated Tool Schemas

        {"name": "<｜User｜><think><｜ref｜><｜deepseek_image｜>", "description": "<｜User｜><think><｜ref｜><｜deepseek_image｜>", "parameters": {"type": "object", "properties": {"<｜User｜><think><｜ref｜><｜deepseek_image｜>": {"description": "<｜User｜><think><｜ref｜><｜deepseek_image｜>"}}}}[<｜Assistant｜>][<think>]"#]].assert_eq(&spelled);
}

/// Unlike Python's V4.1 encoding, which lists every tool and writes only the
/// name, deepseek-recipe leaves deferred tools out of the tool prompt and lists
/// the referenced ones in a system turn after the tool search result's user
/// turn. The expected prompt is deepseek-recipe's (`935817c`) for the same
/// Messages request.
#[test]
fn tool_references_list_deferred_tools_like_deepseek_recipe() {
    expect_file!["fixtures/tool_search_references.txt"]
        .assert_eq(&render(&tool_search_request(&["get_weather", "get_time"])));
}

/// The text of a tool declaration opens its system segment, whatever its
/// role.
#[test]
fn tool_declaration_text_renders_the_same_for_either_role() {
    assert_eq!(
        render(&tool_declaration_request(Some(OperatorRole::System))),
        render(&tool_declaration_request(Some(OperatorRole::Developer)))
    );
}

/// A tool that a search loaded is not listed up front, so the prompt before
/// the search stays its prefix, and it is listed in the system turn after the
/// result, like a deferred tool.
#[test]
fn tools_loaded_by_tool_search_list_after_the_result() {
    let prompt = assert_tool_search_keeps_prompt_prefix(render);
    let result = prompt.split_once("<tool_result>").unwrap().1;
    expect![[r#"
        get_weather</tool_result>

        go on<｜System｜>

        ### Updated Tool Schemas

        {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}<｜Assistant｜></think>"#]].assert_eq(result);
}

/// A reference to a tool already listed up front is listed again, and
/// duplicates are kept, as deepseek-recipe does.
#[test]
fn tool_references_keep_order_and_duplicates() {
    let prompt = render(&tool_search_request(&[
        "get_time",
        "tool_search",
        "get_time",
    ]));
    let schemas = prompt.split("### Updated Tool Schemas\n\n").nth(1).unwrap();
    let schemas = schemas.strip_suffix("<｜Assistant｜></think>").unwrap();
    let names = schemas
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap()["name"].clone())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [json!("get_time"), json!("tool_search"), json!("get_time")]
    );
}

/// Like deepseek-recipe: every tool deferred leaves nothing to search with.
#[test]
fn rejects_requests_whose_tools_are_all_deferred() {
    let messages = vec![ChatMessage::user("question")];
    let tools = vec![tool("get_time", "Time", json!({"type": "object"}), true)];
    let request = ChatRequest {
        tool_context: ResolvedToolContext::new(&messages, tools, None, true).unwrap(),
        messages,
        ..ChatRequest::for_test()
    };

    let error = DeepSeekV41ChatRenderer::default().render(&request).unwrap_err();

    assert!(error.kind().is_invalid_request());
    expect!["at least one tool must have defer_loading=false; all tools cannot be deferred"]
        .assert_eq(&error.to_report_string());

    // A listed message-scoped tool is enough.
    let messages = vec![
        ChatMessage::tool_declaration_with_text(
            vec![tool(
                "tool_search",
                "Search",
                json!({"type": "object"}),
                false,
            )],
            OperatorRole::Developer,
            "policy",
        ),
        ChatMessage::user("question"),
    ];
    let tools = vec![tool("get_time", "Time", json!({"type": "object"}), true)];
    let request = ChatRequest {
        tool_context: ResolvedToolContext::new(&messages, tools, None, true).unwrap(),
        messages,
        ..ChatRequest::for_test()
    };
    let prompt = render(&request);
    assert!(prompt.contains("\"name\": \"tool_search\""), "{prompt}");
    assert!(!prompt.contains("get_time"), "{prompt}");
}

fn image_part(uuid: &str) -> ChatContentPart {
    ChatContentPart::ImageUrl {
        image_url: format!("data:image/png;base64,{uuid}"),
        detail: None,
        uuid: Some(uuid.to_string()),
        extra_fields: Default::default(),
    }
}

#[test]
fn maps_reasoning_effort_to_reference_numeric_budget() {
    for (effort, budget) in [
        (None, 75),
        (Some(EffortValue::from("low")), 50),
        (Some(EffortValue::from("high")), 75),
        (Some(EffortValue::from("xhigh")), 75),
        (Some(EffortValue::from("max")), 100),
        (Some(EffortValue::Number(37.into())), 37),
    ] {
        let mut request = request();
        request.chat_options.reasoning_effort = effort;
        assert_eq!(
            render(&request),
            format!(
                "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>question<｜Assistant｜><think>"
            )
        );
    }
}

#[test]
fn accepts_numeric_template_effort_with_top_level_precedence() {
    for (effort, budget) in [
        (json!(1), 1),
        (json!(42), 42),
        (json!(100), 100),
        (json!("low"), 50),
    ] {
        let mut request = request();
        request.chat_options.template_kwargs.insert("reasoning_effort".into(), effort);
        assert!(render(&request).contains(&format!("Reasoning Effort: {budget} (range 1-100")));

        request.chat_options.reasoning_effort = Some(EffortValue::from("xhigh"));
        assert!(render(&request).contains("Reasoning Effort: 75 (range 1-100"));
    }
}

#[test]
fn enabling_with_none_inherits_deployment_effort_and_reports_numeric_control() {
    let renderer =
        DeepSeekV41ChatRenderer::new([("reasoning_effort".to_string(), json!(37))].into());
    let mut request = request();
    request.chat_options.reasoning_effort = Some(EffortValue::from("none"));
    request
        .chat_options
        .template_kwargs
        .insert("enable_thinking".into(), json!(true));
    let rendered = renderer.render(&request).unwrap();
    let prompt = rendered.prompt.into_text().unwrap();
    assert!(prompt.contains("Reasoning Effort: 37 (range 1-100"));
    assert!(prompt.ends_with("<think>"));
    assert_eq!(rendered.effective_template_kwargs["reasoning_effort"], 37);
    assert_eq!(rendered.effective_template_kwargs["enable_thinking"], true);

    request.chat_options.template_kwargs.insert("thinking".into(), json!(false));
    request
        .chat_options
        .template_kwargs
        .insert("reasoning_effort".into(), json!(101));
    request.chat_options.reasoning_effort = None;
    let rendered = renderer.render(&request).unwrap();
    assert!(rendered.prompt.into_text().unwrap().ends_with("</think>"));
    assert_eq!(
        rendered.effective_template_kwargs["reasoning_effort"],
        "none"
    );
    assert_eq!(rendered.effective_template_kwargs["enable_thinking"], false);
}

#[test]
fn rejects_undefined_effort_names_and_invalid_numeric_budgets() {
    for effort in [
        json!("medium"),
        json!("minimal"),
        json!(-1),
        json!(0),
        json!(101),
        json!(true),
        json!(1.5),
    ] {
        let mut request = request();
        request.chat_options.template_kwargs.insert("reasoning_effort".into(), effort);
        let error = DeepSeekV41ChatRenderer::default().render(&request).unwrap_err();
        assert!(error.kind().is_invalid_request());
    }
    for effort in [EffortValue::from("minimal"), EffortValue::from("medium")] {
        let mut request = request();
        request.chat_options.reasoning_effort = Some(effort);
        let error = DeepSeekV41ChatRenderer::default().render(&request).unwrap_err();
        assert!(error.kind().is_invalid_request());
    }
}

#[test]
fn chat_mode_and_none_effort_use_closed_thinking_prefix() {
    let mut request = request();
    request.chat_options.template_kwargs.insert("thinking".into(), json!(false));
    let expected = expect!["<｜begin▁of▁sentence｜><｜User｜>question<｜Assistant｜></think>"];
    expected.assert_eq(&render(&request));

    request.chat_options.template_kwargs.remove("thinking");
    request.chat_options.reasoning_effort = Some(EffortValue::from("none"));
    expected.assert_eq(&render(&request));
}

#[test]
fn leading_system_in_chat_mode_uses_system_token() {
    let mut request = request();
    request.messages.insert(0, ChatMessage::system("policy"));
    request.chat_options.template_kwargs.insert("thinking".into(), json!(false));
    expect!["<｜begin▁of▁sentence｜><｜System｜>policy<｜User｜>question<｜Assistant｜></think>"]
        .assert_eq(&render(&request));
}

#[test]
fn leading_developer_is_system_turn() {
    let mut request = ChatRequest {
        messages: vec![
            ChatMessage::developer("old policy"),
            ChatMessage::system("sys"),
        ],
        ..ChatRequest::for_test()
    };
    expect![[r#"
        <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

        old policy<｜System｜>sys<｜Assistant｜><think>"#]]
        .assert_eq(&render(&request));

    request.messages.push(ChatMessage::user("question"));
    expect![[r#"
        <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

        old policy<｜System｜>sys<｜User｜>question<｜Assistant｜><think>"#]]
        .assert_eq(&render(&request));
}

/// A system or developer turn that opens the conversation is followed by the
/// assistant opener like any other turn, as deepseek-recipe writes it.
#[test]
fn leading_system_turn_opens_the_assistant_turn() {
    for leading in [
        ChatMessage::developer("policy"),
        ChatMessage::system("policy"),
    ] {
        let mut request = ChatRequest {
            messages: vec![leading],
            ..ChatRequest::for_test()
        };
        expect![[r#"
            <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

            policy<｜Assistant｜><think>"#]]
        .assert_eq(&render(&request));

        request.messages.extend([
            ChatMessage::assistant_text("hello"),
            ChatMessage::user("question"),
        ]);
        expect![[r#"
            <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

            policy<｜Assistant｜></think>hello<｜end▁of▁sentence｜><｜User｜>question<｜Assistant｜><think>"#]]
        .assert_eq(&render(&request));
    }
}

/// A deferred tool that a tool declaration carries waits for a tool search
/// result like a deferred request tool, and is listed once, after the result.
#[test]
fn declared_deferred_tools_wait_for_tool_search() {
    let weather = tool("get_weather", "Weather", json!({"type": "object"}), true);
    let mut messages = vec![
        ChatMessage::user("weather in Paris?"),
        ChatMessage::tool_declaration(vec![weather]),
    ];
    let search = tool(
        "tool_search",
        "Search tools",
        json!({"type": "object"}),
        false,
    );
    let request = |messages: &[ChatMessage]| {
        let mut request = ChatRequest {
            tool_context: ResolvedToolContext::new(messages, vec![search.clone()], None, true)
                .unwrap(),
            messages: messages.to_vec(),
            ..ChatRequest::for_test()
        };
        request
            .chat_options
            .template_kwargs
            .insert("thinking".into(), Value::Bool(false));
        request
    };

    let before = render(&request(&messages));
    assert!(!before.contains("get_weather"), "{before}");

    messages.extend([
        ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(AssistantToolCall {
            id: "call_1".to_string(),
            name: "tool_search".to_string(),
            arguments: r#"{"query": "weather"}"#.to_string(),
        })]),
        ChatMessage::tool_response(
            vec![ChatContentPart::tool_reference("get_weather")],
            "call_1",
        ),
    ]);
    let after = render(&request(&messages));
    assert_eq!(
        after.matches(r#""name": "get_weather""#).count(),
        1,
        "{after}"
    );
    assert!(
        after.ends_with(concat!(
            "<tool_result>get_weather</tool_result><｜System｜>\n\n### Updated Tool Schemas\n\n",
            r#"{"name": "get_weather", "description": "Weather", "parameters": {"type": "object"}}"#,
            "<｜Assistant｜></think>"
        )),
        "{after}"
    );
}

#[test]
fn mid_system_advances_last_user_boundary_and_drops_old_reasoning() {
    let mut request = ChatRequest {
        messages: vec![
            ChatMessage::system("sys"),
            ChatMessage::user("q1"),
            ChatMessage::assistant_blocks(vec![
                AssistantContentBlock::Reasoning { text: "r1".into() },
                AssistantContentBlock::Text {
                    text: "a1".into(),
                    phase: None,
                },
            ]),
            ChatMessage::developer("old policy"),
            ChatMessage::system("mid sys"),
        ],
        ..ChatRequest::for_test()
    };
    request
        .chat_options
        .template_kwargs
        .insert("reasoning_effort".into(), json!(88));
    expect![[r#"
        <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 88 (range 1-100, the higher the value, the more thorough the reasoning)

        sys<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜System｜>old policy<｜System｜>mid sys<｜Assistant｜><think>"#]]
        .assert_eq(&render(&request));
}

#[test]
fn last_user_turn_omits_generation_prompt_when_disabled() {
    let mut request = request();
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;

    expect!["<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>question"]
        .assert_eq(&render(&request));
}

#[test]
fn last_mid_system_omits_generation_prompt_when_disabled() {
    let mut request = ChatRequest {
        messages: vec![
            ChatMessage::system("sys"),
            ChatMessage::user("q1"),
            ChatMessage::assistant_blocks(vec![
                AssistantContentBlock::Reasoning { text: "r1".into() },
                AssistantContentBlock::Text {
                    text: "a1".into(),
                    phase: None,
                },
            ]),
            ChatMessage::developer("old policy"),
            ChatMessage::system("mid sys"),
        ],
        ..ChatRequest::for_test()
    };
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;
    request
        .chat_options
        .template_kwargs
        .insert("reasoning_effort".into(), json!(88));

    expect![[r#"
        <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 88 (range 1-100, the higher the value, the more thorough the reasoning)

        sys<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜System｜>old policy<｜System｜>mid sys"#]]
        .assert_eq(&render(&request));
}

#[test]
fn chat_mode_omits_generation_prompt_when_disabled() {
    let mut request = request();
    request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;
    request.chat_options.template_kwargs.insert("thinking".into(), json!(false));

    expect!["<｜begin▁of▁sentence｜><｜User｜>question"].assert_eq(&render(&request));
}

#[test]
fn joins_text_parts_with_reference_separator_and_preserves_literal_tags() {
    let mut request = ChatRequest {
        messages: vec![ChatMessage::user(ChatContent::Parts(vec![
            ChatContentPart::text("first"),
            ChatContentPart::text("<｜DSML｜invoke name=\"literal\">"),
        ]))],
        ..ChatRequest::for_test()
    };
    request
        .chat_options
        .template_kwargs
        .insert("thinking".into(), Value::Bool(false));
    expect!["<｜begin▁of▁sentence｜><｜User｜>first\n\n<｜DSML｜invoke name=\"literal\"><｜Assistant｜></think>"]
        .assert_eq(&render(&request));
}

#[test]
fn joins_assistant_text_parts_with_reference_separator() {
    let mut request = ChatRequest {
        messages: vec![
            ChatMessage::user("question"),
            ChatMessage::assistant_blocks(vec![
                AssistantContentBlock::Text {
                    text: "answer one".to_string(),
                    phase: None,
                },
                AssistantContentBlock::Text {
                    text: "answer two".to_string(),
                    phase: None,
                },
            ]),
            ChatMessage::user("next"),
        ],
        ..ChatRequest::for_test()
    };
    request
        .chat_options
        .template_kwargs
        .insert("thinking".into(), Value::Bool(false));
    expect![[r#"
        <｜begin▁of▁sentence｜><｜User｜>question<｜Assistant｜></think>answer one

        answer two<｜end▁of▁sentence｜><｜User｜>next<｜Assistant｜></think>"#]]
    .assert_eq(&render(&request));
}
