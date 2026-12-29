// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Value, json};
use vllm_text::Prompt;
use vllm_tokenizer::{DynTokenizer, HuggingFaceTokenizer};

use super::{Glm5NextChatRenderer, encoding};
use crate::renderer::hf::{ChatTemplateContentFormatOption, HfChatRenderer, MultimodalRenderInfo};
use crate::renderer::prompt_writer::{PromptWriter, SpecialTokenizer};
use crate::renderer::test_utils::{
    assert_tool_declaration_lists_tools_up_front, assert_tool_search_keeps_prompt_prefix,
    loaded_tool_search_request,
};
use crate::request::{
    ChatContentPart, ChatMessage, ChatRequest, ChatTool, GenerationPromptMode, ResolvedToolContext,
};
use crate::{AssistantContentBlock, AssistantToolCall, ChatRenderer, EffortValue};

#[derive(Deserialize)]
struct TestCase {
    name: String,
    messages: Vec<Value>,
    tools: Vec<Value>,
    add_generation_prompt: bool,
    #[serde(default)]
    continue_final_message: bool,
    kwargs: HashMap<String, Value>,
    expected: Option<String>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct TestCases {
    cases: Vec<TestCase>,
}

#[test]
fn renders_expected_prompts_and_rejects_invalid_input() {
    let fixtures: TestCases =
        serde_json::from_str(include_str!("fixtures/test_cases.json")).unwrap();
    for case in fixtures.cases {
        let result = encoding::render(
            &case.messages,
            &case.tools,
            if case.continue_final_message {
                GenerationPromptMode::ContinueFinalAssistant
            } else if case.add_generation_prompt {
                GenerationPromptMode::StartNewAssistant
            } else {
                GenerationPromptMode::NoGenerationPrompt
            },
            &case.kwargs,
        );
        if case.error.is_some() {
            assert!(
                result.is_err(),
                "{}: expected rejection, got {result:?}",
                case.name
            );
        } else {
            assert_eq!(result.unwrap(), case.expected.unwrap(), "{}", case.name);
        }
    }
}

fn tool_request(count: usize) -> ChatRequest {
    let calls = (0..count)
        .map(|index| {
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: format!("call_{index}"),
                name: "lookup".into(),
                arguments: json!({"q": format!("城市 {index}"), "values": [true, null, 1.5, 1.0000076293945312]})
                    .to_string(),
            })
        })
        .collect();
    let mut messages = vec![
        ChatMessage::system("助手"),
        ChatMessage::user("查询天气"),
        ChatMessage::assistant_blocks(calls),
    ];
    messages.extend(
        (0..count).rev().map(|index| {
            ChatMessage::tool_response(format!("结果 {index}"), format!("call_{index}"))
        }),
    );
    let tools = vec![ChatTool {
        name: "lookup".into(),
        description: Some("查询天气".into()),
        parameters: json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        strict: Some(true),
        defer_loading: None,
    }];
    let tool_context = ResolvedToolContext::new(&messages, tools, None, true).unwrap();
    ChatRequest {
        messages,
        tool_context,
        ..ChatRequest::for_test()
    }
}

const CHECKPOINT_TEMPLATES: [(&str, &str); 2] = [
    ("GLM-5.3", include_str!("fixtures/glm_5_3.jinja")),
    (
        "GLM-5.3-Flash",
        include_str!("fixtures/glm_5_3_flash.jinja"),
    ),
];

fn hf_renderer(template: &str) -> HfChatRenderer {
    HfChatRenderer::new(
        Some(template.into()),
        HashMap::new(),
        None,
        ChatTemplateContentFormatOption::OpenAi,
    )
    .unwrap()
}

#[test]
fn typed_requests_match_existing_hf_renderer() {
    let native = Glm5NextChatRenderer::default();
    for (name, template) in CHECKPOINT_TEMPLATES {
        let hf = hf_renderer(template);
        for count in [1, 2, 8] {
            let mut request = tool_request(count);
            for clear in [false, true] {
                request
                    .chat_options
                    .template_kwargs
                    .insert("clear_thinking".into(), json!(clear));
                assert_eq!(
                    native.render(&request).unwrap().prompt,
                    hf.render(&request).unwrap().prompt,
                    "{name}"
                );
            }
            request.tool_context.tool_choice = crate::request::ChatToolChoice::None;
            assert_eq!(
                native.render(&request).unwrap().prompt,
                hf.render(&request).unwrap().prompt
            );
        }
    }
}

/// The checkpoint templates render `none` as `Max`, so the HF probe finds a
/// fallback, and the native renderer reports the same one.
#[test]
fn none_effort_fallback_matches_existing_hf_renderer() {
    let native = Glm5NextChatRenderer::default().none_effort_fallback();
    assert_eq!(native, Some("low"));
    for (name, template) in CHECKPOINT_TEMPLATES {
        assert_eq!(
            hf_renderer(template).none_effort_fallback(),
            native,
            "{name}"
        );
    }
}

#[test]
fn flash_media_matches_checkpoint_template() {
    let hf = hf_renderer(CHECKPOINT_TEMPLATES[1].1).with_multimodal(Some(MultimodalRenderInfo {
        image_token: Some("<|image|>".into()),
        video_token: Some("<|video|>".into()),
        audio_token: Some("<|begin_of_audio|>".into()),
    }));
    let mut request = tool_request(2);
    request.messages.push(ChatMessage::user(vec![
        crate::request::ChatContentPart::image_url("unused"),
    ]));
    let expected = hf.render(&request).unwrap();
    let renderer = Glm5NextChatRenderer::default().with_multimodal(true);
    let actual = renderer.render(&request).unwrap();
    assert_eq!(actual.prompt, expected.prompt);
    assert_eq!(
        actual.media_order.as_ref().unwrap(),
        &[crate::renderer::MediaPartSource {
            message_index: 5,
            content_part_index: 0
        }]
    );
    assert!(
        actual
            .prompt
            .into_text()
            .unwrap()
            .contains("<|begin_of_image|><|image|><|end_of_image|>")
    );
}

#[test]
fn media_order_tracks_reordered_tool_responses() {
    use crate::renderer::MediaPartSource;
    use crate::request::ChatContentPart;
    let mut request = tool_request(2);
    request.messages[3] =
        ChatMessage::tool_response(vec![ChatContentPart::image_url("second")], "call_1");
    request.messages[4] =
        ChatMessage::tool_response(vec![ChatContentPart::image_url("first")], "call_0");
    let native = Glm5NextChatRenderer::default().with_multimodal(true).render(&request).unwrap();
    let hf = hf_renderer(CHECKPOINT_TEMPLATES[1].1)
        .with_multimodal(Some(MultimodalRenderInfo {
            image_token: Some("<|image|>".into()),
            video_token: Some("<|video|>".into()),
            audio_token: None,
        }))
        .render(&request)
        .unwrap();
    assert_eq!(native.prompt, hf.prompt);
    assert_eq!(
        native.media_order.unwrap(),
        vec![
            MediaPartSource {
                message_index: 4,
                content_part_index: 0
            },
            MediaPartSource {
                message_index: 3,
                content_part_index: 0
            }
        ]
    );
}

#[test]
fn defaults_request_kwargs_and_typed_effort_have_defined_precedence() {
    let renderer = Glm5NextChatRenderer::new(HashMap::from([
        ("reasoning_effort".into(), json!("low")),
        ("clear_thinking".into(), json!(true)),
    ]));
    let mut request = ChatRequest::for_test();
    request
        .chat_options
        .template_kwargs
        .insert("reasoning_effort".into(), json!("high"));
    let rendered = renderer.render(&request).unwrap();
    assert!(rendered.prompt.into_text().unwrap().contains("Reasoning Effort: High"));
    request.chat_options.reasoning_effort = Some(EffortValue::from("low"));
    let rendered = renderer.render(&request).unwrap();
    assert!(rendered.prompt.into_text().unwrap().contains("Reasoning Effort: Low"));
    assert_eq!(
        rendered.effective_template_kwargs["reasoning_effort"],
        "low"
    );
    assert_eq!(rendered.effective_template_kwargs["clear_thinking"], true);
}

#[test]
fn empty_explicit_reasoning_suppresses_embedded_tag_parsing() {
    let request = ChatRequest {
        messages: vec![ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning {
                text: String::new(),
            },
            AssistantContentBlock::Text {
                text: "<think>literal</think>answer".into(),
                phase: None,
            },
        ])],
        ..ChatRequest::for_test()
    };
    let rendered = Glm5NextChatRenderer::default().render(&request).unwrap();
    assert_eq!(
        rendered.prompt.into_text().unwrap(),
        "[gMASK]<sop><|system|>Reasoning Effort: Max<|assistant|><think></think><think>literal</think>answer<|assistant|><think>"
    );
}

#[test]
fn continue_final_message_matches_existing_hf_renderer() {
    let final_messages = [
        ChatMessage::assistant_text("  partial answer \n"),
        ChatMessage::assistant_text("<think>inline</think>partial"),
        ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning {
                text: "reasoning".into(),
            },
            AssistantContentBlock::Text {
                text: "partial".into(),
                phase: None,
            },
            AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call_0".into(),
                name: "lookup".into(),
                arguments: json!({"q": "x"}).to_string(),
            }),
        ]),
    ];
    let native = Glm5NextChatRenderer::default();
    for (name, template) in CHECKPOINT_TEMPLATES {
        let hf = hf_renderer(template);
        for final_message in &final_messages {
            let mut request = tool_request(1);
            request.messages.push(ChatMessage::user("继续"));
            request.messages.push(final_message.clone());
            request.chat_options.generation_prompt_mode =
                GenerationPromptMode::ContinueFinalAssistant;
            assert_eq!(
                native.render(&request).unwrap().prompt,
                hf.render(&request).unwrap().prompt,
                "{name}: {final_message:?}"
            );
        }
    }
}

/// A tool search result made of tool references expands into the referenced
/// deferred tools' definitions, as the checkpoint templates do.
#[test]
fn tool_references_expand_like_existing_hf_renderer() {
    let native = Glm5NextChatRenderer::default();
    let mut request = tool_request(1);
    request.messages[3] =
        ChatMessage::tool_response(vec![ChatContentPart::tool_reference("lookup")], "call_0");
    let mut tools = request.listed_tools().to_vec();
    tools[0].defer_loading = Some(true);
    request.tool_context = ResolvedToolContext::new(&request.messages, tools, None, true).unwrap();
    for (name, template) in CHECKPOINT_TEMPLATES {
        let prompt = native.render(&request).unwrap().prompt;
        for content_format in [
            ChatTemplateContentFormatOption::OpenAi,
            ChatTemplateContentFormatOption::Auto,
        ] {
            let hf =
                HfChatRenderer::new(Some(template.into()), HashMap::new(), None, content_format)
                    .unwrap();
            assert_eq!(
                prompt,
                hf.render(&request).unwrap().prompt,
                "{name} {content_format:?}"
            );
        }
        let prompt = prompt.into_text().unwrap();
        assert!(
            prompt.contains("<tool_response><tools>\n{\"name\": \"lookup\""),
            "{name}: {prompt}"
        );
    }
}

#[test]
fn tool_declaration_text_renders_as_its_message() {
    let native = Glm5NextChatRenderer::default();
    assert_tool_declaration_lists_tools_up_front(|request| native.render(request).unwrap().prompt);
}

/// A tool that a search loaded reaches the template as a deferred tool: it is
/// not listed up front, and the result's reference expands to its definition,
/// as the checkpoint templates render a declared deferred tool.
#[test]
fn tools_loaded_by_tool_search_expand_like_declared_deferred_tools() {
    let native = Glm5NextChatRenderer::default();
    let prompt = assert_tool_search_keeps_prompt_prefix(|request| {
        native.render(request).unwrap().prompt.into_text().unwrap()
    });
    assert!(
        prompt.contains("<tool_response><tools>\n{\"name\": \"get_weather\""),
        "{prompt}"
    );

    let mut declared = loaded_tool_search_request(true);
    let mut tools = declared.callable_tools().to_vec();
    tools[1].defer_loading = Some(true);
    declared.tool_context =
        ResolvedToolContext::new(&declared.messages, tools, None, true).unwrap();
    for (name, template) in CHECKPOINT_TEMPLATES {
        let hf = hf_renderer(template).render(&declared).unwrap().prompt;
        assert_eq!(prompt, hf.into_text().unwrap(), "{name}");
    }
}

/// History tool-call `arguments` that are not a JSON object render as `{}`,
/// as on the HF renderer, instead of failing the request.
#[test]
fn non_object_tool_call_arguments_match_existing_hf_renderer() {
    let arguments = [r#"{"cmd": "mkdir -p"#, "42", "[]", "null", ""];
    let native = Glm5NextChatRenderer::default();
    for (name, template) in CHECKPOINT_TEMPLATES {
        let hf = hf_renderer(template);
        for arguments in arguments {
            let mut request = tool_request(1);
            request.messages[2] =
                ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(
                    AssistantToolCall {
                        id: "call_0".into(),
                        name: "lookup".into(),
                        arguments: arguments.into(),
                    },
                )]);
            assert_eq!(
                native.render(&request).unwrap().prompt,
                hf.render(&request).unwrap().prompt,
                "{name}: {arguments:?}"
            );
        }
    }
}

#[test]
fn developer_messages_match_existing_hf_renderer() {
    use crate::renderer::MediaPartSource;
    use crate::request::ChatContentPart;
    let mut request = ChatRequest {
        messages: vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::developer("Reply in French."),
            ChatMessage::user("Hi"),
            ChatMessage::assistant_text("Bonjour !"),
            ChatMessage::developer("Be brief."),
            ChatMessage::user("Thanks"),
        ],
        ..ChatRequest::for_test()
    };
    let native = Glm5NextChatRenderer::default().render(&request).unwrap();
    for (name, template) in CHECKPOINT_TEMPLATES {
        assert_eq!(
            native.prompt,
            hf_renderer(template).render(&request).unwrap().prompt,
            "{name}"
        );
    }
    expect_test::expect![[r#"
        [gMASK]<sop><|system|>Reasoning Effort: Max<|system|>You are a helpful assistant.

        Reply in French.<|user|>Hi<|assistant|><think></think>Bonjour !<|system|>Be brief.<|user|>Thanks<|assistant|><think>"#]].assert_eq(&native.prompt.into_text().unwrap());

    // Media after the merged leading turn keeps its message index.
    request.messages.push(ChatMessage::user(vec![ChatContentPart::image_url(
        "unused",
    )]));
    let native = Glm5NextChatRenderer::default().with_multimodal(true).render(&request).unwrap();
    let hf = hf_renderer(CHECKPOINT_TEMPLATES[1].1)
        .with_multimodal(Some(MultimodalRenderInfo {
            image_token: Some("<|image|>".into()),
            video_token: Some("<|video|>".into()),
            audio_token: None,
        }))
        .render(&request)
        .unwrap();
    assert_eq!(native.prompt, hf.prompt);
    assert_eq!(
        native.media_order.unwrap(),
        vec![MediaPartSource {
            message_index: 6,
            content_part_index: 0
        }]
    );
}

#[test]
fn empty_developer_messages_merge_like_existing_hf_renderer() {
    let empty = || vec![ChatContentPart::text("")];
    let conversations = [
        vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::developer(empty()),
            ChatMessage::user("Hi"),
        ],
        vec![
            ChatMessage::developer(empty()),
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("Hi"),
        ],
    ];
    for messages in conversations {
        let request = ChatRequest {
            messages,
            ..ChatRequest::for_test()
        };
        let native = Glm5NextChatRenderer::default().render(&request).unwrap();
        for (name, template) in CHECKPOINT_TEMPLATES {
            assert_eq!(
                native.prompt,
                hf_renderer(template).render(&request).unwrap().prompt,
                "{name}"
            );
        }
        expect_test::expect![[r#"
            [gMASK]<sop><|system|>Reasoning Effort: Max<|system|>You are a helpful assistant.<|user|>Hi<|assistant|><think>"#]]
        .assert_eq(&native.prompt.into_text().unwrap());
    }
}

/// A tool declaration without text writes no turn when it opens the
/// conversation either: its tools are listed up front, as request tools are.
#[test]
fn leading_tool_declaration_without_text_writes_no_turn() {
    let up_front = ChatRequest {
        messages: vec![ChatMessage::user("Hi")],
        ..tool_request(0)
    };
    let tools = up_front.tool_context.initial_tools().to_vec();
    let messages = vec![
        ChatMessage::tool_declaration(tools),
        ChatMessage::user("Hi"),
    ];
    let declaring = ChatRequest {
        tool_context: ResolvedToolContext::new(&messages, Vec::new(), None, true).unwrap(),
        messages,
        ..ChatRequest::for_test()
    };

    let native = Glm5NextChatRenderer::default().render(&declaring).unwrap();
    for (name, template) in CHECKPOINT_TEMPLATES {
        assert_eq!(
            native.prompt,
            hf_renderer(template).render(&declaring).unwrap().prompt,
            "{name}"
        );
    }
    assert_eq!(
        native.prompt,
        Glm5NextChatRenderer::default().render(&up_front).unwrap().prompt
    );
}

/// A later developer message without content writes no turn. With tools it is
/// a mid-conversation declaration: the tools are listed up front, and the
/// tool results around it stay one run.
#[test]
fn later_empty_developer_messages_match_existing_hf_renderer() {
    let mut declaring = tool_request(2);
    let tools = vec![ChatTool {
        name: "now".into(),
        description: None,
        parameters: json!({"type": "object"}),
        strict: None,
        defer_loading: None,
    }];
    declaring.messages.insert(4, ChatMessage::tool_declaration(tools));
    declaring.tool_context = ResolvedToolContext::new(
        &declaring.messages,
        declaring.tool_context.initial_tools().to_vec(),
        None,
        true,
    )
    .unwrap();
    let empty = ChatRequest {
        messages: vec![
            ChatMessage::user("Hi"),
            ChatMessage::assistant_text("Hello"),
            ChatMessage::developer(""),
            ChatMessage::user("Thanks"),
        ],
        ..ChatRequest::for_test()
    };

    let mut prompts = Vec::new();
    for request in [declaring, empty] {
        let native = Glm5NextChatRenderer::default().render(&request).unwrap();
        for (name, template) in CHECKPOINT_TEMPLATES {
            assert_eq!(
                native.prompt,
                hf_renderer(template).render(&request).unwrap().prompt,
                "{name}"
            );
        }
        prompts.push(native.prompt.into_text().unwrap());
    }
    expect_test::expect![[r#"
        [gMASK]<sop><|system|>Reasoning Effort: Max<|system|>
        # Tools

        You may call one or more functions to assist with the user query.

        You are provided with function signatures within <tools></tools> XML tags:
        <tools>
        {"name": "lookup", "description": "查询天气", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
        {"name": "now", "description": null, "parameters": {"type": "object"}}
        </tools>

        For each function call, output the function name and arguments within the following XML format:
        <tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call><|system|>助手<|user|>查询天气<|assistant|><think></think><tool_call>lookup<arg_key>q</arg_key><arg_value>城市 0</arg_value><arg_key>values</arg_key><arg_value>[true, null, 1.5, 1.0000076293945312]</arg_value></tool_call><tool_call>lookup<arg_key>q</arg_key><arg_value>城市 1</arg_value><arg_key>values</arg_key><arg_value>[true, null, 1.5, 1.0000076293945312]</arg_value></tool_call><|observation|><tool_response>结果 0</tool_response><tool_response>结果 1</tool_response><|assistant|><think>

        [gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Hi<|assistant|><think></think>Hello<|user|>Thanks<|assistant|><think>"#]].assert_eq(&prompts.join("\n\n"));
}

#[test]
fn media_in_merged_leading_turn_keeps_source_indices() {
    use crate::renderer::MediaPartSource;
    let request = ChatRequest {
        messages: vec![
            ChatMessage::system(vec![
                ChatContentPart::image_url("unused"),
                ChatContentPart::text("You are a helpful assistant."),
            ]),
            ChatMessage::developer(vec![
                ChatContentPart::text("Reply in French."),
                ChatContentPart::image_url("unused"),
            ]),
            ChatMessage::user("Hi"),
        ],
        ..ChatRequest::for_test()
    };
    let native = Glm5NextChatRenderer::default().with_multimodal(true).render(&request).unwrap();
    let hf = hf_renderer(CHECKPOINT_TEMPLATES[1].1)
        .with_multimodal(Some(MultimodalRenderInfo {
            image_token: Some("<|image|>".into()),
            video_token: Some("<|video|>".into()),
            audio_token: None,
        }))
        .render(&request)
        .unwrap();
    assert_eq!(native.prompt, hf.prompt);
    assert_eq!(
        native.media_order.unwrap(),
        vec![
            MediaPartSource {
                message_index: 0,
                content_part_index: 0
            },
            MediaPartSource {
                message_index: 1,
                content_part_index: 1
            },
        ]
    );
    expect_test::expect![[r#"
        [gMASK]<sop><|system|>Reasoning Effort: Max<|system|><|begin_of_image|><|image|><|end_of_image|>You are a helpful assistant.

        Reply in French.<|begin_of_image|><|image|><|end_of_image|><|user|>Hi<|assistant|><think>"#]].assert_eq(&native.prompt.into_text().unwrap());
}

#[test]
fn media_parts_render_reminders_without_multimodal_inputs() {
    let request = ChatRequest {
        messages: vec![ChatMessage::user(vec![
            crate::request::ChatContentPart::image_url("unused"),
        ])],
        ..ChatRequest::for_test()
    };
    let rendered = Glm5NextChatRenderer::default().render(&request).unwrap();
    assert!(rendered.prompt.into_text().unwrap().contains("unable to process this image"));
    assert_eq!(rendered.media_order, Some(Vec::new()));
}

/// Exercise BPE merges, added-token recognition and Unicode without a checkpoint download.
fn tokenizer_fixture() -> Value {
    let vocab: serde_json::Map<String, Value> = (0u32..256)
        .map(|byte| {
            let ch = match byte {
                33..=126 | 161..=172 | 174..=255 => char::from_u32(byte).unwrap(),
                _ => {
                    let index = (0..byte)
                        .filter(|b| !matches!(b, 33..=126 | 161..=172 | 174..=255))
                        .count();
                    char::from_u32(256 + index as u32).unwrap()
                }
            };
            (ch.to_string(), json!(byte))
        })
        .chain([("ab".into(), json!(256)), ("abc".into(), json!(257))])
        .collect();
    let tokens = [
        "[gMASK]",
        "<sop>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "<|image|>",
        "<|video|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
        "<|begin_of_audio|>",
        "<|end_of_audio|>",
    ];
    json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
        "added_tokens": tokens.iter().enumerate().map(|(i, content)| json!({
            "id": 258 + i, "content": content, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false, "special": i < 6,
        })).collect::<Vec<_>>(),
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": " ?\\p{L}+| ?[^\\s\\p{L}]+|\\s+"},
             "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false,
             "trim_offsets": true, "use_regex": false}
        ]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": true,
                           "trim_offsets": false, "use_regex": true},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": false, "use_regex": false},
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
                  "continuing_subword_prefix": null, "end_of_word_suffix": null,
                  "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                  "vocab": vocab, "merges": [["a", "b"], ["ab", "c"]]}
    })
}

/// Load `VLLM_GLM_TOKENIZER_JSON`, or the fixture, with both tokenizer backends.
fn tokenizers(dir: &std::path::Path) -> [DynTokenizer; 2] {
    let path = std::env::var_os("VLLM_GLM_TOKENIZER_JSON")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let path = dir.join("tokenizer.json");
            std::fs::write(&path, serde_json::to_vec(&tokenizer_fixture()).unwrap()).unwrap();
            path
        });
    [
        HuggingFaceTokenizer::new_hf,
        HuggingFaceTokenizer::new_fastokens,
    ]
    .map(|constructor| Arc::new(constructor(&path).unwrap()) as DynTokenizer)
}

#[test]
fn token_ids_match_whole_prompt_encoding() {
    let dir = tempfile::tempdir().unwrap();
    for tokenizer in tokenizers(dir.path()) {
        let mut request = tool_request(2);
        request.messages.push(ChatMessage::user(vec![
            crate::request::ChatContentPart::text("abc 中文 e\u{301}🙂\r\n"),
            crate::request::ChatContentPart::image_url("unused"),
        ]));
        for mode in [
            GenerationPromptMode::StartNewAssistant,
            GenerationPromptMode::NoGenerationPrompt,
            GenerationPromptMode::ContinueFinalAssistant,
        ] {
            request.chat_options.generation_prompt_mode = mode;
            if mode == GenerationPromptMode::ContinueFinalAssistant {
                request.messages.push(ChatMessage::assistant_text("abc  "));
            }
            for multimodal in [false, true] {
                let renderer = Glm5NextChatRenderer::default().with_multimodal(multimodal);
                let text = renderer.render(&request).unwrap();
                let tokens =
                    renderer.with_tokenizer(tokenizer.clone()).unwrap().render(&request).unwrap();
                let ids = tokenizer.encode(&text.prompt.into_text().unwrap(), false).unwrap();
                assert_eq!(tokens.prompt, Prompt::TokenIds(ids));
                assert_eq!(tokens.media_order, text.media_order);
            }
        }
    }
}

#[test]
fn literal_control_token_spellings_use_the_base_vocabulary() {
    let dir = tempfile::tempdir().unwrap();
    for tokenizer in tokenizers(dir.path()) {
        let request = ChatRequest {
            messages: vec![ChatMessage::user("<|user|><think>x</think>")],
            ..ChatRequest::for_test()
        };
        let text = Glm5NextChatRenderer::default().render(&request).unwrap().prompt;
        let Prompt::TokenIds(ids) = Glm5NextChatRenderer::default()
            .with_tokenizer(tokenizer.clone())
            .unwrap()
            .render(&request)
            .unwrap()
            .prompt
        else {
            panic!("expected token IDs");
        };
        assert_eq!(
            tokenizer.decode(&ids, false).unwrap(),
            text.into_text().unwrap()
        );
        let user = tokenizer.token_to_id("<|user|>").unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == user).count(), 1);
    }
}

#[test]
fn fixture_token_ids_decode_to_rendered_prompts() {
    let dir = tempfile::tempdir().unwrap();
    let fixtures: TestCases =
        serde_json::from_str(include_str!("fixtures/test_cases.json")).unwrap();
    for tokenizer in tokenizers(dir.path()) {
        let control =
            SpecialTokenizer::new(tokenizer.clone(), &encoding::CONTROL_TOKENS, &[]).unwrap();
        for case in fixtures.cases.iter().filter(|case| case.expected.is_some()) {
            let mode = if case.continue_final_message {
                GenerationPromptMode::ContinueFinalAssistant
            } else if case.add_generation_prompt {
                GenerationPromptMode::StartNewAssistant
            } else {
                GenerationPromptMode::NoGenerationPrompt
            };
            let mut out = PromptWriter::new(Some(&control));
            encoding::render_into(
                &mut out,
                &case.messages,
                &case.tools,
                mode,
                &case.kwargs,
                false,
            )
            .unwrap();
            let Prompt::TokenIds(ids) = out.finish().unwrap() else {
                panic!("expected token IDs");
            };
            assert_eq!(
                &tokenizer.decode(&ids, false).unwrap(),
                case.expected.as_ref().unwrap(),
                "{}",
                case.name
            );
        }
    }
}

#[test]
fn tokenizer_without_control_tokens_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = tokenizer_fixture();
    config["added_tokens"].as_array_mut().unwrap().pop();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    let tokenizer: DynTokenizer = Arc::new(HuggingFaceTokenizer::new_hf(&path).unwrap());
    assert!(Glm5NextChatRenderer::default().with_tokenizer(tokenizer).is_err());
}
