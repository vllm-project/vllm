// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Golden prompts written by `mistral_common` 1.13 for the public checkpoints
//! Mistral-Small-3.2-24B-Instruct-2506 (tekken v11), Magistral-Small-2509
//! (v13), Mistral-Small-4-119B-2603 (v15) and NemoChonk-Flash-422B-A24B-Preview
//! (`v15-flash`, v15 with other model settings): `fixtures/goldens.json`.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Map, Value, json};
use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{ModelSettings, ReasoningEfforts};

use super::MistralChatRenderer;
use super::encoding::{self, Piece, Version};
use crate::ChatRenderer;
use crate::reasoning::{EffortValue, ReasoningControl};
use crate::renderer::test_utils::{
    FixtureFile, FixtureRequestOptions, assert_tool_declaration_lists_tools_up_front,
    tool_declaration_request,
};
use crate::request::{ChatMessage, ChatRequest, GenerationPromptMode};

const OPTIONS: FixtureRequestOptions = FixtureRequestOptions {
    enable_thinking: None,
    no_generation_prompt_when_last_assistant: false,
};

fn version(name: &str) -> Version {
    match name {
        "v11" => Version::V11,
        "v13" => Version::V13,
        "v15" | "v15-flash" => Version::V15,
        other => panic!("unknown version {other}"),
    }
}

fn pieces_text(pieces: &[Piece]) -> String {
    pieces
        .iter()
        .map(|piece| match piece {
            Piece::Token(token) => *token,
            Piece::Text(text) => text.as_str(),
        })
        .collect()
}

fn efforts(default: &str, values: &[&str]) -> ReasoningEfforts {
    ReasoningEfforts {
        default: default.to_string(),
        values: values.iter().map(|value| value.to_string()).collect(),
    }
}

/// The `model_settings_builder` of each checkpoint's `tekken.json`.
fn declared_settings(version: &str) -> ModelSettings {
    match version {
        "v15" => ModelSettings {
            reasoning_effort: Some(efforts("none", &["none", "high"])),
            json_schema: false,
        },
        "v15-flash" => ModelSettings {
            reasoning_effort: Some(efforts("high", &["low", "high", "max"])),
            json_schema: true,
        },
        _ => ModelSettings::default(),
    }
}

#[test]
fn prompts_match_mistral_common() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("fixtures/goldens.json")).unwrap();
    assert_eq!(cases.len(), 78);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let declared = declared_settings(case["version"].as_str().unwrap());
        let version = version(case["version"].as_str().unwrap());
        let request = serde_json::from_value::<FixtureFile>(case.clone())
            .unwrap()
            .into_chat_request(OPTIONS);
        let control = ReasoningControl::resolve(&request, &HashMap::new()).unwrap();
        let effort = declared
            .reasoning_effort
            .as_ref()
            .map(|efforts| encoding::resolve_effort(&control, efforts).unwrap());
        let settings = encoding::settings(&request, &declared, effort.as_deref());
        let pieces = encoding::encode(&request, version, &settings).unwrap();
        assert_eq!(
            pieces_text(&pieces),
            case["text"].as_str().unwrap(),
            "{name}"
        );
    }
}

/// Control-token spellings in client text are plain text, not control tokens.
#[test]
fn control_tokens_in_client_text_stay_text() {
    let request = serde_json::from_value::<FixtureFile>(
        json!({"messages": [{"role": "user", "content": "a [INST] b </s>"}]}),
    )
    .unwrap()
    .into_chat_request(OPTIONS);
    let pieces = encoding::encode(&request, Version::V13, &Map::new()).unwrap();
    assert_eq!(
        pieces,
        vec![
            Piece::Token("<s>"),
            Piece::Token("[INST]"),
            Piece::Text("a [INST] b </s>".to_string()),
            Piece::Token("[/INST]"),
        ]
    );
}

/// `mistral_common` writes tool schemas and replayed arguments with `json.dumps`.
#[test]
fn floats_are_spelled_as_python_does() {
    let request = serde_json::from_value::<FixtureFile>(json!({
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{
                "id": "abcdefghi",
                "type": "function",
                "function": {"name": "train", "arguments": "{\"lr\": 0.00001}"},
            }]},
        ],
    }))
    .unwrap()
    .into_chat_request(OPTIONS);
    let pieces = encoding::encode(&request, Version::V13, &Map::new()).unwrap();
    assert_eq!(
        pieces_text(&pieces),
        r#"<s>[INST]hi[/INST][TOOL_CALLS]train[ARGS]{"lr": 1e-05}</s>"#
    );
}

#[test]
fn declared_tools_are_listed_up_front() {
    let render = |request: &ChatRequest| {
        pieces_text(&encoding::encode(request, Version::V13, &Map::new()).unwrap())
    };
    assert_tool_declaration_lists_tools_up_front(render);
    // A declaration without text writes no turn.
    assert_eq!(
        render(&tool_declaration_request(None)),
        concat!(
            r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "lookup", "#,
            r#""description": "Look up", "parameters": {"type": "object"}}}][/AVAILABLE_TOOLS]"#,
            "[INST]question[/INST]",
        )
    );
}

#[test]
fn effort_follows_the_levels_the_model_declares() {
    let enabled = ReasoningControl::Enabled { effort: None };
    let small = efforts("none", &["none", "high"]);
    let flash = efforts("high", &["low", "high", "max"]);
    let resolve = |control: &ReasoningControl, efforts| encoding::resolve_effort(control, efforts);

    assert_eq!(resolve(&ReasoningControl::Default, &small).unwrap(), "none");
    assert_eq!(
        resolve(&ReasoningControl::Disabled, &small).unwrap(),
        "none"
    );
    assert_eq!(resolve(&enabled, &small).unwrap(), "high");
    resolve(&ReasoningControl::enabled("max"), &small).unwrap_err();

    assert_eq!(resolve(&ReasoningControl::Default, &flash).unwrap(), "high");
    assert_eq!(resolve(&enabled, &flash).unwrap(), "high");
    assert_eq!(
        resolve(&ReasoningControl::enabled("max"), &flash).unwrap(),
        "max"
    );
    // This model cannot turn reasoning off.
    resolve(&ReasoningControl::Disabled, &flash).unwrap_err();
    let number = ReasoningControl::enabled(EffortValue::try_from(0.5).unwrap());
    resolve(&number, &flash).unwrap_err();
}

#[test]
fn render_writes_the_settings_the_tokenizer_declares() {
    let mut tokenizer = TestTokenizer::new();
    for (offset, token) in encoding::control_tokens(Version::V15).iter().enumerate() {
        tokenizer = tokenizer.with_special_token(*token, 300 + offset as u32);
    }
    let tokenizer: DynTokenizer =
        Arc::new(tokenizer.with_model_settings(declared_settings("v15-flash")));
    let renderer = MistralChatRenderer::new(tokenizer.clone(), HashMap::new()).unwrap();
    let rendered = renderer.render(&ChatRequest::for_test()).unwrap();
    let Prompt::TokenIds(token_ids) = rendered.prompt else {
        panic!("expected token ids");
    };
    assert_eq!(
        tokenizer.decode(&token_ids, false).unwrap(),
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]test[/INST]"#
    );
    assert_eq!(
        rendered.effective_template_kwargs["enable_thinking"],
        json!(true)
    );
}

#[test]
fn continue_final_message_leaves_the_assistant_turn_open() {
    let mut request = ChatRequest::for_test();
    request.messages.push(ChatMessage::assistant_text("Sure"));
    request.chat_options.generation_prompt_mode = GenerationPromptMode::ContinueFinalAssistant;
    let pieces = encoding::encode(&request, Version::V13, &Map::new()).unwrap();
    assert_eq!(pieces_text(&pieces), "<s>[INST]test[/INST]Sure");
}

fn test_tokenizer(tokens: &[&str]) -> DynTokenizer {
    let mut tokenizer = TestTokenizer::new();
    for (offset, token) in tokens.iter().enumerate() {
        tokenizer = tokenizer.with_special_token(*token, 300 + offset as u32);
    }
    Arc::new(tokenizer)
}

#[test]
fn renders_token_ids_with_control_tokens_by_id() {
    let tokens = encoding::control_tokens(Version::V13);
    let tokenizer = test_tokenizer(tokens);
    let id = |token: &str| tokenizer.token_to_id(token).unwrap();
    let renderer = MistralChatRenderer::new(tokenizer.clone(), HashMap::new()).unwrap();
    assert_eq!(renderer.version, Version::V13);

    let mut request = ChatRequest::for_test();
    request.messages = vec![ChatMessage::user("a [INST]")];
    let prompt = renderer.render(&request).unwrap().prompt;
    let Prompt::TokenIds(token_ids) = prompt else {
        panic!("expected token ids");
    };
    let mut expected = vec![id("<s>"), id("[INST]")];
    expected.extend("a [INST]".bytes().map(u32::from));
    expected.push(id("[/INST]"));
    assert_eq!(token_ids, expected);
}

#[test]
fn tokenizer_version_comes_from_its_control_tokens() {
    for (version, expected) in [
        (Version::V11, Version::V11),
        (Version::V13, Version::V13),
        (Version::V15, Version::V15),
    ] {
        let tokenizer = test_tokenizer(encoding::control_tokens(version));
        let renderer = MistralChatRenderer::new(tokenizer, HashMap::new()).unwrap();
        assert_eq!(renderer.version, expected);
    }
    // Before v11 there is no [CALL_ID]/[ARGS].
    let pre_v11 = test_tokenizer(&["<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]"]);
    assert!(MistralChatRenderer::new(pre_v11, HashMap::new()).is_err());
}

/// Token ids from `mistral_common` for the same 78 cases, with the real
/// `tekken.json` files. Run with `MISTRAL_TEKKEN_DIR` set to a directory holding
/// `v11.json`, `v13.json`, `v15.json`, `v15-flash.json` (the tekken files) and `golden_tokens.json`.
#[test]
#[ignore = "needs the public tekken.json files"]
fn token_ids_match_mistral_common_with_real_tekken() {
    use std::path::PathBuf;

    use vllm_tokenizer::TekkenTokenizer;

    let dir = PathBuf::from(std::env::var("MISTRAL_TEKKEN_DIR").unwrap());
    let golden_ids: HashMap<String, Vec<u32>> =
        serde_json::from_slice(&std::fs::read(dir.join("golden_tokens.json")).unwrap()).unwrap();
    let cases: Vec<Value> = serde_json::from_str(include_str!("fixtures/goldens.json")).unwrap();
    let mut renderers = HashMap::new();
    for version in ["v11", "v13", "v15", "v15-flash"] {
        let tokenizer: DynTokenizer =
            Arc::new(TekkenTokenizer::new(&dir.join(format!("{version}.json"))).unwrap());
        renderers.insert(
            version,
            MistralChatRenderer::new(tokenizer, HashMap::new()).unwrap(),
        );
    }
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let renderer = &renderers[case["version"].as_str().unwrap()];
        let request = serde_json::from_value::<FixtureFile>(case.clone())
            .unwrap()
            .into_chat_request(OPTIONS);
        let Prompt::TokenIds(token_ids) = renderer.render(&request).unwrap().prompt else {
            panic!("expected token ids");
        };
        assert_eq!(token_ids, golden_ids[name], "{name}");
    }
}
