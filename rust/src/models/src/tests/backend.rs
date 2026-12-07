// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;

use tempfile::tempdir;
use thiserror_ext::AsReport as _;
use vllm_chat::{
    ChatBackend, ChatContent, ChatMessage, ChatRequest, EffortValue, HfChatBackend,
    LoadModelBackendsOptions, NewChatOutputProcessorOptions, ParserSelection, RendererSelection,
};
use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;
use vllm_tokenizer::test_utils::TestTokenizer;

fn request_with_user_text(text: &str) -> ChatRequest {
    ChatRequest {
        request_id: "renderer-selection-test".to_string(),
        messages: vec![ChatMessage::User {
            content: ChatContent::Text(text.to_string()),
        }],
        ..ChatRequest::for_test()
    }
}

fn write_json(path: &std::path::Path, content: &str) {
    std::fs::write(path, content).unwrap();
}

fn resolved_files(
    config_json: &str,
    tokenizer_config_json: &str,
) -> vllm_text::backend::hf::ResolvedModelFiles {
    let dir = tempdir().unwrap();
    let root = dir.keep();
    let config_path = root.join("config.json");
    let tokenizer_config_path = root.join("tokenizer_config.json");
    write_json(&config_path, config_json);
    write_json(&tokenizer_config_path, tokenizer_config_json);

    write_json(&root.join("tokenizer.json"), "{}");
    futures::executor::block_on(vllm_text::backend::hf::ResolvedModelFiles::new(
        root.to_str().unwrap(),
        None,
    ))
    .unwrap()
}

/// A test tokenizer with the special tokens of the native `deepseek_v4`
/// renderer (which fails to load without them) and of the Harmony
/// `gpt_oss` renderer and parser.
fn test_tokenizer() -> DynTokenizer {
    let tokens = [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
        "｜DSML｜",
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    ];
    Arc::new(
        (tokens.into_iter().zip(1000..)).fold(harmony_tokenizer(), |tokenizer, (token, id)| {
            tokenizer.with_special_token(token, id)
        }),
    )
}

/// A tokenizer with the Harmony formatting tokens, which the `gpt_oss`
/// renderer and parser resolve at construction.
fn harmony_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_special_token("<|return|>", 200002)
        .with_special_token("<|channel|>", 200005)
        .with_special_token("<|start|>", 200006)
        .with_special_token("<|end|>", 200007)
        .with_special_token("<|message|>", 200008)
        .with_special_token("<|call|>", 200012)
}

fn backend_for_selection(
    renderer: RendererSelection,
    config_json: &str,
    tokenizer_config_json: &str,
) -> HfChatBackend {
    load_backend(renderer, config_json, tokenizer_config_json, None).unwrap()
}

fn load_backend(
    renderer: RendererSelection,
    config_json: &str,
    tokenizer_config_json: &str,
    chat_template: Option<&str>,
) -> vllm_chat::Result<HfChatBackend> {
    HfChatBackend::from_resolved_model_files(
        resolved_files(config_json, tokenizer_config_json),
        "test-model".to_string(),
        LoadModelBackendsOptions {
            revision: None,
            tokenizer: None,
            hf_config: None,
            hf_overrides: Default::default(),
            generation_config: Default::default(),
            override_generation_config: Default::default(),
            renderer,
            tool_call_parser: ParserSelection::Auto,
            reasoning_parser: ParserSelection::Auto,
            // These fixtures are text configs; a spec-backed model type
            // (e.g. `kimi_k31`) would otherwise need its media tokens.
            language_model_only: true,
            chat_template_content_format: Default::default(),
            chat_template: chat_template.map(str::to_string),
            trust_request_chat_template: false,
            default_chat_template_kwargs: HashMap::new(),
            limit_mm_per_prompt: HashMap::new(),
            mm_processor_kwargs: HashMap::new(),
            media_access: Default::default(),
            skip_tokenizer_init: false,
            hf_token: None,
        },
        test_tokenizer(),
        &crate::registry(),
    )
}

fn render_prompt(
    renderer: RendererSelection,
    config_json: &str,
    tokenizer_config_json: &str,
) -> String {
    backend_for_selection(renderer, config_json, tokenizer_config_json)
        .chat_renderer()
        .render(&request_with_user_text("hello"))
        .unwrap()
        .prompt
        .into_text()
        .expect("renderer should return text prompt")
}

#[test]
fn auto_uses_deepseek_renderer_for_deepseek_v32_model_type() {
    let prompt = render_prompt(
        RendererSelection::Auto,
        r#"{"model_type":"deepseek_v32"}"#,
        r#"{}"#,
    );

    assert_eq!(
        prompt,
        "<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>"
    );
}

#[test]
fn auto_uses_kimi_k3_renderer_with_k31_efforts_for_kimi_k31_model_type() {
    let backend = backend_for_selection(
        RendererSelection::Auto,
        r#"{"model_type":"kimi_k31"}"#,
        r#"{}"#,
    );
    let mut request = request_with_user_text("hello");
    request.chat_options.reasoning_effort = Some(EffortValue::from("medium"));

    let rendered = backend.chat_renderer().render(&request).unwrap();

    assert!(matches!(rendered.prompt, Prompt::TokenIds(_)));
    assert_eq!(
        rendered.effective_template_kwargs["thinking_effort"],
        "medium"
    );
}

#[test]
fn native_renderer_inherits_deployment_reasoning_below_request_controls() {
    let tokenizer = test_tokenizer();
    let text = |prompt: Prompt| tokenizer.decode(&prompt.into_token_ids().unwrap(), false);
    let backend = HfChatBackend::from_resolved_model_files(
        resolved_files(r#"{"model_type":"deepseek_v4"}"#, "{}"),
        "test-model".to_string(),
        LoadModelBackendsOptions {
            default_chat_template_kwargs: [
                ("thinking".to_string(), serde_json::json!(false)),
                ("reasoning_effort".to_string(), serde_json::json!("low")),
            ]
            .into(),
            ..Default::default()
        },
        tokenizer.clone(),
        &crate::registry(),
    )
    .unwrap();
    let mut request = request_with_user_text("hello");
    let rendered = backend.chat_renderer().render(&request).unwrap();
    assert!(text(rendered.prompt).unwrap().ends_with("</think>"));
    assert_eq!(rendered.effective_template_kwargs["enable_thinking"], false);

    request.chat_options.reasoning_effort = Some(vllm_chat::EffortValue::from("max"));
    let rendered = backend.chat_renderer().render(&request).unwrap();
    let prompt = text(rendered.prompt).unwrap();
    assert!(prompt.contains("Reasoning Effort: Beyond maximum"));
    assert!(prompt.ends_with("<think>"));
    assert_eq!(
        rendered.effective_template_kwargs["reasoning_effort"],
        "max"
    );
    assert_eq!(rendered.effective_template_kwargs["thinking"], true);
}

#[tokio::test]
async fn reasoning_effort_map_rewrites_typed_effort_only() {
    let backend = backend_for_selection(
        RendererSelection::Auto,
        r#"{"model_type":"deepseek_v4"}"#,
        "{}",
    );
    let processor = vllm_chat::ChatRequestProcessor::new(Arc::new(backend), None, None)
        .with_reasoning_effort_map([("high".to_string(), "max".to_string())].into());

    let mut request = request_with_user_text("hello");
    request.chat_options.reasoning_effort = Some(vllm_chat::EffortValue::from("high"));
    let prepared = processor.prepare_for_tokenization(request).await.unwrap();
    assert_eq!(
        prepared.reasoning_parser_kwargs.chat_template_kwargs["reasoning_effort"],
        "max"
    );

    let mut request = request_with_user_text("hello");
    request.chat_options.template_kwargs =
        [("reasoning_effort".to_string(), serde_json::json!("high"))].into();
    let prepared = processor.prepare_for_tokenization(request).await.unwrap();
    assert_eq!(
        prepared.reasoning_parser_kwargs.chat_template_kwargs["reasoning_effort"],
        "high"
    );
}

#[tokio::test]
async fn unset_template_kwargs_leave_defaults_in_place() {
    // `null` leaves a key unset, like Python's `merge_kwargs`; `"auto"` is
    // an ordinary value (Python unsets it too).
    let unset_kwargs = || {
        HashMap::from([
            ("enable_thinking".to_string(), serde_json::Value::Null),
            ("mode".to_string(), serde_json::json!("auto")),
            ("extra".to_string(), serde_json::Value::Null),
        ])
    };

    const TOKENIZER_CONFIG: &str =
        r#"{"chat_template":"{{ enable_thinking }}|{{ mode }}|{{ extra is defined }}"}"#;
    let backend = HfChatBackend::from_resolved_model_files(
        resolved_files(r#"{"model_type":"llama"}"#, TOKENIZER_CONFIG),
        "test-model".to_string(),
        LoadModelBackendsOptions {
            default_chat_template_kwargs: HashMap::from([
                ("enable_thinking".to_string(), serde_json::json!(false)),
                ("mode".to_string(), serde_json::json!("strict")),
            ]),
            ..Default::default()
        },
        test_tokenizer(),
        &crate::registry(),
    )
    .unwrap();
    let mut request = request_with_user_text("hello");
    request.chat_options.template_kwargs = unset_kwargs();
    let prepared = vllm_chat::ChatRequestProcessor::new(Arc::new(backend), None, None)
        .prepare_for_tokenization(request)
        .await
        .unwrap();
    assert_eq!(
        prepared.prompt,
        Prompt::Text("False|auto|False".to_string())
    );

    // Native renderers read the same canonical kwargs, so an unset toggle
    // is not a malformed one.
    let backend = backend_for_selection(
        RendererSelection::Auto,
        r#"{"model_type":"deepseek_v4"}"#,
        "{}",
    );
    let mut request = request_with_user_text("hello");
    request.chat_options.template_kwargs = unset_kwargs();
    vllm_chat::ChatRequestProcessor::new(Arc::new(backend), None, None)
        .prepare_for_tokenization(request)
        .await
        .unwrap();
}

#[tokio::test]
async fn only_hf_renderer_accepts_chat_template() {
    use RendererSelection::Auto;

    const HF_CONFIG: &str = r#"{"model_type":"llama"}"#;
    const NATIVE_CONFIG: &str = r#"{"model_type":"deepseek_v4"}"#;
    const TOKENIZER_CONFIG: &str = r#"{"chat_template":"{{ messages[0].content }}"}"#;
    const TEMPLATE: &str = "{{ messages[0].content }}!";

    load_backend(Auto, HF_CONFIG, TOKENIZER_CONFIG, Some(TEMPLATE)).unwrap();
    let Err(error) = load_backend(Auto, NATIVE_CONFIG, TOKENIZER_CONFIG, Some(TEMPLATE)) else {
        panic!("native renderers should reject --chat-template");
    };
    expect_test::expect!["--chat-template is not supported by the `deepseek_v4` renderer; use --tokenizer-mode hf to render a Jinja chat template"]
        .assert_eq(&error.to_report_string());

    let prepare = async |config_json| {
        let backend = backend_for_selection(Auto, config_json, TOKENIZER_CONFIG);
        let mut request = request_with_user_text("hello");
        request.chat_options.chat_template = Some(TEMPLATE.to_string());
        vllm_chat::ChatRequestProcessor::new(Arc::new(backend), None, None)
            .prepare_for_tokenization(request)
            .await
            .unwrap_err()
    };
    // The HF renderer goes on to its trust check.
    assert!(matches!(
        prepare(HF_CONFIG).await,
        vllm_chat::Error::UntrustedRequestChatTemplate
    ));
    let error = prepare(NATIVE_CONFIG).await;
    assert_eq!(
        error.kind(),
        vllm_chat::ErrorKind::invalid_param("chat_template")
    );
    expect_test::expect!["chat_template is not supported by this chat renderer"]
        .assert_eq(&error.to_report_string());
}

#[test]
fn parser_selections_are_resolved_and_built_at_load() {
    const HF_CONFIG: &str = r#"{"model_type":"qwen2"}"#;
    const TOKENIZER_CONFIG: &str = r#"{"chat_template":"{{ messages[0].content }}"}"#;
    let explicit = |name: &str| ParserSelection::Explicit(name.to_string());
    // The effective parser names, or why the model cannot be loaded.
    let load = |model_id: &str,
                config_json: &str,
                tokenizer: TestTokenizer,
                tool_call_parser: ParserSelection,
                reasoning_parser: ParserSelection| {
        HfChatBackend::from_resolved_model_files(
            resolved_files(config_json, TOKENIZER_CONFIG),
            model_id.to_string(),
            LoadModelBackendsOptions {
                tool_call_parser,
                reasoning_parser,
                // Text fixtures; `test/Muse-Spark` would otherwise need
                // its multimodal processor.
                language_model_only: true,
                ..Default::default()
            },
            Arc::new(tokenizer),
            &crate::registry(),
        )
        .map(|backend| {
            (
                backend.tool_call_parser_name().map(str::to_string),
                backend.reasoning_parser_name().map(str::to_string),
            )
        })
        .map_err(|error| error.to_report_string())
    };
    let think_tokenizer = || {
        TestTokenizer::new()
            .with_regular_token("<think>", 1000)
            .with_regular_token("</think>", 1001)
    };

    let results = [
        // The tokenizer lacks the explicit reasoning parser's markers.
        load(
            "test-model",
            HF_CONFIG,
            TestTokenizer::new(),
            ParserSelection::Auto,
            explicit("qwen3"),
        ),
        load(
            "test-model",
            HF_CONFIG,
            think_tokenizer(),
            ParserSelection::Auto,
            explicit("qwen3"),
        ),
        // An automatic match by model name the tokenizer cannot support
        // fails too, naming the selection that turns it off.
        load(
            "Qwen/Qwen3-8B",
            HF_CONFIG,
            TestTokenizer::new(),
            ParserSelection::Auto,
            ParserSelection::Auto,
        ),
        load(
            "Qwen/Qwen3-8B",
            HF_CONFIG,
            think_tokenizer(),
            ParserSelection::Auto,
            ParserSelection::Auto,
        ),
        // An automatic unified match is turned off by both selections.
        load(
            "google/gemma-4-test",
            HF_CONFIG,
            TestTokenizer::new(),
            ParserSelection::Auto,
            ParserSelection::Auto,
        ),
        // `hf` needs the checkpoint's `response_template`.
        load(
            "test-model",
            HF_CONFIG,
            TestTokenizer::new(),
            explicit("hf"),
            explicit("hf"),
        ),
        // The automatic reasoning match is a different unified parser.
        load(
            "google/gemma-4-test",
            HF_CONFIG,
            TestTokenizer::new(),
            explicit("hermes"),
            ParserSelection::Auto,
        ),
        // So is turning reasoning parsing off.
        load(
            "google/gemma-4-test",
            HF_CONFIG,
            TestTokenizer::new(),
            ParserSelection::Auto,
            ParserSelection::None,
        ),
        // Another name of the automatic unified match is the same parser.
        load(
            "test/Muse-Spark",
            HF_CONFIG,
            TestTokenizer::new()
                .with_special_token("<|start|>", 1000)
                .with_special_token("<|message|>", 1001)
                .with_special_token("<|eom|>", 1002)
                .with_special_token("<|eot|>", 1003),
            explicit("musespark"),
            ParserSelection::Auto,
        ),
    ];

    expect_test::expect![[r#"
        [
            Err(
                "failed to initialize reasoning parser `qwen3`: tokenizer is missing reasoning delimiter token `<think>`",
            ),
            Ok(
                (
                    None,
                    Some(
                        "qwen3",
                    ),
                ),
            ),
            Err(
                "reasoning parser `qwen3` was selected automatically for model `Qwen/Qwen3-8B` but cannot be used with it; select a parser explicitly, or pass `--reasoning-parser none` to disable reasoning parsing: failed to initialize reasoning parser `qwen3`: tokenizer is missing reasoning delimiter token `<think>`",
            ),
            Ok(
                (
                    Some(
                        "qwen3_json",
                    ),
                    Some(
                        "qwen3",
                    ),
                ),
            ),
            Err(
                "unified parser `gemma4` was selected automatically for model `google/gemma-4-test` but cannot be used with it; select a parser explicitly, or pass `--tool-call-parser none --reasoning-parser none` to disable unified parsing: failed to initialize unified parser `gemma4`: tokenizer is missing unified parser token `<|channel>`",
            ),
            Err(
                "failed to initialize unified parser `hf`: the model's tokenizer_config.json provides no response_template",
            ),
            Err(
                "unified parsing requires the tool and reasoning selections to resolve to the same parser; resolved tool=hermes, reasoning=gemma4",
            ),
            Err(
                "unified parsing requires the tool and reasoning selections to resolve to the same parser; resolved tool=gemma4, reasoning=none",
            ),
            Ok(
                (
                    Some(
                        "muse",
                    ),
                    Some(
                        "muse",
                    ),
                ),
            ),
        ]
    "#]].assert_debug_eq(&results);
}

#[test]
fn auto_uses_harmony_renderer_and_parser_for_gpt_oss_model_type() {
    let backend = HfChatBackend::from_resolved_model_files(
        resolved_files(
            r#"{"model_type":"gpt_oss"}"#,
            r#"{"chat_template":"{{ messages[0].content }}"}"#,
        ),
        "openai/gpt-oss-20b".to_string(),
        LoadModelBackendsOptions {
            language_model_only: true,
            ..Default::default()
        },
        test_tokenizer(),
        &crate::registry(),
    )
    .unwrap();

    let prompt = backend.chat_renderer().render(&request_with_user_text("hello")).unwrap().prompt;
    assert!(matches!(prompt, Prompt::TokenIds(_)));

    let mut request = request_with_user_text("hello");
    backend
        .new_chat_output_processor(
            &mut request,
            NewChatOutputProcessorOptions {
                tool_strict_level: None,
            },
        )
        .unwrap();
    // The parser matches Harmony markers by token identity.
    assert_eq!(request.decode_options.skip_special_tokens, Some(false));
    assert_eq!(backend.tool_call_parser_name(), Some("openai_gptoss"));
    assert_eq!(backend.reasoning_parser_name(), Some("openai_gptoss"));
}

#[test]
fn explicit_deepseek_renderer_overrides_generic_model_type() {
    let prompt = render_prompt(
        RendererSelection::Explicit("deepseek_v32".to_string()),
        r#"{"model_type":"qwen2"}"#,
        r#"{"chat_template":"{{ messages[0].content }}"}"#,
    );

    assert_eq!(
        prompt,
        "<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>"
    );
}

#[test]
fn auto_uses_nested_text_config_model_type() {
    let prompt = render_prompt(
        RendererSelection::Auto,
        r#"{"text_config":{"model_type":"deepseek_v32","num_attention_heads":32}}"#,
        r#"{}"#,
    );

    assert_eq!(
        prompt,
        "<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>"
    );
}
