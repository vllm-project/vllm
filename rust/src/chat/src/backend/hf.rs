// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use thiserror_ext::AsReport as _;
use tracing::{info, warn};
use vllm_text::backend::hf::{
    HfTextBackend, ModelFileSources, ModelSource, ResolvedModelFiles, load_model_config,
    load_tokenizer_config,
};
use vllm_text::tokenizer::DynTokenizer;
use vllm_text::{DynTextBackend, TextBackend as _};

use crate::backend::tokenizerless::TokenizerlessChatBackend;
use crate::backend::{
    ChatBackend, DynChatBackend, LoadModelBackendsOptions, LoadedModelBackends,
    NewChatOutputProcessorOptions,
};
use crate::error::{Error, Result, bail_multimodal};
use crate::multimodal::{MultimodalConfigFiles, MultimodalModelInfo};
use crate::output::{DefaultChatOutputProcessor, ResolvedParsers};
use crate::parser::unified::{HfTemplateError, ResponseTemplate};
use crate::registry::ModelRegistry;
use crate::renderer::hf::{HfChatRenderer, MultimodalRenderInfo};
use crate::renderer::{DynChatRenderer, RendererContext};
use crate::request::ChatRequest;
use crate::{DynChatOutputProcessor, RendererSelection};

/// [`ChatBackend`] implementation built on Hugging Face model files.
pub struct HfChatBackend {
    chat_renderer: DynChatRenderer,
    multimodal_model_info: Option<MultimodalModelInfo>,
    /// How model output is parsed, resolved from the parser selections.
    output_parsers: ResolvedParsers,
}

impl HfChatBackend {
    /// Load the chat backend from resolved Hugging Face model files.
    pub fn from_resolved_model_files(
        files: ResolvedModelFiles,
        model_id: String,
        options: LoadModelBackendsOptions,
        tokenizer: DynTokenizer,
        registry: &ModelRegistry,
    ) -> Result<Self> {
        let model_config = load_model_config(files.config_path.as_deref())?;
        let model_type = model_config.model_type().unwrap_or_default();
        let multimodal_model_info = if options.language_model_only {
            None
        } else {
            MultimodalModelInfo::from_paths(
                model_id.clone(),
                (!model_type.is_empty()).then_some(model_type.to_string()),
                MultimodalConfigFiles {
                    config: files.config_path.as_deref(),
                    preprocessor_config: files.preprocessor_config_path.as_deref(),
                    video_preprocessor_config: files.video_preprocessor_config_path.as_deref(),
                    processor_config: files.processor_config_path.as_deref(),
                },
                tokenizer.clone(),
                options.limit_mm_per_prompt.clone(),
                &options.mm_processor_kwargs,
                &options.media_access,
                &registry.multimodal,
            )?
        };
        if multimodal_model_info.is_none() && !options.mm_processor_kwargs.is_empty() {
            bail_multimodal!("mm_processor_kwargs requires a supported multimodal processor");
        }
        let multimodal_render_info = resolve_multimodal_render_info(multimodal_model_info.as_ref());
        let response_template = load_response_template(&files)?;
        let output_parsers = ResolvedParsers::with_response_template(
            &model_id,
            tokenizer.clone(),
            &response_template,
            &options.tool_call_parser,
            &options.reasoning_parser,
            registry,
        )?;

        let renderer = registry.renderers.resolve(&options.renderer, model_type, &model_id)?;
        let renderer_name = renderer.map_or(RendererSelection::HF_LITERAL, |(name, _)| name);
        // Only the HF renderer renders Jinja templates.
        if renderer.is_some() && options.chat_template.is_some() {
            return Err(Error::UnsupportedChatTemplateOption {
                renderer: renderer_name.to_owned(),
            });
        }
        let chat_renderer: DynChatRenderer = match renderer {
            None => Arc::new(HfChatRenderer::load(
                &files,
                options,
                multimodal_render_info,
            )?),
            Some((_, creator)) => creator.as_ref()(RendererContext {
                model_type,
                tokenizer: tokenizer.clone(),
                default_chat_template_kwargs: options.default_chat_template_kwargs,
            })?,
        };

        info!(
            model_id,
            model_type,
            renderer = renderer_name,
            "loaded chat backend with Hugging Face model files"
        );

        Ok(Self {
            chat_renderer,
            multimodal_model_info,
            output_parsers,
        })
    }
}

/// Load and compile the checkpoint's `response_template`, if any.
///
/// A missing or unusable template is kept as an error, so that only requests
/// selecting the `hf` parser fail.
fn load_response_template(
    files: &ResolvedModelFiles,
) -> Result<std::result::Result<Arc<ResponseTemplate>, HfTemplateError>> {
    let Some(template) =
        load_tokenizer_config(files.tokenizer_config_path.as_deref())?.response_template
    else {
        return Ok(Err(HfTemplateError::Missing));
    };
    Ok(match ResponseTemplate::from_json(&template) {
        Ok(template) => {
            info!("loaded response_template for the `hf` parser");
            Ok(Arc::new(template))
        }
        Err(error) => {
            warn!(error = %error.as_report(), "the `hf` parser cannot execute the model's response_template");
            Err(error)
        }
    })
}

impl ChatBackend for HfChatBackend {
    fn chat_renderer(&self) -> DynChatRenderer {
        self.chat_renderer.clone()
    }

    fn multimodal_model_info(&self) -> Option<&MultimodalModelInfo> {
        self.multimodal_model_info.as_ref()
    }

    fn new_chat_output_processor(
        &self,
        request: &mut ChatRequest,
        options: NewChatOutputProcessorOptions,
    ) -> Result<DynChatOutputProcessor> {
        Ok(Box::new(DefaultChatOutputProcessor::new(
            request,
            &self.output_parsers,
            options.tool_strict_level,
        )?))
    }

    fn tool_call_parser_name(&self) -> Option<&str> {
        self.output_parsers.tool_call_parser_name()
    }

    fn reasoning_parser_name(&self) -> Option<&str> {
        self.output_parsers.reasoning_parser_name()
    }
}

/// Load the Hugging Face text and chat backends for the given model id.
pub(super) async fn load_model_backends(
    model_id: &str,
    options: LoadModelBackendsOptions,
    registry: &ModelRegistry,
) -> Result<LoadedModelBackends> {
    let mut files = ResolvedModelFiles::from_sources(&ModelFileSources {
        model: ModelSource {
            id: model_id.to_string(),
            revision: options.revision.clone(),
        },
        tokenizer: options.tokenizer.clone(),
        hf_config: options.hf_config.clone(),
        skip_tokenizer_init: options.skip_tokenizer_init,
        hf_token: options.hf_token.clone(),
    })
    .await?;
    files.apply_overrides(&options.hf_overrides)?;
    let text_backend = HfTextBackend::from_resolved_model_files(
        files.clone(),
        model_id.to_string(),
        options.generation_config,
        &options.override_generation_config,
    )?;
    let tokenizer = text_backend.tokenizer();
    // Rendering and parsing a chat need a tokenizer.
    let chat_backend: DynChatBackend = if text_backend.has_tokenizer() {
        Arc::new(HfChatBackend::from_resolved_model_files(
            files,
            model_id.to_string(),
            options,
            tokenizer,
            registry,
        )?)
    } else {
        Arc::new(TokenizerlessChatBackend)
    };
    let text_backend: DynTextBackend = Arc::new(text_backend);

    Ok(LoadedModelBackends {
        text_backend,
        chat_backend,
    })
}

fn resolve_multimodal_render_info(
    info: Option<&MultimodalModelInfo>,
) -> Option<MultimodalRenderInfo> {
    use llm_multimodal::Modality;

    info.map(|info| MultimodalRenderInfo {
        image_token: info.placeholder_token(Modality::Image).map(str::to_string),
        video_token: info.placeholder_token(Modality::Video).map(str::to_string),
        audio_token: info.placeholder_token(Modality::Audio).map(str::to_string),
    })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::collections::HashMap;
    use std::sync::Arc;

    use tempfile::tempdir;
    use thiserror_ext::AsReport as _;
    use vllm_llm::MmInputFormat;
    use vllm_text::Prompt;
    use vllm_text::tokenizer::DynTokenizer;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::HfChatBackend;
    use crate::backend::{ChatBackend, LoadModelBackendsOptions, NewChatOutputProcessorOptions};
    use crate::request::{ChatContent, ChatMessage, ChatRequest, ResolvedToolContext};
    use crate::{ChatTool, EffortValue, ParserSelection, RendererSelection};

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
    ) -> crate::Result<HfChatBackend> {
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
            &crate::registry::builtin(),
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

        assert_matches!(rendered.prompt, Prompt::TokenIds(_));
        assert_eq!(
            rendered.effective_template_kwargs["thinking_effort"],
            "medium"
        );
    }

    #[test]
    fn auto_uses_hf_renderer_for_other_model_types() {
        let prompt = render_prompt(
            RendererSelection::Auto,
            r#"{"model_type":"qwen2"}"#,
            r#"{"chat_template":"{{ messages[0].content }}"}"#,
        );

        assert_eq!(prompt, "hello");
    }

    #[test]
    fn hf_renderer_selects_named_tokenizer_config_templates_like_transformers() {
        let config = r#"{"model_type":"llama"}"#;
        let named_templates = r#"{"chat_template":[
            {"name":"default","template":"default:{{ messages[0].content }}"},
            {"name":"tool_use","template":"tool_use:{{ tools[0].function.name }}"}
        ]}"#;
        let load = |files, chat_template: Option<&str>| {
            HfChatBackend::from_resolved_model_files(
                files,
                "test-model".to_string(),
                LoadModelBackendsOptions {
                    chat_template: chat_template.map(str::to_owned),
                    ..Default::default()
                },
                test_tokenizer(),
                &crate::registry::builtin(),
            )
            .unwrap()
        };

        let tokenizer_config_only = load(resolved_files(config, named_templates), None);
        // A configured or dedicated template replaces every named template,
        // `tool_use` included.
        let configured = load(
            resolved_files(config, named_templates),
            Some("configured:{{ messages[0].content }}"),
        );
        let mut files = resolved_files(config, named_templates);
        let dedicated_path =
            files.config_path.as_ref().unwrap().with_file_name("chat_template.jinja");
        std::fs::write(&dedicated_path, "dedicated:{{ messages[0].content }}").unwrap();
        files.chat_template_path = Some(dedicated_path);
        let dedicated = load(files, None);

        let request = request_with_user_text("hello");
        let mut with_tools = request.clone();
        with_tools.tool_context = ResolvedToolContext::new(
            &request.messages,
            vec![ChatTool {
                name: "lookup".to_string(),
                description: None,
                parameters: serde_json::json!({"type": "object"}),
                strict: None,
                defer_loading: None,
            }],
            None,
            true,
        )
        .unwrap();
        let rendered = [tokenizer_config_only, configured, dedicated].map(|backend| {
            [&request, &with_tools].map(|request| {
                backend.chat_renderer().render(request).unwrap().prompt.into_text().unwrap()
            })
        });

        assert_eq!(
            rendered,
            [
                ["default:hello", "tool_use:lookup"],
                ["configured:hello", "configured:hello"],
                ["dedicated:hello", "dedicated:hello"],
            ]
            .map(|row| row.map(str::to_owned))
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
            &crate::registry::builtin(),
        )
        .unwrap();
        let mut request = request_with_user_text("hello");
        let rendered = backend.chat_renderer().render(&request).unwrap();
        assert!(text(rendered.prompt).unwrap().ends_with("</think>"));
        assert_eq!(rendered.effective_template_kwargs["enable_thinking"], false);

        request.chat_options.reasoning_effort = Some(crate::EffortValue::from("max"));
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
        let processor =
            crate::ChatRequestProcessor::new(Arc::new(backend), MmInputFormat::for_test(), None)
                .with_reasoning_effort_map([("high".to_string(), "max".to_string())].into());

        let mut request = request_with_user_text("hello");
        request.chat_options.reasoning_effort = Some(crate::EffortValue::from("high"));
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

    /// A request's `none` becomes the renderer's fallback when the model cannot
    /// turn reasoning off with it, unless `--reasoning-effort-map` maps `none`
    /// to an effort; `auto` means the same as no entry.
    #[tokio::test]
    async fn none_effort_falls_back_when_the_model_cannot_turn_reasoning_off() {
        const HONORS_NONE: &str = "Reasoning: {{ 'on' if enable_thinking else 'off' }}";
        const REJECTS_NONE: &str = "{% if reasoning_effort == 'none' %}\
            {{ raise_exception('reasoning_effort=none is not supported') }}{% endif %}\
            Reasoning: {{ reasoning_effort }}";
        // Like GLM-5.3, any effort but low and high renders as max.
        const NONE_AS_MAX: &str =
            "Reasoning: {{ reasoning_effort if reasoning_effort in ['low', 'high'] else 'max' }}";
        let hf = |template| (r#"{"model_type":"llama"}"#, Some(template));
        let harmony = (r#"{"model_type":"gpt_oss"}"#, None);

        let mut actual = String::new();
        // The last column is the `none` entry of `--reasoning-effort-map`.
        for (name, (config, chat_template), mapped_none) in [
            ("honors none", hf(HONORS_NONE), None),
            ("rejects none", hf(REJECTS_NONE), None),
            ("none as max", hf(NONE_AS_MAX), None),
            ("harmony", harmony, None),
            ("harmony", harmony, Some("auto")),
            ("harmony", harmony, Some("none")),
            ("none as max", hf(NONE_AS_MAX), Some("high")),
        ] {
            let backend =
                load_backend(RendererSelection::Auto, config, "{}", chat_template).unwrap();
            let processor = crate::ChatRequestProcessor::new(
                Arc::new(backend),
                MmInputFormat::for_test(),
                None,
            )
            .with_reasoning_effort_map(
                (mapped_none.into_iter())
                    .map(|effort| ("none".to_string(), effort.to_string()))
                    .collect(),
            );
            let mut request = request_with_user_text("hello");
            request.chat_options.reasoning_effort = Some(EffortValue::from("none"));
            let rendered = match processor.prepare_for_tokenization(request).await {
                Ok(prepared) => {
                    let prompt = match prepared.prompt {
                        Prompt::Text(text) => text,
                        Prompt::TokenIds(ids) => test_tokenizer().decode(&ids, false).unwrap(),
                    };
                    prompt.lines().find(|line| line.starts_with("Reasoning:")).unwrap().to_string()
                }
                Err(error) => format!("error: {}", error.as_report()),
            };
            let mapped_none = mapped_none.unwrap_or("-");
            actual.push_str(&format!("{name}, none -> {mapped_none}: {rendered}\n"));
        }
        expect_test::expect![[r#"
            honors none, none -> -: Reasoning: off
            rejects none, none -> -: Reasoning: low
            none as max, none -> -: Reasoning: low
            harmony, none -> -: Reasoning: low
            harmony, none -> auto: Reasoning: low
            harmony, none -> none: error: reasoning_effort="none" is not supported by Harmony. Supported values are: low, medium, high.
            none as max, none -> high: Reasoning: high
        "#]].assert_eq(&actual);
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
            &crate::registry::builtin(),
        )
        .unwrap();
        let mut request = request_with_user_text("hello");
        request.chat_options.template_kwargs = unset_kwargs();
        let prepared =
            crate::ChatRequestProcessor::new(Arc::new(backend), MmInputFormat::for_test(), None)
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
        crate::ChatRequestProcessor::new(Arc::new(backend), MmInputFormat::for_test(), None)
            .prepare_for_tokenization(request)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn non_boolean_enable_thinking_is_rejected() {
        let hf = r#"{"model_type":"llama"}"#;
        let native = r#"{"model_type":"deepseek_v4"}"#;
        let prepare = async |config_json, kwargs: serde_json::Value| {
            let backend = backend_for_selection(
                RendererSelection::Auto,
                config_json,
                r#"{"chat_template":"{{ enable_thinking }}"}"#,
            );
            let mut request = request_with_user_text("hello");
            request.chat_options.template_kwargs = serde_json::from_value(kwargs).unwrap();
            crate::ChatRequestProcessor::new(Arc::new(backend), None, None)
                .prepare_for_tokenization(request)
                .await
        };

        let cases = [
            (hf, serde_json::json!({"enable_thinking": 0})),
            (hf, serde_json::json!({"enable_thinking": "false"})),
            (native, serde_json::json!({"enable_thinking": 0})),
            // Also when native renderers read the `thinking` alias instead.
            (
                native,
                serde_json::json!({"thinking": true, "enable_thinking": "false"}),
            ),
        ];
        let mut messages = Vec::new();
        for (config_json, kwargs) in cases {
            let error = prepare(config_json, kwargs).await.unwrap_err();
            assert_eq!(
                error.kind(),
                crate::ErrorKind::invalid_param("chat_template_kwargs")
            );
            messages.push(error.to_report_string());
        }
        expect_test::expect![[r#"
            [
                "template kwarg `enable_thinking` must be a boolean, got 0",
                "template kwarg `enable_thinking` must be a boolean, got \"false\"",
                "template kwarg `enable_thinking` must be a boolean, got 0",
                "template kwarg `enable_thinking` must be a boolean, got \"false\"",
            ]
        "#]]
        .assert_debug_eq(&messages);
    }

    #[tokio::test]
    async fn template_kwargs_chat_template_is_the_request_template() {
        const TOKENIZER_CONFIG: &str = r#"{"chat_template":"model"}"#;
        let prepare = async |trusted, chat_template: Option<&str>, kwarg: serde_json::Value| {
            let backend = HfChatBackend::from_resolved_model_files(
                resolved_files(r#"{"model_type":"llama"}"#, TOKENIZER_CONFIG),
                "test-model".to_string(),
                LoadModelBackendsOptions {
                    trust_request_chat_template: trusted,
                    ..Default::default()
                },
                test_tokenizer(),
                &crate::registry::builtin(),
            )
            .unwrap();
            let mut request = request_with_user_text("hello");
            request.chat_options.chat_template = chat_template.map(str::to_string);
            request.chat_options.template_kwargs =
                HashMap::from([("chat_template".to_string(), kwarg)]);
            crate::ChatRequestProcessor::new(Arc::new(backend), MmInputFormat::for_test(), None)
                .prepare_for_tokenization(request)
                .await
                .map(|prepared| prepared.prompt.into_text().unwrap())
        };
        let kwarg = || serde_json::json!("from kwargs");

        assert_matches!(
            prepare(false, None, kwarg()).await,
            Err(crate::Error::UntrustedRequestChatTemplate)
        );
        assert_eq!(prepare(true, None, kwarg()).await.unwrap(), "from kwargs");
        // The top-level field wins over the kwarg, which is then not read.
        assert_eq!(
            prepare(true, Some("top-level"), kwarg()).await.unwrap(),
            "top-level"
        );
        assert_eq!(
            prepare(true, Some("top-level"), serde_json::json!(42)).await.unwrap(),
            "top-level"
        );
        // `null` leaves it unset, so the model's template renders untrusted.
        assert_eq!(
            prepare(false, None, serde_json::Value::Null).await.unwrap(),
            "model"
        );
        let error = prepare(true, None, serde_json::json!(42)).await.unwrap_err();
        assert_eq!(
            error.kind(),
            crate::ErrorKind::invalid_param("chat_template_kwargs")
        );
    }

    #[tokio::test]
    async fn only_hf_renderer_accepts_chat_template() {
        use RendererSelection::Auto;

        const HF_CONFIG: &str = r#"{"model_type":"llama"}"#;
        const NATIVE_CONFIG: &str = r#"{"model_type":"deepseek_v4"}"#;
        const TOKENIZER_CONFIG: &str = r#"{"chat_template":"{{ messages[0].content }}"}"#;
        const TEMPLATE: &str = "{{ messages[0].content }}!";

        load_backend(Auto, HF_CONFIG, TOKENIZER_CONFIG, Some(TEMPLATE)).unwrap();
        let hy_v4 = "hy_v4".parse().unwrap();
        load_backend(hy_v4, HF_CONFIG, TOKENIZER_CONFIG, Some(TEMPLATE)).unwrap();
        let Err(error) = load_backend(Auto, NATIVE_CONFIG, TOKENIZER_CONFIG, Some(TEMPLATE)) else {
            panic!("native renderers should reject --chat-template");
        };
        expect_test::expect!["--chat-template is not supported by the `deepseek_v4` renderer; use --tokenizer-mode hf to render a Jinja chat template"]
            .assert_eq(&error.to_report_string());

        let prepare = async |config_json| {
            let backend = backend_for_selection(Auto, config_json, TOKENIZER_CONFIG);
            let mut request = request_with_user_text("hello");
            request.chat_options.chat_template = Some(TEMPLATE.to_string());
            crate::ChatRequestProcessor::new(Arc::new(backend), MmInputFormat::for_test(), None)
                .prepare_for_tokenization(request)
                .await
                .unwrap_err()
        };
        // The HF renderer goes on to its trust check.
        assert_matches!(
            prepare(HF_CONFIG).await,
            crate::Error::UntrustedRequestChatTemplate
        );
        let error = prepare(NATIVE_CONFIG).await;
        assert_eq!(
            error.kind(),
            crate::ErrorKind::invalid_param("chat_template")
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
                &crate::registry::builtin(),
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
    fn unregistered_parser_name_fails_at_load() {
        let error = HfChatBackend::from_resolved_model_files(
            resolved_files(
                r#"{"model_type":"qwen2"}"#,
                r#"{"chat_template":"{{ messages[0].content }}"}"#,
            ),
            "test-model".to_string(),
            LoadModelBackendsOptions {
                tool_call_parser: ParserSelection::Explicit("json".to_string()),
                ..Default::default()
            },
            test_tokenizer(),
            &crate::registry::test_registry(),
        )
        .err()
        .unwrap();

        expect_test::expect![
            "tool parser `json` is not registered (choose from: test_tool, test_tool_alias)"
        ]
        .assert_eq(&error.to_report_string());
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
            &crate::registry::builtin(),
        )
        .unwrap();

        let prompt =
            backend.chat_renderer().render(&request_with_user_text("hello")).unwrap().prompt;
        assert_matches!(prompt, Prompt::TokenIds(_));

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
    fn language_model_only_skips_multimodal_preprocessor_config() {
        let mut files = resolved_files(
            r#"{"model_type":"deepseek_v0_vl"}"#,
            r#"{"chat_template":"{{ messages[0].content }}"}"#,
        );
        let preprocessor_config_path = files
            .config_path
            .as_ref()
            .unwrap()
            .parent()
            .unwrap()
            .join("preprocessor_config.json");
        write_json(&preprocessor_config_path, r#"{"size":[672,672]}"#);
        files.preprocessor_config_path = Some(preprocessor_config_path.clone());

        let backend = HfChatBackend::from_resolved_model_files(
            files.clone(),
            "test-model".to_string(),
            LoadModelBackendsOptions {
                language_model_only: true,
                chat_template_content_format: Default::default(),
                chat_template: None,
                default_chat_template_kwargs: HashMap::new(),
                ..Default::default()
            },
            test_tokenizer(),
            &crate::registry::builtin(),
        )
        .unwrap();

        assert!(backend.multimodal_model_info().is_none());

        let invalid_preprocessor_config = r#"{"size":[672,672]"#;
        write_json(&preprocessor_config_path, invalid_preprocessor_config);

        let error = HfChatBackend::from_resolved_model_files(
            files,
            "test-model".to_string(),
            LoadModelBackendsOptions {
                chat_template_content_format: Default::default(),
                chat_template: None,
                default_chat_template_kwargs: HashMap::new(),
                ..Default::default()
            },
            test_tokenizer(),
            &crate::registry::builtin(),
        )
        .err()
        .expect("invalid preprocessor config should fail without language_model_only");
        assert!(error.to_string().contains(&format!(
            "failed to parse {}",
            preprocessor_config_path.display()
        )));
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
    fn explicit_hf_renderer_overrides_deepseek_v32_model_type() {
        let prompt = render_prompt(
            RendererSelection::Hf,
            r#"{"model_type":"deepseek_v32"}"#,
            r#"{"chat_template":"{{ messages[0].content }}"}"#,
        );

        assert_eq!(prompt, "hello");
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

    #[tokio::test]
    async fn skip_tokenizer_init_rejects_every_chat_request() {
        let dir = tempdir().unwrap();
        write_json(
            &dir.path().join("config.json"),
            r#"{"model_type":"qwen3","vocab_size":128}"#,
        );

        let backends = super::load_model_backends(
            dir.path().to_str().unwrap(),
            LoadModelBackendsOptions {
                skip_tokenizer_init: true,
                ..Default::default()
            },
            &crate::registry::builtin(),
        )
        .await
        .unwrap();
        assert!(!backends.text_backend.has_tokenizer());

        let chat_backend = backends.chat_backend;
        let mut request = request_with_user_text("hello");
        let errors = [
            chat_backend.chat_renderer().render(&request).err().unwrap(),
            chat_backend
                .new_chat_output_processor(
                    &mut request,
                    NewChatOutputProcessorOptions {
                        tool_strict_level: None,
                    },
                )
                .err()
                .unwrap(),
        ];
        for error in errors {
            assert!(error.kind().is_invalid_request());
            assert_eq!(
                error.to_report_string(),
                "this request needs a tokenizer, which is not loaded when \
                 `--skip-tokenizer-init` is set"
            );
        }
    }

    #[tokio::test]
    async fn chat_prepare_short_circuits_invalid_text_params_before_rendering() {
        let backend = backend_for_selection(
            RendererSelection::Auto,
            r#"{"model_type":"llama"}"#,
            r#"{"chat_template":"{{ messages[0].content }}"}"#,
        );
        let processor =
            crate::ChatRequestProcessor::new(Arc::new(backend), MmInputFormat::for_test(), None);

        // Include an untrusted per-request template so reaching the renderer
        // would fail with `UntrustedRequestChatTemplate` instead of the shared
        // `vllm-text` parameter error.
        let base_request = || {
            let mut request = request_with_user_text("hello");
            request.chat_options.chat_template = Some("{{ messages[0].content }}!".to_string());
            request
        };

        type Mutate = fn(&mut ChatRequest);
        let cases: &[(&str, Mutate, crate::ErrorKind)] = &[
            (
                "temperature",
                |r| r.sampling_params.temperature = Some(3.0),
                crate::ErrorKind::invalid_param("temperature"),
            ),
            (
                "max_tokens",
                |r| r.sampling_params.max_tokens = Some(0),
                crate::ErrorKind::invalid_param("max_tokens"),
            ),
            (
                "min_tokens > max_tokens",
                |r| {
                    r.sampling_params.min_tokens = Some(10);
                    r.sampling_params.max_tokens = Some(5);
                },
                crate::ErrorKind::invalid_request(),
            ),
            (
                "logprobs",
                |r| r.sampling_params.logprobs = Some(-2),
                crate::ErrorKind::invalid_param("logprobs"),
            ),
            (
                "stop",
                |r| r.decode_options.stop_strings = Some(vec![String::new()]),
                crate::ErrorKind::invalid_param("stop"),
            ),
            (
                "cache_salt",
                |r| r.cache_salt = Some(String::new()),
                crate::ErrorKind::invalid_param("cache_salt"),
            ),
        ];

        for &(label, mutate, expected_kind) in cases {
            let mut request = base_request();
            mutate(&mut request);
            let error = processor.prepare_for_tokenization(request).await.expect_err(label);
            assert_eq!(error.kind(), expected_kind, "{label}: {error}");
        }
    }
}
