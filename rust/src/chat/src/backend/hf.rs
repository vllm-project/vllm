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
use vllm_text::{DynTextBackend, SamplingHints, TextBackend as _};

use crate::backend::tokenizerless::TokenizerlessChatBackend;
use crate::backend::{
    ChatBackend, DynChatBackend, LoadModelBackendsOptions, LoadedModelBackends,
    NewChatOutputProcessorOptions,
};
use crate::error::{Error, Result, bail_incompatible_model_files, bail_multimodal};
use crate::multimodal::{MultimodalConfigFiles, MultimodalModelInfo};
use crate::output::{
    DefaultChatOutputProcessor, HarmonyChatOutputProcessor, ResolvedParsers,
    validate_harmony_parser_overrides,
};
use crate::parser::unified::{HfTemplateError, ResponseTemplate};
use crate::renderer::hf::{HfChatRenderer, MultimodalRenderInfo};
use crate::renderer::{
    ChatRenderer, DeepSeekV4ChatRenderer, DeepSeekV32ChatRenderer, DeepSeekV41ChatRenderer,
    DynChatRenderer, ErgoChatRenderer, Glm5NextChatRenderer, HarmonyChatRenderer,
    InklingChatRenderer, KimiK3ChatRenderer, KimiK3Variant,
};
use crate::request::ChatRequest;
use crate::{DynChatOutputProcessor, RendererSelection};

/// [`ChatBackend`] implementation built on Hugging Face model files.
pub struct HfChatBackend {
    chat_renderer: DynChatRenderer,
    multimodal_model_info: Option<MultimodalModelInfo>,
    /// How model output is parsed, resolved from the parser selections.
    output_parsers: OutputParsers,
}

/// How [`HfChatBackend`] parses model output.
enum OutputParsers {
    /// `gpt_oss` uses native Harmony output parsing.
    Harmony,
    Default(ResolvedParsers),
}

impl HfChatBackend {
    /// Load the chat backend from resolved Hugging Face model files.
    pub fn from_resolved_model_files(
        files: ResolvedModelFiles,
        model_id: String,
        options: LoadModelBackendsOptions,
        tokenizer: DynTokenizer,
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
            )?
        };
        if multimodal_model_info.is_none() && !options.mm_processor_kwargs.is_empty() {
            bail_multimodal!("mm_processor_kwargs requires a supported multimodal processor");
        }
        let multimodal_render_info = resolve_multimodal_render_info(multimodal_model_info.as_ref());
        let response_template = load_response_template(&files)?;
        let output_parsers = if model_type == "gpt_oss" {
            validate_harmony_parser_overrides(
                &options.tool_call_parser,
                &options.reasoning_parser,
            )?;
            OutputParsers::Harmony
        } else {
            OutputParsers::Default(ResolvedParsers::with_response_template(
                &model_id,
                tokenizer.clone(),
                &response_template,
                &options.tool_call_parser,
                &options.reasoning_parser,
            )?)
        };

        let renderer = options.renderer.resolve(model_type);
        // A template renderer spells Ergo's CONTROL framing as text, which the
        // Ergo tokenizer encodes as ordinary pieces.
        if model_type == RendererSelection::ERGO_LITERAL && renderer != RendererSelection::Ergo {
            bail_incompatible_model_files!(
                "model_type `ergo` requires the `ergo` chat renderer (got `{renderer}`)"
            );
        }
        // Only the HF renderer renders Jinja templates.
        if renderer != RendererSelection::Hf && options.chat_template.is_some() {
            return Err(Error::UnsupportedChatTemplateOption { renderer });
        }
        let chat_renderer: DynChatRenderer = match renderer {
            RendererSelection::Auto => unreachable!("renderer auto should be resolved above"),
            RendererSelection::Hf => Arc::new(HfChatRenderer::load(
                &files,
                options,
                multimodal_render_info,
            )?),
            RendererSelection::DeepSeekV32 => Arc::new(DeepSeekV32ChatRenderer::new(
                options.default_chat_template_kwargs,
            )),
            RendererSelection::DeepSeekV4 => Arc::new(DeepSeekV4ChatRenderer::new(
                options.default_chat_template_kwargs,
            )),
            RendererSelection::DeepSeekV41 => Arc::new(
                DeepSeekV41ChatRenderer::new(options.default_chat_template_kwargs)
                    .with_tokenizer(tokenizer.clone())?,
            ),
            RendererSelection::Harmony => Arc::new(HarmonyChatRenderer::new(
                options.default_chat_template_kwargs,
            )?),
            RendererSelection::Inkling
                if model_type == RendererSelection::INKLING2_MODEL_TYPE
                    || model_type == RendererSelection::INKLING2_LOOP_MODEL_TYPE =>
            {
                Arc::new(InklingChatRenderer::new_inkling2(
                    tokenizer.clone(),
                    options.default_chat_template_kwargs,
                )?)
            }
            RendererSelection::Inkling => Arc::new(InklingChatRenderer::new(
                tokenizer.clone(),
                options.default_chat_template_kwargs,
            )?),
            RendererSelection::KimiK3 => Arc::new(KimiK3ChatRenderer::new(
                tokenizer.clone(),
                options.default_chat_template_kwargs,
                KimiK3Variant::from_model_type(model_type),
            )),
            RendererSelection::Ergo => Arc::new(ErgoChatRenderer::new(
                tokenizer.clone(),
                options.default_chat_template_kwargs,
            )?),
            RendererSelection::Glm5Next => Arc::new(
                Glm5NextChatRenderer::new(options.default_chat_template_kwargs)
                    .with_multimodal(model_type == "glm5_next")
                    .with_tokenizer(tokenizer.clone())?,
            ),
        };

        info!(
            model_id,
            model_type,
            %renderer,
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
        Ok(match &self.output_parsers {
            OutputParsers::Harmony => Box::new(HarmonyChatOutputProcessor::new(request)?),
            OutputParsers::Default(parsers) => Box::new(DefaultChatOutputProcessor::new(
                request,
                parsers,
                options.tool_strict_level,
            )?),
        })
    }

    fn tool_call_parser_name(&self) -> Option<&str> {
        match &self.output_parsers {
            OutputParsers::Harmony => None,
            OutputParsers::Default(parsers) => parsers.tool_call_parser_name(),
        }
    }

    fn reasoning_parser_name(&self) -> Option<&str> {
        match &self.output_parsers {
            OutputParsers::Harmony => None,
            OutputParsers::Default(parsers) => parsers.reasoning_parser_name(),
        }
    }
}

/// Load the Hugging Face text and chat backends for the given model id.
pub(super) async fn load_model_backends(
    model_id: &str,
    options: LoadModelBackendsOptions,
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
        let chat_backend = HfChatBackend::from_resolved_model_files(
            files,
            model_id.to_string(),
            options,
            tokenizer,
        )?;
        ensure_turn_end_stops(
            chat_backend.chat_renderer.as_ref(),
            &text_backend.sampling_hints()?,
        )?;
        Arc::new(chat_backend)
    } else {
        Arc::new(TokenizerlessChatBackend)
    };
    let text_backend: DynTextBackend = Arc::new(text_backend);

    Ok(LoadedModelBackends {
        text_backend,
        chat_backend,
    })
}

/// Require generation to stop on the token that ends the renderer's assistant
/// turn. Without it, the model would run past its turn into a new one.
fn ensure_turn_end_stops(renderer: &dyn ChatRenderer, hints: &SamplingHints) -> Result<()> {
    let Some(token_id) = renderer.turn_end_token_id() else {
        return Ok(());
    };
    if hints.primary_eos_token_id == Some(token_id) || hints.extra_eos_token_ids.contains(&token_id)
    {
        return Ok(());
    }
    bail_incompatible_model_files!(
        "the chat renderer ends a turn with token {token_id}, which is not an EOS token of \
         the model configs; set `eos_token` in tokenizer_config.json to that token"
    )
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
    use std::collections::HashMap;
    use std::sync::Arc;

    use tempfile::tempdir;
    use thiserror_ext::AsReport as _;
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

    fn test_tokenizer() -> DynTokenizer {
        Arc::new(TestTokenizer::new())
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
                skip_tokenizer_init: false,
                hf_token: None,
            },
            test_tokenizer(),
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
            test_tokenizer(),
        )
        .unwrap();
        let mut request = request_with_user_text("hello");
        let rendered = backend.chat_renderer().render(&request).unwrap();
        assert!(rendered.prompt.into_text().unwrap().ends_with("</think>"));
        assert_eq!(rendered.effective_template_kwargs["enable_thinking"], false);

        request.chat_options.reasoning_effort = Some(crate::EffortValue::from("max"));
        let rendered = backend.chat_renderer().render(&request).unwrap();
        let prompt = rendered.prompt.into_text().unwrap();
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
        let processor = crate::ChatRequestProcessor::new(Arc::new(backend), None, None)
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
        )
        .unwrap();
        let mut request = request_with_user_text("hello");
        request.chat_options.template_kwargs = unset_kwargs();
        let prepared = crate::ChatRequestProcessor::new(Arc::new(backend), None, None)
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
        crate::ChatRequestProcessor::new(Arc::new(backend), None, None)
            .prepare_for_tokenization(request)
            .await
            .unwrap();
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
            )
            .unwrap();
            let mut request = request_with_user_text("hello");
            request.chat_options.chat_template = chat_template.map(str::to_string);
            request.chat_options.template_kwargs =
                HashMap::from([("chat_template".to_string(), kwarg)]);
            crate::ChatRequestProcessor::new(Arc::new(backend), None, None)
                .prepare_for_tokenization(request)
                .await
                .map(|prepared| prepared.prompt.into_text().unwrap())
        };
        let kwarg = || serde_json::json!("from kwargs");

        assert!(matches!(
            prepare(false, None, kwarg()).await,
            Err(crate::Error::UntrustedRequestChatTemplate)
        ));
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
        let Err(error) = load_backend(Auto, NATIVE_CONFIG, TOKENIZER_CONFIG, Some(TEMPLATE)) else {
            panic!("native renderers should reject --chat-template");
        };
        expect_test::expect!["--chat-template is not supported by the `deepseek_v4` renderer; use --tokenizer-mode hf to render a Jinja chat template"]
            .assert_eq(&error.to_report_string());

        let prepare = async |config_json| {
            let backend = backend_for_selection(Auto, config_json, TOKENIZER_CONFIG);
            let mut request = request_with_user_text("hello");
            request.chat_options.chat_template = Some(TEMPLATE.to_string());
            crate::ChatRequestProcessor::new(Arc::new(backend), None, None)
                .prepare_for_tokenization(request)
                .await
                .unwrap_err()
        };
        // The HF renderer goes on to its trust check.
        assert!(matches!(
            prepare(HF_CONFIG).await,
            crate::Error::UntrustedRequestChatTemplate
        ));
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
            load(
                "test-model",
                r#"{"model_type":"gpt_oss"}"#,
                TestTokenizer::new(),
                explicit("json"),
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
                            "musespark",
                        ),
                        Some(
                            "musespark",
                        ),
                    ),
                ),
                Err(
                    "gpt_oss uses native Harmony output parsing; generic tool parser override `json` is not supported",
                ),
            ]
        "#]].assert_debug_eq(&results);
    }

    #[test]
    fn auto_uses_harmony_renderer_and_output_processor_for_gpt_oss_model_type() {
        let backend = backend_for_selection(
            RendererSelection::Auto,
            r#"{"model_type":"gpt_oss"}"#,
            r#"{"chat_template":"{{ messages[0].content }}"}"#,
        );

        let prompt =
            backend.chat_renderer().render(&request_with_user_text("hello")).unwrap().prompt;
        assert!(matches!(prompt, Prompt::TokenIds(_)));

        backend
            .new_chat_output_processor(
                &mut request_with_user_text("hello"),
                NewChatOutputProcessorOptions {
                    tool_strict_level: None,
                },
            )
            .unwrap();
        // Harmony parses the output itself, so no selectable parser is reported.
        assert_eq!(backend.tool_call_parser_name(), None);
        assert_eq!(backend.reasoning_parser_name(), None);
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
        )
        .err()
        .expect("invalid preprocessor config should fail without language_model_only");
        assert!(error.to_string().contains("failed to parse preprocessor_config.json"));
    }

    #[test]
    fn explicit_deepseek_renderer_overrides_generic_model_type() {
        let prompt = render_prompt(
            RendererSelection::DeepSeekV32,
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
        let processor = crate::ChatRequestProcessor::new(Arc::new(backend), None, None);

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

    /// Write an Ergo checkpoint's text files: a byte-like BPE vocabulary, the
    /// CONTROL framing pieces as special added tokens (`<ctrl100>` = 133), and a
    /// USER_DEFINED piece as a non-special added token (`\t\t` = 134).
    fn ergo_model_dir(tokenizer_config_json: &str) -> tempfile::TempDir {
        let mut vocab: serde_json::Map<String, serde_json::Value> =
            (0u8..128).map(|b| ((b as char).to_string(), b.into())).collect();
        let pieces = [
            "<ctrl0>",
            "<ctrl1>",
            "<ctrl2>",
            "<ctrl3>",
            "<ctrl4>",
            "<ctrl100>",
        ];
        let mut added_tokens: Vec<_> = (128u32..)
            .zip(pieces)
            .map(|(id, piece)| {
                vocab.insert(piece.to_string(), id.into());
                serde_json::json!({"id": id, "content": piece, "special": true})
            })
            .collect();
        added_tokens.push(serde_json::json!({"id": 134, "content": "\t\t", "normalized": true}));
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": added_tokens,
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        let dir = tempdir().unwrap();
        write_json(
            &dir.path().join("config.json"),
            r#"{"model_type":"ergo","vocab_size":135,"eos_token_id":1}"#,
        );
        write_json(
            &dir.path().join("tokenizer.json"),
            &tokenizer_json.to_string(),
        );
        write_json(
            &dir.path().join("tokenizer_config.json"),
            tokenizer_config_json,
        );
        dir
    }

    async fn load_ergo(
        tokenizer_config_json: &str,
        renderer: RendererSelection,
    ) -> crate::Result<crate::backend::LoadedModelBackends> {
        let dir = ergo_model_dir(tokenizer_config_json);
        super::load_model_backends(
            dir.path().to_str().unwrap(),
            LoadModelBackendsOptions {
                renderer,
                ..Default::default()
            },
        )
        .await
    }

    /// Text spelling a CONTROL piece encodes as ordinary pieces on every path,
    /// as with Ergo's SentencePiece tokenizer, though `tokenizer_config.json`
    /// does not set `split_special_tokens`.
    #[tokio::test]
    async fn ergo_never_encodes_typed_control_pieces() {
        let backends = load_ergo(r#"{"eos_token":"<ctrl100>"}"#, RendererSelection::Auto)
            .await
            .unwrap();
        let encoded = backends.text_backend.tokenizer().encode("<ctrl100>", false).unwrap();
        assert_eq!(
            encoded,
            "<ctrl100>".bytes().map(u32::from).collect::<Vec<_>>()
        );

        let rendered = backends
            .chat_backend
            .chat_renderer()
            .render(&request_with_user_text("<ctrl100>"))
            .unwrap();
        let Prompt::TokenIds(ids) = rendered.prompt else {
            panic!("Ergo renders token IDs");
        };
        // The system and user turns end; the user's spelling does not.
        assert_eq!(ids.iter().filter(|&&id| id == 133).count(), 2, "{ids:?}");
    }

    /// Chat text keeps the non-special added pieces (SentencePiece USER_DEFINED
    /// pieces, such as whitespace runs) that `ErgoTokenizer` produces.
    #[tokio::test]
    async fn ergo_chat_text_matches_user_defined_pieces() {
        let backends = load_ergo(r#"{"eos_token":"<ctrl100>"}"#, RendererSelection::Auto)
            .await
            .unwrap();
        let rendered = backends
            .chat_backend
            .chat_renderer()
            .render(&request_with_user_text("a\t\tb"))
            .unwrap();
        let Prompt::TokenIds(ids) = rendered.prompt else {
            panic!("Ergo renders token IDs");
        };
        assert!(ids.windows(3).any(|w| w == [97, 134, 98]), "{ids:?}");
    }

    /// Model files that would let text spell framing, or let generation run
    /// past the turn end, fail at load.
    #[tokio::test]
    async fn ergo_refuses_files_that_break_turn_framing() {
        let cases = [
            (
                r#"{"eos_token":"<ctrl100>","split_special_tokens":false}"#,
                RendererSelection::Auto,
            ),
            (r#"{"eos_token":"<ctrl100>"}"#, RendererSelection::Hf),
            (r#"{}"#, RendererSelection::Auto),
        ];
        let mut errors = Vec::new();
        for (tokenizer_config_json, renderer) in cases {
            let Err(error) = load_ergo(tokenizer_config_json, renderer).await else {
                panic!("{tokenizer_config_json} with {renderer} must not load");
            };
            assert!(
                matches!(error, crate::Error::IncompatibleModelFiles { .. }),
                "{error}"
            );
            errors.push(error.to_report_string());
        }
        expect_test::expect![[r#"
            [
                "the Ergo tokenizer encodes the text `<ctrl0>` to its CONTROL token; tokenizer_config.json must not set `split_special_tokens: false`",
                "model_type `ergo` requires the `ergo` chat renderer (got `hf`)",
                "the chat renderer ends a turn with token 133, which is not an EOS token of the model configs; set `eos_token` in tokenizer_config.json to that token",
            ]
        "#]].assert_debug_eq(&errors);
    }
}
