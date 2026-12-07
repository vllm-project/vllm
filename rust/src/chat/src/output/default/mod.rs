// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Default output processing pipeline.

mod parsers;
mod unified;

use futures::StreamExt as _;
use vllm_parser::output_grammar::{BuiltOutputGrammar, OutputGrammarContext};
use vllm_parser::unified::{CombinedParser, UnifiedParser};
use xgrammar_structural_tag::ToolChoice;
use xgrammar_structural_tag::format::Format;

pub use self::parsers::ResolvedParsers;
use self::unified::unified_event_stream;
use super::structural_tag::answer_format;
use super::structured::structured_chat_event_stream;
use crate::error::Result;
use crate::output::{ChatOutputProcessor, DynChatEventStream, DynDecodedTextEventStream};
use crate::parser::ToolStrictLevel;
use crate::request::{ChatRequest, ChatTool};
use crate::{Error, Result as ChatResult};

/// Default request-scoped output processor used by Hugging Face style chat
/// backends.
///
/// This implementation assumes the backend already emitted decoded text deltas,
/// then optionally layers unified reasoning and tool-call parsing before
/// assembling final structured chat events.
pub struct DefaultChatOutputProcessor {
    parser: Box<dyn UnifiedParser>,
    max_tool_calls: Option<usize>,
    /// Request facts the initialized parser needs to build its output grammar.
    /// Absent for the plain-text-only processor, which never builds one.
    grammar_inputs: Option<GrammarInputs>,
}

/// Request-scoped inputs for [`UnifiedParser::build_output_grammar`], captured
/// at construction because the chat request is consumed before the prompt is
/// tokenized.
struct GrammarInputs {
    tools: Vec<ChatTool>,
    tool_choice: ToolChoice,
    tool_strict_level: ToolStrictLevel,
    parallel_tool_calls: bool,
    /// The request's structured-output constraint, normalized for composition
    /// into the output grammar. The original stays on the request until an
    /// output grammar replaces it.
    answer: Option<Format>,
}

impl DefaultChatOutputProcessor {
    /// Build the default output processor and apply any parser-specific request
    /// adjustments.
    ///
    /// The request's parser is built here so that request validation, prompt
    /// rendering, and streaming all observe the same parser-adjusted
    /// request state. The parser is initialized and its output grammar built
    /// later, once the final prompt token IDs are known.
    pub fn new(
        request: &mut ChatRequest,
        parsers: &ResolvedParsers,
        tool_strict_level: Option<ToolStrictLevel>,
    ) -> ChatResult<Self> {
        let parser = parsers.create(request)?;

        if parser.preserve_special_tokens() {
            request.decode_options.skip_special_tokens = Some(false);
        }
        let tool_strict_level =
            tool_strict_level.unwrap_or_else(|| parser.default_tool_strict_level());

        Ok(Self {
            parser,
            max_tool_calls: request.max_tool_calls(),
            grammar_inputs: Some(GrammarInputs {
                tools: request.tools().to_vec(),
                tool_choice: request.tool_choice().into(),
                tool_strict_level,
                parallel_tool_calls: request.parallel_tool_calls(),
                answer: request.sampling_params.structured_outputs.as_ref().and_then(answer_format),
            }),
        })
    }

    /// Build the plain-text-only default output processor.
    ///
    /// This keeps the default structured chat-event assembly but disables both
    /// reasoning parsing and tool-call parsing completely, so that all
    /// content is treated as opaque text.
    pub fn plain_text_only() -> Self {
        Self {
            parser: Box::new(CombinedParser::plain_text_only()),
            max_tool_calls: None,
            grammar_inputs: None,
        }
    }
}

impl ChatOutputProcessor for DefaultChatOutputProcessor {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.parser.initialize(prompt_token_ids).map_err(|error| {
            Error::OutputParserInitialization {
                error: Box::new(error),
            }
        })
    }

    fn build_output_grammar(&self) -> Result<Option<BuiltOutputGrammar>> {
        let Some(inputs) = &self.grammar_inputs else {
            return Ok(None);
        };
        self.parser
            .build_output_grammar(&OutputGrammarContext {
                tools: &inputs.tools,
                tool_choice: &inputs.tool_choice,
                tool_strict_level: inputs.tool_strict_level,
                parallel_tool_calls: inputs.parallel_tool_calls,
                answer: inputs.answer.as_ref(),
            })
            .map_err(|error| Error::OutputGrammar {
                error: Box::new(error),
            })
    }

    /// Transforms a raw generate-output token stream into structured chat
    /// events through two sequential stages once text decoding has
    /// already happened:
    ///
    /// 1. [`unified_event_stream`] — reasoning and tool-call parsing
    /// 2. [`structured_chat_event_stream`] — final block assembly
    fn process(self: Box<Self>, decoded: DynDecodedTextEventStream) -> Result<DynChatEventStream> {
        let parsed = unified_event_stream(decoded, self.parser);
        let structured = structured_chat_event_stream(parsed, self.max_tool_calls);

        Ok(structured.boxed())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use thiserror_ext::AsReport as _;
    use vllm_text::tokenizer::DynTokenizer;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::{DefaultChatOutputProcessor, ResolvedParsers};
    use crate::parser::unified::{HfTemplateError, ResponseTemplate};
    use crate::parser::{ParserSelection, ToolStrictLevel};
    use crate::request::ChatRequest;

    /// Resolve the selections for `model_id` with the model's
    /// `response_template` and build one request's processor.
    fn new_processor_with_template(
        request: &mut ChatRequest,
        model_id: &str,
        tokenizer: DynTokenizer,
        response_template: &TemplateResult,
        tool_call_parser: &ParserSelection,
        reasoning_parser: &ParserSelection,
        tool_strict_level: Option<ToolStrictLevel>,
    ) -> crate::Result<DefaultChatOutputProcessor> {
        let parsers = ResolvedParsers::with_response_template(
            model_id,
            tokenizer,
            response_template,
            tool_call_parser,
            reasoning_parser,
            &crate::registry::ModelRegistry::new(),
        )?;
        DefaultChatOutputProcessor::new(request, &parsers, tool_strict_level)
    }

    fn tokenizer() -> Arc<TestTokenizer> {
        let ergo = [
            "<ctrl0>",
            "<ctrl1>",
            "<ctrl2>",
            "<ctrl3>",
            "<ctrl4>",
            "<ctrl100>",
            "<eos>",
        ];
        Arc::new(
            ergo.into_iter().zip(258..).fold(
                TestTokenizer::new()
                    .with_regular_token("<|channel>", 256)
                    .with_regular_token("<channel|>", 257),
                |tokenizer, (token, id)| tokenizer.with_special_token(token, id),
            ),
        )
    }

    type TemplateResult = Result<Arc<ResponseTemplate>, HfTemplateError>;

    fn loaded_template() -> TemplateResult {
        Ok(Arc::new(
            ResponseTemplate::from_json(&serde_json::json!({
                "start_anchor": "<|turn>model\n",
                "fields": {
                    "thinking": {"open": "<|channel>thought\n", "close": "<channel|>"},
                    "content": {"close": "<turn|>"},
                },
            }))
            .unwrap(),
        ))
    }

    fn invalid_template() -> TemplateResult {
        let error = ResponseTemplate::from_json(&serde_json::json!({"fields": {"content": {}}}))
            .unwrap_err();
        Err(error)
    }

    /// Build a processor for `model_id`, returning whether it keeps special
    /// tokens (only parsers that need them, such as `hf`, turn this on).
    fn keeps_special_tokens(
        model_id: &str,
        template: &TemplateResult,
        tool: &ParserSelection,
        reasoning: &ParserSelection,
    ) -> crate::Result<bool> {
        let mut request = ChatRequest::for_test();
        new_processor_with_template(
            &mut request,
            model_id,
            tokenizer(),
            template,
            tool,
            reasoning,
            None,
        )?;
        Ok(request.decode_options.skip_special_tokens == Some(false))
    }

    #[test]
    fn explicit_hf_uses_the_model_response_template() {
        let hf = ParserSelection::Explicit("hf".to_string());
        assert!(keeps_special_tokens("other-model", &loaded_template(), &hf, &hf).unwrap());
    }

    #[test]
    fn explicit_hf_without_usable_template_fails() {
        let hf = ParserSelection::Explicit("hf".to_string());
        let error = |template| {
            keeps_special_tokens("other-model", &template, &hf, &hf)
                .unwrap_err()
                .to_report_string()
        };
        expect_test::expect!["failed to initialize unified parser `hf`: the model's tokenizer_config.json provides no response_template"]
            .assert_eq(&error(Err(HfTemplateError::Missing)));
        expect_test::expect!["failed to initialize unified parser `hf`: invalid response_template: response_template must define 'start_anchor' or 'start_anchor_pattern'."]
            .assert_eq(&error(invalid_template()));
    }

    #[test]
    fn hf_requires_matching_parser_selections() {
        let error = keeps_special_tokens(
            "other-model",
            &loaded_template(),
            &ParserSelection::Explicit("hf".to_string()),
            &ParserSelection::None,
        )
        .unwrap_err();

        expect_test::expect!["unified parsing requires the tool and reasoning selections to resolve to the same parser; resolved tool=hf, reasoning=none"]
            .assert_eq(&format!("{error}"));
    }
}
