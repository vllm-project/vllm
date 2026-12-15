// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use thiserror::Error;
use thiserror_ext::{Construct, Macro};
pub use vllm_text::ErrorKind;

pub(crate) type BoxedError = Box<dyn std::error::Error + Send + Sync>;

#[derive(Debug, Error, Construct, Macro)]
#[thiserror_ext(macro(path = "crate::error"))]
pub enum Error {
    #[error("chat request must contain at least one message")]
    EmptyMessages,
    #[error("{renderer} renderer does not support continue_final_message")]
    UnsupportedContinueFinalMessage { renderer: &'static str },
    #[error("chat template is required but none was configured")]
    MissingChatTemplate,
    /// The chat template could not be loaded or compiled, or this renderer
    /// failed; request-caused refusals use the typed variants below.
    #[error("chat template error: {0}")]
    ChatTemplate(String),
    /// The chat template failed while rendering this request, including its
    /// `raise_exception`. The request's values usually cause it (a template
    /// filter given a list instead of a string), and a template that is broken
    /// for every request fails every request anyway, so it is the request's
    /// error, as in Python.
    #[error("{message}")]
    ChatTemplateRender { message: String },
    /// The request's own `chat_template` failed to compile.
    #[error("{message}")]
    InvalidRequestChatTemplate { message: String },
    /// `continue_final_message` without a final assistant message to
    /// continue, or the template dropped the final message.
    #[error("{message}")]
    InvalidContinueFinalMessage { message: String },
    /// The messages break a rule of the model's prompt format, such as a tool
    /// result without a matching tool call.
    #[error("{message}")]
    InvalidMessages { message: String },
    #[error("{message}")]
    InvalidChatTemplateKwargs { message: String },
    #[error("{0}")]
    InvalidReasoningEffort(String),
    #[error("{message}")]
    InvalidReasoningControl { message: String },
    #[error("chat role `{role}` is not supported by this chat renderer")]
    UnsupportedChatRole { role: String },
    #[error(
        "Chat template is passed with request, but --trust-request-chat-template is not set. \
         Refused request with untrusted chat template."
    )]
    UntrustedRequestChatTemplate,
    #[error("chat_template is not supported by this chat renderer")]
    UnsupportedRequestChatTemplate,
    #[error(
        "--chat-template is not supported by the `{renderer}` renderer; use --tokenizer-mode hf to render a Jinja chat template"
    )]
    UnsupportedChatTemplateOption { renderer: String },
    #[error(
        "unknown renderer `{name}` (expected one of: {})",
        .available_names.join(", ")
    )]
    RendererUnavailableByName {
        name: String,
        available_names: Vec<String>,
    },
    #[error("multimodal input is not supported by this chat renderer")]
    UnsupportedMultimodalRenderer,
    #[error("unsupported multimodal content: {0}")]
    UnsupportedMultimodalContent(&'static str),
    #[error("`{0}` content parts are not supported by this chat renderer")]
    UnsupportedContentPart(&'static str),
    #[error("`{modality}` input is not supported by this model")]
    UnsupportedModality { modality: String },
    #[error(
        "`{modality}` input is not supported by the Rust frontend for this model; set \
         VLLM_USE_RUST_FRONTEND=0 to serve it with the Python frontend, or pass \
         --limit-mm-per-prompt '{{\"{modality}\": 0}}' to disable it"
    )]
    RustFrontendUnsupportedModality { modality: &'static str },
    #[error("At most {limit} {modality}(s) may be provided in one prompt.")]
    MmLimitExceeded { modality: String, limit: usize },
    #[error("{message}")]
    MmUuidReference { message: String },
    #[error("invalid inline multimodal features: {message}")]
    InvalidPreprocessedMultimodal { message: String },
    /// The prompt has no placeholder left for some media items: the request's
    /// token IDs or chat template leave it out, or the media sits where the
    /// template renders none. Python's `PromptUpdateMismatchError`.
    #[error("the tokenized prompt has no placeholder for {remaining} `{modality}` item(s)")]
    MissingMultimodalPlaceholder {
        remaining: usize,
        modality: &'static str,
    },
    #[error(
        "`{modality}` features without encoder inputs require an engine that consumes encoder outputs from an EC or KV transfer"
    )]
    MissingEncoderInput { modality: String },
    #[error(
        "failed to prepare media after the last preprocessed feature range, ending at offset {offset}"
    )]
    MediaAfterPreprocessed {
        offset: usize,
        #[source]
        source: Box<Error>,
    },
    #[error(
        "the Rust frontend cannot serve multimodal input for model `{model_id}` \
         (model_type `{model_type}`); pass --language-model-only to serve it as a text-only \
         model, or set VLLM_USE_RUST_FRONTEND=0 to use the Python frontend"
    )]
    MultimodalModelUnsupported {
        model_id: String,
        model_type: String,
        /// Why dynamo-multimodal resolves no family for the checkpoint.
        #[source]
        source: Option<dynamo_multimodal::MmError>,
    },
    #[error("multimodal preprocessing error: {0}")]
    Multimodal(#[message] String),
    #[error(transparent)]
    Mm(#[from] dynamo_multimodal::MmError),
    /// A media URL or local file that was fetched or read and failed.
    #[error("failed to fetch media")]
    MediaFetch(#[source] dynamo_multimodal::MmError),
    #[error("{kind} parsing is not available for model `{model_id}`")]
    ParserUnavailableForModel {
        kind: &'static str,
        model_id: String,
    },
    #[error("{kind} parsing is disabled by frontend configuration")]
    ParserDisabled { kind: &'static str },
    #[error(
        "unified parsing requires the tool and reasoning selections to resolve to the same parser; resolved tool={tool}, reasoning={reasoning}"
    )]
    IncompatibleParserSelections { tool: String, reasoning: String },
    #[error(
        "{kind} parser `{name}` is not registered{}",
        available_parser_hint(.available_names)
    )]
    ParserUnavailableByName {
        kind: &'static str,
        name: String,
        available_names: Vec<String>,
    },
    #[error("failed to initialize {kind} parser `{name}`")]
    ParserInitialization {
        kind: &'static str,
        name: String,
        #[source]
        error: BoxedError,
    },
    /// A parser that `auto` matched by model name but cannot build for the
    /// model. This refuses the start rather than serving without the parser:
    /// a managed engine gets the same selection, and would still wait for the
    /// end of reasoning that the frontend no longer parses before applying
    /// structured outputs.
    #[error(
        "{kind} parser `{name}` was selected automatically for model `{model_id}` but cannot be used with it; select a parser explicitly, or pass `{disable}` to disable {kind} parsing"
    )]
    UnusableAutoParser {
        kind: &'static str,
        name: String,
        model_id: String,
        disable: &'static str,
        #[source]
        error: Box<Error>,
    },
    #[error("failed to initialize request output parser")]
    OutputParserInitialization {
        #[source]
        error: BoxedError,
    },
    #[error("chat request stream `{request_id}` closed before terminal output")]
    StreamClosedBeforeTerminalOutput { request_id: String },
    #[error("tool call stream state is inconsistent: {message}")]
    ToolCallStreamInvariant { message: String },
    #[error("duplicate tool name `{name}`")]
    DuplicateToolName { name: String },
    #[error("tool_choice requires at least one available tool")]
    ToolChoiceRequiresTools,
    #[error("tool_choice function `{name}` was not found in the available tools")]
    ToolChoiceFunctionNotFound { name: String },
    #[error("tool_reference `{name}` was not found in the available tools")]
    ToolReferenceNotFound { name: String },
    #[error("at least one tool must have defer_loading=false; all tools cannot be deferred")]
    AllToolsDeferred,
    #[error("failed to build output grammar")]
    OutputGrammar {
        #[source]
        error: BoxedError,
    },
    #[error(
        "Tool calling that constrains output is not supported with beam search: \
         `tool_choice` `required` or a named function, strict tools or \
         `--tool-strict-level`, or a tool parser that always constrains output."
    )]
    OutputGrammarWithBeamSearch { param: Option<&'static str> },
    #[error(transparent)]
    Text(#[from] vllm_text::Error),
    #[error(transparent)]
    Tokenizer(#[from] vllm_tokenizer::TokenizerError),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Classify this error as a client request-validation failure (with its
    /// canonical OpenAI `param`, if any), media the request names that cannot
    /// be used, a request that cannot be taken now, or an internal server
    /// failure.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Text(error) => error.kind(),
            Self::MediaAfterPreprocessed { source, .. } => source.kind(),
            Self::EmptyMessages
            | Self::UnsupportedChatRole { .. }
            | Self::ToolReferenceNotFound { .. }
            | Self::InvalidMessages { .. } => ErrorKind::invalid_param("messages"),
            Self::UnsupportedContinueFinalMessage { .. }
            | Self::InvalidContinueFinalMessage { .. } => {
                ErrorKind::invalid_param("continue_final_message")
            }
            Self::InvalidReasoningEffort(_) => ErrorKind::invalid_param("reasoning_effort"),
            Self::OutputGrammarWithBeamSearch { param } => {
                ErrorKind::InvalidRequest { param: *param }
            }
            Self::DuplicateToolName { .. } | Self::AllToolsDeferred => {
                ErrorKind::invalid_param("tools")
            }
            Self::ToolChoiceRequiresTools | Self::ToolChoiceFunctionNotFound { .. } => {
                ErrorKind::invalid_param("tool_choice")
            }
            Self::UntrustedRequestChatTemplate
            | Self::UnsupportedRequestChatTemplate
            | Self::InvalidRequestChatTemplate { .. } => ErrorKind::invalid_param("chat_template"),
            Self::InvalidChatTemplateKwargs { .. } => {
                ErrorKind::invalid_param("chat_template_kwargs")
            }
            Self::ChatTemplateRender { .. }
            | Self::InvalidReasoningControl { .. }
            | Self::ParserUnavailableForModel { .. }
            | Self::ParserDisabled { .. }
            | Self::UnsupportedMultimodalRenderer
            | Self::UnsupportedMultimodalContent(_)
            | Self::UnsupportedContentPart(_)
            | Self::UnsupportedModality { .. }
            | Self::RustFrontendUnsupportedModality { .. }
            | Self::MmLimitExceeded { .. }
            | Self::MmUuidReference { .. }
            | Self::MissingMultimodalPlaceholder { .. }
            | Self::InvalidPreprocessedMultimodal { .. }
            | Self::MissingEncoderInput { .. }
            | Self::Tokenizer(vllm_tokenizer::TokenizerError::Unavailable) => {
                ErrorKind::invalid_request()
            }
            Self::OutputGrammar { error } => match error.downcast_ref() {
                Some(vllm_parser::output_grammar::OutputGrammarError::UnsupportedRequest(_)) => {
                    ErrorKind::invalid_request()
                }
                _ => ErrorKind::Internal,
            },
            Self::Mm(error) => mm_error_kind(error),
            Self::MediaFetch(_) => ErrorKind::Unprocessable,
            Self::MissingChatTemplate
            | Self::ChatTemplate(_)
            | Self::UnsupportedChatTemplateOption { .. }
            | Self::RendererUnavailableByName { .. }
            | Self::MultimodalModelUnsupported { .. }
            | Self::Multimodal(_)
            | Self::IncompatibleParserSelections { .. }
            | Self::ParserUnavailableByName { .. }
            | Self::ParserInitialization { .. }
            | Self::UnusableAutoParser { .. }
            | Self::OutputParserInitialization { .. }
            | Self::StreamClosedBeforeTerminalOutput { .. }
            | Self::ToolCallStreamInvariant { .. }
            | Self::Tokenizer(vllm_tokenizer::TokenizerError::Backend { .. }) => {
                ErrorKind::Internal
            }
        }
    }
}

/// Classify a multimodal processing error: media the request got wrong, over
/// a limit, or in a form the family does not take is the request's; a failure
/// on this side stays a server error.
fn mm_error_kind(error: &dynamo_multimodal::MmError) -> ErrorKind {
    use dynamo_multimodal::MmError;
    match error {
        MmError::InvalidInput { .. }
        | MmError::LimitExceeded { .. }
        | MmError::Unsupported { .. } => ErrorKind::invalid_request(),
        _ => ErrorKind::Internal,
    }
}

/// Format the available-parser suffix used in user-facing error messages.
fn available_parser_hint(available_names: &[String]) -> String {
    if available_names.is_empty() {
        String::new()
    } else {
        format!(" (choose from: {})", available_names.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use itertools::Itertools as _;

    use super::*;

    /// Only what the request got wrong is a validation error, and a media URL
    /// that cannot be fetched is unprocessable; a failure on this side is not.
    #[test]
    fn multimodal_error_is_request_validation_error_only_when_the_request_is_at_fault() {
        use dynamo_multimodal::MmError;
        let errors = [
            Error::from(MmError::invalid_input("image is truncated")),
            Error::from(MmError::limit_exceeded("image is too large")),
            Error::from(MmError::unsupported("CMYK images are not supported")),
            Error::from(MmError::internal("preprocessing failed")),
            Error::MediaFetch(MmError::invalid_input(
                "media url returned HTTP 404 Not Found",
            )),
            Error::MediaFetch(MmError::internal("connection refused")),
            Error::MediaFetch(MmError::limit_exceeded("body is over the cap")),
        ];
        let rendered = errors
            .into_iter()
            .map(|error| format!("{:?}: {error}", error.kind()))
            .join("\n");
        expect![[r#"
            InvalidRequest { param: None }: image is truncated
            InvalidRequest { param: None }: image is too large
            InvalidRequest { param: None }: CMYK images are not supported
            Internal: preprocessing failed
            Unprocessable: failed to fetch media
            Unprocessable: failed to fetch media
            Unprocessable: failed to fetch media"#]]
        .assert_eq(&rendered);
    }
}
