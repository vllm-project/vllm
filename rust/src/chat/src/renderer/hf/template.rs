// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Chat template support for tokenizers using Jinja2 templates.
//!
//! This module is inlined from SMG's tokenizer crate with local adaptations:
//! - thinking-related detection/state is removed
//! - special tokens are wired to `vllm_text::backends::hf::HfSpecialTokens`

use fs_err as fs;
use std::collections::HashMap;
use std::error::Error as _;
use std::ffi::OsStr;
use std::iter;
use std::path::Path;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::Serde;
use minijinja::{Environment, Error as MinijinjaError, ErrorKind, Value};
use serde::{Deserialize, Serialize};
use serde_json::{self};
use thiserror::Error as ThisError;
use vllm_text::backend::hf::HfSpecialTokens;
use vllm_tokenizer::parse_checkpoint_json;

use super::developer::DeveloperRole;
use super::error::TemplateError;
use super::float;
use super::format::{
    ChatTemplateContentFormat, ChatTemplateContentFormatOption, ContentCapabilities, ProbeContext,
    none_effort_fallback, renders_tool_references,
};
use super::generation::{render_generation, rewrite_generation_blocks};
use super::tojson::hf_tojson_filter;
use crate::renderer::hf::{TemplateMessage, TemplateTool};
use crate::request::{ChatDocument, ChatMessage};

type Result<T> = std::result::Result<T, TemplateError>;

/// Default fuel budget for rendering request-supplied templates. Prevents
/// unbounded loops and string operations from exhausting CPU. Template
/// instructions and the data that filters and functions process consume fuel;
/// when depleted, rendering aborts with an error.
const DEFAULT_TEMPLATE_FUEL: u64 = 500_000;

/// Fuel budget for request-supplied templates from the value of
/// `VLLM_CHAT_TEMPLATE_FUEL`, if set. `0` disables the limit.
pub(super) fn request_template_fuel(value: Option<&OsStr>) -> Result<Option<u64>> {
    let fuel = match value {
        None => DEFAULT_TEMPLATE_FUEL,
        Some(value) => value
            .to_str()
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| TemplateError::InvalidFuel(value.to_owned()))?,
    };
    Ok((fuel > 0).then_some(fuel))
}

/// Render the `chat` template of `env` with `ctx`.
fn render(env: &Environment<'_>, ctx: TemplateContext<'_>) -> Result<String> {
    // Transformers binds `tools` and `documents` to `None` when absent, so
    // templates guarding with `tools is none` take the no-tools branch.
    // Serialize those defaults before `ctx` so an explicit `template_kwargs`
    // entry still applies when the corresponding request field is unset.
    #[derive(Serialize)]
    struct WithOptionalDefaults<'a> {
        tools: Option<()>,
        documents: Option<()>,
        #[serde(flatten)]
        ctx: TemplateContext<'a>,
    }

    let tmpl = env.get_template("chat")?;
    tmpl.render(Serde(WithOptionalDefaults {
        tools: None,
        documents: None,
        ctx,
    }))
    .map_err(|error| match error.kind() {
        ErrorKind::OutOfFuel => TemplateError::OutOfFuel(error),
        _ => TemplateError::Jinja(error),
    })
}

/// Whitespace handling Transformers compiles chat templates with.
pub(super) fn template_syntax() -> std::result::Result<SyntaxConfig, MinijinjaError> {
    SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()
}

/// Build a pre-configured environment with the given template string.
fn build_environment(template: String) -> Result<Environment<'static>> {
    let mut env = Environment::new();

    env.set_syntax(template_syntax()?);

    env.add_template_owned("chat".to_owned(), template)?;

    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.set_formatter(float::format_value);
    env.add_filter("string", float::string);
    env.add_filter("tojson", hf_tojson_filter);
    env.add_filter("length", length);
    env.add_filter("count", length);
    env.add_test("iterable", is_iterable);
    env.add_function("__hf_generation", render_generation);
    env.add_function("strftime_now", |format: String| {
        // Like Python on glibc, keep unknown directives and a trailing '%' literal.
        let items = chrono::format::StrftimeItems::new_lenient(&format);
        let mut output = String::new();
        chrono::Local::now()
            .format_with_items(items)
            .write_to(&mut output)
            .map_err(|_| {
                MinijinjaError::new(ErrorKind::InvalidOperation, "invalid strftime format")
            })?;
        Ok::<_, MinijinjaError>(output)
    });
    env.add_function("raise_exception", raise_exception);

    Ok(env)
}

/// Jinja2's `length` filter (alias `count`), which is Python's `len`: an
/// undefined value has length 0, so templates may guard an absent variable with
/// `var | length > 0`. Other values keep MiniJinja's behavior.
fn length(value: &Value) -> std::result::Result<usize, MinijinjaError> {
    if value.is_undefined() {
        return Ok(0);
    }
    minijinja::filters::length(value)
}

/// Jinja2's `iterable` test, matching Python's `iter(value)`: `none` is not
/// iterable, so templates guarding with `tools is iterable and tools | length > 0`
/// short-circuit when `tools` is `none` instead of failing in `length`.
fn is_iterable(value: &Value) -> bool {
    !value.is_none() && minijinja::tests::is_iterable(value)
}

/// Error source attached by [`raise_exception`], so that an exception thrown
/// by the template can be told apart from a template that fails to render.
#[derive(Debug, ThisError)]
#[error("{message}")]
struct ThrownTemplateException {
    message: String,
}

/// Throw an exception with the template's own message, aborting rendering.
fn raise_exception(message: Value) -> std::result::Result<Value, MinijinjaError> {
    let thrown = ThrownTemplateException {
        message: message.to_string(),
    };
    let error = MinijinjaError::new(
        ErrorKind::InvalidOperation,
        "chat template threw an exception",
    );
    Err(error.with_source(thrown))
}

impl TemplateError {
    /// Return the template's own message if rendering was aborted by
    /// [`raise_exception`].
    pub(super) fn thrown_message(&self) -> Option<&str> {
        let Self::Jinja(error) = self else {
            return None;
        };
        iter::successors(error.source(), |&error| error.source())
            .find_map(|error| error.downcast_ref::<ThrownTemplateException>())
            .map(|thrown| thrown.message.as_str())
    }
}

/// The variables a chat template renders with. A later field wins over an
/// earlier one of the same name: template kwargs override special tokens, and
/// the request's own fields override template kwargs, as in Python.
#[serde_with::skip_serializing_none]
#[derive(Default, Serialize)]
pub(super) struct TemplateContext<'a> {
    #[serde(flatten)]
    pub(super) special_tokens: Option<&'a HfSpecialTokens>,
    #[serde(flatten)]
    pub(super) template_kwargs: Option<&'a HashMap<String, serde_json::Value>>,
    pub(super) messages: &'a [TemplateMessage<'a>],
    pub(super) add_generation_prompt: bool,
    pub(super) continue_final_message: bool,
    pub(super) tools: Option<&'a [TemplateTool]>,
    pub(super) documents: Option<&'a [ChatDocument]>,
}

/// Load chat template from a file (`.jinja` or `.json` containing Jinja).
pub fn load_chat_template(template_path: &Path) -> Result<Option<String>> {
    let content = fs::read_to_string(template_path).map_err(TemplateError::ReadTemplateFile)?;

    if template_path.extension().is_some_and(|ext| ext == "json") {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum ChatTemplateFile {
            String(String),
            Object { chat_template: String },
        }

        let json_value =
            parse_checkpoint_json(&content).map_err(|source| TemplateError::ParseTemplateJson {
                path: template_path.to_owned(),
                source,
            })?;
        let json_template = serde_json::from_value(json_value)
            .map_err(|_| TemplateError::InvalidTemplateJson(template_path.to_owned()))?;

        return Ok(Some(match json_template {
            ChatTemplateFile::String(template) => template,
            ChatTemplateFile::Object { chat_template } => chat_template,
        }));
    }

    let template = content.trim().replace("\\n", "\n");
    Ok(Some(template))
}

/// Resolve a configured chat template value into a template string.
pub fn resolve_chat_template(chat_template: &str) -> Result<String> {
    let path = Path::new(chat_template);
    if path.exists() {
        return load_chat_template(path).map(|template| template.unwrap_or_default());
    }

    const JINJA_CHARS: [char; 3] = ['{', '}', '\n'];
    if chat_template.chars().any(|c| JINJA_CHARS.contains(&c)) {
        return Ok(chat_template.to_string());
    }

    Err(TemplateError::MissingTemplatePath(chat_template.to_owned()))
}

/// One compiled chat template with its Jinja environment and content format
/// selection.
pub(super) struct CompiledChatTemplate {
    /// Cached, fully-configured environment for one compiled template.
    env: Environment<'static>,
    content_format: ContentFormatSelection,
    developer_role: DeveloperRole,
    /// Whether the template renders `tool_reference` parts.
    renders_tool_references: bool,
    /// The effort to use for `none` if the template cannot turn reasoning off
    /// with it.
    none_effort_fallback: Option<&'static str>,
}

/// How a template's content format is chosen.
enum ContentFormatSelection {
    /// Configured with `--chat-template-content-format`.
    Configured(ChatTemplateContentFormat),
    /// Chosen per message from the template's capabilities, probed when the
    /// template is compiled.
    Auto(ContentCapabilities),
}

impl ContentFormatSelection {
    fn content_format_for(&self, message: &ChatMessage) -> ChatTemplateContentFormat {
        match self {
            Self::Configured(content_format) => *content_format,
            Self::Auto(capabilities) => capabilities.content_format_for(message),
        }
    }
}

impl CompiledChatTemplate {
    /// Compile the given chat template string into a [`CompiledChatTemplate`].
    ///
    /// Each render is limited to `fuel` units of MiniJinja fuel; `None` removes
    /// the limit. With [`ChatTemplateContentFormatOption::Auto`], the template
    /// is probed here, rendering with `probe` and under the same fuel limit.
    pub fn new(
        template: String,
        content_format: ChatTemplateContentFormatOption,
        fuel: Option<u64>,
        probe: &ProbeContext<'_>,
    ) -> Result<Self> {
        let template = rewrite_generation_blocks(template)?;
        let mut env = build_environment(template)?;
        env.set_fuel(fuel);
        let content_format = match content_format {
            ChatTemplateContentFormatOption::Auto => ContentFormatSelection::Auto(
                ContentCapabilities::probe(&|ctx| render(&env, ctx), probe),
            ),
            ChatTemplateContentFormatOption::String => {
                ContentFormatSelection::Configured(ChatTemplateContentFormat::String)
            }
            ChatTemplateContentFormatOption::OpenAi => {
                ContentFormatSelection::Configured(ChatTemplateContentFormat::OpenAi)
            }
        };
        let developer_role = DeveloperRole::probe(
            env.get_template("chat")?.source(),
            &|ctx| render(&env, ctx),
            probe,
        );
        let renders_tool_references = renders_tool_references(&|ctx| render(&env, ctx), probe);
        let none_effort_fallback = none_effort_fallback(
            &|ctx| render(&env, ctx),
            probe,
            content_format.content_format_for(&ChatMessage::user("")),
        );
        Ok(Self {
            env,
            content_format,
            developer_role,
            renders_tool_references,
            none_effort_fallback,
        })
    }

    /// Apply the compiled template to the given context and return the rendered
    /// prompt.
    pub fn apply(&self, ctx: TemplateContext<'_>) -> Result<String> {
        render(&self.env, ctx)
    }

    /// The content format to render `message` with.
    pub fn content_format_for(&self, message: &ChatMessage) -> ChatTemplateContentFormat {
        self.content_format.content_format_for(message)
    }

    /// How developer messages reach this template.
    pub fn developer_role(&self) -> DeveloperRole {
        self.developer_role
    }

    /// Whether this template renders `tool_reference` parts of messages in
    /// `content_format`: they reach it only as parts, in the `openai` format.
    pub fn renders_tool_references(&self, content_format: ChatTemplateContentFormat) -> bool {
        self.renders_tool_references && content_format == ChatTemplateContentFormat::OpenAi
    }

    /// The effort to use for `none` if this template cannot turn reasoning
    /// off with it.
    pub fn none_effort_fallback(&self) -> Option<&'static str> {
        self.none_effort_fallback
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use expect_test::expect;
    use tempfile::TempDir;
    use thiserror_ext::AsReport as _;
    use vllm_text::backend::hf::{HfSpecialTokens, NamedSpecialToken};

    use super::*;

    fn compile(
        template: String,
        content_format: ChatTemplateContentFormatOption,
    ) -> Result<CompiledChatTemplate> {
        CompiledChatTemplate::new(template, content_format, None, &ProbeContext::default())
    }

    fn content_format_for_user_message(
        template: &CompiledChatTemplate,
    ) -> ChatTemplateContentFormat {
        template.content_format_for(&ChatMessage::user("hello"))
    }

    #[test]
    fn test_chat_template_state_valid_template() {
        let template = compile(
            "{{ messages }}".to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();
        assert_eq!(
            content_format_for_user_message(&template),
            ChatTemplateContentFormat::String
        );
        let result = template.apply(TemplateContext::default()).unwrap();
        assert_eq!(result, "[]");
    }

    #[test]
    fn test_midchain_dotted_integer_lookup() {
        let template = compile(
            "{{ values.0.name }}".to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();
        let mut kwargs = HashMap::new();
        kwargs.insert("values".to_string(), serde_json::json!([{"name": "first"}]));

        let result = template
            .apply(TemplateContext {
                template_kwargs: Some(&kwargs),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(result, "first");
    }

    #[test]
    fn test_chat_template_state_invalid_template() {
        let result = compile(
            "{% invalid".to_string(),
            ChatTemplateContentFormatOption::Auto,
        );
        assert!(result.is_err());
        let err = result.err().unwrap().to_string();
        assert!(
            err.contains("failed to render jinja template"),
            "Error should explain parse failure, got: {err}"
        );
    }

    #[test]
    fn test_strftime_now_matches_transformers_contract() {
        // `strftime_now` renders local wall-clock time with strftime-style
        // formats, like the transformers Jinja environment.
        let template = compile(
            "{{ strftime_now('literal') }}|{{ strftime_now('%Y-%m-%d') }}".to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();

        let result = template.apply(TemplateContext::default()).unwrap();

        let (literal, date) = result.split_once('|').unwrap();
        assert_eq!(literal, "literal");
        let is_digit_at =
            |range: std::ops::Range<usize>| date[range].chars().all(|c| c.is_ascii_digit());
        assert!(
            date.len() == 10 && is_digit_at(0..4) && is_digit_at(5..7) && is_digit_at(8..10),
            "expected %Y-%m-%d date, got: {date}"
        );
    }

    #[test]
    fn test_strftime_now_preserves_unknown_directives_and_trailing_percent() {
        let template = compile(
            "{{ strftime_now('literal %Q %% %') }}".to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();
        let result = template.apply(TemplateContext::default()).unwrap();
        assert_eq!(result, "literal %Q % %");
    }

    #[test]
    fn test_raise_exception_returns_template_message() {
        let template = compile(
            "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '.') }}"
                .to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();
        let mut kwargs = HashMap::new();
        kwargs.insert("reasoning_effort".to_string(), serde_json::json!("high"));

        let error = template
            .apply(TemplateContext {
                template_kwargs: Some(&kwargs),
                ..Default::default()
            })
            .unwrap_err();

        assert_eq!(
            error.thrown_message(),
            Some("Unexpected reasoning effort high."),
            "expected an exception thrown by the template, got: {error:?}"
        );
    }

    #[test]
    fn test_raise_exception_in_untaken_branch_renders() {
        let template = compile(
            "{% if messages %}{{ raise_exception('unreachable') }}{% endif %}ok".to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();

        assert_eq!(template.apply(TemplateContext::default()).unwrap(), "ok");
    }

    #[test]
    fn test_unknown_function_is_not_reported_as_thrown() {
        let template = compile(
            "{{ undefined_helper('not registered') }}".to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();

        let error = template.apply(TemplateContext::default()).unwrap_err();

        assert_eq!(
            error.thrown_message(),
            None,
            "expected a jinja render error, got: {error:?}"
        );
    }

    #[test]
    fn test_length_of_undefined_is_zero() {
        // The tools guard of `examples/tool_chat_template_hermes.jinja`.
        let template = compile(
            "{% if tools is iterable and tools | length > 0 %}tools{% else %}none{% endif %} \
             {{ missing | count }} {{ [1, 2] | length }}"
                .to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();
        assert_eq!(
            template.apply(TemplateContext::default()).unwrap(),
            "none 0 2"
        );

        // Like Python's `len(None)`, `none` still has no length.
        let template = compile(
            "{{ none | length }}".to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();
        let error = template.apply(TemplateContext::default()).unwrap_err();
        expect!["failed to render jinja template: invalid operation: cannot calculate length of value of type none (in chat:1)"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn test_absent_tools_and_documents_are_none() {
        // OLMo 3 and similar templates branch on `tools is none` when no tools
        // are provided, matching Transformers' `tools=None` and `documents=None`.
        let template = compile(
            concat!(
                "{% if tools is none %}no-tools{% else %}has-tools{% endif %}|",
                "{% if documents is none %}no-docs{% else %}has-docs{% endif %}",
            )
            .to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();
        assert_eq!(
            template.apply(TemplateContext::default()).unwrap(),
            "no-tools|no-docs"
        );

        let tool = TemplateTool {
            tool_type: "function",
            function: crate::renderer::hf::TemplateToolDefinition {
                name: "get_weather".to_string(),
                description: None,
                parameters: serde_json::json!({"type": "object", "properties": {}}),
                strict: None,
                defer_loading: None,
            },
        };
        let doc: ChatDocument = [("title".to_string(), "doc".to_string())].into();
        assert_eq!(
            template
                .apply(TemplateContext {
                    tools: Some(&[tool]),
                    documents: Some(&[doc]),
                    ..Default::default()
                })
                .unwrap(),
            "has-tools|has-docs"
        );
    }

    #[test]
    fn test_none_is_not_iterable() {
        // MiniJinja's built-in `is iterable` returns true for `none`, which
        // breaks templates guarding with `tools is iterable and tools | length > 0`
        // once absent `tools` is serialized as `none`.
        let template = compile(
            "{{ none is iterable }}|{{ tools is iterable }}|{{ [1] is iterable }}|{{ 'a' is iterable }}"
                .to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();
        assert_eq!(
            template.apply(TemplateContext::default()).unwrap(),
            "False|False|True|True"
        );
    }

    #[test]
    fn test_template_kwargs_override_none_defaults_when_request_fields_unset() {
        let template = compile(
            concat!(
                "{% if documents is none %}none{% else %}{{ documents[0].title }}{% endif %}|",
                "{% if tools is none %}none{% else %}{{ tools[0].function.name }}{% endif %}",
            )
            .to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();

        let kwargs = HashMap::from([
            (
                "documents".to_string(),
                serde_json::json!([{"title": "from-kwargs"}]),
            ),
            (
                "tools".to_string(),
                serde_json::json!([{"type": "function", "function": {"name": "kwarg_tool"}}]),
            ),
        ]);
        assert_eq!(
            template
                .apply(TemplateContext {
                    template_kwargs: Some(&kwargs),
                    ..Default::default()
                })
                .unwrap(),
            "from-kwargs|kwarg_tool"
        );
    }

    /// Each turn costs a fixed number of instructions, like a chat template's message loop.
    fn render_turns(turns: usize, fuel: Option<u64>) -> Result<String> {
        let template =
            "{% for turn in turns %}{% for _ in range(10) %}{{ turn }}{% endfor %}{% endfor %}";
        let template = CompiledChatTemplate::new(
            template.to_string(),
            ChatTemplateContentFormatOption::String,
            fuel,
            &ProbeContext::default(),
        )?;
        let mut kwargs = HashMap::new();
        kwargs.insert("turns".to_string(), serde_json::json!(vec![0; turns]));
        template.apply(TemplateContext {
            template_kwargs: Some(&kwargs),
            ..Default::default()
        })
    }

    #[test]
    fn test_long_conversation_exceeds_default_fuel() {
        let error = render_turns(20_000, Some(DEFAULT_TEMPLATE_FUEL)).unwrap_err();
        expect!["chat template exceeded its fuel budget; adjust VLLM_CHAT_TEMPLATE_FUEL to override: engine ran out of fuel (in chat:1)"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn test_raised_or_disabled_fuel_renders_long_conversation() {
        render_turns(20_000, Some(5_000_000)).unwrap();
        render_turns(20_000, None).unwrap();
    }

    #[test]
    fn test_request_template_fuel_rejects_invalid_value() {
        assert_eq!(
            request_template_fuel(None).unwrap(),
            Some(DEFAULT_TEMPLATE_FUEL)
        );
        assert_eq!(
            request_template_fuel(Some("2000000".as_ref())).unwrap(),
            Some(2_000_000)
        );
        assert_eq!(request_template_fuel(Some("0".as_ref())).unwrap(), None);
        let error = request_template_fuel(Some("-1".as_ref())).unwrap_err();
        expect![[r#"VLLM_CHAT_TEMPLATE_FUEL must be a non-negative integer, got "-1""#]]
            .assert_eq(&error.to_report_string());
    }

    #[test]
    fn test_special_tokens_injected_into_context() {
        let template = "{{ bos_token }}hello{{ eos_token }}";
        let template =
            compile(template.to_string(), ChatTemplateContentFormatOption::Auto).unwrap();

        let special_tokens = HfSpecialTokens {
            bos_token: Some(NamedSpecialToken::Text("<s>".to_string())),
            eos_token: Some(NamedSpecialToken::Text("</s>".to_string())),
            ..Default::default()
        };

        let result = template
            .apply(TemplateContext {
                special_tokens: Some(&special_tokens),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(result, "<s>hello</s>");
    }

    #[test]
    fn test_special_tokens_undefined_when_not_provided() {
        let template = "{% if bos_token is defined %}{{ bos_token }}{% endif %}hello";
        let template =
            compile(template.to_string(), ChatTemplateContentFormatOption::Auto).unwrap();

        let result = template.apply(TemplateContext::default()).unwrap();
        assert_eq!(result, "hello");
    }

    #[test]
    fn test_special_tokens_partial() {
        let template =
            "{{ bos_token }}hello{% if eos_token is defined %}{{ eos_token }}{% endif %}";
        let template =
            compile(template.to_string(), ChatTemplateContentFormatOption::Auto).unwrap();

        let special_tokens = HfSpecialTokens {
            bos_token: Some(NamedSpecialToken::Text("<s>".to_string())),
            eos_token: None,
            ..Default::default()
        };

        let result = template
            .apply(TemplateContext {
                special_tokens: Some(&special_tokens),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(result, "<s>hello");
    }

    #[test]
    fn test_tojson_filter_supports_indent_and_sort_keys() {
        let template = compile(
            "{{ payload | tojson(indent=2, sort_keys=true) }}".to_string(),
            ChatTemplateContentFormatOption::Auto,
        )
        .unwrap();
        let mut kwargs = HashMap::new();
        kwargs.insert("payload".to_string(), serde_json::json!({"b": 1, "a": 2}));

        let result = template
            .apply(TemplateContext {
                template_kwargs: Some(&kwargs),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(result, "{\n  \"a\": 2,\n  \"b\": 1\n}");
    }

    #[test]
    fn test_load_chat_template_from_file_jinja() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("chat_template.jinja");
        fs::write(&path, "{{ messages }}").unwrap();

        let template = load_chat_template(&path).unwrap();

        assert_eq!(template.as_deref(), Some("{{ messages }}"));
    }

    #[test]
    fn test_resolve_chat_template_from_inline_literal() {
        let template = resolve_chat_template("{{ messages }}").unwrap();

        assert_eq!(template, "{{ messages }}");
    }

    #[test]
    fn test_resolve_chat_template_from_existing_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("chat_template.jinja");
        fs::write(&path, "{{ messages }}").unwrap();

        let template = resolve_chat_template(path.to_str().unwrap()).unwrap();

        assert_eq!(template, "{{ messages }}");
    }

    #[test]
    fn test_resolve_chat_template_rejects_missing_path_like_value() {
        let error = resolve_chat_template("missing_template.jinja").unwrap_err();

        expect![[
            r#"chat template "missing_template.jinja" looks like a file path but does not exist"#
        ]]
        .assert_eq(&error.to_report_string());
    }

    #[test]
    fn test_load_chat_template_errors_name_the_file() {
        let dir = TempDir::new().unwrap();
        let invalid_json = dir.path().join("custom.json");
        fs::write(&invalid_json, "{").unwrap();
        let invalid_shape = dir.path().join("template.json");
        fs::write(&invalid_shape, "[]").unwrap();
        let missing = dir.path().join("missing.jinja");

        let errors = [&invalid_json, &invalid_shape, &missing]
            .map(|path| load_chat_template(path).unwrap_err().to_report_string() + "\n");
        expect![[r#"
            failed to parse chat template file <dir>/custom.json: EOF parsing object at line 1 column 1
            chat template file <dir>/template.json does not contain a valid template
            failed to read chat template file: failed to open file `<dir>/missing.jinja`: No such file or directory (os error 2)
        "#]].assert_eq(&errors.concat().replace(dir.path().to_str().unwrap(), "<dir>"));
    }

    #[test]
    fn test_chat_template_state_respects_explicit_content_format_override() {
        let template = compile(
            "{% for item in messages[0].content %}{{ item.text }}{% endfor %}".to_string(),
            ChatTemplateContentFormatOption::String,
        )
        .unwrap();

        assert_eq!(
            content_format_for_user_message(&template),
            ChatTemplateContentFormat::String
        );
    }

    #[test]
    fn test_load_chat_template_from_file_json_string() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("chat_template.json");
        fs::write(&path, "\"{{ messages }}\"").unwrap();

        let template = load_chat_template(&path).unwrap();

        assert_eq!(template.as_deref(), Some("{{ messages }}"));
    }

    #[test]
    fn test_load_chat_template_from_file_json_object() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("chat_template.json");
        fs::write(&path, r#"{"chat_template":"{{ messages }}"}"#).unwrap();

        let template = load_chat_template(&path).unwrap();

        assert_eq!(template.as_deref(), Some("{{ messages }}"));
    }
}
