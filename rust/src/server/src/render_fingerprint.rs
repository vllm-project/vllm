// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context as _, Result, bail};
use ryu_js::Buffer;
use serde::Serialize;
use serde_json::{Number, Value};
use sha2::{Digest as _, Sha256};
use thiserror_ext::AsReport as _;
use tracing::{debug, info};
use vllm_chat::RendererSelection;
use vllm_text::backend::hf::ResolvedModelFiles;

use crate::config::ServerConfig;

const RENDER_FINGERPRINT_SCHEMA: u8 = 1;
const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

#[derive(Debug, Serialize)]
struct RenderFingerprintManifest {
    schema: u8,
    files: BTreeMap<String, Option<String>>,
    flags: RenderFingerprintFlags,
}

#[derive(Debug, Serialize)]
struct RenderFingerprintFlags {
    tokenizer_mode: RendererSelection,
    config_format: &'static str,
    trust_remote_code: bool,
    chat_template: Option<String>,
    chat_template_fallback: Option<String>,
    chat_template_content_format: String,
    default_chat_template_kwargs: Option<BTreeMap<String, Value>>,
    reasoning_parser: Option<String>,
    reasoning_effort_map: Option<BTreeMap<String, String>>,
    anthropic_disabled_thinking_effort: &'static str,
    exclude_tools_when_tool_choice_none: bool,
    hf_overrides: Option<BTreeMap<String, Value>>,
    mm_processor_kwargs: Option<BTreeMap<String, Value>>,
    media_io_kwargs: Option<Value>,
    language_model_only: bool,
    interleave_mm_strings: bool,
    video_pruning_rate: Option<Value>,
    video_pruning_method: Option<String>,
    max_model_len: Option<u64>,
    trust_request_chat_template: bool,
}

pub(crate) async fn for_server(
    config: &ServerConfig,
    renderer: Option<RendererSelection>,
    tokenizer_library: Option<&str>,
    max_model_len: u64,
    multimodal: bool,
    files: &ResolvedModelFiles,
) -> Result<String> {
    let default_chat_template_kwargs =
        config.default_chat_template_kwargs.as_ref().and_then(optional_canonical_map);
    fingerprint_with_identity(
        renderer,
        tokenizer_library,
        manifest(
            flags(
                config.renderer.clone(),
                config.chat_template.as_deref(),
                optional_canonical_map(&config.hf_overrides.0),
                default_chat_template_kwargs,
                optional_reasoning_effort_map(&config.reasoning_effort_map),
                reasoning_parser(&config.reasoning_parser),
                config.exclude_tools_when_tool_choice_none,
                config.chat_template_content_format.to_string(),
                optional_canonical_map(&config.mm_processor_kwargs),
                config.language_model_only,
                multimodal.then_some(max_model_len),
                config.trust_request_chat_template,
            )?,
            file_fingerprints(files).await?,
        ),
    )
}

/// Preserve startup when an optional compatibility fingerprint cannot be built.
pub(crate) fn log_failure_and_omit(result: Result<String>) -> Option<String> {
    result
        .inspect_err(|error| {
            tracing::warn!(
                error = %error.as_report(),
                "could not compute render fingerprint; it will not be reported"
            );
        })
        .ok()
}

fn flags(
    tokenizer_mode: RendererSelection,
    chat_template: Option<&str>,
    hf_overrides: Option<BTreeMap<String, Value>>,
    default_chat_template_kwargs: Option<BTreeMap<String, Value>>,
    reasoning_effort_map: Option<BTreeMap<String, String>>,
    reasoning_parser: Option<String>,
    exclude_tools_when_tool_choice_none: bool,
    chat_template_content_format: String,
    mm_processor_kwargs: Option<BTreeMap<String, Value>>,
    language_model_only: bool,
    max_model_len: Option<u64>,
    trust_request_chat_template: bool,
) -> Result<RenderFingerprintFlags> {
    Ok(RenderFingerprintFlags {
        tokenizer_mode,
        config_format: "auto",
        trust_remote_code: false,
        chat_template: configured_chat_template(chat_template)?,
        chat_template_fallback: None,
        chat_template_content_format,
        default_chat_template_kwargs,
        reasoning_parser,
        reasoning_effort_map,
        // The Messages route always maps disabled thinking to this effort.
        anthropic_disabled_thinking_effort: "none",
        exclude_tools_when_tool_choice_none,
        hf_overrides,
        mm_processor_kwargs,
        // `--media-io-kwargs` is an `Unsupported` argument, so it is never set.
        media_io_kwargs: None,
        language_model_only,
        interleave_mm_strings: false,
        video_pruning_rate: None,
        video_pruning_method: None,
        max_model_len,
        trust_request_chat_template,
    })
}

fn manifest(
    flags: RenderFingerprintFlags,
    files: BTreeMap<String, Option<String>>,
) -> RenderFingerprintManifest {
    RenderFingerprintManifest {
        schema: RENDER_FINGERPRINT_SCHEMA,
        files,
        flags,
    }
}

fn fingerprint_with_identity(
    renderer: Option<RendererSelection>,
    tokenizer_library: Option<&str>,
    manifest: RenderFingerprintManifest,
) -> Result<String> {
    let payload = canonical_json(&manifest)?;
    let renderer = renderer.map(|renderer| renderer.to_string()).unwrap_or_else(|| "none".into());
    let tokenizer_library = tokenizer_library.unwrap_or("none");
    let tag = format!(
        "vllm-rs/{};renderer={renderer};tokenizer={tokenizer_library}",
        vllm_build_info::VERSION,
    );
    let render_fingerprint = format!(
        "rf{RENDER_FINGERPRINT_SCHEMA}:{:x}:{tag}",
        Sha256::digest(payload)
    );
    debug!(?manifest, "computed render fingerprint manifest");
    info!(%render_fingerprint, "computed render fingerprint");
    Ok(render_fingerprint)
}

fn canonical_json(value: impl Serialize) -> Result<Vec<u8>> {
    let value =
        serde_json::to_value(value).context("failed to serialize render fingerprint manifest")?;
    let mut output = Vec::new();
    append_canonical_json(&value, &mut output)?;
    Ok(output)
}

fn append_canonical_json(value: &Value, output: &mut Vec<u8>) -> Result<()> {
    match value {
        Value::Null => output.extend_from_slice(b"null"),
        Value::Bool(value) => output.extend_from_slice(if *value { b"true" } else { b"false" }),
        Value::Number(number) => append_canonical_number(number, output)?,
        Value::String(value) => serde_json::to_writer(&mut *output, value)
            .context("failed to serialize render fingerprint string")?,
        Value::Array(values) => {
            output.push(b'[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    output.push(b',');
                }
                append_canonical_json(value, output)?;
            }
            output.push(b']');
        }
        Value::Object(values) => {
            let mut values = values.iter().collect::<Vec<_>>();
            values.sort_unstable_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));

            output.push(b'{');
            for (index, (key, value)) in values.into_iter().enumerate() {
                if index != 0 {
                    output.push(b',');
                }
                serde_json::to_writer(&mut *output, key)
                    .context("failed to serialize render fingerprint key")?;
                output.push(b':');
                append_canonical_json(value, output)?;
            }
            output.push(b'}');
        }
    }
    Ok(())
}

fn append_canonical_number(number: &Number, output: &mut Vec<u8>) -> Result<()> {
    if let Some(value) = number.as_i64() {
        if value.unsigned_abs() > MAX_SAFE_INTEGER {
            bail!("integer outside ±(2^53 - 1) in render fingerprint manifest");
        }
        output.extend_from_slice(value.to_string().as_bytes());
    } else if let Some(value) = number.as_u64() {
        if value > MAX_SAFE_INTEGER {
            bail!("integer outside ±(2^53 - 1) in render fingerprint manifest");
        }
        output.extend_from_slice(value.to_string().as_bytes());
    } else if let Some(value) = number.as_f64() {
        if !value.is_finite() {
            bail!("non-finite number in render fingerprint manifest");
        }
        if value == 0.0 {
            output.push(b'0');
        } else {
            let mut buffer = Buffer::new();
            output.extend_from_slice(buffer.format_finite(value).as_bytes());
        }
    } else {
        bail!("unsupported number in render fingerprint manifest");
    }
    Ok(())
}

#[cfg(test)]
fn fingerprint(renderer: RendererSelection, manifest: RenderFingerprintManifest) -> Result<String> {
    fingerprint_with_identity(Some(renderer), Some("fastokens/test"), manifest)
}

async fn file_fingerprints(files: &ResolvedModelFiles) -> Result<BTreeMap<String, Option<String>>> {
    files
        .fingerprint_files()
        .await?
        .into_iter()
        .map(|(name, path)| Ok((name, fingerprint_file(path.as_deref())?)))
        .collect()
}

fn fingerprint_file(path: Option<&Path>) -> Result<Option<String>> {
    path.map(|path| {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read renderer input {}", path.display()))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    })
    .transpose()
}

fn configured_chat_template(template: Option<&str>) -> Result<Option<String>> {
    template
        .map(|template| {
            if let Some(path) = vllm_chat::configured_chat_template_path(template) {
                std::fs::read_to_string(path)
                    .with_context(|| format!("failed to read chat template {}", path.display()))
            } else {
                vllm_chat::resolve_chat_template(template).map_err(Into::into)
            }
        })
        .transpose()
}

fn optional_canonical_map<'a>(
    values: impl IntoIterator<Item = (&'a String, &'a Value)>,
) -> Option<BTreeMap<String, Value>> {
    let values = values
        .into_iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<BTreeMap<_, _>>();
    (!values.is_empty()).then_some(values)
}

fn optional_reasoning_effort_map(
    values: &HashMap<crate::ReasoningEffort, String>,
) -> Option<BTreeMap<String, String>> {
    let values = values
        .iter()
        .map(|(effort, value)| (effort.as_str().to_string(), value.clone()))
        .collect::<BTreeMap<_, _>>();
    (!values.is_empty()).then_some(values)
}

fn reasoning_parser(selection: &vllm_chat::ParserSelection) -> Option<String> {
    (!matches!(selection, vllm_chat::ParserSelection::Auto)).then(|| selection.to_string())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use vllm_chat::{ChatTemplateContentFormatOption, ParserSelection, RendererSelection};
    use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;

    use super::*;
    use crate::config::HttpListenerMode;
    use crate::fingerprint::FingerprintMode;

    const TEST_TOKENIZER_LIBRARY: &str = "fastokens/test";

    fn server_config(model: &str) -> ServerConfig {
        ServerConfig {
            model: model.to_string(),
            revision: None,
            tokenizer: None,
            hf_config: None,
            skip_tokenizer_init: false,
            hf_token: None,
            hf_overrides: Default::default(),
            generation_config: Default::default(),
            override_generation_config: Default::default(),
            served_model_name: Vec::new(),
            listener_mode: HttpListenerMode::InheritedFd { fd: -1 },
            grpc_listener_mode: None,
            tool_call_parser: ParserSelection::Auto,
            reasoning_parser: ParserSelection::Auto,
            tool_strict_level: None,
            structured_outputs_backend: StructuredOutputBackend::default(),
            renderer: RendererSelection::Hf,
            language_model_only: false,
            chat_template: None,
            decisions_read_strategy: None,
            default_chat_template_kwargs: None,
            reasoning_effort_map: HashMap::new(),
            trust_request_chat_template: false,
            exclude_tools_when_tool_choice_none: false,
            limit_mm_per_prompt: Default::default(),
            mm_processor_kwargs: HashMap::new(),
            media_access: Default::default(),
            media_concurrency: std::num::NonZeroUsize::new(4).unwrap(),
            chat_template_content_format: ChatTemplateContentFormatOption::Auto,
            max_logprobs: None,
            api_server_options: Default::default(),
            fingerprint_mode: FingerprintMode::default(),
            cors: Default::default(),
            access_log: Default::default(),
            tls: None,
            root_path: None,
            api_keys: Vec::new(),
            keep_alive_on_engine_death: false,
            shutdown_timeout: Duration::ZERO,
            keep_alive_timeout: Duration::ZERO,
        }
    }

    async fn model_files() -> (tempfile::TempDir, ResolvedModelFiles) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"tokenizer_class":"TokenizersBackend"}"#,
        )
        .unwrap();
        std::fs::write(dir.path().join("config.json"), "{}").unwrap();
        let files = ResolvedModelFiles::new(dir.path().to_str().unwrap(), None).await.unwrap();
        (dir, files)
    }

    fn test_manifest() -> RenderFingerprintManifest {
        manifest(
            RenderFingerprintFlags {
                tokenizer_mode: RendererSelection::Auto,
                config_format: "auto",
                trust_remote_code: false,
                chat_template: None,
                chat_template_fallback: None,
                chat_template_content_format: "auto".to_string(),
                default_chat_template_kwargs: None,
                reasoning_parser: None,
                reasoning_effort_map: None,
                anthropic_disabled_thinking_effort: "none",
                exclude_tools_when_tool_choice_none: false,
                hf_overrides: None,
                mm_processor_kwargs: None,
                media_io_kwargs: None,
                language_model_only: false,
                interleave_mm_strings: false,
                video_pruning_rate: None,
                video_pruning_method: None,
                max_model_len: None,
                trust_request_chat_template: false,
            },
            BTreeMap::from([("tokenizer.json".to_string(), Some("abc".to_string()))]),
        )
    }

    #[test]
    fn render_fingerprint_is_stable_for_the_same_inputs() {
        let first = fingerprint(RendererSelection::Hf, test_manifest()).unwrap();
        let second = fingerprint(RendererSelection::Hf, test_manifest()).unwrap();

        assert_eq!(first, second);
        assert!(first.starts_with("rf1:"));
        assert_eq!(first.split(':').count(), 3);
        assert!(first.contains(":vllm-rs/"));
        assert!(first.contains(";renderer=hf;tokenizer=fastokens/test"));
    }

    #[test]
    fn render_fingerprint_changes_with_rendering_inputs() {
        let baseline = fingerprint(RendererSelection::Hf, test_manifest()).unwrap();

        let mut changed_manifest = test_manifest();
        changed_manifest.flags.default_chat_template_kwargs = Some(BTreeMap::from([(
            "enable_thinking".to_string(),
            serde_json::json!(false),
        )]));
        assert_ne!(
            baseline,
            fingerprint(RendererSelection::Hf, changed_manifest).unwrap()
        );

        let mut changed_manifest = test_manifest();
        changed_manifest.flags.hf_overrides = Some(BTreeMap::from([(
            "rope_scaling".to_string(),
            serde_json::json!({"factor": 4}),
        )]));
        assert_ne!(
            baseline,
            fingerprint(RendererSelection::Hf, changed_manifest).unwrap()
        );

        let mut changed_manifest = test_manifest();
        changed_manifest
            .files
            .insert("tokenizer.json".to_string(), Some("def".to_string()));
        assert_ne!(
            baseline,
            fingerprint(RendererSelection::Hf, changed_manifest).unwrap()
        );
    }

    #[test]
    fn render_fingerprint_canonicalizes_nested_json_keys() {
        let mut first_nested = serde_json::Map::new();
        first_nested.insert("second".to_string(), serde_json::json!(2));
        first_nested.insert("first".to_string(), serde_json::json!(1));
        let mut second_nested = serde_json::Map::new();
        second_nested.insert("first".to_string(), serde_json::json!(1));
        second_nested.insert("second".to_string(), serde_json::json!(2));

        let mut first_manifest = test_manifest();
        first_manifest.flags.hf_overrides = Some(BTreeMap::from([(
            "nested".to_string(),
            serde_json::json!([{"value": first_nested}]),
        )]));
        let mut second_manifest = test_manifest();
        second_manifest.flags.hf_overrides = Some(BTreeMap::from([(
            "nested".to_string(),
            serde_json::json!([{"value": second_nested}]),
        )]));

        assert_eq!(
            fingerprint(RendererSelection::Hf, first_manifest).unwrap(),
            fingerprint(RendererSelection::Hf, second_manifest).unwrap()
        );
    }

    #[test]
    fn canonical_json_matches_rfc8785_key_and_number_rules() {
        let value = serde_json::json!({
            "\u{e000}": "after supplementary-plane key",
            "😀": 1e-7,
            "nested": {"second": 2, "first": 1},
        });

        assert_eq!(
            canonical_json(value).unwrap(),
            concat!(
                "{\"nested\":{\"first\":1,\"second\":2},\"",
                "\u{1f600}",
                "\":1e-7,\"",
                "\u{e000}",
                "\":\"after supplementary-plane key\"}"
            )
            .as_bytes()
        );
        assert_eq!(
            canonical_json(serde_json::json!([-0.0, 4.0, 1e21, 0.000001])).unwrap(),
            b"[0,4,1e+21,0.000001]"
        );
        assert!(canonical_json(serde_json::json!(1u64 << 53)).is_err());
    }

    #[test]
    fn fingerprint_failures_are_omitted() {
        assert_eq!(
            log_failure_and_omit(Err(anyhow::anyhow!("bad input"))),
            None
        );
    }

    async fn server_fingerprint(
        config: &ServerConfig,
        renderer: RendererSelection,
        max_model_len: u64,
        multimodal: bool,
        files: &ResolvedModelFiles,
    ) -> String {
        for_server(
            config,
            Some(renderer),
            Some(TEST_TOKENIZER_LIBRARY),
            max_model_len,
            multimodal,
            files,
        )
        .await
        .unwrap()
    }

    /// A frontend and a worker of a text-only model may differ in
    /// `--max-model-len`; for a multimodal model it changes the prompt.
    #[tokio::test]
    async fn max_model_len_is_fingerprinted_for_multimodal_models_only() {
        let (_dir, files) = model_files().await;
        let config = server_config("org/model");
        let fingerprint = async |max_model_len, multimodal| {
            server_fingerprint(
                &config,
                RendererSelection::Hf,
                max_model_len,
                multimodal,
                &files,
            )
            .await
        };

        assert_eq!(
            fingerprint(4096, false).await,
            fingerprint(2048, false).await
        );
        assert_eq!(fingerprint(4096, true).await, fingerprint(4096, true).await);
        assert_ne!(fingerprint(4096, true).await, fingerprint(2048, true).await);
    }

    #[tokio::test]
    async fn render_fingerprint_ignores_non_rendering_options() {
        let (_dir, files) = model_files().await;
        let baseline = server_config("org/model");
        let mut changed = server_config("/models/model");
        changed.tool_call_parser = ParserSelection::Explicit("hermes".to_string());
        changed.tool_strict_level = Some(vllm_chat::ToolStrictLevel::Parameter);

        assert_eq!(
            server_fingerprint(&baseline, RendererSelection::Hf, 4096, false, &files).await,
            server_fingerprint(&changed, RendererSelection::Hf, 4096, false, &files).await
        );
    }

    #[tokio::test]
    async fn render_fingerprint_changes_with_resolved_rendering_inputs() {
        let (dir, files) = model_files().await;
        let fingerprint = async |config: &ServerConfig, renderer| {
            server_fingerprint(config, renderer, 4096, false, &files).await
        };
        let baseline = fingerprint(&server_config("org/model"), RendererSelection::Hf).await;

        let mut changed_reasoning = server_config("org/model");
        changed_reasoning.reasoning_parser = ParserSelection::None;
        assert_ne!(
            baseline,
            fingerprint(&changed_reasoning, RendererSelection::Hf).await
        );

        let mut changed_tokenizer_mode = server_config("org/model");
        changed_tokenizer_mode.renderer = RendererSelection::Auto;
        assert_ne!(
            baseline,
            fingerprint(&changed_tokenizer_mode, RendererSelection::Hf).await
        );

        let mut changed_mm_kwargs = server_config("org/model");
        changed_mm_kwargs
            .mm_processor_kwargs
            .insert("image".to_string(), serde_json::json!({"size": 256}));
        assert_ne!(
            baseline,
            fingerprint(&changed_mm_kwargs, RendererSelection::Hf).await
        );

        assert_ne!(
            baseline,
            fingerprint(
                &server_config("org/model"),
                RendererSelection::Explicit("harmony".to_string())
            )
            .await
        );

        std::fs::write(dir.path().join("config.json"), r#"{"changed":true}"#).unwrap();
        assert_ne!(
            baseline,
            fingerprint(&server_config("org/model"), RendererSelection::Hf).await
        );
    }

    #[tokio::test]
    async fn render_fingerprint_preserves_configured_template_file_text() {
        let (_dir, files) = model_files().await;
        let template = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(template.path(), "{{ messages }}\r\n").unwrap();

        let mut from_file = server_config("org/model");
        from_file.chat_template = Some(template.path().to_str().unwrap().to_string());
        let mut inline = server_config("org/model");
        inline.chat_template = Some("{{ messages }}\r\n".to_string());

        assert_eq!(
            server_fingerprint(&from_file, RendererSelection::Hf, 4096, false, &files).await,
            server_fingerprint(&inline, RendererSelection::Hf, 4096, false, &files).await
        );
    }

    /// The fixture shared with the Python frontend pins the digest both must
    /// compute from the same model files and command-line flags.
    #[tokio::test]
    async fn shared_fixture_pins_the_digest() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tests/renderers/render_fingerprint_fixture");
        let expected: Value =
            serde_json::from_slice(&std::fs::read(fixture.join("expected.json")).unwrap()).unwrap();
        let flags = &expected["manifest"]["flags"];
        let template = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(template.path(), flags["chat_template"].as_str().unwrap()).unwrap();
        let model = fixture.join("model");
        let mut config = server_config(model.to_str().unwrap());
        config.renderer = RendererSelection::Auto;
        config.chat_template = Some(template.path().to_str().unwrap().to_string());
        config.chat_template_content_format = ChatTemplateContentFormatOption::String;
        config.default_chat_template_kwargs =
            Some(serde_json::from_value(flags["default_chat_template_kwargs"].clone()).unwrap());
        config.reasoning_parser =
            ParserSelection::Explicit(flags["reasoning_parser"].as_str().unwrap().to_string());
        config.trust_request_chat_template = true;
        let files = ResolvedModelFiles::new(model.to_str().unwrap(), None).await.unwrap();

        assert_eq!(
            serde_json::to_value(file_fingerprints(&files).await.unwrap()).unwrap(),
            expected["manifest"]["files"]
        );
        let fingerprint =
            server_fingerprint(&config, RendererSelection::Hf, 4096, false, &files).await;
        assert_eq!(
            fingerprint.split(':').nth(1),
            expected["digest"].as_str(),
            "{fingerprint}"
        );
    }

    #[test]
    fn file_fingerprint_tracks_content() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("tokenizer.json");
        std::fs::write(&file, "first").unwrap();
        let first = fingerprint_file(Some(&file)).unwrap();

        std::fs::write(&file, "second").unwrap();
        let second = fingerprint_file(Some(&file)).unwrap();

        assert_ne!(first, second);
    }
}
